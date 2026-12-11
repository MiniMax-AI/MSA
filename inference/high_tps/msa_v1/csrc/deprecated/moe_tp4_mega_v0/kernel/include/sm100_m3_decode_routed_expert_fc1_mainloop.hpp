#pragma once

#include "deprecated/moe_tp4_mega_v0/kernel/include/sm100_m3_decode_routed_expert_fc1_route_activation.hpp"

namespace cutlass::m3_decode::collective {

template <class Traits>
struct Sm100M3DecodeRoutedExpertFc1Mainloop : Sm100M3DecodeRoutedExpertFc1RouteActivation<Traits> {
  using Base = Sm100M3DecodeRoutedExpertFc1RouteActivation<Traits>;
  using Base::kAccumulatorEmptyBarrierBase;
  using Base::kAccumulatorFullBarrierBase;
  using Base::kAccumulatorStages;
  using Base::kAccumulatorStageStride;
  using Base::kActivationScaleColumns;
  using Base::kActivationScaleOffset;
  using Base::kActivationScalePack;
  using Base::kActivationValueBytesPerStage;
  using Base::kEpilogueBarrierId;
  using Base::kEpilogueThreads;
  using Base::kKStages;
  using Base::kMmaPerKTile;
  using Base::kPipelineStages;
  using Base::kRouteTileN;
  using Base::kScaleCopyPipelineStages;
  using Base::kStageBytes;
  using Base::kTileK;
  using Base::kTileM;
  using Base::kTmaTransactionBytes;
  using Base::kWeightEmptyBarrierBase;
  using Base::kWeightFullBarrierBase;
  using Base::kWeightScaleOffset;
  using Base::kWeightValueBytesPerStage;
  using Base::kWorkerBarrierId;
  using Base::kWorkerThreads;
  using typename Base::AccumulatorShape;
  using typename Base::ElementA;
  using typename Base::ElementB;
  using typename Base::ElementScale;
  using typename Base::Params;
  using typename Base::ScaleTensorSet;
  using typename Base::SmemLayoutA;
  using typename Base::SmemLayoutB;
  using typename Base::SmemLayoutSFA;
  using typename Base::SmemLayoutSFB;
  using typename Base::SmemOverlay;
  using typename Base::Storage;
  using typename Base::TiledMma;
  using typename Base::UtccpOp;
  static constexpr int kPipelineBarrierCount = kAccumulatorEmptyBarrierBase + kAccumulatorStages;
  static_assert(kPipelineBarrierCount == Storage::kRoutedExpertFc1BarrierCount);

  CUTE_DEVICE static uint64_t *weight_full_barrier(Storage &storage, int stage) {
    return storage.phase_barrier_ptr(Storage::kRoutedExpertFc1BarrierBase + kWeightFullBarrierBase +
                                     stage);
  }

  CUTE_DEVICE static uint64_t *weight_empty_barrier(Storage &storage, int stage) {
    return storage.phase_barrier_ptr(Storage::kRoutedExpertFc1BarrierBase +
                                     kWeightEmptyBarrierBase + stage);
  }

  CUTE_DEVICE static uint64_t *accumulator_full_barrier(Storage &storage, int stage) {
    return storage.phase_barrier_ptr(Storage::kRoutedExpertFc1BarrierBase +
                                     kAccumulatorFullBarrierBase + stage);
  }

  CUTE_DEVICE static uint64_t *accumulator_empty_barrier(Storage &storage, int stage) {
    return storage.phase_barrier_ptr(Storage::kRoutedExpertFc1BarrierBase +
                                     kAccumulatorEmptyBarrierBase + stage);
  }

  CUTE_DEVICE static void worker_sync() {
    Sm100M3DecodeNamedBarrier::sync(kWorkerThreads, kWorkerBarrierId);
  }

  CUTE_DEVICE static void epilogue_sync() {
    Sm100M3DecodeNamedBarrier::sync(kEpilogueThreads, kEpilogueBarrierId);
  }

  template <int Stages> CUTE_DEVICE static uint32_t full_phase(int event) {
    return static_cast<uint32_t>((event / Stages) & 1);
  }

  template <int Stages> CUTE_DEVICE static uint32_t empty_phase(int event) {
    return static_cast<uint32_t>(1 ^ ((event / Stages) & 1));
  }

  CUTE_DEVICE static ScaleTensorSet make_scale_tensors(SmemOverlay overlay, int weight_stage,
                                                       int activation_stage) {
    auto acc = cute::make_tensor<typename TiledMma::FrgTypeC>(AccumulatorShape{});
    auto sfa = cute::make_tensor(cute::make_smem_ptr(reinterpret_cast<ElementScale *>(
                                     overlay.weight_scale_ptr(weight_stage))),
                                 SmemLayoutSFA{});
    auto sfb = cute::make_tensor(cute::make_smem_ptr(reinterpret_cast<ElementScale *>(
                                     overlay.activation_scale_ptr(activation_stage))),
                                 SmemLayoutSFB{});
    auto tmem_sfa = cute::make_tensor<typename TiledMma::FrgTypeSFA>(cute::shape(SmemLayoutSFA{}));
    auto tmem_sfb = cute::make_tensor<typename TiledMma::FrgTypeSFB>(cute::shape(SmemLayoutSFB{}));
    return {acc, sfa, sfb, tmem_sfa, tmem_sfb};
  }

  CUTE_DEVICE static void bind_tmem_base(ScaleTensorSet &tensors, uint32_t tmem_base,
                                         int accumulator_stage = 0) {
    tensors.acc.data() = tmem_base + accumulator_stage * kAccumulatorStageStride;
    tensors.tmem_sfa.data() = tmem_base + cutlass::detail::find_tmem_tensor_col_offset(tensors.acc);
    tensors.tmem_sfb.data() = tensors.tmem_sfa.data().get() +
                              cutlass::detail::find_tmem_tensor_col_offset(tensors.tmem_sfa);
  }

  CUTE_DEVICE static void initialize_pipeline(Storage &storage, int thread_idx) {
    if (thread_idx == 0) {
      CUTLASS_PRAGMA_UNROLL
      for (int stage = 0; stage < kPipelineStages; ++stage) {
        cute::initialize_barrier(weight_full_barrier(storage, stage)[0], 2);
        cute::initialize_barrier(weight_empty_barrier(storage, stage)[0], 1);
      }
      CUTLASS_PRAGMA_UNROLL
      for (int stage = 0; stage < kAccumulatorStages; ++stage) {
        cute::initialize_barrier(accumulator_full_barrier(storage, stage)[0], 1);
        cute::initialize_barrier(accumulator_empty_barrier(storage, stage)[0], 1);
      }
    }
    cutlass::arch::fence_barrier_init();
    worker_sync();
  }

  CUTE_DEVICE static void load_tma_pipeline(Storage &storage, Params const &params,
                                            SmemOverlay overlay, int expert_id, int m_tile,
                                            int tile_event, int const *route_tokens) {
    if (cute::elect_one_sync()) {
      Sm100M3DecodeTma::prefetch_tensormap(&params.tma.routed_fc1_w);
      Sm100M3DecodeTma::prefetch_tensormap(&params.tma.routed_fc1_w_sf);
      Sm100M3DecodeTma::prefetch_tensormap(&params.tma.routed_activation);
    }
    CUTLASS_PRAGMA_NO_UNROLL
    for (int k_stage = 0; k_stage < kKStages; ++k_stage) {
      int const event = tile_event * kKStages + k_stage;
      int const stage = event % kPipelineStages;
      Sm100M3DecodeBarrier::wait(weight_empty_barrier(storage, stage),
                                 empty_phase<kPipelineStages>(event));
      uint64_t *full = weight_full_barrier(storage, stage);
      if (cute::elect_one_sync()) {
        cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(full, kTmaTransactionBytes);
      }
      __syncwarp();
      if (cute::elect_one_sync()) {
        Sm100M3DecodeTma::load_3d_predicated(
            &params.tma.routed_fc1_w, overlay.weight_value_ptr(stage), full, k_stage * kTileK,
            m_tile * kTileM, expert_id, 1, cute::TMA::CacheHintSm90::EVICT_FIRST);
        Sm100M3DecodeTma::load_2d_gather4_predicated(
            &params.tma.routed_activation, overlay.activation_value_ptr(stage), full,
            k_stage * kTileK, route_tokens[0], route_tokens[1], route_tokens[2], route_tokens[3],
            1);
        Sm100M3DecodeTma::load_2d_gather4_predicated(
            &params.tma.routed_activation,
            overlay.activation_value_ptr(stage) + kActivationValueBytesPerStage / 2, full,
            k_stage * kTileK, route_tokens[4], route_tokens[5], route_tokens[6], route_tokens[7],
            1);
        Sm100M3DecodeTma::load_4d_predicated(
            &params.tma.routed_fc1_w_sf, overlay.weight_scale_ptr(stage), full, 0, 0,
            m_tile * kKStages + k_stage, expert_id, 1, cute::TMA::CacheHintSm90::EVICT_FIRST);
      }
    }
  }

  template <int PendingGroups>
  CUTE_DEVICE static void retire_activation_scale_stage(Storage &storage, int event) {
    cute::cp_async_wait<PendingGroups>();
    __syncwarp();
    if (cute::elect_one_sync()) {
      cutlass::arch::ClusterBarrier::arrive(weight_full_barrier(storage, event % kPipelineStages));
    }
  }

  template <int PendingGroups>
  CUTE_DEVICE static void drain_activation_scale_pipeline(Storage &storage, int event) {
    retire_activation_scale_stage<PendingGroups>(storage, event);
    if constexpr (PendingGroups > 0) {
      drain_activation_scale_pipeline<PendingGroups - 1>(storage, event + 1);
    }
  }

  template <int WorkBundle>
  CUTE_DEVICE static void load_activation_scale_pipeline(Storage &storage, Params const &params,
                                                         SmemOverlay overlay, int expert_slot) {
    auto const *offsets = static_cast<int32_t const *>(params.routed_expert_route_offsets_ptr);
    auto const *tokens = static_cast<int32_t const *>(params.routed_route_token_ids_ptr);
    int const route_begin = offsets[expert_slot];
    int const route_count = offsets[expert_slot + 1] - route_begin;
    int const lane = static_cast<int>(threadIdx.x) % cutlass::NumThreadsPerWarp;
    int const route_row = lane % kRouteTileN;
    int const source_route = route_row < route_count ? route_row : 0;
    int const route_token = tokens[route_begin + source_route];
    int const scale_block = lane / kRouteTileN;
    auto const *activation_scale = static_cast<uint8_t const *>(params.routed_activation_sf_ptr);

    constexpr int kEventCount = WorkBundle * kKStages;
    CUTLASS_PRAGMA_NO_UNROLL
    for (int event = 0; event < kEventCount; ++event) {
      if (event >= kScaleCopyPipelineStages) {
        retire_activation_scale_stage<kScaleCopyPipelineStages - 1>(
            storage, event - kScaleCopyPipelineStages);
      }
      int const stage = event % kPipelineStages;
      Sm100M3DecodeBarrier::wait(weight_empty_barrier(storage, stage),
                                 empty_phase<kPipelineStages>(event));
      int const k_stage = event % kKStages;
      int const scale_column = k_stage * (kTileK / 16) + scale_block * kActivationScalePack;
      auto const *source = reinterpret_cast<uint32_t const *>(
          activation_scale + route_token * kActivationScaleColumns + scale_column);
      auto *destination = reinterpret_cast<uint32_t *>(overlay.activation_scale_ptr(stage) +
                                                       scale_block * 512 + route_row * 16);
      cute::SM80_CP_ASYNC_CACHEALWAYS<uint32_t>::copy(*source, *destination);
      cute::cp_async_fence();
    }
    int const drain_event = kEventCount - kScaleCopyPipelineStages;
    drain_activation_scale_pipeline<kScaleCopyPipelineStages - 1>(storage, drain_event);
  }

  CUTE_DEVICE static void mma_pipeline(Storage &storage, SmemOverlay overlay, uint32_t tmem_base,
                                       int tile_event) {
    auto tiled_mma = TiledMma{};
    auto tensors = make_scale_tensors(overlay, 0, 0);
    int const accumulator_stage = tile_event % kAccumulatorStages;
    bind_tmem_base(tensors, tmem_base, accumulator_stage);
    Sm100M3DecodeBarrier::wait(accumulator_empty_barrier(storage, accumulator_stage),
                               empty_phase<kAccumulatorStages>(tile_event));

    auto sfa_staged_layout =
        cute::make_layout(cute::append(cute::shape(SmemLayoutSFA{}), cute::Int<kPipelineStages>{}),
                          cute::append(cute::stride(SmemLayoutSFA{}), cute::Int<kStageBytes>{}));
    auto sfb_staged_layout =
        cute::make_layout(cute::append(cute::shape(SmemLayoutSFB{}), cute::Int<kPipelineStages>{}),
                          cute::append(cute::stride(SmemLayoutSFB{}), cute::Int<kStageBytes>{}));
    auto sfa_staged = cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<ElementScale *>(overlay.weight_scale_ptr(0))),
        sfa_staged_layout);
    auto sfb_staged = cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<ElementScale *>(overlay.activation_scale_ptr(0))),
        sfb_staged_layout);
    auto sfa_compact =
        cute::make_tensor(sfa_staged.data(), cute::filter_zeros(sfa_staged.layout()));
    auto sfb_compact =
        cute::make_tensor(sfb_staged.data(), cute::filter_zeros(sfb_staged.layout()));
    auto tmem_sfa_compact =
        cute::make_tensor(tensors.tmem_sfa.data(), cute::filter_zeros(tensors.tmem_sfa.layout()));
    auto tmem_sfb_compact =
        cute::make_tensor(tensors.tmem_sfb.data(), cute::filter_zeros(tensors.tmem_sfb.layout()));
    auto copy_sfa = cute::make_utccp_copy(UtccpOp{}, tmem_sfa_compact);
    auto copy_sfb = cute::make_utccp_copy(UtccpOp{}, tmem_sfb_compact);
    auto source_sfa =
        cute::get_utccp_smem_desc_tensor<UtccpOp>(copy_sfa.get_slice(0).partition_S(sfa_compact));
    auto source_sfb =
        cute::get_utccp_smem_desc_tensor<UtccpOp>(copy_sfb.get_slice(0).partition_S(sfb_compact));
    auto destination_sfa = copy_sfa.get_slice(0).partition_D(tmem_sfa_compact);
    auto destination_sfb = copy_sfb.get_slice(0).partition_D(tmem_sfb_compact);

    CUTLASS_PRAGMA_NO_UNROLL
    for (int k_stage = 0; k_stage < kKStages; ++k_stage) {
      int const event = tile_event * kKStages + k_stage;
      int const stage = event % kPipelineStages;
      Sm100M3DecodeBarrier::wait(weight_full_barrier(storage, stage),
                                 full_phase<kPipelineStages>(event));
      auto weight = cute::make_tensor(
          cute::make_smem_ptr(reinterpret_cast<ElementA *>(overlay.weight_value_ptr(stage))),
          SmemLayoutA{});
      auto activation = cute::make_tensor(
          cute::make_smem_ptr(reinterpret_cast<ElementB *>(overlay.activation_value_ptr(stage))),
          SmemLayoutB{});
      auto fragment_a = TiledMma::make_fragment_A(weight);
      auto fragment_b = TiledMma::make_fragment_B(activation);
      if (cute::elect_one_sync()) {
        cute::copy(copy_sfa, source_sfa(cute::_, cute::_, cute::_, cute::_, stage),
                   destination_sfa);
        cute::copy(copy_sfb, source_sfb(cute::_, cute::_, cute::_, cute::_, stage),
                   destination_sfb);
      }
      CUTLASS_PRAGMA_UNROLL
      for (int k_block = 0; k_block < kMmaPerKTile; ++k_block) {
        tiled_mma.accumulate_ =
            k_stage == 0 && k_block == 0 ? cute::UMMA::ScaleOut::Zero : cute::UMMA::ScaleOut::One;
        cute::gemm(tiled_mma.with(tiled_mma.accumulate_,
                                  tensors.tmem_sfa(cute::_, cute::_, k_block),
                                  tensors.tmem_sfb(cute::_, cute::_, k_block)),
                   fragment_a(cute::_, cute::_, k_block, 0),
                   fragment_b(cute::_, cute::_, k_block, 0), tensors.acc);
      }
      cutlass::arch::umma_arrive(weight_empty_barrier(storage, stage));
    }
    cutlass::arch::umma_arrive(accumulator_full_barrier(storage, accumulator_stage));
  }
};

} // namespace cutlass::m3_decode::collective
