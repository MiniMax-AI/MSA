#pragma once

#include "deprecated/moe_tp4_mega_v0/kernel/include/sm100_m3_decode_routed_expert_fc2_sync.hpp"

namespace cutlass::m3_decode::collective {

template <class Traits>
struct Sm100M3DecodeRoutedExpertFc2Mainloop : Sm100M3DecodeRoutedExpertFc2Sync<Traits> {
  using Base = Sm100M3DecodeRoutedExpertFc2Sync<Traits>;
  using Base::accumulator_empty_barrier;
  using Base::accumulator_full_barrier;
  using Base::activation_multicast_ready_barrier;
  using Base::kAccumulatorColumns;
  using Base::kAccumulatorStages;
  using Base::kAccumulatorStageStride;
  using Base::kActivationMulticastCtas;
  using Base::kActivationScaleBytesPerStage;
  using Base::kActivationTmaWarp;
  using Base::kDependentActivationBytes;
  using Base::kEpilogueThreads;
  using Base::kEvenActivationMulticastMask;
  using Base::kFirstWeightTransactionBytes;
  using Base::kHiddenSize;
  using Base::kInstructionK;
  using Base::kIntermediateSize;
  using Base::kKStages;
  using Base::kMmaPerKTile;
  using Base::kOddActivationMulticastMask;
  using Base::kPipelineStages;
  using Base::kScaleFactorColumnsPerStage;
  using Base::kStageBytes;
  using Base::kStitchFirstOverwriteEvent;
  using Base::kStitchInitBarrierId;
  using Base::kStitchInitThreads;
  using Base::kTileK;
  using Base::kTileM;
  using Base::kWeightScaleTileBytes;
  using Base::kWeightTileBytes;
  using Base::kWeightTmaWarp;
  using Base::kWeightTransactionBytes;
  using Base::kWeightValueBytesPerStage;
  using Base::scale_ready_barrier;
  using Base::stitch_weight_scale_full_barrier;
  using Base::stitch_weight_scale_released_barrier;
  using Base::weight_empty_barrier;
  using Base::weight_full_barrier;
  using Base::weight_issued_barrier;
  using Base::worker_sync;
  using typename Base::AccumulatorShape;
  using typename Base::ElementA;
  using typename Base::ElementB;
  using typename Base::ElementScale;
  using typename Base::Params;
  using typename Base::ScaleTensorSet;
  using typename Base::Scheduler;
  using typename Base::SmemLayoutA;
  using typename Base::SmemLayoutB;
  using typename Base::SmemLayoutSFA;
  using typename Base::SmemLayoutSFB;
  using typename Base::SmemOverlay;
  using typename Base::Storage;
  using typename Base::TiledMma;
  using typename Base::UtccpOp;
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

  CUTE_DEVICE static void prefetch_weights_l2(Params const &params, int output_tile, int pair_rank,
                                              int active_experts, int lane_idx) {
    auto const *active_ids = static_cast<int32_t const *>(params.routed_active_expert_ids_ptr);
    auto const *weights = static_cast<uint8_t const *>(params.routed_fc2_w_ptr);
    auto const *scales = static_cast<uint8_t const *>(params.routed_fc2_w_sf_ptr);
    constexpr int kWeightBytesPerExpert = kHiddenSize * kIntermediateSize / 2;
    constexpr int kScaleBytesPerExpert = kHiddenSize * (kIntermediateSize / 16);
    int prefetched_experts = 0;
    for (int expert_slot = pair_rank; expert_slot < active_experts && prefetched_experts < 2;
         expert_slot += 2, ++prefetched_experts) {
      int const expert_id = active_ids[expert_slot];
      auto const *weight_tile =
          weights + expert_id * kWeightBytesPerExpert + output_tile * kWeightTileBytes;
      auto const *scale_tile =
          scales + expert_id * kScaleBytesPerExpert + output_tile * kWeightScaleTileBytes;
      for (int offset = lane_idx * 128; offset < kWeightTileBytes;
           offset += cutlass::NumThreadsPerWarp * 128) {
        asm volatile("prefetch.global.L2 [%0];" : : "l"(weight_tile + offset));
      }
      for (int offset = lane_idx * 128; offset < kWeightScaleTileBytes;
           offset += cutlass::NumThreadsPerWarp * 128) {
        asm volatile("prefetch.global.L2 [%0];" : : "l"(scale_tile + offset));
      }
    }
  }

  CUTE_DEVICE static void bind_tmem_base(ScaleTensorSet &tensors, uint32_t tmem_base,
                                         int accumulator_stage, int scale_stage = 0) {
    tensors.acc.data() = tmem_base + accumulator_stage * kAccumulatorStageStride;
    tensors.tmem_sfa.data() =
        tmem_base + kAccumulatorColumns + scale_stage * kScaleFactorColumnsPerStage;
    tensors.tmem_sfb.data() = tensors.tmem_sfa.data().get() +
                              cutlass::detail::find_tmem_tensor_col_offset(tensors.tmem_sfa);
  }

  CUTE_DEVICE static void initialize_pipeline(Storage &storage, int thread_idx,
                                              int activation_multicast_ctas) {
    if (thread_idx == 0) {
      CUTLASS_PRAGMA_UNROLL
      for (int stage = 0; stage < kPipelineStages; ++stage) {
        cute::initialize_barrier(weight_full_barrier(storage, stage)[0], 1);
        cute::initialize_barrier(weight_empty_barrier(storage, stage)[0], 1);
        cute::initialize_barrier(weight_issued_barrier(storage, stage)[0], 1);
        cute::initialize_barrier(activation_multicast_ready_barrier(storage, stage)[0],
                                 activation_multicast_ctas);
        cute::initialize_barrier(scale_ready_barrier(storage, stage)[0], 1);
      }
      CUTLASS_PRAGMA_UNROLL
      for (int stage = 0; stage < kAccumulatorStages; ++stage) {
        cute::initialize_barrier(accumulator_full_barrier(storage, stage)[0], 1);
        cute::initialize_barrier(accumulator_empty_barrier(storage, stage)[0],
                                 kEpilogueThreads / cutlass::NumThreadsPerWarp);
      }
    }
    cutlass::arch::fence_barrier_init();
    worker_sync();
  }

  CUTE_DEVICE static void
  initialize_and_preload_stitch_weight_scale(Storage &storage, Params const &params, int thread_idx,
                                             int output_tile, int expert_lane, int routed_work) {
    constexpr int kPreloadThreadStart = kActivationTmaWarp * cutlass::NumThreadsPerWarp;
    if (thread_idx >= cutlass::NumThreadsPerWarp && thread_idx < kPreloadThreadStart) {
      return;
    }
    if (thread_idx == 0) {
      cute::initialize_barrier(stitch_weight_scale_full_barrier(storage)[0], 1);
      cute::initialize_barrier(stitch_weight_scale_released_barrier(storage)[0], 1);
    }
    cutlass::arch::fence_barrier_init();
    Sm100M3DecodeNamedBarrier::sync(kStitchInitThreads, kStitchInitBarrierId);
    if (thread_idx >= kPreloadThreadStart && cute::elect_one_sync()) {
      if (expert_lane * Scheduler::kRoutedWorkPerExpert < routed_work) {
        auto const *active_ids = static_cast<int32_t const *>(params.routed_active_expert_ids_ptr);
        auto const *scales = static_cast<uint8_t const *>(params.routed_fc2_w_sf_ptr);
        constexpr int kScaleBytesPerExpert = kHiddenSize * (kIntermediateSize / 16);
        int const expert_id = active_ids[expert_lane];
        auto const *scale_tile =
            scales + expert_id * kScaleBytesPerExpert + output_tile * kWeightScaleTileBytes;
        uint64_t *scale_full = stitch_weight_scale_full_barrier(storage);
        cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(scale_full,
                                                                       kWeightScaleTileBytes);
        auto overlay = SmemOverlay{&storage};
        cute::SM90_BULK_COPY_G2S::copy(scale_tile, scale_full, overlay.stitch_weight_scale_ptr(),
                                       kWeightScaleTileBytes);
      }
    }
  }

  CUTE_DEVICE static void
  issue_activation_multicast_tma_event(Storage &storage, Params const &params, SmemOverlay overlay,
                                       int expert_slot, int event, int coordinator_rank,
                                       int cluster_rank, uint16_t multicast_mask) {
    int const stage = event % kPipelineStages;
    Sm100M3DecodeBarrier::wait(weight_issued_barrier(storage, stage),
                               full_phase<kPipelineStages>(event));
    uint64_t *full = weight_full_barrier(storage, stage);
    if (cute::elect_one_sync()) {
      cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(
          full, kDependentActivationBytes + kActivationScaleBytesPerStage);
      auto const *activation_scales = static_cast<uint8_t const *>(params.routed_mid_sf_ptr);
      cute::SM90_BULK_COPY_G2S::copy(
          activation_scales + expert_slot * kActivationScaleBytesPerStage, full,
          overlay.activation_scale_ptr(stage), kActivationScaleBytesPerStage);
      cutlass::arch::ClusterBarrier::arrive(activation_multicast_ready_barrier(storage, stage),
                                            coordinator_rank, 1);
      if (cluster_rank == coordinator_rank) {
        Sm100M3DecodeBarrier::wait(activation_multicast_ready_barrier(storage, stage),
                                   full_phase<kPipelineStages>(event));
        Sm100M3DecodeTma::load_4d_multicast_predicated(
            &params.tma.routed_mid, overlay.activation_value_ptr(stage), full, multicast_mask, 0, 0,
            0, expert_slot, 1, cute::TMA::CacheHintSm90::EVICT_LAST);
      }
    }
  }

  CUTE_DEVICE static void issue_weight_tma_event(Storage &storage, Params const &params,
                                                 SmemOverlay overlay, int output_tile,
                                                 int expert_slot, int event) {
    auto const *active_ids = static_cast<int32_t const *>(params.routed_active_expert_ids_ptr);
    auto const *scales = static_cast<uint8_t const *>(params.routed_fc2_w_sf_ptr);
    constexpr int kScaleBytesPerExpert = kHiddenSize * (kIntermediateSize / 16);
    int const expert_id = active_ids[expert_slot];
    int const stage = event % kPipelineStages;
    if (event == kStitchFirstOverwriteEvent) {
      Sm100M3DecodeBarrier::wait(stitch_weight_scale_released_barrier(storage), 0);
    }
    Sm100M3DecodeBarrier::wait(weight_empty_barrier(storage, stage),
                               empty_phase<kPipelineStages>(event));
    uint64_t *full = weight_full_barrier(storage, stage);
    if (cute::elect_one_sync()) {
      cutlass::arch::ClusterTransactionBarrier::expect_transaction(
          full, event == 0 ? kFirstWeightTransactionBytes : kWeightTransactionBytes);
      CUTLASS_PRAGMA_UNROLL
      for (int k_group = 0; k_group < 3; ++k_group) {
        Sm100M3DecodeTma::load_3d_predicated(&params.tma.routed_fc2_w,
                                             overlay.weight_value_ptr(stage) +
                                                 k_group * (kWeightValueBytesPerStage / 3),
                                             full, k_group * (kTileK / 3), output_tile * kTileM,
                                             expert_id, 1, cute::TMA::CacheHintSm90::EVICT_FIRST);
      }
      if (event != 0) {
        auto const *scale_tile =
            scales + expert_id * kScaleBytesPerExpert + output_tile * kWeightScaleTileBytes;
        cute::SM90_BULK_COPY_G2S::copy(scale_tile, full, overlay.weight_scale_ptr(stage),
                                       kWeightScaleTileBytes);
      }
      cutlass::arch::ClusterBarrier::arrive(weight_issued_barrier(storage, stage));
    }
  }

  CUTE_DEVICE static void preload_activation_events(Storage &storage, Params const &params,
                                                    int warp_idx, int expert_lane,
                                                    int expert_stride, int active_experts,
                                                    int activation_preload_events, uint32_t epoch) {
    if (warp_idx != kActivationTmaWarp || activation_preload_events == 0) {
      return;
    }
    auto overlay = SmemOverlay{&storage};
    int const cluster_rank = static_cast<int>(cute::block_rank_in_cluster());
    uint16_t const multicast_mask =
        expert_lane == 0 ? kEvenActivationMulticastMask : kOddActivationMulticastMask;
    uint32_t ready_experts = Scheduler::routed_expert_fc1_ready_mask(params, active_experts, epoch);
    CUTLASS_PRAGMA_UNROLL
    for (int expert_event = 0; expert_event < 2; ++expert_event) {
      if (expert_event >= activation_preload_events) {
        break;
      }
      int const expert_slot = expert_lane + expert_stride * expert_event;
      if (expert_slot >= active_experts) {
        break;
      }
      uint32_t const expert_bit = uint32_t{1} << expert_slot;
      if ((ready_experts & expert_bit) == 0) {
        Scheduler::wait_routed_expert_fc1_expert(params, expert_slot, epoch);
        ready_experts |= expert_bit;
      }
      issue_activation_multicast_tma_event(storage, params, overlay, expert_slot, expert_event,
                                           expert_lane, cluster_rank, multicast_mask);
    }
  }

  CUTE_DEVICE static void
  initialize_and_preload_weights(Storage &storage, Params const &params, int thread_idx,
                                 int warp_idx, int output_tile, int expert_lane, int expert_stride,
                                 int active_experts, int activation_multicast_ctas,
                                 int activation_preload_events, uint32_t epoch) {
    if (warp_idx == kActivationTmaWarp && cute::elect_one_sync() &&
        static_cast<int>(cute::block_rank_in_cluster()) == expert_lane) {
      Sm100M3DecodeTma::prefetch_tensormap(&params.tma.routed_mid);
      Sm100M3DecodeTma::prefetch_tensormap(&params.tma.routed_mid_sf);
    }
    initialize_pipeline(storage, thread_idx, activation_multicast_ctas);
    auto overlay = SmemOverlay{&storage};
    if (warp_idx == kWeightTmaWarp) {
      CUTLASS_PRAGMA_UNROLL
      for (int expert_event = 0; expert_event < 2; ++expert_event) {
        int const expert_slot = expert_lane + expert_stride * expert_event;
        if (expert_slot >= active_experts) {
          break;
        }
        issue_weight_tma_event(storage, params, overlay, output_tile, expert_slot, expert_event);
      }
    }
    preload_activation_events(storage, params, warp_idx, expert_lane, expert_stride, active_experts,
                              activation_preload_events, epoch);
  }

  CUTE_DEVICE static void load_weight_tma_pipeline(Storage &storage, Params const &params,
                                                   SmemOverlay overlay, int output_tile,
                                                   int expert_lane, int expert_stride,
                                                   int active_experts) {
    int expert_event = 2;
    for (int expert_slot = expert_lane + expert_stride * expert_event; expert_slot < active_experts;
         expert_slot += expert_stride, ++expert_event) {
      issue_weight_tma_event(storage, params, overlay, output_tile, expert_slot, expert_event);
    }
  }

  CUTE_DEVICE static void load_activation_tma_pipeline(Storage &storage, Params const &params,
                                                       SmemOverlay overlay, int expert_lane,
                                                       int expert_stride, int coordinator_rank,
                                                       int cluster_rank, uint16_t multicast_mask,
                                                       int active_experts, int initial_event,
                                                       uint32_t epoch) {
    uint32_t ready_experts = Scheduler::routed_expert_fc1_ready_mask(params, active_experts, epoch);
    int expert_event = initial_event;
    for (int expert_slot = expert_lane + expert_stride * expert_event; expert_slot < active_experts;
         expert_slot += expert_stride, ++expert_event) {
      uint32_t const expert_bit = uint32_t{1} << expert_slot;
      if ((ready_experts & expert_bit) == 0) {
        Scheduler::wait_routed_expert_fc1_expert(params, expert_slot, epoch);
        ready_experts |= expert_bit;
      }
      issue_activation_multicast_tma_event(storage, params, overlay, expert_slot, expert_event,
                                           coordinator_rank, cluster_rank, multicast_mask);
    }
  }

  CUTE_DEVICE static void mma_pipeline(Storage &storage, SmemOverlay overlay, uint32_t tmem_base,
                                       int expert_lane, int expert_stride, int active_experts) {
    auto tiled_mma = TiledMma{};
    auto tensors = make_scale_tensors(overlay, 0, 0);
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
    if (expert_lane < active_experts) {
      bind_tmem_base(tensors, tmem_base, 0, 0);
      auto tmem_sfa_compact =
          cute::make_tensor(tensors.tmem_sfa.data(), cute::filter_zeros(tensors.tmem_sfa.layout()));
      auto copy_sfa = cute::make_utccp_copy(UtccpOp{}, tmem_sfa_compact);
      auto sfa_stitch = cute::make_tensor(
          cute::make_smem_ptr(reinterpret_cast<ElementScale *>(overlay.stitch_weight_scale_ptr())),
          SmemLayoutSFA{});
      auto sfa_stitch_compact =
          cute::make_tensor(sfa_stitch.data(), cute::filter_zeros(sfa_stitch.layout()));
      auto source_stitch_sfa = cute::get_utccp_smem_desc_tensor<UtccpOp>(
          copy_sfa.get_slice(0).partition_S(sfa_stitch_compact));
      auto destination_sfa = copy_sfa.get_slice(0).partition_D(tmem_sfa_compact);
      Sm100M3DecodeBarrier::wait(stitch_weight_scale_full_barrier(storage), 0);
      if (cute::elect_one_sync()) {
        cute::copy(copy_sfa, source_stitch_sfa, destination_sfa);
      }
    }
    int expert_event = 0;
    for (int expert_slot = expert_lane; expert_slot < active_experts;
         expert_slot += expert_stride, ++expert_event) {
      int const accumulator_stage = expert_event % kAccumulatorStages;
      Sm100M3DecodeBarrier::wait(accumulator_empty_barrier(storage, accumulator_stage),
                                 empty_phase<kAccumulatorStages>(expert_event));
      CUTLASS_PRAGMA_UNROLL
      for (int k_stage = 0; k_stage < kKStages; ++k_stage) {
        int const event = expert_event * kKStages + k_stage;
        int const stage = event % kPipelineStages;
        bind_tmem_base(tensors, tmem_base, accumulator_stage, stage);
        auto tmem_sfa_compact = cute::make_tensor(tensors.tmem_sfa.data(),
                                                  cute::filter_zeros(tensors.tmem_sfa.layout()));
        auto tmem_sfb_compact = cute::make_tensor(tensors.tmem_sfb.data(),
                                                  cute::filter_zeros(tensors.tmem_sfb.layout()));
        auto copy_sfa = cute::make_utccp_copy(UtccpOp{}, tmem_sfa_compact);
        auto copy_sfb = cute::make_utccp_copy(UtccpOp{}, tmem_sfb_compact);
        auto source_sfa = cute::get_utccp_smem_desc_tensor<UtccpOp>(
            copy_sfa.get_slice(0).partition_S(sfa_compact));
        auto source_sfb = cute::get_utccp_smem_desc_tensor<UtccpOp>(
            copy_sfb.get_slice(0).partition_S(sfb_compact));
        auto destination_sfa = copy_sfa.get_slice(0).partition_D(tmem_sfa_compact);
        auto destination_sfb = copy_sfb.get_slice(0).partition_D(tmem_sfb_compact);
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
          if (event != 0) {
            cute::copy(copy_sfa, source_sfa(cute::_, cute::_, cute::_, cute::_, stage),
                       destination_sfa);
          }
          cute::copy(copy_sfb, source_sfb(cute::_, cute::_, cute::_, cute::_, stage),
                     destination_sfb);
        }
        cutlass::arch::umma_arrive(scale_ready_barrier(storage, stage));
        Sm100M3DecodeBarrier::wait(scale_ready_barrier(storage, stage),
                                   full_phase<kPipelineStages>(event));
        if (event == 0 && cute::elect_one_sync()) {
          cutlass::arch::ClusterBarrier::arrive(stitch_weight_scale_released_barrier(storage));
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
  }
};

} // namespace cutlass::m3_decode::collective
