#pragma once

#include "deprecated/moe_tp4_mega_v0/kernel/include/sm100_m3_decode_routed_expert_fc2_epilogue.hpp"

namespace cutlass::m3_decode::collective {

template <class Traits>
struct Sm100M3DecodeRoutedExpertFc2 : Sm100M3DecodeRoutedExpertFc2Epilogue<Traits> {
  using Base = Sm100M3DecodeRoutedExpertFc2Epilogue<Traits>;
  using Base::epilogue_pipeline;
  using Base::initialize_and_preload_stitch_weight_scale;
  using Base::kActivationTmaWarp;
  using Base::kAllocationColumns;
  using Base::kEpilogueThreads;
  using Base::kMmaWarp;
  using Base::kSharedAccumulatorColumns;
  using Base::kWeightTmaWarp;
  using Base::kWorkerThreads;
  using Base::load_activation_tma_pipeline;
  using Base::load_weight_tma_pipeline;
  using Base::mma_pipeline;
  using Base::worker_sync;
  using typename Base::Params;
  using typename Base::SmemOverlay;
  using typename Base::Storage;
  CUTE_DEVICE static void run(Storage &storage, Params const &params, int thread_idx, int warp_idx,
                              int output_tile, int expert_lane, int expert_stride, int pair_rank,
                              int activation_coordinator, uint16_t activation_multicast_mask,
                              int active_experts, int activation_preload_events, uint32_t epoch) {
    uint32_t const allocation_base = storage.tmem_state_ptr()[0];
    uint32_t const tmem_base = allocation_base + kSharedAccumulatorColumns;
    auto overlay = SmemOverlay{&storage};
    // Keep the loop bound in a per-thread register so independent K2 warp
    // roles can advance without uniform-control serialization.
    int pipeline_active_experts;
    asm volatile("mov.u32 %0, %1;" : "=r"(pipeline_active_experts) : "r"(active_experts));
    int const cluster_rank = static_cast<int>(cute::block_rank_in_cluster());
    if (warp_idx == kWeightTmaWarp) {
      load_weight_tma_pipeline(storage, params, overlay, output_tile, expert_lane, expert_stride,
                               pipeline_active_experts);
    } else if (warp_idx == kActivationTmaWarp) {
      load_activation_tma_pipeline(storage, params, overlay, expert_lane, expert_stride,
                                   activation_coordinator, cluster_rank, activation_multicast_mask,
                                   pipeline_active_experts, activation_preload_events, epoch);
    } else if (warp_idx == kMmaWarp) {
      mma_pipeline(storage, overlay, tmem_base, expert_lane, expert_stride,
                   pipeline_active_experts);
    } else if (thread_idx < kEpilogueThreads) {
      epilogue_pipeline(storage, params, overlay, tmem_base, output_tile, expert_lane,
                        expert_stride, pair_rank, pipeline_active_experts, thread_idx, epoch);
    }
    worker_sync();
    if (thread_idx < cutlass::NumThreadsPerWarp) {
      cute::TMEM::Allocator1Sm allocator;
      uint32_t const base =
          __shfl_sync(0xffffffffu, allocation_base, 0, cutlass::NumThreadsPerWarp);
      allocator.free(base, kAllocationColumns);
    }
  }
};

} // namespace cutlass::m3_decode::collective
