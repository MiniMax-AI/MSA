#pragma once
#include "deprecated/common/kernel/include/sm100_m3_decode_execution.hpp"
#include "deprecated/common/kernel/include/sm100_m3_decode_scheduler.hpp"
#include "deprecated/common/kernel/include/sm100_m3_decode_storage.hpp"
#include "cute/arch/tmem_allocator_sm100.hpp"
#include "deprecated/moe_tp4_mega_v0/kernel/include/sm100_m3_decode_routed_expert_fc1.hpp"
#include "deprecated/moe_tp4_mega_v0/kernel/include/sm100_m3_decode_routed_expert_fc2.hpp"
#include "deprecated/moe_tp4_mega_v0/kernel/include/sm100_m3_decode_router.hpp"
#include "deprecated/moe_tp4_mega_v0/kernel/include/sm100_m3_decode_shared_expert.hpp"
namespace cutlass::m3_decode::collective {
template <class Traits> struct MoeInitialTask {
  CUTLASS_DEVICE static uint32_t run(Sm100M3DecodeKernelParams<Traits> const &params,
                                     SharedStorage<Traits> &storage, uint8_t *smem, int thread_idx,
                                     int warp_idx, int lane_idx, int cluster_size, int cluster_rank,
                                     int cluster_ordinal) {
    using Scheduler = Sm100M3DecodeScheduler<Traits>;
    using SharedExpert = Sm100M3DecodeSharedExpert<Traits>;
    using FusionControl = Sm100M3DecodeSharedControl<Traits>;
    using RoutedExpertFc1 = Sm100M3DecodeRoutedExpertFc1<Traits>;
    using Router = Sm100M3DecodeRouter<Traits>;
    uint32_t shared_epoch = 0;

    bool const is_shared_cluster = cluster_size == Scheduler::kFallbackClusterSize &&
                                   cluster_ordinal >= Scheduler::kSharedFallbackClusterStart &&
                                   cluster_ordinal < Scheduler::kRoutedFallbackClusterStart;
    int const shared_worker = (cluster_ordinal - Scheduler::kSharedFallbackClusterStart) *
                                  Scheduler::kFallbackClusterSize +
                              cluster_rank;
    bool const is_shared_primary = is_shared_cluster && shared_worker < Scheduler::kSharedCtas;
    int router_expert = -1;
    if (cluster_size == Scheduler::kPreferredClusterSize) {
      router_expert = m3_decode_logical_block_idx();
    } else {
      int const fallback_cta = m3_decode_logical_block_idx() - Scheduler::kPreferredCtas;
      int const router_fallback_cta = fallback_cta - Scheduler::kSharedCtas;
      if (router_fallback_cta >= 0 && router_fallback_cta < 8) {
        router_expert = Scheduler::kPreferredCtas + router_fallback_cta;
      }
    }
    if (router_expert >= 0) {
      bool const quantize_activation = cluster_size == Scheduler::kPreferredClusterSize &&
                                       cluster_ordinal < Scheduler::kAttentionTasks;
      bool const build_schedule = Router::run_expert_normalized_input_task(
          params, smem, thread_idx, router_expert, quantize_activation ? cluster_ordinal : -1,
          cluster_rank);
      if (build_schedule) {
        auto &schedule = *reinterpret_cast<typename RoutedExpertFc1::ScheduleStorage *>(
            &storage.smem_cluster_reduction);
        RoutedExpertFc1::template build_schedule<true>(params, schedule, thread_idx,
                                                       Scheduler::routed_ready_address(params),
                                                       Scheduler::current_generation_prefix());
      }
    } else if (is_shared_primary) {
      shared_epoch = FusionControl::epoch(params, Scheduler::kPreferredCtas);
      SharedExpert::run_fc1_no_split_task(storage, params, thread_idx, warp_idx, shared_epoch,
                                          shared_worker);
    }
    if (!is_shared_primary) {
      shared_epoch = FusionControl::wait_epoch(params);
    }

    return shared_epoch;
  }
};
template <class Traits> struct MoeTailTask {
  CUTLASS_DEVICE static void run(Sm100M3DecodeKernelParams<Traits> const &params,
                                 SharedStorage<Traits> &storage, uint8_t *smem, int thread_idx,
                                 int warp_idx, int lane_idx, int cluster_size, int cluster_rank,
                                 int cluster_ordinal, uint32_t shared_epoch) {
    using Scheduler = Sm100M3DecodeScheduler<Traits>;
    using SharedExpert = Sm100M3DecodeSharedExpert<Traits>;
    using FusionControl = Sm100M3DecodeSharedControl<Traits>;
    using RoutedExpertFc1 = Sm100M3DecodeRoutedExpertFc1<Traits>;
    using Router = Sm100M3DecodeRouter<Traits>;

    int const cluster_start = m3_decode_logical_block_idx() - cluster_rank;
    constexpr int kNonSharedRemapCtas =
        Scheduler::kPreferredClusterSize +
        Scheduler::kRoutedFallbackClusters * Scheduler::kFallbackClusterSize;
    constexpr int kSharedRemapCtas =
        Scheduler::kE28RoutedExpertFc1RemapCtas > kNonSharedRemapCtas
            ? Scheduler::kE28RoutedExpertFc1RemapCtas - kNonSharedRemapCtas
            : 0;
    bool const tail_is_shared_cluster = cluster_size == Scheduler::kFallbackClusterSize &&
                                        cluster_ordinal >= Scheduler::kSharedFallbackClusterStart &&
                                        cluster_ordinal < Scheduler::kRoutedFallbackClusterStart;
    int const tail_shared_worker = (cluster_ordinal - Scheduler::kSharedFallbackClusterStart) *
                                       Scheduler::kFallbackClusterSize +
                                   cluster_rank;
    bool const tail_is_shared_primary =
        tail_is_shared_cluster && tail_shared_worker < Scheduler::kSharedCtas;
    if (tail_is_shared_primary && tail_shared_worker >= kSharedRemapCtas) {
      return;
    }

    constexpr int kK2PreferredClusterStart = 1;
    bool const is_k2_cluster =
        cluster_size == Scheduler::kPreferredClusterSize &&
        cluster_ordinal >= kK2PreferredClusterStart &&
        cluster_ordinal < kK2PreferredClusterStart + Scheduler::kRoutedExpertFc2Tasks / 4;
    int const pair_rank = cluster_rank & 1;
    int const k2_output_tile = (cluster_ordinal - kK2PreferredClusterStart) * 4 + cluster_rank / 2;
    bool const early_shared_owner = is_k2_cluster && pair_rank == 0;
    using RoutedExpertFc2 = Sm100M3DecodeRoutedExpertFc2<Traits>;
    static_assert(RoutedExpertFc2::kStitchRequiredSmemBytes <= SharedExpert::kPipelineBarrierOffset,
                  "Routed K2 stitch storage must not overlap Shared Expert barriers.");
    if (early_shared_owner) {
      if (thread_idx < cutlass::NumThreadsPerWarp) {
        cute::TMEM::Allocator1Sm allocator;
        allocator.allocate(RoutedExpertFc2::kAllocationColumns, storage.tmem_state_ptr());
        allocator.release_allocation_lock();
      }
      __syncthreads();
      SharedExpert::run_fc2_direct_task_retain_tmem(storage, params, thread_idx, warp_idx,
                                                    shared_epoch, k2_output_tile);
    }

    int const routed_work = Scheduler::wait_routed_work(params, storage, thread_idx);
    if (is_k2_cluster && thread_idx < RoutedExpertFc2::kWorkerThreads) {
      RoutedExpertFc2::initialize_and_preload_stitch_weight_scale(
          storage, params, thread_idx, k2_output_tile, pair_rank, routed_work);
    }

    int routed_task = -1;
    if (cluster_size == Scheduler::kPreferredClusterSize) {
      routed_task = cluster_start + cluster_rank;
    } else if (cluster_ordinal >= Scheduler::kRoutedFallbackClusterStart) {
      routed_task = Scheduler::kPreferredCtas +
                    (cluster_ordinal - Scheduler::kRoutedFallbackClusterStart) *
                        Scheduler::kFallbackClusterSize +
                    cluster_rank;
    }
    if (routed_work == 28 * Scheduler::kRoutedWorkPerExpert) {
      constexpr int kSkippedPreferredClusters =
          Scheduler::kE28RoutedExpertFc1RemapCtas / Scheduler::kPreferredClusterSize;
      constexpr int kFallbackRemapCtas =
          Scheduler::kE28RoutedExpertFc1RemapCtas - Scheduler::kPreferredClusterSize;
      constexpr int kFallbackRemapClusters = kFallbackRemapCtas / Scheduler::kFallbackClusterSize;
      if (cluster_size == Scheduler::kPreferredClusterSize) {
        if (cluster_ordinal < kSkippedPreferredClusters) {
          routed_task = -1;
        } else if (cluster_ordinal == Scheduler::kPreferredClusters - 1) {
          routed_task = cluster_rank;
        }
      } else {
        int const remap_cluster =
            cluster_ordinal >= Scheduler::kRoutedFallbackClusterStart
                ? cluster_ordinal - Scheduler::kRoutedFallbackClusterStart
                : Scheduler::kRoutedFallbackClusters +
                      (cluster_ordinal - Scheduler::kSharedFallbackClusterStart);
        routed_task = remap_cluster >= 0 && remap_cluster < kFallbackRemapClusters
                          ? Scheduler::kPreferredClusterSize +
                                remap_cluster * Scheduler::kFallbackClusterSize + cluster_rank
                          : -1;
      }
    }
    if (routed_task >= 0 && routed_task < routed_work) {
      if (thread_idx < Sm100M3DecodeRoutedExpertFc1<Traits>::kWorkerThreads) {
        if (early_shared_owner) {
          Sm100M3DecodeRoutedExpertFc1<Traits>::template run_task_preallocated<
              RoutedExpertFc2::kSharedAccumulatorColumns>(storage, params, thread_idx, warp_idx,
                                                          routed_task);
        } else if (is_k2_cluster) {
          Sm100M3DecodeRoutedExpertFc1<Traits>::template run_task<true>(storage, params, thread_idx,
                                                                        warp_idx, routed_task);
        } else {
          Sm100M3DecodeRoutedExpertFc1<Traits>::run_task(storage, params, thread_idx, warp_idx,
                                                         routed_task);
        }
      }
      __syncthreads();
    }
    bool const retained_k1_tmem = routed_task >= 0 && routed_task < routed_work;
    if (is_k2_cluster && !early_shared_owner && !retained_k1_tmem) {
      if (thread_idx < cutlass::NumThreadsPerWarp) {
        cute::TMEM::Allocator1Sm allocator;
        allocator.allocate(RoutedExpertFc2::kAllocationColumns, storage.tmem_state_ptr());
        allocator.release_allocation_lock();
      }
      __syncthreads();
    }
    int const active_experts = routed_work / Scheduler::kRoutedWorkPerExpert;
    bool const completed_k1_cluster =
        routed_task >= 0 && (routed_task - cluster_rank) < routed_work;
    bool const requires_cluster_join =
        completed_k1_cluster ||
        (is_k2_cluster && routed_work != 28 * Scheduler::kRoutedWorkPerExpert);
    if (is_k2_cluster && thread_idx < RoutedExpertFc2::kWorkerThreads) {
      int const activation_preload_events =
          routed_work == 28 * Scheduler::kRoutedWorkPerExpert && routed_task < 0 ? 2 : 0;
      RoutedExpertFc2::initialize_and_preload_weights(
          storage, params, thread_idx, warp_idx, k2_output_tile, pair_rank, 2, active_experts,
          RoutedExpertFc2::kActivationMulticastCtas, activation_preload_events, shared_epoch);
    }
    if (is_k2_cluster) {
      RoutedExpertFc2::initialize_pair_reduction(
          storage, thread_idx, pair_rank, RoutedExpertFc2::kDsmBytes, true,
          k2_output_tile >= RoutedExpertFc2::kCompactReduceTileStart &&
              k2_output_tile <
                  RoutedExpertFc2::kCompactReduceTileStart + RoutedExpertFc2::kCompactReduceCtas);
    }
    if (requires_cluster_join) {
      cute::cluster_sync();
    }
    if (completed_k1_cluster) {
      Scheduler::publish_routed_expert_fc1_cluster(params, cluster_size, routed_task - cluster_rank,
                                                   routed_work, shared_epoch, thread_idx,
                                                   cluster_rank);
    }
    if (is_k2_cluster && routed_task >= 0 && routed_work == 28 * Scheduler::kRoutedWorkPerExpert &&
        thread_idx < RoutedExpertFc2::kWorkerThreads) {
      RoutedExpertFc2::preload_activation_events(storage, params, warp_idx, pair_rank, 2,
                                                 active_experts, 2, shared_epoch);
    }
    if (is_k2_cluster) {
      __syncthreads();
      if (thread_idx < RoutedExpertFc2::kWorkerThreads) {
        int const activation_preload_events =
            routed_work == 28 * Scheduler::kRoutedWorkPerExpert ? 2 : 0;
        RoutedExpertFc2::run(storage, params, thread_idx, warp_idx, k2_output_tile, pair_rank, 2,
                             pair_rank, pair_rank,
                             pair_rank == 0 ? RoutedExpertFc2::kEvenActivationMulticastMask
                                            : RoutedExpertFc2::kOddActivationMulticastMask,
                             active_experts, activation_preload_events, shared_epoch);
      }
      RoutedExpertFc2::allreduce_output_compact(storage, params, k2_output_tile, pair_rank,
                                                thread_idx);
    }
  }
};
template <class Traits> struct Sm100M3DecodeMegaMoeMainloop {
  using DeviceParams = Sm100M3DecodeKernelParams<Traits>;
  CUTLASS_DEVICE static void run_device(DeviceParams const &params, uint8_t *smem) {
    run_decode_schedule<Traits, MoeInitialTask<Traits>, MoeTailTask<Traits>>(params, smem);
  }
};

} // namespace cutlass::m3_decode::collective
