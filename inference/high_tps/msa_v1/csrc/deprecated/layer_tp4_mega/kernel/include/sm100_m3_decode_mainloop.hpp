#pragma once
#include "deprecated/attention_mega_v0/kernel/include/sm100_m3_decode_mainloop.hpp"
#include "deprecated/moe_tp4_mega_v0/kernel/include/sm100_m3_decode_mainloop.hpp"
namespace cutlass::m3_decode::collective {
template <class Traits> struct FusedMoeTasks {
  CUTLASS_DEVICE static uint32_t epoch(Sm100M3DecodeKernelParams<Traits> const &params) {
    return Sm100M3DecodeSharedControl<Traits>::epoch(params);
  }
  CUTLASS_DEVICE static void run_shared_fc1(SharedStorage<Traits> &storage,
                                            Sm100M3DecodeKernelParams<Traits> const &params,
                                            int thread_idx, int warp_idx, uint32_t shared_epoch,
                                            int shared_worker) {
    Sm100M3DecodeSharedExpert<Traits>::run_fc1_no_split_task(storage, params, thread_idx, warp_idx,
                                                             shared_epoch, shared_worker);
  }
  CUTLASS_DEVICE static void finish_attention(Sm100M3DecodeKernelParams<Traits> const &params,
                                              SharedStorage<Traits> &storage, uint8_t *smem,
                                              int thread_idx, int q_token_idx) {
    using Tp4Tail = Sm100M3DecodeTp4AllReduce<Traits>;
    using Scheduler = Sm100M3DecodeScheduler<Traits>;
    using RoutedExpertFc1 = Sm100M3DecodeRoutedExpertFc1<Traits>;

    Tp4Tail::run_task(params, smem, thread_idx, q_token_idx);
    int const cluster_rank = static_cast<int>(cute::block_rank_in_cluster());
    bool const build_schedule = Scheduler::arrive_router_token(params, thread_idx, cluster_rank);
    if (build_schedule) {
      auto &schedule = *reinterpret_cast<typename RoutedExpertFc1::ScheduleStorage *>(
          &storage.smem_cluster_reduction);
      RoutedExpertFc1::template build_schedule<true>(params, schedule, thread_idx,
                                                     Scheduler::routed_ready_address(params),
                                                     Scheduler::current_generation_prefix());
    }
  }
};
template <class Traits> struct Sm100M3DecodeMainloop {
  using DeviceParams = Sm100M3DecodeKernelParams<Traits>;
  CUTLASS_DEVICE static void run_device(DeviceParams const &params, uint8_t *smem) {
    run_decode_schedule<Traits, AttentionInitialTask<Traits, true, FusedMoeTasks<Traits>>,
                        MoeTailTask<Traits>>(params, smem);
  }
};

} // namespace cutlass::m3_decode::collective
