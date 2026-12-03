#pragma once

#include "deprecated/moe_tp4_mega_v0/kernel/include/sm100_m3_decode_shared_expert_epilogue.hpp"

namespace cutlass::m3_decode::collective {

template <class Traits>
struct Sm100M3DecodeSharedExpert : Sm100M3DecodeSharedExpertEpilogue<Traits> {
  using Base = Sm100M3DecodeSharedExpertEpilogue<Traits>;
  using Base::activation_desc;
  using Base::activation_scale_desc;
  using Base::init_fc1_mailbox;
  using Base::init_pipeline;
  using Base::kActivationLoadWarp;
  using Base::kEpilogueWarps;
  using Base::kEpilogueWarpStart;
  using Base::kFc1Split;
  using Base::kFc2EntryBarrierId;
  using Base::kFc2EntryThreads;
  using Base::kFc2EventOffset;
  using Base::kPipelineStages;
  using Base::kPostAttentionNormWarps;
  using Base::kPostAttentionNormWarpStart;
  using Base::kScaleLoadWarp;
  using Base::kTcWarps;
  using Base::kTcWarpStart;
  using Base::kWeightLoadWarp;
  using Base::load_activation_pipeline;
  using Base::load_weight_pipeline;
  using Base::logical_rank;
  using Base::phase_m_tile;
  using Base::physical_cluster;
  using Base::run_fc1_epilogue;
  using Base::run_fc1_quant;
  using Base::run_fc2_epilogue;
  using Base::run_scale_pipeline;
  using Base::run_tc_pipeline;
  using Base::smem_overlay;
  using Base::store_fc1_quant;
  using Base::weight_desc;
  using Base::weight_scale_desc;
  using typename Base::FusionControl;
  using typename Base::Params;
  using typename Base::Storage;
  template <bool Fc1, bool Independent, int Fc1Split = kFc1Split, bool RetainFc2Accumulator = false>
  CUTLASS_DEVICE static void run_phase(Storage &storage, Params const &params, int thread_idx,
                                       int warp_idx, uint32_t shared_epoch, int task_id) {
    init_pipeline(storage, thread_idx);
    if (warp_idx == kWeightLoadWarp && cute::elect_one_sync()) {
      Sm100M3DecodeTma::prefetch_tensormap(Base::template weight_desc<Fc1>(params));
      Sm100M3DecodeTma::prefetch_tensormap(Base::template weight_scale_desc<Fc1>(params));
      Sm100M3DecodeTma::prefetch_tensormap(Base::template activation_desc<Fc1>(params));
      Sm100M3DecodeTma::prefetch_tensormap(Base::template activation_scale_desc<Fc1>(params));
      if constexpr (Fc1 && !Independent) {
        Sm100M3DecodeTma::prefetch_tensormap(Base::template weight_desc<false>(params));
        Sm100M3DecodeTma::prefetch_tensormap(Base::template weight_scale_desc<false>(params));
        Sm100M3DecodeTma::prefetch_tensormap(Base::template activation_desc<false>(params));
        Sm100M3DecodeTma::prefetch_tensormap(Base::template activation_scale_desc<false>(params));
      }
    }
    __syncthreads();

    auto overlay = smem_overlay(storage);
    if (warp_idx == kWeightLoadWarp) {
      Base::template load_weight_pipeline<Fc1, Independent, Fc1Split>(storage, params, overlay,
                                                                      task_id);
    } else if (warp_idx == kActivationLoadWarp) {
      Base::template load_activation_pipeline<Fc1, Independent, Fc1Split>(storage, params, overlay,
                                                                          shared_epoch);
    } else if (warp_idx == kScaleLoadWarp) {
      Base::template run_scale_pipeline<Fc1, Independent, Fc1Split>(storage, overlay);
    } else if (warp_idx >= kEpilogueWarpStart && warp_idx < kEpilogueWarpStart + kEpilogueWarps) {
      int const epilogue_thread = thread_idx - kEpilogueWarpStart * cutlass::NumThreadsPerWarp;
      if constexpr (Fc1) {
        Base::template run_fc1_epilogue<Fc1Split>(storage, overlay, epilogue_thread);
      } else {
        constexpr uint32_t kEpiloguePhase =
            ((Fc1 || Independent ? 0 : kFc2EventOffset) / kPipelineStages) & 1;
        Base::template run_fc2_epilogue<!RetainFc2Accumulator, Fc1Split == 1,
                                        !RetainFc2Accumulator>(
            storage, params, overlay, epilogue_thread, task_id, kEpiloguePhase);
      }
    } else if (warp_idx >= kTcWarpStart && warp_idx < kTcWarpStart + kTcWarps) {
      Base::template run_tc_pipeline<Fc1, Independent, Fc1Split>(storage, overlay,
                                                                 warp_idx - kTcWarpStart);
    } else if constexpr (Fc1) {
      if (warp_idx >= kPostAttentionNormWarpStart &&
          warp_idx < kPostAttentionNormWarpStart + kPostAttentionNormWarps) {
        int const quant_thread = thread_idx -
                                 kPostAttentionNormWarpStart * cutlass::NumThreadsPerWarp +
                                 kEpilogueWarps * cutlass::NumThreadsPerWarp;
        Base::template run_fc1_epilogue<Fc1Split>(storage, overlay, quant_thread);
      }
    }
    __syncthreads();
    if constexpr (Fc1) {
      if (Fc1Split == 1 || logical_rank() == 0) {
        run_fc1_quant(params, overlay, thread_idx,
                      Base::template phase_m_tile<true, Fc1Split>(task_id));
        __syncthreads();
        if (thread_idx == 0) {
          store_fc1_quant(params, overlay, Base::template phase_m_tile<true, Fc1Split>(task_id));
        }
        __syncthreads();
      }
    }
  }

  CUTLASS_DEVICE static void run_fc2_phase(Storage &storage, Params const &params, int thread_idx,
                                           int warp_idx, uint32_t shared_epoch, int task_id) {
    auto overlay = smem_overlay(storage);
    if (warp_idx == kActivationLoadWarp ||
        (warp_idx >= kEpilogueWarpStart && warp_idx < kEpilogueWarpStart + kEpilogueWarps)) {
      if (warp_idx == kActivationLoadWarp && cute::elect_one_sync()) {
        FusionControl::wait_fc1(params, shared_epoch);
      }
      Sm100M3DecodeNamedBarrier::sync(kFc2EntryThreads, kFc2EntryBarrierId);
    }
    if (warp_idx == kActivationLoadWarp) {
      Base::template load_activation_pipeline<false, false>(storage, params, overlay, shared_epoch);
    } else if (warp_idx == kScaleLoadWarp) {
      Base::template run_scale_pipeline<false, false>(storage, overlay);
    } else if (warp_idx >= kEpilogueWarpStart && warp_idx < kEpilogueWarpStart + kEpilogueWarps) {
      int const epilogue_thread = thread_idx - kEpilogueWarpStart * cutlass::NumThreadsPerWarp;
      Base::template run_fc2_epilogue<true>(storage, params, overlay, epilogue_thread, task_id, 1);
    } else if (warp_idx >= kTcWarpStart && warp_idx < kTcWarpStart + kTcWarps) {
      Base::template run_tc_pipeline<false, false>(storage, overlay, warp_idx - kTcWarpStart);
    }
  }

  CUTLASS_DEVICE static void run(Storage &storage, Params const &params, int thread_idx,
                                 int warp_idx, uint32_t shared_epoch) {
    int const task_id = physical_cluster();
    init_fc1_mailbox(storage, thread_idx);
    if (thread_idx < cutlass::NumThreadsPerWarp) {
      cute::TMEM::Allocator1Sm allocator;
      allocator.allocate(Traits::kNumTmemCols, storage.tmem_state_ptr());
    }
    __syncthreads();

    run_phase<true, false>(storage, params, thread_idx, warp_idx, shared_epoch, task_id);
    if (thread_idx == 0 && logical_rank() == 0) {
      FusionControl::publish_fc1(params);
    }
    __syncthreads();

    run_fc2_phase(storage, params, thread_idx, warp_idx, shared_epoch, task_id);
  }

  CUTLASS_DEVICE static void run_fc1_task(Storage &storage, Params const &params, int thread_idx,
                                          int warp_idx, uint32_t shared_epoch, int task_id) {
    init_fc1_mailbox(storage, thread_idx);
    if (thread_idx < cutlass::NumThreadsPerWarp) {
      cute::TMEM::Allocator1Sm allocator;
      allocator.allocate(Traits::kNumTmemCols, storage.tmem_state_ptr());
    }
    __syncthreads();
    run_phase<true, true>(storage, params, thread_idx, warp_idx, shared_epoch, task_id);
    if (thread_idx == 0 && logical_rank() == 0) {
      FusionControl::publish_fc1(params);
    }
    __syncthreads();
    if (thread_idx < cutlass::NumThreadsPerWarp) {
      cute::TMEM::Allocator1Sm allocator;
      uint32_t const tmem_base = __shfl_sync(0xffffffffu, storage.tmem_state_ptr()[0], 0, 32);
      allocator.free(tmem_base, Traits::kNumTmemCols);
    }
  }

  CUTLASS_DEVICE static void run_fc2_task(Storage &storage, Params const &params, int thread_idx,
                                          int warp_idx, uint32_t shared_epoch, int task_id) {
    if (thread_idx < cutlass::NumThreadsPerWarp) {
      cute::TMEM::Allocator1Sm allocator;
      allocator.allocate(Traits::kNumTmemCols, storage.tmem_state_ptr());
    }
    __syncthreads();
    run_phase<false, true>(storage, params, thread_idx, warp_idx, shared_epoch, task_id);
  }

  CUTLASS_DEVICE static void run_fc1_no_split_task(Storage &storage, Params const &params,
                                                   int thread_idx, int warp_idx,
                                                   uint32_t shared_epoch, int m_tile) {
    if (thread_idx < cutlass::NumThreadsPerWarp) {
      cute::TMEM::Allocator1Sm allocator;
      allocator.allocate(Traits::kNumTmemCols, storage.tmem_state_ptr());
    }
    __syncthreads();
    run_phase<true, true, 1>(storage, params, thread_idx, warp_idx, shared_epoch, m_tile);
    if (thread_idx == 0) {
      FusionControl::publish_fc1(params);
    }
    __syncthreads();
    if (thread_idx < cutlass::NumThreadsPerWarp) {
      cute::TMEM::Allocator1Sm allocator;
      uint32_t const tmem_base = __shfl_sync(0xffffffffu, storage.tmem_state_ptr()[0], 0, 32);
      allocator.free(tmem_base, Traits::kNumTmemCols);
    }
  }

  CUTLASS_DEVICE static void run_fc2_direct_task(Storage &storage, Params const &params,
                                                 int thread_idx, int warp_idx,
                                                 uint32_t shared_epoch, int m_tile) {
    if (thread_idx < cutlass::NumThreadsPerWarp) {
      cute::TMEM::Allocator1Sm allocator;
      allocator.allocate(Traits::kNumTmemCols, storage.tmem_state_ptr());
    }
    __syncthreads();
    run_phase<false, true, 1>(storage, params, thread_idx, warp_idx, shared_epoch, m_tile);
  }

  CUTLASS_DEVICE static void run_fc2_direct_task_retain_tmem(Storage &storage, Params const &params,
                                                             int thread_idx, int warp_idx,
                                                             uint32_t shared_epoch, int m_tile) {
    run_phase<false, true, 1, true>(storage, params, thread_idx, warp_idx, shared_epoch, m_tile);
  }
};

} // namespace cutlass::m3_decode::collective
