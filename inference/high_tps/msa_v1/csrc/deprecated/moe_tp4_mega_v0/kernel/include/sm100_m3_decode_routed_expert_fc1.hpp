#pragma once

#include "deprecated/common/kernel/include/sm100_m3_decode_storage.hpp"
#include "deprecated/moe_tp4_mega_v0/kernel/include/sm100_m3_decode_routed_expert_fc1_epilogue.hpp"

namespace cutlass::m3_decode::collective {

template <class Traits>
struct Sm100M3DecodeRoutedExpertFc1 : Sm100M3DecodeRoutedExpertFc1Epilogue<Traits> {
  using Base = Sm100M3DecodeRoutedExpertFc1Epilogue<Traits>;
  using Base::accumulator_empty_barrier;
  using Base::build_schedule;
  using Base::copy_accumulator_to_smem;
  using Base::epilogue_sync;
  using Base::initialize_pipeline;
  using Base::kAccumulatorStages;
  using Base::kActiveExpertBound;
  using Base::kAttentionCtas;
  using Base::kEpilogueThreads;
  using Base::kFc1Tiles;
  using Base::kGridCtas;
  using Base::kMmaWarp;
  using Base::kRetainedTmemColumns;
  using Base::kRouteTileN;
  using Base::kScaleWarp;
  using Base::kScheduleNotReady;
  using Base::kTmaWarp;
  using Base::kTmemColumns;
  using Base::load_activation_scale_pipeline;
  using Base::load_schedule_acquire;
  using Base::load_tma_pipeline;
  using Base::mma_pipeline;
  using Base::quantize_activation_slice;
  using Base::quantize_mid_tile;
  using Base::smem_overlay;
  using Base::store_schedule_release;
  using Base::worker_sync;
  using typename Base::Params;
  using typename Base::RouterStorage;
  using typename Base::ScheduleStorage;
  using typename Base::Storage;

  template <int WorkBundle>
  CUTE_DEVICE static void run_work(Storage &storage, Params const &params, uint32_t tmem_base,
                                   int work_idx, int thread_idx, int warp_idx) {
    static_assert(kFc1Tiles % WorkBundle == 0);
    constexpr int kBundlesPerExpert = kFc1Tiles / WorkBundle;
    int const expert_slot = work_idx / kBundlesPerExpert;
    int const bundle = work_idx - expert_slot * kBundlesPerExpert;
    int const expert_id =
        static_cast<int32_t const *>(params.routed_active_expert_ids_ptr)[expert_slot];
    auto overlay = smem_overlay(storage);
    initialize_pipeline(storage, thread_idx);

    if (warp_idx == kTmaWarp) {
      auto const *offsets = static_cast<int32_t const *>(params.routed_expert_route_offsets_ptr);
      auto const *tokens = static_cast<int32_t const *>(params.routed_route_token_ids_ptr);
      int const route_begin = offsets[expert_slot];
      int const route_count = offsets[expert_slot + 1] - route_begin;
      int const lane = static_cast<int>(threadIdx.x) % cutlass::NumThreadsPerWarp;
      int const route_row = lane % kRouteTileN;
      int const source_route = route_row < route_count ? route_row : 0;
      int const lane_route_token = tokens[route_begin + source_route];
      int route_tokens[kRouteTileN];
      CUTLASS_PRAGMA_UNROLL
      for (int route = 0; route < kRouteTileN; ++route) {
        route_tokens[route] = __shfl_sync(0xffffffffu, lane_route_token, route);
      }
      CUTLASS_PRAGMA_UNROLL
      for (int bundled_tile = 0; bundled_tile < WorkBundle; ++bundled_tile) {
        int const m_tile = bundle * WorkBundle + bundled_tile;
        load_tma_pipeline(storage, params, overlay, expert_id, m_tile, bundled_tile, route_tokens);
      }
    } else if (warp_idx == kScaleWarp) {
      load_activation_scale_pipeline<WorkBundle>(storage, params, overlay, expert_slot);
    } else if (warp_idx == kMmaWarp) {
      CUTLASS_PRAGMA_UNROLL
      for (int bundled_tile = 0; bundled_tile < WorkBundle; ++bundled_tile) {
        mma_pipeline(storage, overlay, tmem_base, bundled_tile);
      }
    } else if (thread_idx < kEpilogueThreads) {
      CUTLASS_PRAGMA_UNROLL
      for (int bundled_tile = 0; bundled_tile < WorkBundle; ++bundled_tile) {
        int const m_tile = bundle * WorkBundle + bundled_tile;
        copy_accumulator_to_smem(storage, overlay, tmem_base, thread_idx, bundled_tile);
        epilogue_sync();
        quantize_mid_tile(params, overlay, expert_slot, expert_id, m_tile, thread_idx);
        epilogue_sync();
        if (thread_idx == 0) {
          cutlass::arch::ClusterBarrier::arrive(
              accumulator_empty_barrier(storage, bundled_tile % kAccumulatorStages));
        }
      }
      // K2 consumes the GMEM handoff through the async proxy in the same
      // kernel.  Publish every epilogue thread's generic stores before the
      // cluster completion event can release a dependent TMA/cp.async load.
      asm volatile("fence.proxy.async.global;" : : : "memory");
    }
    worker_sync();
  }

  template <int WorkBundle>
  CUTE_DEVICE static void run_static(Storage &storage, Params const &params, uint32_t tmem_base,
                                     int active_experts, int thread_idx, int warp_idx) {
    static_assert(kFc1Tiles % WorkBundle == 0);
    constexpr int kBundlesPerExpert = kFc1Tiles / WorkBundle;
    int const work_count = active_experts * kBundlesPerExpert;
    int const work_idx = m3_decode_logical_block_idx();
    if (work_idx < work_count) {
      run_work<WorkBundle>(storage, params, tmem_base, work_idx, thread_idx, warp_idx);
    }
  }

  CUTE_DEVICE static void run(Storage &storage, Params const &params, int thread_idx,
                              int warp_idx) {
    if (thread_idx < cutlass::NumThreadsPerWarp) {
      cute::TMEM::Allocator1Sm allocator;
      allocator.allocate(kTmemColumns, storage.tmem_state_ptr());
      allocator.release_allocation_lock();
    }
    if (thread_idx == 0) {
      auto const *ready = static_cast<uint32_t const *>(params.routed_active_expert_count_ptr);
      uint32_t active_experts;
      do {
        m3_decode_check_deadline();
        active_experts = load_schedule_acquire(ready);
      } while (active_experts == kScheduleNotReady);
      storage.tmem_state_ptr()[1] = active_experts;
    }
    worker_sync();
    uint32_t const tmem_base = storage.tmem_state_ptr()[0];
    int const active_experts = static_cast<int>(storage.tmem_state_ptr()[1]);
    if (active_experts <= 28) {
      static_assert(28 * (kFc1Tiles / 3) <= kGridCtas);
      run_static<3>(storage, params, tmem_base, active_experts, thread_idx, warp_idx);
    } else {
      static_assert(kActiveExpertBound * (kFc1Tiles / 4) <= kGridCtas);
      run_static<4>(storage, params, tmem_base, active_experts, thread_idx, warp_idx);
    }
    worker_sync();
    if (thread_idx < cutlass::NumThreadsPerWarp) {
      cute::TMEM::Allocator1Sm allocator;
      uint32_t const base = __shfl_sync(0xffffffffu, tmem_base, 0, 32);
      allocator.free(base, kTmemColumns);
    }
  }

  template <bool RetainTmem = false>
  CUTE_DEVICE static void run_task(Storage &storage, Params const &params, int thread_idx,
                                   int warp_idx, int work_idx) {
    if (thread_idx < cutlass::NumThreadsPerWarp) {
      cute::TMEM::Allocator1Sm allocator;
      constexpr int kAllocationColumns = RetainTmem ? kRetainedTmemColumns : kTmemColumns;
      allocator.allocate(kAllocationColumns, storage.tmem_state_ptr());
      allocator.release_allocation_lock();
    }
    worker_sync();
    uint32_t const tmem_base = storage.tmem_state_ptr()[0];
    run_work<3>(storage, params, tmem_base, work_idx, thread_idx, warp_idx);
    if constexpr (!RetainTmem) {
      if (thread_idx < cutlass::NumThreadsPerWarp) {
        cute::TMEM::Allocator1Sm allocator;
        uint32_t const base = __shfl_sync(0xffffffffu, tmem_base, 0, 32);
        allocator.free(base, kTmemColumns);
      }
    }
  }

  template <int TmemColumnOffset>
  CUTE_DEVICE static void run_task_preallocated(Storage &storage, Params const &params,
                                                int thread_idx, int warp_idx, int work_idx) {
    static_assert(TmemColumnOffset + kTmemColumns <= kRetainedTmemColumns);
    worker_sync();
    uint32_t const tmem_base = storage.tmem_state_ptr()[0] + TmemColumnOffset;
    run_work<3>(storage, params, tmem_base, work_idx, thread_idx, warp_idx);
  }

  CUTE_DEVICE static void prepare(Params const &params, Storage &storage, int thread_idx) {
    if (m3_decode_logical_block_idx() == 0) {
      auto &schedule = *reinterpret_cast<ScheduleStorage *>(&storage.smem_cluster_reduction);
      build_schedule(params, schedule, thread_idx);
    }
  }

  CUTE_DEVICE static void reset_schedule_ready(Params const &params, int thread_idx) {
    if (m3_decode_logical_block_idx() == 0 && thread_idx == 0) {
      store_schedule_release(static_cast<uint32_t *>(params.routed_active_expert_count_ptr),
                             kScheduleNotReady);
    }
  }

  CUTE_DEVICE static void quantize(Params const &params, Storage &storage, int thread_idx) {
    if (m3_decode_logical_block_idx() < kAttentionCtas) {
      auto const &router_storage = *reinterpret_cast<RouterStorage const *>(&storage);
      quantize_activation_slice(params, router_storage, thread_idx);
    }
  }
};

} // namespace cutlass::m3_decode::collective
