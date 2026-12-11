#pragma once

#include "deprecated/moe_tp4_mega_v0/kernel/include/sm100_m3_decode_routed_expert_fc2_mainloop.hpp"

namespace cutlass::m3_decode::collective {

template <class Traits>
struct Sm100M3DecodeRoutedExpertFc2Epilogue : Sm100M3DecodeRoutedExpertFc2Mainloop<Traits> {
  using Base = Sm100M3DecodeRoutedExpertFc2Mainloop<Traits>;
  using Base::accumulator_empty_barrier;
  using Base::accumulator_full_barrier;
  using Base::allreduce_output_tile;
  using Base::bind_tmem_base;
  using Base::dsm_barrier;
  using Base::epilogue_sync;
  using Base::full_phase;
  using Base::kAccumulatorStages;
  using Base::kCompactBufferStateIndex;
  using Base::kEpilogueThreads;
  using Base::kHiddenSize;
  using Base::kPairReadyBytes;
  using Base::kSharedAccumulatorColumns;
  using Base::kTileM;
  using Base::kTileN;
  using Base::make_scale_tensors;
  using Base::pair_ready_barrier;
  using Base::pair_ready_payload;
  using Base::routed_expert_fc2_partial_output;
  using typename Base::ElementAccumulator;
  using typename Base::Params;
  using typename Base::SmemOverlay;
  using typename Base::Storage;
  using typename Base::TiledMma;
  CUTE_DEVICE static void copy_accumulator_to_smem(Storage &storage, SmemOverlay overlay,
                                                   uint32_t tmem_base, int epilogue_thread,
                                                   int expert_event) {
    int const accumulator_stage = expert_event % kAccumulatorStages;
    Sm100M3DecodeBarrier::wait(accumulator_full_barrier(storage, accumulator_stage),
                               full_phase<kAccumulatorStages>(expert_event));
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
    auto partitioned_bridge = TiledMma{}.get_slice(0).partition_C(bridge);
    auto copy_slice = tiled_copy.get_slice(epilogue_thread);
    auto tmem_source = copy_slice.partition_S(tensors.acc);
    auto smem_destination = copy_slice.partition_D(partitioned_bridge);
    auto registers = cute::make_tensor<ElementAccumulator>(cute::shape(smem_destination));
    cute::copy(tiled_copy, tmem_source, registers);
    cutlass::arch::fence_view_async_tmem_load();
    cute::copy(registers, smem_destination);
  }

  CUTE_DEVICE static void add_token(float value, int token, float &acc0, float &acc1, float &acc2,
                                    float &acc3, float &acc4, float &acc5, float &acc6,
                                    float &acc7) {
    if (token == 0)
      acc0 += value;
    else if (token == 1)
      acc1 += value;
    else if (token == 2)
      acc2 += value;
    else if (token == 3)
      acc3 += value;
    else if (token == 4)
      acc4 += value;
    else if (token == 5)
      acc5 += value;
    else if (token == 6)
      acc6 += value;
    else
      acc7 += value;
  }

  CUTE_DEVICE static void store_remote_int4(int4 value, int4 *address, uint64_t *barrier,
                                            int peer_rank) {
    uint32_t const remote_address =
        cute::set_block_rank(cute::cast_smem_ptr_to_uint(address), peer_rank);
    uint32_t const remote_barrier =
        cute::set_block_rank(cute::cast_smem_ptr_to_uint(barrier), peer_rank);
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
                 "[%0], {%1,%2,%3,%4}, [%5];"
                 :
                 : "r"(remote_address), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w),
                   "r"(remote_barrier)
                 : "memory");
  }

  CUTE_DEVICE static void epilogue_pipeline(Storage &storage, Params const &params,
                                            SmemOverlay overlay, uint32_t tmem_base,
                                            int output_tile, int expert_lane, int expert_stride,
                                            int pair_rank, int active_experts, int epilogue_thread,
                                            uint32_t epoch) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    float acc4 = 0.0f;
    float acc5 = 0.0f;
    float acc6 = 0.0f;
    float acc7 = 0.0f;
    auto const *offsets = static_cast<int32_t const *>(params.routed_expert_route_offsets_ptr);
    auto const *route_tokens = static_cast<int32_t const *>(params.routed_route_token_ids_ptr);
    auto const *route_scales = static_cast<float const *>(params.routed_route_scales_ptr);
    auto const *active_expert_ids =
        static_cast<int32_t const *>(params.routed_active_expert_ids_ptr);
    auto const *fc2_alpha = static_cast<float const *>(params.routed_fc2_alpha_ptr);
    int expert_event = 0;
    for (int expert_slot = expert_lane; expert_slot < active_experts;
         expert_slot += expert_stride, ++expert_event) {
      copy_accumulator_to_smem(storage, overlay, tmem_base, epilogue_thread, expert_event);
      __syncwarp();
      int const accumulator_stage = expert_event % kAccumulatorStages;
      if ((epilogue_thread & (cutlass::NumThreadsPerWarp - 1)) == 0) {
        cutlass::arch::ClusterBarrier::arrive(
            accumulator_empty_barrier(storage, accumulator_stage));
      }
      int const route_begin = offsets[expert_slot];
      int const route_end = offsets[expert_slot + 1];
      float const expert_alpha = fc2_alpha[active_expert_ids[expert_slot]];
      float const *bridge = overlay.accumulator_bridge();
      for (int route = 0; route < route_end - route_begin; ++route) {
        int const route_index = route_begin + route;
        float const fc2_output = __bfloat162float(
            __float2bfloat16_rn(bridge[epilogue_thread + route * kTileM] * expert_alpha));
        float const route_weight = route_scales[route_index];
        if constexpr (Traits::kMoeQueryTokens == 1) {
          acc0 += fc2_output * route_weight;
        } else {
          int const token = route_tokens[route_index];
          add_token(fc2_output * route_weight, token, acc0, acc1, acc2, acc3, acc4, acc5, acc6,
                    acc7);
        }
      }
    }

    int const cluster_rank = static_cast<int>(cute::block_rank_in_cluster());
    float *partial = reinterpret_cast<float *>(overlay.weight_value_ptr(0));
    if (pair_rank == 0 && epilogue_thread == 0) {
      store_remote_int4(make_int4(0, 0, 0, 0), pair_ready_payload(storage),
                        pair_ready_barrier(storage), cluster_rank + 1);
    } else if (pair_rank != 0 && epilogue_thread == 0) {
      Sm100M3DecodeBarrier::wait(pair_ready_barrier(storage), 0);
    }
    epilogue_sync();
    if (pair_rank != 0) {
      int const owner_rank = cluster_rank - 1;
      int4 first = make_int4(__float_as_int(acc0), __float_as_int(acc1), __float_as_int(acc2),
                             __float_as_int(acc3));
      int4 second = make_int4(__float_as_int(acc4), __float_as_int(acc5), __float_as_int(acc6),
                              __float_as_int(acc7));
      auto *packed_partial = reinterpret_cast<int4 *>(partial);
      store_remote_int4(first, packed_partial + epilogue_thread, dsm_barrier(storage), owner_rank);
      store_remote_int4(second, packed_partial + kEpilogueThreads + epilogue_thread,
                        dsm_barrier(storage), owner_rank);
      return;
    }

    Sm100M3DecodeBarrier::wait(dsm_barrier(storage), 0);
    int const first = 4 * epilogue_thread;
    int const second = 4 * (kEpilogueThreads + epilogue_thread);
    acc0 += partial[first];
    acc1 += partial[first + 1];
    acc2 += partial[first + 2];
    acc3 += partial[first + 3];
    acc4 += partial[second];
    acc5 += partial[second + 1];
    acc6 += partial[second + 2];
    acc7 += partial[second + 3];
    auto shared_tensors = make_scale_tensors(overlay, 0, 0);
    uint32_t const shared_tmem_base = tmem_base - kSharedAccumulatorColumns;
    bind_tmem_base(shared_tensors, shared_tmem_base, 0);
    constexpr int kAccumulatorBitsPerRow = kTileN * cutlass::sizeof_bits<ElementAccumulator>::value;
    auto shared_tmem_load =
        cute::TMEM::op_repeater<cute::SM100_TMEM_LOAD_32dp32b1x, kAccumulatorBitsPerRow>();
    auto shared_tiled_copy = cute::make_tmem_copy(shared_tmem_load, shared_tensors.acc);
    auto shared_copy_slice = shared_tiled_copy.get_slice(epilogue_thread);
    auto shared_source = shared_copy_slice.partition_S(shared_tensors.acc);
    auto shared_bridge = cute::make_tensor(
        cute::make_smem_ptr(overlay.accumulator_bridge()),
        cute::make_layout(cute::make_shape(cute::Int<kTileM>{}, cute::Int<kTileN>{}),
                          cute::make_stride(cute::Int<1>{}, cute::Int<kTileM>{})));
    auto shared_partition = TiledMma{}.get_slice(0).partition_C(shared_bridge);
    auto shared_destination = shared_copy_slice.partition_D(shared_partition);
    auto shared_accumulator =
        cute::make_tensor<ElementAccumulator>(cute::shape(shared_destination));
    cute::copy(shared_tiled_copy, shared_source, shared_accumulator);
    cutlass::arch::fence_view_async_tmem_load();
    int const partial_buffer = static_cast<int>((epoch - 1) & 1u);
    auto *output = routed_expert_fc2_partial_output(params, partial_buffer);
    if (epilogue_thread == 0) {
      storage.tmem_state_ptr()[kCompactBufferStateIndex] = static_cast<uint32_t>(partial_buffer);
    }
    int const channel = output_tile * kTileM + epilogue_thread;
    output[channel] =
        __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(shared_accumulator(0))) + acc0);
    if constexpr (Traits::kMoeQueryTokens > 1) {
      output[kHiddenSize + channel] =
          __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(shared_accumulator(1))) + acc1);
    }
    if constexpr (Traits::kMoeQueryTokens > 2) {
      output[2 * kHiddenSize + channel] =
          __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(shared_accumulator(2))) + acc2);
    }
    if constexpr (Traits::kMoeQueryTokens > 3) {
      output[3 * kHiddenSize + channel] =
          __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(shared_accumulator(3))) + acc3);
    }
    if constexpr (Traits::kMoeQueryTokens > 4) {
      output[4 * kHiddenSize + channel] =
          __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(shared_accumulator(4))) + acc4);
    }
    if constexpr (Traits::kMoeQueryTokens > 5) {
      output[5 * kHiddenSize + channel] =
          __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(shared_accumulator(5))) + acc5);
    }
    if constexpr (Traits::kMoeQueryTokens > 6) {
      output[6 * kHiddenSize + channel] =
          __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(shared_accumulator(6))) + acc6);
    }
    if constexpr (Traits::kMoeQueryTokens > 7) {
      output[7 * kHiddenSize + channel] =
          __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(shared_accumulator(7))) + acc7);
    }
    allreduce_output_tile(storage, params, output_tile, epilogue_thread);
  }

  CUTE_DEVICE static void initialize_pair_reduction(Storage &storage, int thread_idx, int pair_rank,
                                                    uint32_t transaction_bytes,
                                                    bool initialize_pair_ready,
                                                    bool initialize_compact_ready) {
    if (thread_idx == 0) {
      if (pair_rank == 0 && transaction_bytes != 0) {
        cutlass::arch::ClusterTransactionBarrier::init(dsm_barrier(storage), 1);
        cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(dsm_barrier(storage),
                                                                       transaction_bytes);
        int const cluster_rank = static_cast<int>(cute::block_rank_in_cluster());
        if (initialize_compact_ready && cluster_rank != 0) {
          cutlass::arch::ClusterTransactionBarrier::init(pair_ready_barrier(storage), 1);
          cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(
              pair_ready_barrier(storage), kPairReadyBytes);
        }
      } else if (pair_rank != 0 && initialize_pair_ready) {
        cutlass::arch::ClusterTransactionBarrier::init(pair_ready_barrier(storage), 1);
        cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(pair_ready_barrier(storage),
                                                                       kPairReadyBytes);
      }
    }
    cutlass::arch::fence_barrier_init();
    __syncthreads();
  }
};

} // namespace cutlass::m3_decode::collective
