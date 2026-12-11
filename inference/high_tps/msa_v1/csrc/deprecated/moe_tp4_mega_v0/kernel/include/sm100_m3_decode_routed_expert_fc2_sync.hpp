#pragma once

#include "deprecated/moe_tp4_mega_v0/kernel/include/sm100_m3_decode_routed_expert_fc2_config.hpp"

namespace cutlass::m3_decode::collective {

template <class Traits>
struct Sm100M3DecodeRoutedExpertFc2Sync : Sm100M3DecodeRoutedExpertFc2Config<Traits> {
  using Base = Sm100M3DecodeRoutedExpertFc2Config<Traits>;
  using Base::kAccumulatorEmptyBarrierBase;
  using Base::kAccumulatorFullBarrierBase;
  using Base::kActivationMulticastReadyBarrierOffset;
  using Base::kCompactBarrierId;
  using Base::kCompactBufferStateIndex;
  using Base::kCompactReduceCtas;
  using Base::kCompactReduceThreads;
  using Base::kCompactReduceTileStart;
  using Base::kCompactTilesPerCta;
  using Base::kDsmBarrierOffset;
  using Base::kElementsPerVector;
  using Base::kEpilogueBarrierId;
  using Base::kEpilogueThreads;
  using Base::kHiddenSize;
  using Base::kOutputTileCount;
  using Base::kPairReadyBarrierOffset;
  using Base::kPairReadyPayloadOffset;
  using Base::kPipelineBarrierOffset;
  using Base::kScaleReadyBarrierOffset;
  using Base::kStitchWeightScaleFullBarrierOffset;
  using Base::kStitchWeightScaleReleasedBarrierOffset;
  using Base::kTileM;
  using Base::kTpWorldSize;
  using Base::kWeightEmptyBarrierBase;
  using Base::kWeightFullBarrierBase;
  using Base::kWeightIssuedBarrierOffset;
  using Base::kWorkerBarrierId;
  using Base::kWorkerThreads;
  using typename Base::Params;
  using typename Base::Storage;
  CUTE_DEVICE static uint64_t *weight_full_barrier(Storage &storage, int stage) {
    auto *base = reinterpret_cast<uint8_t *>(&storage) + kPipelineBarrierOffset;
    return reinterpret_cast<uint64_t *>(base) + kWeightFullBarrierBase + stage;
  }
  CUTE_DEVICE static uint64_t *weight_empty_barrier(Storage &storage, int stage) {
    auto *base = reinterpret_cast<uint8_t *>(&storage) + kPipelineBarrierOffset;
    return reinterpret_cast<uint64_t *>(base) + kWeightEmptyBarrierBase + stage;
  }
  CUTE_DEVICE static uint64_t *accumulator_full_barrier(Storage &storage, int stage) {
    auto *base = reinterpret_cast<uint8_t *>(&storage) + kPipelineBarrierOffset;
    return reinterpret_cast<uint64_t *>(base) + kAccumulatorFullBarrierBase + stage;
  }
  CUTE_DEVICE static uint64_t *accumulator_empty_barrier(Storage &storage, int stage) {
    auto *base = reinterpret_cast<uint8_t *>(&storage) + kPipelineBarrierOffset;
    return reinterpret_cast<uint64_t *>(base) + kAccumulatorEmptyBarrierBase + stage;
  }
  CUTE_DEVICE static uint64_t *weight_issued_barrier(Storage &storage, int stage) {
    auto *base = reinterpret_cast<uint8_t *>(&storage);
    return reinterpret_cast<uint64_t *>(base + kWeightIssuedBarrierOffset) + stage;
  }
  CUTE_DEVICE static uint64_t *activation_multicast_ready_barrier(Storage &storage, int stage) {
    auto *base = reinterpret_cast<uint8_t *>(&storage);
    return reinterpret_cast<uint64_t *>(base + kActivationMulticastReadyBarrierOffset) + stage;
  }
  CUTE_DEVICE static uint64_t *scale_ready_barrier(Storage &storage, int stage) {
    auto *base = reinterpret_cast<uint8_t *>(&storage);
    return reinterpret_cast<uint64_t *>(base + kScaleReadyBarrierOffset) + stage;
  }
  CUTE_DEVICE static uint64_t *dsm_barrier(Storage &storage) {
    auto *base = reinterpret_cast<uint8_t *>(&storage);
    return reinterpret_cast<uint64_t *>(base + kDsmBarrierOffset);
  }
  CUTE_DEVICE static uint64_t *pair_ready_barrier(Storage &storage) {
    auto *base = reinterpret_cast<uint8_t *>(&storage);
    return reinterpret_cast<uint64_t *>(base + kPairReadyBarrierOffset);
  }
  CUTE_DEVICE static int4 *pair_ready_payload(Storage &storage) {
    auto *base = reinterpret_cast<uint8_t *>(&storage);
    return reinterpret_cast<int4 *>(base + kPairReadyPayloadOffset);
  }
  CUTE_DEVICE static uint64_t *stitch_weight_scale_full_barrier(Storage &storage) {
    auto *base = reinterpret_cast<uint8_t *>(&storage);
    return reinterpret_cast<uint64_t *>(base + kStitchWeightScaleFullBarrierOffset);
  }
  CUTE_DEVICE static uint64_t *stitch_weight_scale_released_barrier(Storage &storage) {
    auto *base = reinterpret_cast<uint8_t *>(&storage);
    return reinterpret_cast<uint64_t *>(base + kStitchWeightScaleReleasedBarrierOffset);
  }
  CUTE_DEVICE static void worker_sync() {
    Sm100M3DecodeNamedBarrier::sync(kWorkerThreads, kWorkerBarrierId);
  }

  CUTE_DEVICE static void epilogue_sync() {
    Sm100M3DecodeNamedBarrier::sync(kEpilogueThreads, kEpilogueBarrierId);
  }

  CUTE_DEVICE static uint8_t *tp_unicast_base(Params const &params) {
    return reinterpret_cast<uint8_t *>(params.tp_unicast_ptr);
  }

  CUTE_DEVICE static uint8_t *tp_multicast_base(Params const &params) {
    return reinterpret_cast<uint8_t *>(params.tp_multicast_ptr);
  }

  CUTE_DEVICE static uint32_t load_acquire_sys(uint32_t const *address) {
    uint32_t value;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
    return value;
  }

  CUTE_DEVICE static uint32_t fetch_add_relaxed_gpu(uint32_t *address, uint32_t value) {
    uint32_t previous;
    asm volatile("atom.relaxed.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(previous)
                 : "l"(address), "r"(value)
                 : "memory");
    return previous;
  }

  CUTE_DEVICE static uint32_t fetch_add_acq_rel_gpu(uint32_t *address, uint32_t value) {
    uint32_t previous;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(previous)
                 : "l"(address), "r"(value)
                 : "memory");
    return previous;
  }

  CUTE_DEVICE static void multicast_release_add_sys(uint32_t *address, uint32_t value) {
    asm volatile("multimem.red.release.sys.global.add.u32 [%0], %1;"
                 :
                 : "l"(address), "r"(value)
                 : "memory");
    asm volatile("fence.proxy.alias;" : : : "memory");
  }

  CUTE_DEVICE static int4 multicast_load_reduce(int4 const *address) {
    int4 value;
    asm volatile("multimem.ld_reduce.global.add.acc::f32.v4.bf16x2 "
                 "{%0,%1,%2,%3}, [%4];"
                 : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                 : "l"(address));
    return value;
  }

  CUTE_DEVICE static int4 add_bf16_residual(int4 value, int4 residual) {
    auto *value_pairs = reinterpret_cast<__nv_bfloat162 *>(&value);
    auto const *residual_pairs = reinterpret_cast<__nv_bfloat162 const *>(&residual);
    CUTLASS_PRAGMA_UNROLL
    for (int pair = 0; pair < 4; ++pair) {
      float2 value_f32 = __bfloat1622float2(value_pairs[pair]);
      float2 const residual_f32 = __bfloat1622float2(residual_pairs[pair]);
      value_pairs[pair] =
          __floats2bfloat162_rn(value_f32.x + residual_f32.x, value_f32.y + residual_f32.y);
    }
    return value;
  }

  CUTE_DEVICE static uint32_t arrive_output_tiles_phase(Params const &params, int output_tile) {
    constexpr size_t kControlOffset = mega_atten::m3_decode::tp4_nvls::kControlOffset;
    constexpr int kSystemEntryWord =
        mega_atten::m3_decode::tp4_nvls::kRoutedExpertFc2GroupEntryWord + 1;
    constexpr int kLocalEntryWord = mega_atten::m3_decode::tp4_nvls::kRoutedExpertFc2GroupLocalWord;
    auto *control_uc = reinterpret_cast<uint32_t *>(tp_unicast_base(params) + kControlOffset);
    uint32_t const old_phase = load_acquire_sys(control_uc + kSystemEntryWord) & 0x80000000u;
    uint32_t *local_entry = control_uc + kLocalEntryWord;
    uint32_t const previous = fetch_add_acq_rel_gpu(local_entry, 1);
    bool const is_last = (previous & 0x7fffffffu) == static_cast<uint32_t>(kOutputTileCount - 1);
    if (is_last) {
      static_cast<void>(fetch_add_relaxed_gpu(local_entry, 0x80000000u - kOutputTileCount));
      auto *control_mc = reinterpret_cast<uint32_t *>(tp_multicast_base(params) + kControlOffset);
      uint32_t const system_arrival = params.tp_rank == 0 ? 0x80000000u - (kTpWorldSize - 1) : 1u;
      multicast_release_add_sys(control_mc + kSystemEntryWord, system_arrival);
    }
    return old_phase;
  }

  CUTE_DEVICE static __nv_bfloat16 *routed_expert_fc2_partial_output(Params const &params,
                                                                     int buffer) {
    constexpr size_t kPayloadBytes = mega_atten::m3_decode::tp4_nvls::kPayloadBytes;
    return reinterpret_cast<__nv_bfloat16 *>(tp_unicast_base(params) + buffer * kPayloadBytes);
  }

  CUTE_DEVICE static void allreduce_output_tile(Storage &storage, Params const &params,
                                                int output_tile, int epilogue_thread) {
    epilogue_sync();
    if (epilogue_thread == 0) {
      uint32_t const old_phase = arrive_output_tiles_phase(params, output_tile);
      if (output_tile >= kCompactReduceTileStart &&
          output_tile < kCompactReduceTileStart + kCompactReduceCtas) {
        storage.tmem_state_ptr()[0] = old_phase;
      }
    }
  }

  CUTE_DEVICE static void allreduce_output_compact(Storage &storage, Params const &params,
                                                   int output_tile, int pair_rank, int thread_idx) {
    if (pair_rank != 0 || output_tile < kCompactReduceTileStart ||
        output_tile >= kCompactReduceTileStart + kCompactReduceCtas ||
        thread_idx >= kCompactReduceThreads) {
      return;
    }
    constexpr size_t kControlOffset = mega_atten::m3_decode::tp4_nvls::kControlOffset;
    constexpr int kSystemEntryWord =
        mega_atten::m3_decode::tp4_nvls::kRoutedExpertFc2GroupEntryWord + 1;
    Sm100M3DecodeNamedBarrier::sync(kCompactReduceThreads, kCompactBarrierId);
    constexpr size_t kPayloadBytes = mega_atten::m3_decode::tp4_nvls::kPayloadBytes;
    auto const *residual = reinterpret_cast<int4 const *>(params.attention_residual_ptr);
    auto *output = reinterpret_cast<int4 *>(params.next_hidden_ptr);
    int const reduce_tile = output_tile - kCompactReduceTileStart;
    int const token = thread_idx / (kTileM / kElementsPerVector);
    bool const valid_token = token < Traits::kMoeQueryTokens;
    int const vector_in_token = thread_idx % (kTileM / kElementsPerVector);
    int const vector_0 = token * (kHiddenSize / kElementsPerVector) +
                         reduce_tile * kCompactTilesPerCta * (kTileM / kElementsPerVector) +
                         vector_in_token;
    int const vector_1 = vector_0 + kTileM / kElementsPerVector;
    int const vector_2 = vector_1 + kTileM / kElementsPerVector;
    int const partial_buffer = static_cast<int>(storage.tmem_state_ptr()[kCompactBufferStateIndex]);
    int4 const residual_0 = valid_token ? residual[vector_0] : make_int4(0, 0, 0, 0);
    int4 const residual_1 = valid_token ? residual[vector_1] : make_int4(0, 0, 0, 0);
    int4 const residual_2 = valid_token ? residual[vector_2] : make_int4(0, 0, 0, 0);
    if ((thread_idx & (cutlass::NumThreadsPerWarp - 1)) == 0) {
      auto const *control_uc =
          reinterpret_cast<uint32_t const *>(tp_unicast_base(params) + kControlOffset);
      uint32_t const old_phase = storage.tmem_state_ptr()[0];
      while ((load_acquire_sys(control_uc + kSystemEntryWord) & 0x80000000u) == old_phase) {
        m3_decode_check_deadline();
      }
    }
    __syncwarp();
    if (!valid_token) {
      return;
    }
    auto const *input =
        reinterpret_cast<int4 const *>(tp_multicast_base(params) + partial_buffer * kPayloadBytes);
    int4 const reduced_0 = multicast_load_reduce(input + vector_0);
    int4 const reduced_1 = multicast_load_reduce(input + vector_1);
    int4 const reduced_2 = multicast_load_reduce(input + vector_2);
    output[vector_0] = add_bf16_residual(reduced_0, residual_0);
    output[vector_1] = add_bf16_residual(reduced_1, residual_1);
    output[vector_2] = add_bf16_residual(reduced_2, residual_2);
  }
};

} // namespace cutlass::m3_decode::collective
