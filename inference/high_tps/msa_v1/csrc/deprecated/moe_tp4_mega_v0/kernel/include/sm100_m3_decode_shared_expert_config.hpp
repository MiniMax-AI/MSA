#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <type_traits>

#include "deprecated/attention_mega_v0/kernel/include/sm100_m3_decode_output_projection.hpp"
#include "deprecated/attention_mega_v0/kernel/include/sm100_m3_decode_problem.hpp"
#include "deprecated/common/kernel/include/sm100_m3_decode_pipeline.hpp"
#include "deprecated/common/kernel/include/sm100_m3_decode_shared_control.hpp"
#include "deprecated/common/kernel/include/sm100_m3_decode_storage.hpp"
#include "cute/arch/cluster_sm90.hpp"
#include "cutlass/arch/barrier.h"
#include "cutlass/cutlass.h"
#include "cutlass/numeric_conversion.h"

namespace cutlass::m3_decode::collective {

template <class Traits> struct Sm100M3DecodeSharedExpertConfig {
  using Storage = SharedStorage<Traits>;
  using Params = Sm100M3DecodeKernelParams<Traits>;
  using OutputProjection = Sm100M3DecodeOutputProjection<Traits>;
  using FusionControl = Sm100M3DecodeSharedControl<Traits>;
  using ElementA = typename OutputProjection::ElementA;
  using ElementB = typename OutputProjection::ElementB;
  using ElementAccumulator = typename OutputProjection::ElementAccumulator;
  using ElementScale = typename OutputProjection::ElementScale;
  using ElementOutput = typename OutputProjection::ElementOutput;
  using TiledMma = typename OutputProjection::TiledMma;
  using SmemLayoutA = typename OutputProjection::SmemLayoutA;
  using SmemLayoutB = typename OutputProjection::SmemLayoutB;
  using SmemLayoutSFA = typename OutputProjection::SmemLayoutSFA;
  using SmemLayoutSFB = typename OutputProjection::SmemLayoutSFB;

  static constexpr int kTileM = 128;
  static constexpr int kTileN = 8;
  static constexpr int kTileK = 128;
  static constexpr int kHiddenSize = 6144;
  static constexpr int kIntermediateSize = 768;
  static constexpr int kFc1Rows = 2 * kIntermediateSize;
  static constexpr int kFc1Split = 4;
  static constexpr int kFc1TotalKStages = kHiddenSize / kTileK;
  static constexpr int kFc1KStages = kFc1TotalKStages / kFc1Split;
  static constexpr int kFc2KStages = kIntermediateSize / kTileK;
  static constexpr int kFc2EventOffset = kFc1KStages;
  static constexpr int kFc1MTiles = kFc1Rows / kTileM;
  static constexpr int kFc2MTiles = kHiddenSize / kTileM;
  static constexpr int kPipelineStages = 8;
  static constexpr int kWeightLoadWarp = 0;
  static constexpr int kActivationLoadWarp = 1;
  static constexpr int kScaleLoadWarp = 2;
  static constexpr int kEpilogueWarpStart = 4;
  static constexpr int kEpilogueWarps = 4;
  static constexpr int kTcWarpStart = 8;
  static constexpr int kTcWarps = 4;
  static constexpr int kMmaKBlocks = 4;
  static constexpr int kPostAttentionNormWarpStart = 12;
  static constexpr int kPostAttentionNormWarps = 4;

  static constexpr int kWeightFullBarrierBase = 0;
  static constexpr int kWeightEmptyBarrierBase = kWeightFullBarrierBase + kPipelineStages;
  static constexpr int kTcReadyBarrierBase = kWeightEmptyBarrierBase + kPipelineStages;
  static constexpr int kAccumulatorReadyBarrierSlot = kTcReadyBarrierBase + kPipelineStages;
  static constexpr int kEpilogueFullBarrierSlot = kAccumulatorReadyBarrierSlot + 1;
  static constexpr int kMailboxBarrierSlot = kEpilogueFullBarrierSlot + 1;
  static constexpr int kPipelineBarrierCount = kEpilogueFullBarrierSlot + 1;
  static constexpr int kPipelineBarrierBytes = kPipelineBarrierCount * sizeof(uint64_t);
  static constexpr int kPipelineBarrierOffset = Storage::kSharedExpertTailBarrierOffset;

  static constexpr int kWeightValueBytesPerStage = kTileM * kTileK;
  static constexpr int kWeightScaleBytesPerStage = 512;
  static constexpr int kActivationValueBytesPerStage = kTileN * kTileK;
  static constexpr int kActivationScaleBytesPerStage = 512;
  static constexpr int kActivationTransactionBytes = kActivationValueBytesPerStage + kTileN * 16;
  static constexpr int kActivationStageBytes = 1536;
  static constexpr int kActivationStorageBytes = kPipelineStages * kActivationStageBytes;
  static constexpr int kAccumulatorElements = kTileM * kTileN;
  static constexpr int kAccumulatorElementsPerThread =
      kAccumulatorElements / (kEpilogueWarps * cutlass::NumThreadsPerWarp);
  static constexpr int kMailboxSlots = kFc1Split - 1;
  static constexpr int kMailboxBytes = kMailboxSlots * kAccumulatorElements * sizeof(float);
  static constexpr int kBridgeBytes = kAccumulatorElements * sizeof(float);
  static constexpr int kMailboxOffset = kActivationStorageBytes;
  static constexpr int kBridgeOffset = kMailboxOffset + kMailboxBytes;
  static constexpr int kSharedStorageBytes = kBridgeOffset + kBridgeBytes;
  static constexpr int kMidPayloadBytes = Traits::kMoeQueryTokens * kIntermediateSize;
  static constexpr int kMidStoreChannels = 64;
  static constexpr int kFc1MailboxTransactionBytes = kMailboxBytes;
  static constexpr int kFc2TmemDeallocBarrierId = 12;
  static constexpr int kFc2EntryBarrierId = 13;
  static constexpr int kFc2EntryThreads = (1 + kEpilogueWarps) * cutlass::NumThreadsPerWarp;
  static constexpr int kFc1EpilogueThreads = 8 * cutlass::NumThreadsPerWarp;

  static_assert(kFc1TotalKStages == 48);
  static_assert(kFc1KStages == 12);
  static_assert(kFc2KStages == 6);
  static_assert(kFc1MTiles == 12);
  static_assert(kFc2MTiles == 48);
  static_assert(kAccumulatorElementsPerThread == 8);
  static_assert(kSharedStorageBytes <= Traits::kClusterReductionSmemBytes);
  static_assert(kPipelineBarrierOffset >= sizeof(Storage));
  static_assert(kPipelineBarrierOffset % alignof(uint64_t) == 0);
  static_assert(kMailboxBarrierSlot < Storage::ReusablePipelineStorage::kNumBarriers);

  struct SmemOverlay {
    Storage *storage;

    CUTLASS_DEVICE uint8_t *weight_stage_base(int stage) const {
      return storage->smem_kv.raw_ptr(stage);
    }

    CUTLASS_DEVICE uint8_t *weight_value_ptr(int stage) const { return weight_stage_base(stage); }

    CUTLASS_DEVICE uint8_t *weight_scale_ptr(int stage) const {
      return weight_stage_base(stage) + kWeightValueBytesPerStage;
    }

    CUTLASS_DEVICE uint8_t *activation_stage_base(int stage) const {
      return reinterpret_cast<uint8_t *>(&storage->smem_cluster_reduction) +
             stage * kActivationStageBytes;
    }

    CUTLASS_DEVICE uint8_t *activation_value_ptr(int stage) const {
      return activation_stage_base(stage);
    }

    CUTLASS_DEVICE uint8_t *activation_scale_ptr(int stage) const {
      return activation_stage_base(stage) + kActivationValueBytesPerStage;
    }

    CUTLASS_DEVICE float *mailbox_ptr() const {
      return reinterpret_cast<float *>(
          reinterpret_cast<uint8_t *>(&storage->smem_cluster_reduction) + kMailboxOffset);
    }

    CUTLASS_DEVICE uint8_t *mid_store_payload_ptr() const {
      return reinterpret_cast<uint8_t *>(mailbox_ptr());
    }

    CUTLASS_DEVICE float *bridge_ptr() const {
      return reinterpret_cast<float *>(
          reinterpret_cast<uint8_t *>(&storage->smem_cluster_reduction) + kBridgeOffset);
    }
  };

  CUTLASS_DEVICE static SmemOverlay smem_overlay(Storage &storage) { return SmemOverlay{&storage}; }

  CUTLASS_DEVICE static int dedicated_cta() {
    return m3_decode_logical_block_idx() - OutputProjection::kAttentionCtas;
  }

  CUTLASS_DEVICE static int physical_cluster() { return dedicated_cta() / 8; }

  CUTLASS_DEVICE static int physical_rank() {
    return static_cast<int>(cute::block_rank_in_cluster());
  }

  CUTLASS_DEVICE static int logical_group() { return physical_rank() / kFc1Split; }

  CUTLASS_DEVICE static int logical_rank() { return physical_rank() % kFc1Split; }

  CUTLASS_DEVICE static int logical_owner_rank() { return logical_group() * kFc1Split; }

  CUTLASS_DEVICE static int fc1_m_tile(int task_id) { return task_id * 2 + logical_group(); }

  CUTLASS_DEVICE static int fc2_m_tile(int task_id) { return task_id * 8 + physical_rank(); }

  CUTLASS_DEVICE static uint64_t *weight_full_barrier(Storage &storage, int stage) {
    return pipeline_barrier(storage, kWeightFullBarrierBase + stage);
  }

  CUTLASS_DEVICE static uint64_t *weight_empty_barrier(Storage &storage, int stage) {
    return pipeline_barrier(storage, kWeightEmptyBarrierBase + stage);
  }

  CUTLASS_DEVICE static uint64_t *tc_ready_barrier(Storage &storage, int stage) {
    return pipeline_barrier(storage, kTcReadyBarrierBase + stage);
  }

  CUTLASS_DEVICE static uint64_t *accumulator_ready_barrier(Storage &storage) {
    return pipeline_barrier(storage, kAccumulatorReadyBarrierSlot);
  }

  CUTLASS_DEVICE static uint64_t *epilogue_full_barrier(Storage &storage) {
    return pipeline_barrier(storage, kEpilogueFullBarrierSlot);
  }

  CUTLASS_DEVICE static uint64_t *mailbox_barrier(Storage &storage) {
    return storage.reusable_pipelines.ptr(kMailboxBarrierSlot);
  }

  CUTLASS_DEVICE static uint64_t *pipeline_barrier(Storage &storage, int slot) {
    auto *base = reinterpret_cast<uint8_t *>(&storage);
    return reinterpret_cast<uint64_t *>(base + kPipelineBarrierOffset) + slot;
  }

  template <int Stages> CUTLASS_DEVICE static uint32_t full_phase(int event) {
    return static_cast<uint32_t>((event / Stages) & 1);
  }

  template <int Stages> CUTLASS_DEVICE static uint32_t empty_phase(int event) {
    return static_cast<uint32_t>(1 ^ ((event / Stages) & 1));
  }

  CUTLASS_DEVICE static void init_pipeline(Storage &storage, int thread_idx) {
    if (thread_idx == 0) {
      for (int stage = 0; stage < kPipelineStages; ++stage) {
        cute::initialize_barrier(weight_full_barrier(storage, stage)[0], 2);
        cute::initialize_barrier(weight_empty_barrier(storage, stage)[0], kTcWarps);
        cute::initialize_barrier(tc_ready_barrier(storage, stage)[0], 1);
      }
      cute::initialize_barrier(accumulator_ready_barrier(storage)[0], kTcWarps);
      cute::initialize_barrier(epilogue_full_barrier(storage)[0], kTcWarps);
    }
    cutlass::arch::fence_barrier_init();
    __syncthreads();
  }

  CUTLASS_DEVICE static void init_fc1_mailbox(Storage &storage, int thread_idx) {
    if (thread_idx == 0) {
      cutlass::arch::ClusterTransactionBarrier::init(mailbox_barrier(storage), 1);
      if (logical_rank() == 0) {
        cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(mailbox_barrier(storage),
                                                                       kFc1MailboxTransactionBytes);
      }
    }
    cutlass::arch::fence_barrier_init();
    __syncthreads();
    cute::cluster_sync();
  }

  template <bool Fc1> CUTLASS_DEVICE static CUtensorMap const *weight_desc(Params const &params) {
    if constexpr (Fc1) {
      return &params.tma.shared_fc1_w;
    } else {
      return &params.tma.shared_fc2_w;
    }
  }

  template <bool Fc1>
  CUTLASS_DEVICE static CUtensorMap const *weight_scale_desc(Params const &params) {
    if constexpr (Fc1) {
      return &params.tma.shared_fc1_w_sf;
    } else {
      return &params.tma.shared_fc2_w_sf;
    }
  }

  template <bool Fc1>
  CUTLASS_DEVICE static CUtensorMap const *activation_desc(Params const &params) {
    if constexpr (Fc1) {
      return &params.tma.shared_activation;
    } else {
      return &params.tma.shared_mid;
    }
  }

  template <bool Fc1>
  CUTLASS_DEVICE static CUtensorMap const *activation_scale_desc(Params const &params) {
    if constexpr (Fc1) {
      return &params.tma.shared_activation_sf;
    } else {
      return &params.tma.shared_mid_sf;
    }
  }

  template <bool Fc1, int Fc1Split = kFc1Split>
  CUTLASS_DEVICE static int global_k_stage(int local_stage) {
    if constexpr (Fc1) {
      constexpr int kStagesPerSplit = kFc1TotalKStages / Fc1Split;
      if constexpr (Fc1Split == 1) {
        return local_stage;
      } else {
        return logical_rank() * kStagesPerSplit + local_stage;
      }
    } else {
      return local_stage;
    }
  }

  template <bool Fc1, int Fc1Split = kFc1Split>
  CUTLASS_DEVICE static int phase_m_tile(int task_id) {
    if constexpr (Fc1) {
      if constexpr (Fc1Split == 1) {
        return task_id;
      } else {
        return fc1_m_tile(task_id);
      }
    } else {
      if constexpr (Fc1Split == 1) {
        return task_id;
      } else {
        return fc2_m_tile(task_id);
      }
    }
  }

  template <bool Fc1, int Fc1Split = kFc1Split>
  CUTLASS_DEVICE static int weight_scale_tile(int local_stage, int task_id) {
    int const total_stages = Fc1 ? kFc1TotalKStages : kFc2KStages;
    return phase_m_tile<Fc1, Fc1Split>(task_id) * total_stages +
           global_k_stage<Fc1, Fc1Split>(local_stage);
  }

  CUTLASS_DEVICE static typename OutputProjection::ScaleTensorSet
  make_scale_tensors(SmemOverlay overlay, int weight_stage, int activation_stage) {
    auto acc = cute::make_tensor<typename TiledMma::FrgTypeC>(
        typename OutputProjection::AccumulatorShape{});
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
};

} // namespace cutlass::m3_decode::collective
