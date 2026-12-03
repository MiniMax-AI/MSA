#pragma once

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>

#include "deprecated/attention_mega_v0/kernel/include/sm100_m3_decode_problem.hpp"
#include "deprecated/common/kernel/include/sm100_m3_decode_nvfp4_quant.hpp"
#include "deprecated/common/kernel/include/sm100_m3_decode_pipeline.hpp"
#include "deprecated/common/kernel/include/sm100_m3_decode_storage.hpp"
#include "cute/algorithm/copy.hpp"
#include "cute/arch/cluster_sm90.hpp"
#include "cute/arch/copy_sm100.hpp"
#include "cute/arch/copy_sm80.hpp"
#include "cute/arch/mma_sm100_umma.hpp"
#include "cute/atom/copy_traits_sm100.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/atom/mma_traits_sm100.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/detail/sm100_tmem_helper.hpp"
#include "cutlass/numeric_types.h"
#include "deprecated/moe_tp4_mega_v0/kernel/include/sm100_m3_decode_router.hpp"

namespace cutlass::m3_decode::collective {

template <class Traits> struct Sm100M3DecodeRoutedExpertFc1Config {
  using Params = Sm100M3DecodeKernelParams<Traits>;
  using Storage = SharedStorage<Traits>;
  using Router = Sm100M3DecodeRouter<Traits>;
  using RouterStorage = typename Router::SharedStorage;
  using RouterConfig = Sm100M3DecodeRouterTraits;
  using Nvfp4Quant = Sm100M3DecodeNvfp4Quant;
  using ElementA = cutlass::float_e2m1_t;
  using ElementB = cutlass::float_e2m1_t;
  using ElementAccumulator = float;
  using ElementScale = cutlass::float_ue4m3_t;

  static constexpr int kTokenCount = 8;
  static constexpr int kTopK = 4;
  static constexpr int kRouteCount = kTokenCount * kTopK;
  static constexpr int kExpertCount = 128;
  static constexpr int kActiveExpertBound = kRouteCount;
  static constexpr int kRouteTileN = 8;
  static constexpr int kHiddenSize = 6144;
  static constexpr int kHiddenPerCta = kHiddenSize / 8;
  static constexpr int kActivationBytes = kHiddenSize / 2;
  static constexpr int kActivationBytesPerCta = kHiddenPerCta / 2;
  static constexpr int kActivationScaleColumns = kHiddenSize / 16;
  static constexpr int kActivationScaleColumnsPerCta = kHiddenPerCta / 16;
  static constexpr int kActivationScalePack = 4;
  static constexpr int kActivationScaleRows = 128;
  static constexpr int kIntermediateSize = 768;
  static constexpr int kMidBytes = kIntermediateSize / 2;
  static constexpr int kMidScaleColumns = kIntermediateSize / 16;
  static constexpr int kAttentionCtas = 64;
  static constexpr int kGridCtas = 112;
  static constexpr int kTileM = 128;
  static constexpr int kTileN = 8;
  static constexpr int kTileK = 256;
  static constexpr int kKStages = kHiddenSize / kTileK;
  static constexpr int kFc1Tiles = kIntermediateSize / 64;
  static constexpr int kPipelineStages = 6;
  static constexpr int kMmaWarp = 4;
  static constexpr int kScaleWarp = 5;
  static constexpr int kTmaWarp = 6;
  static constexpr int kWorkerThreads = 7 * cutlass::NumThreadsPerWarp;
  static constexpr int kWorkerBarrierId = 14;
  static constexpr int kEpilogueThreads = 4 * cutlass::NumThreadsPerWarp;
  static constexpr int kEpilogueBarrierId = 15;
  static constexpr int kAccumulatorStages = 2;
  static constexpr int kAccumulatorStageStride = 40;
  static constexpr int kTmemColumns = 64;
  static constexpr int kRetainedTmemColumns = 256;
  static constexpr int kWeightValueBytesPerStage = kTileM * kTileK / 2;
  static constexpr int kActivationValueBytesPerStage = kTileN * kTileK / 2;
  static constexpr int kWeightScaleBytesPerStage = kTileM * (kTileK / 16);
  static constexpr int kActivationScaleBytesPerStage = 128 * (kTileK / 16);
  static constexpr int kWeightValueOffset = 0;
  static constexpr int kActivationValueOffset = kWeightValueOffset + kWeightValueBytesPerStage;
  static constexpr int kWeightScaleOffset = kActivationValueOffset + kActivationValueBytesPerStage;
  static constexpr int kActivationScaleOffset = kWeightScaleOffset + kWeightScaleBytesPerStage;
  static constexpr int kStageBytes = kActivationScaleOffset + kActivationScaleBytesPerStage;
  static constexpr int kPipelineBytes = kPipelineStages * kStageBytes;
  static constexpr int kTmaTransactionBytes =
      kWeightValueBytesPerStage + kActivationValueBytesPerStage + kWeightScaleBytesPerStage;
  static constexpr int kScaleCopyPipelineStages = 4;
  static constexpr int kWeightFullBarrierBase = 0;
  static constexpr int kWeightEmptyBarrierBase = kWeightFullBarrierBase + kPipelineStages;
  static constexpr int kAccumulatorFullBarrierBase = kWeightEmptyBarrierBase + kPipelineStages;
  static constexpr int kAccumulatorEmptyBarrierBase =
      kAccumulatorFullBarrierBase + kAccumulatorStages;
  static constexpr uint32_t kScheduleNotReady = 0xffffffffu;

  using MmaOp =
      cute::SM100_MMA_MXF4_SS<ElementA, ElementB, ElementAccumulator, ElementScale, kTileM, kTileN,
                              16, cute::UMMA::Major::K, cute::UMMA::Major::K>;
  using MmaTraits = cute::MMA_Traits<MmaOp>;
  using TiledMma = decltype(cute::make_tiled_mma(MmaOp{}));
  static constexpr int kInstructionK = MmaTraits::K;
  static constexpr int kScaleVectorSize = MmaTraits::SFVecSize;
  static constexpr int kMmaPerKTile = kTileK / kInstructionK;
  using TileShape = cute::Shape<cute::Int<kTileM>, cute::Int<kTileN>, cute::Int<kTileK>>;
  using MmaShapeA = decltype(cute::partition_shape_A(
      TiledMma{}, cute::make_shape(cute::Int<kTileM>{}, cute::Int<kTileK>{})));
  using MmaShapeB = decltype(cute::partition_shape_B(
      TiledMma{}, cute::make_shape(cute::Int<kTileN>{}, cute::Int<kTileK>{})));
  using AccumulatorShape = decltype(cute::partition_shape_C(
      TiledMma{}, cute::make_shape(cute::Int<kTileM>{}, cute::Int<kTileN>{})));
  using SmemLayoutAtomA = cute::UMMA::Layout_K_SW128_Atom<ElementA>;
  using SmemLayoutAtomB = cute::UMMA::Layout_K_SW128_Atom<ElementB>;
  using SmemLayoutA = decltype(cute::UMMA::tile_to_mma_shape(
      SmemLayoutAtomA{}, cute::append(MmaShapeA{}, cute::Int<1>{}),
      cute::Step<cute::_1, cute::_2, cute::_3>{}));
  using SmemLayoutB = decltype(cute::UMMA::tile_to_mma_shape(
      SmemLayoutAtomB{}, cute::append(MmaShapeB{}, cute::Int<1>{}),
      cute::Step<cute::_1, cute::_2, cute::_3>{}));
  using ScaleLayoutConfig = cutlass::detail::Sm1xxBlockScaledConfig<kScaleVectorSize>;
  using SmemLayoutSFA = decltype(ScaleLayoutConfig::deduce_smem_layoutSFA(TiledMma{}, TileShape{}));
  using SmemLayoutSFB = decltype(ScaleLayoutConfig::deduce_smem_layoutSFB(TiledMma{}, TileShape{}));
  using UtccpOp = cute::SM100_UTCCP_4x32dp128bit_1cta;

  struct alignas(16) ScheduleStorage {
    uint8_t expert_counts[kExpertCount];
    int32_t expert_slots[kExpertCount];
    int32_t active_expert_ids[kActiveExpertBound];
    int32_t expert_route_offsets[kActiveExpertBound + 1];
  };

  static_assert(kHiddenPerCta == 768);
  static_assert(kActivationBytesPerCta == 384);
  static_assert(kActivationScaleColumnsPerCta == 48);
  static_assert(kInstructionK == 64);
  static_assert(kScaleVectorSize == 16);
  static_assert(kMmaPerKTile == 4);
  static_assert(kKStages == 24);
  static_assert(kFc1Tiles == 12);
  static_assert(kWorkerThreads == 224);
  static_assert(kEpilogueThreads == 128);
  static_assert(kAccumulatorStageStride * (kAccumulatorStages - 1) + 8 <= kTmemColumns);
  static_assert(kTmemColumns <= kRetainedTmemColumns);
  static_assert(kStageBytes == 21504);
  static_assert(kTmaTransactionBytes == 19456);
  static_assert(kScaleCopyPipelineStages < kPipelineStages);
  static_assert(kPipelineBytes <= sizeof(typename Storage::SmemKv));
  static_assert(cute::cosize_v<SmemLayoutA> * cutlass::sizeof_bits<ElementA>::value / 8 ==
                kWeightValueBytesPerStage);
  static_assert(cute::cosize_v<SmemLayoutB> * cutlass::sizeof_bits<ElementB>::value / 8 ==
                kActivationValueBytesPerStage);
  static_assert(cute::cosize_v<SmemLayoutSFA> == kWeightScaleBytesPerStage);
  static_assert(cute::cosize_v<SmemLayoutSFB> == kActivationScaleBytesPerStage);
  static_assert(kAccumulatorEmptyBarrierBase + kAccumulatorStages <=
                Storage::ReusablePipelineStorage::kNumBarriers);
  static_assert(sizeof(ScheduleStorage) <= Traits::kClusterReductionSmemBytes);

  struct SmemOverlay {
    Storage *storage;

    CUTE_DEVICE uint8_t *stage_base(int stage) const {
      return reinterpret_cast<uint8_t *>(&storage->smem_kv) + stage * kStageBytes;
    }

    CUTE_DEVICE uint8_t *weight_value_ptr(int stage) const {
      return stage_base(stage) + kWeightValueOffset;
    }

    CUTE_DEVICE uint8_t *activation_value_ptr(int stage) const {
      return stage_base(stage) + kActivationValueOffset;
    }

    CUTE_DEVICE uint8_t *weight_scale_ptr(int stage) const {
      return stage_base(stage) + kWeightScaleOffset;
    }

    CUTE_DEVICE uint8_t *activation_scale_ptr(int stage) const {
      return stage_base(stage) + kActivationScaleOffset;
    }

    CUTE_DEVICE float *accumulator_bridge() const {
      return reinterpret_cast<float *>(&storage->smem_cluster_reduction);
    }
  };

  struct ScaleTensorSet {
    decltype(cute::make_tensor<typename TiledMma::FrgTypeC>(AccumulatorShape{})) acc;
    decltype(cute::make_tensor(cute::make_smem_ptr(static_cast<ElementScale *>(nullptr)),
                               SmemLayoutSFA{})) sfa;
    decltype(cute::make_tensor(cute::make_smem_ptr(static_cast<ElementScale *>(nullptr)),
                               SmemLayoutSFB{})) sfb;
    decltype(cute::make_tensor<typename TiledMma::FrgTypeSFA>(
        cute::shape(SmemLayoutSFA{}))) tmem_sfa;
    decltype(cute::make_tensor<typename TiledMma::FrgTypeSFB>(
        cute::shape(SmemLayoutSFB{}))) tmem_sfb;
  };

  CUTE_DEVICE static int blocked_scale_offset(int row, int column, int column_count) {
    int const row_block = row / kActivationScaleRows;
    int const row_in_block = row % kActivationScaleRows;
    int const column_block = column / 4;
    int const column_in_block = column % 4;
    return row_block * kActivationScaleRows * column_count + column_block * 512 +
           (row_in_block % 32) * 16 + (row_in_block / 32) * 4 + column_in_block;
  }
};

} // namespace cutlass::m3_decode::collective
