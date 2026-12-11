#pragma once

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

#include "deprecated/attention_mega_v0/kernel/include/sm100_m3_decode_problem.hpp"
#include "deprecated/common/kernel/include/sm100_m3_decode_pipeline.hpp"
#include "deprecated/common/kernel/include/sm100_m3_decode_scheduler.hpp"
#include "deprecated/common/kernel/include/sm100_m3_decode_storage.hpp"
#include "common/kernel/include/tp4_nvls_layout.hpp"
#include "cute/algorithm/copy.hpp"
#include "cute/arch/copy_sm100.hpp"
#include "cute/arch/mma_sm100_umma.hpp"
#include "cute/atom/copy_traits_sm100.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/atom/mma_traits_sm100.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/detail/sm100_tmem_helper.hpp"
#include "cutlass/numeric_types.h"
#include "deprecated/moe_tp4_mega_v0/kernel/include/sm100_m3_decode_routed_expert_fc1_config.hpp"

namespace cutlass::m3_decode::collective {

template <class Traits> struct Sm100M3DecodeRoutedExpertFc2Config {
  using Params = Sm100M3DecodeKernelParams<Traits>;
  using Storage = SharedStorage<Traits>;
  using Scheduler = Sm100M3DecodeScheduler<Traits>;
  using RoutedExpertFc1Config = Sm100M3DecodeRoutedExpertFc1Config<Traits>;
  using ElementA = cutlass::float_e2m1_t;
  using ElementB = cutlass::float_e2m1_t;
  using ElementAccumulator = float;
  using ElementScale = cutlass::float_ue4m3_t;

  static constexpr int kTokenCount = 8;
  static constexpr int kHiddenSize = 6144;
  static constexpr int kIntermediateSize = 768;
  static constexpr int kTileM = 128;
  static constexpr int kTileN = 8;
  static constexpr int kTileK = 768;
  static constexpr int kKStages = kIntermediateSize / kTileK;
  static constexpr int kPipelineStages = 3;
  static constexpr int kAccumulatorStages = 4;
  static constexpr int kAccumulatorStageStride = 8;
  static constexpr int kAccumulatorColumns = kAccumulatorStages * kAccumulatorStageStride;
  static constexpr int kScaleFactorColumns = 96;
  static constexpr int kScaleFactorColumnsPerStage = kScaleFactorColumns / kPipelineStages;
  static constexpr int kTmemColumns = kAccumulatorColumns + kScaleFactorColumns;
  static constexpr int kSharedAccumulatorColumns = 8;
  static constexpr int kAllocationColumns = 256;
  static constexpr int kMmaWarp = 4;
  static constexpr int kWeightTmaWarp = 6;
  static constexpr int kActivationTmaWarp = 7;
  static constexpr int kWorkerThreads = 8 * cutlass::NumThreadsPerWarp;
  static constexpr int kWorkerBarrierId = 14;
  static constexpr int kEpilogueThreads = 4 * cutlass::NumThreadsPerWarp;
  static constexpr int kEpilogueBarrierId = 15;
  static constexpr int kWeightValueBytesPerStage = kTileM * kTileK / 2;
  static constexpr int kActivationValueBytesPerStage = kTileN * kTileK / 2;
  static constexpr int kWeightScaleBytesPerStage = kTileM * (kTileK / 16);
  static constexpr int kActivationScaleBytesPerStage = 128 * (kTileK / 16);
  static constexpr int kActivationMulticastCtas = 4;
  static constexpr uint16_t kEvenActivationMulticastMask = 0x55;
  static constexpr uint16_t kOddActivationMulticastMask = 0xaa;
  static constexpr int kWeightValueOffset = 0;
  static constexpr int kActivationValueOffset = kWeightValueOffset + kWeightValueBytesPerStage;
  static constexpr int kWeightScaleOffset = kActivationValueOffset + kActivationValueBytesPerStage;
  static constexpr int kActivationScaleOffset = kWeightScaleOffset + kWeightScaleBytesPerStage;
  static constexpr int kStageBytes = kActivationScaleOffset + kActivationScaleBytesPerStage;
  static constexpr int kPipelineBytes = kPipelineStages * kStageBytes;
  static constexpr int kDsmBytes = kTileM * kTokenCount * sizeof(float);
  static constexpr int kPairReadyBytes = sizeof(int4);
  static constexpr int kWeightTileBytes = kTileM * kIntermediateSize / 2;
  static constexpr int kWeightScaleTileBytes = kTileM * (kIntermediateSize / 16);
  static constexpr int kWeightFullBarrierBase = 0;
  static constexpr int kWeightEmptyBarrierBase = kWeightFullBarrierBase + kPipelineStages;
  static constexpr int kAccumulatorFullBarrierBase = kWeightEmptyBarrierBase + kPipelineStages;
  static constexpr int kAccumulatorEmptyBarrierBase =
      kAccumulatorFullBarrierBase + kAccumulatorStages;
  static constexpr int kPipelineBarrierCount = kAccumulatorEmptyBarrierBase + kAccumulatorStages;
  static constexpr int kPipelineBarrierOffset = kPipelineBytes;
  static constexpr int kWeightIssuedBarrierOffset =
      kPipelineBarrierOffset + kPipelineBarrierCount * sizeof(uint64_t);
  static constexpr int kActivationMulticastReadyBarrierOffset =
      kWeightIssuedBarrierOffset + kPipelineStages * sizeof(uint64_t);
  static constexpr int kScaleReadyBarrierOffset =
      kActivationMulticastReadyBarrierOffset + kPipelineStages * sizeof(uint64_t);
  static constexpr int kDsmBarrierOffset =
      kScaleReadyBarrierOffset + kPipelineStages * sizeof(uint64_t);
  static constexpr int kPairReadyBarrierOffset = kDsmBarrierOffset + sizeof(uint64_t);
  static constexpr int kPairReadyPayloadOffset =
      ((kPairReadyBarrierOffset + static_cast<int>(sizeof(uint64_t)) + 15) / 16) * 16;
  static constexpr int kAccumulatorBridgeOffset =
      (kPairReadyPayloadOffset + kPairReadyBytes + 127) & -128;
  static constexpr int kRequiredSmemBytes = kAccumulatorBridgeOffset + kDsmBytes;
  static constexpr int kStitchWeightScaleOffset =
      offsetof(Storage, smem_kv) + RoutedExpertFc1Config::kPipelineBytes;
  static constexpr int kStitchFirstOverwriteEvent = kStitchWeightScaleOffset / kStageBytes;
  static constexpr int kStitchWeightScaleFullBarrierOffset = kRequiredSmemBytes;
  static constexpr int kStitchWeightScaleReleasedBarrierOffset =
      kPairReadyPayloadOffset + kPairReadyBytes;
  static constexpr int kStitchRequiredSmemBytes =
      kStitchWeightScaleFullBarrierOffset + sizeof(uint64_t);
  static constexpr int kStitchInitBarrierId = 11;
  static constexpr int kStitchInitThreads = 2 * cutlass::NumThreadsPerWarp;
  static constexpr int kWeightTransactionBytes =
      kWeightValueBytesPerStage + kWeightScaleBytesPerStage;
  static constexpr int kFirstWeightTransactionBytes = kWeightValueBytesPerStage;
  static constexpr int kDependentActivationBytes = kActivationValueBytesPerStage;
  static constexpr int kTpWorldSize = mega_atten::m3_decode::tp4_nvls::kWorldSize;
  static constexpr int kOutputTileCount = mega_atten::m3_decode::tp4_nvls::kOutputTileCount;
  static constexpr int kCompactReduceCtas = 16;
  static constexpr int kCompactReduceTileStart = 0;
  static constexpr int kCompactTilesPerCta = kOutputTileCount / kCompactReduceCtas;
  static constexpr int kCompactVectorsPerThread = 3;
  static constexpr int kCompactReduceThreads =
      ((Traits::kMoeQueryTokens * kTileM / (sizeof(int4) / sizeof(__nv_bfloat16)) +
        cutlass::NumThreadsPerWarp - 1) /
       cutlass::NumThreadsPerWarp) *
      cutlass::NumThreadsPerWarp;
  static constexpr int kCompactBarrierId = 13;
  static constexpr int kCompactBufferStateIndex = 2;
  static constexpr int kElementsPerVector = sizeof(int4) / sizeof(__nv_bfloat16);
  static constexpr int kVectorsPerOutputTile = kTileM * kTokenCount / kElementsPerVector;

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

  static_assert(kKStages == 1);
  static_assert(kStageBytes == 64512);
  static_assert(kRequiredSmemBytes <= kM3DecodeRoleSmemBytes);
  static_assert(kStitchWeightScaleOffset + kWeightScaleBytesPerStage <= offsetof(Storage, smem_p));
  static_assert(kStitchWeightScaleOffset % 128 == 0);
  static_assert(kStitchFirstOverwriteEvent == kPipelineStages - 1);
  static_assert(kStitchWeightScaleOffset >= kStitchFirstOverwriteEvent * kStageBytes);
  static_assert(kStitchWeightScaleOffset + kWeightScaleBytesPerStage <=
                (kStitchFirstOverwriteEvent + 1) * kStageBytes);
  static_assert(kPairReadyPayloadOffset + kPairReadyBytes ==
                kStitchWeightScaleReleasedBarrierOffset);
  static_assert(kStitchWeightScaleReleasedBarrierOffset + static_cast<int>(sizeof(uint64_t)) <=
                kAccumulatorBridgeOffset);
  static_assert(kAccumulatorBridgeOffset + kDsmBytes == kStitchWeightScaleFullBarrierOffset);
  static_assert(kStitchWeightScaleFullBarrierOffset + static_cast<int>(sizeof(uint64_t)) ==
                Storage::kPhaseBarrierOffset);
  static_assert(kStitchWeightScaleReleasedBarrierOffset == 193760);
  static_assert(kStitchWeightScaleFullBarrierOffset == 197888);
  static_assert(kStitchRequiredSmemBytes == 197896);
  static_assert(kStitchRequiredSmemBytes <= kM3DecodeRoleSmemBytes);
  static_assert(kDsmBytes <= Traits::kClusterReductionSmemBytes);
  static_assert(kScaleFactorColumns % kPipelineStages == 0);
  static_assert(kScaleFactorColumnsPerStage == 32);
  static_assert(kSharedAccumulatorColumns + kTmemColumns <= kAllocationColumns);
  static_assert(kWeightTransactionBytes == 55296);
  static_assert(kFirstWeightTransactionBytes == 49152);
  static_assert(kDependentActivationBytes == 3072);
  static_assert(kOutputTileCount == 48);
  static_assert(kOutputTileCount % kCompactReduceCtas == 0);
  static_assert(kCompactTilesPerCta == 3);
  static_assert(Traits::kMoeQueryTokens != 8 || kCompactReduceThreads == 128);
  static_assert(kCompactReduceThreads % cutlass::NumThreadsPerWarp == 0);
  static_assert(kCompactReduceThreads <= Traits::kNumThreads);
  static_assert(Traits::kTmemSwStateBytes >= (kCompactBufferStateIndex + 1) * sizeof(uint32_t));
  static_assert(kVectorsPerOutputTile == kEpilogueThreads);

  struct SmemOverlay {
    Storage *storage;

    CUTE_DEVICE uint8_t *stage_base(int stage) const {
      return reinterpret_cast<uint8_t *>(storage) + stage * kStageBytes;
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
    CUTE_DEVICE uint8_t *stitch_weight_scale_ptr() const {
      return reinterpret_cast<uint8_t *>(storage) + kStitchWeightScaleOffset;
    }
    CUTE_DEVICE float *accumulator_bridge() const {
      return reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(storage) +
                                       kAccumulatorBridgeOffset);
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
};

} // namespace cutlass::m3_decode::collective
