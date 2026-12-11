#pragma once

#include "deprecated/moe_tp4_mega_v0/kernel/include/sm100_m3_decode_shared_expert_config.hpp"

namespace cutlass::m3_decode::collective {

template <class Traits>
struct Sm100M3DecodeSharedExpertMainloop : Sm100M3DecodeSharedExpertConfig<Traits> {
  using Base = Sm100M3DecodeSharedExpertConfig<Traits>;
  using Base::accumulator_ready_barrier;
  using Base::activation_desc;
  using Base::activation_scale_desc;
  using Base::empty_phase;
  using Base::epilogue_full_barrier;
  using Base::full_phase;
  using Base::global_k_stage;
  using Base::kActivationStageBytes;
  using Base::kActivationTransactionBytes;
  using Base::kFc1KStages;
  using Base::kFc1Split;
  using Base::kFc1TotalKStages;
  using Base::kFc2EventOffset;
  using Base::kFc2KStages;
  using Base::kMmaKBlocks;
  using Base::kPipelineStages;
  using Base::kTileK;
  using Base::kTileM;
  using Base::kWeightScaleBytesPerStage;
  using Base::kWeightValueBytesPerStage;
  using Base::logical_rank;
  using Base::make_scale_tensors;
  using Base::phase_m_tile;
  using Base::tc_ready_barrier;
  using Base::weight_desc;
  using Base::weight_empty_barrier;
  using Base::weight_full_barrier;
  using Base::weight_scale_desc;
  using Base::weight_scale_tile;
  using typename Base::ElementA;
  using typename Base::ElementB;
  using typename Base::ElementScale;
  using typename Base::FusionControl;
  using typename Base::OutputProjection;
  using typename Base::Params;
  using typename Base::SmemLayoutA;
  using typename Base::SmemLayoutB;
  using typename Base::SmemLayoutSFA;
  using typename Base::SmemLayoutSFB;
  using typename Base::SmemOverlay;
  using typename Base::Storage;
  using typename Base::TiledMma;
  template <bool Fc1, int Fc1Split = kFc1Split>
  CUTLASS_DEVICE static void issue_weight_stage(Storage &storage, Params const &params,
                                                SmemOverlay overlay, int local_stage, int event,
                                                int task_id) {
    int const stage = event % kPipelineStages;
    Sm100M3DecodeBarrier::wait(weight_empty_barrier(storage, stage),
                               Base::template empty_phase<kPipelineStages>(event));
    if (cute::elect_one_sync()) {
      uint64_t *full = weight_full_barrier(storage, stage);
      cutlass::arch::ClusterTransactionBarrier::arrive_and_expect_tx(
          full, kWeightValueBytesPerStage + kWeightScaleBytesPerStage);
      int const global_stage = Base::template global_k_stage<Fc1, Fc1Split>(local_stage);
      Sm100M3DecodeTma::load_2d_predicated(
          Base::template weight_desc<Fc1>(params), overlay.weight_value_ptr(stage), full,
          global_stage * kTileK, Base::template phase_m_tile<Fc1, Fc1Split>(task_id) * kTileM, 1);
      Sm100M3DecodeTma::load_3d_predicated(
          Base::template weight_scale_desc<Fc1>(params), overlay.weight_scale_ptr(stage), full, 0,
          0, Base::template weight_scale_tile<Fc1, Fc1Split>(local_stage, task_id), 1);
    }
  }

  template <bool Fc1, bool Independent, int Fc1Split = kFc1Split>
  CUTLASS_DEVICE static void load_weight_pipeline(Storage &storage, Params const &params,
                                                  SmemOverlay overlay, int task_id) {
    constexpr int kStages = Fc1 ? kFc1TotalKStages / Fc1Split : kFc2KStages;
    constexpr int kEventOffset = Fc1 || Independent ? 0 : kFc2EventOffset;
    CUTLASS_PRAGMA_NO_UNROLL
    for (int k_stage = 0; k_stage < kStages; ++k_stage) {
      issue_weight_stage<Fc1, Fc1Split>(storage, params, overlay, k_stage, kEventOffset + k_stage,
                                        task_id);
    }
    if constexpr (Fc1 && !Independent) {
      CUTLASS_PRAGMA_NO_UNROLL
      for (int k_stage = 0; k_stage < kFc2KStages; ++k_stage) {
        issue_weight_stage<false, Fc1Split>(storage, params, overlay, k_stage,
                                            kFc2EventOffset + k_stage, task_id);
      }
    }
  }

  template <bool Fc1, bool Independent, int Fc1Split = kFc1Split>
  CUTLASS_DEVICE static void load_activation_pipeline(Storage &storage, Params const &params,
                                                      SmemOverlay overlay, uint32_t shared_epoch) {
    constexpr int kStages = Fc1 ? kFc1TotalKStages / Fc1Split : kFc2KStages;
    constexpr int kEventOffset = Fc1 || Independent ? 0 : kFc2EventOffset;
    if constexpr (!Fc1 && Independent) {
      if (cute::elect_one_sync()) {
        FusionControl::wait_fc1(params, shared_epoch);
      }
      __syncwarp();
    }
    if constexpr (Fc1 && Fc1Split != 1) {
      if (cute::elect_one_sync()) {
        FusionControl::wait_activation_partition(params, shared_epoch, logical_rank());
      }
      __syncwarp();
    }
    CUTLASS_PRAGMA_NO_UNROLL
    for (int k_stage = 0; k_stage < kStages; ++k_stage) {
      if constexpr (Fc1 && Fc1Split == 1) {
        if (k_stage % kFc1KStages == 0) {
          if (cute::elect_one_sync()) {
            FusionControl::wait_activation_partition(params, shared_epoch, k_stage / kFc1KStages);
          }
          __syncwarp();
        }
      }
      int const event = kEventOffset + k_stage;
      int const stage = event % kPipelineStages;
      if (event >= kPipelineStages) {
        int const previous = event - kPipelineStages;
        Sm100M3DecodeBarrier::wait(weight_empty_barrier(storage, stage),
                                   Base::template full_phase<kPipelineStages>(previous));
      }
      uint64_t *full = weight_full_barrier(storage, stage);
      if (cute::elect_one_sync()) {
        cutlass::arch::ClusterTransactionBarrier::expect_transaction(full,
                                                                     kActivationTransactionBytes);
        int const global_stage = Base::template global_k_stage<Fc1, Fc1Split>(k_stage);
        Sm100M3DecodeTma::load_2d_predicated(Base::template activation_desc<Fc1>(params),
                                             overlay.activation_value_ptr(stage), full,
                                             global_stage * kTileK, 0, 1);
        Sm100M3DecodeTma::load_3d_predicated(Base::template activation_scale_desc<Fc1>(params),
                                             overlay.activation_scale_ptr(stage), full, 0, 0,
                                             global_stage, 1);
        cutlass::arch::ClusterBarrier::arrive(full);
      }
    }
  }

  template <bool Fc1, bool Independent, int Fc1Split = kFc1Split>
  CUTLASS_DEVICE static void run_scale_pipeline(Storage &storage, SmemOverlay overlay) {
    constexpr int kStages = Fc1 ? kFc1TotalKStages / Fc1Split : kFc2KStages;
    constexpr int kEventOffset = Fc1 || Independent ? 0 : kFc2EventOffset;
    auto tensors = make_scale_tensors(overlay, 0, 0);
    uint32_t const tmem_base = storage.tmem_state_ptr()[0];
    OutputProjection::bind_tmem_base(tensors, tmem_base, 0);

    auto sfa_staged_layout = cute::make_layout(
        cute::append(cute::shape(SmemLayoutSFA{}), cute::Int<kPipelineStages>{}),
        cute::append(cute::stride(SmemLayoutSFA{}), cute::Int<Traits::kRawKvStageBytes>{}));
    auto sfb_staged_layout = cute::make_layout(
        cute::append(cute::shape(SmemLayoutSFB{}), cute::Int<kPipelineStages>{}),
        cute::append(cute::stride(SmemLayoutSFB{}), cute::Int<kActivationStageBytes>{}));
    auto sfa_staged = cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<ElementScale *>(overlay.weight_scale_ptr(0))),
        sfa_staged_layout);
    auto sfb_staged = cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<ElementScale *>(overlay.activation_scale_ptr(0))),
        sfb_staged_layout);
    auto sfa_compact =
        cute::make_tensor(sfa_staged.data(), cute::filter_zeros(sfa_staged.layout()));
    auto sfb_compact =
        cute::make_tensor(sfb_staged.data(), cute::filter_zeros(sfb_staged.layout()));
    auto tmem_sfa_compact =
        cute::make_tensor(tensors.tmem_sfa.data(), cute::filter_zeros(tensors.tmem_sfa.layout()));
    auto tmem_sfb_compact =
        cute::make_tensor(tensors.tmem_sfb.data(), cute::filter_zeros(tensors.tmem_sfb.layout()));
    auto copy_sfa = cute::make_utccp_copy(typename OutputProjection::UtccpOp{}, tmem_sfa_compact);
    auto copy_sfb = cute::make_utccp_copy(typename OutputProjection::UtccpOp{}, tmem_sfb_compact);
    auto src_sfa = cute::get_utccp_smem_desc_tensor<typename OutputProjection::UtccpOp>(
        copy_sfa.get_slice(0).partition_S(sfa_compact));
    auto src_sfb = cute::get_utccp_smem_desc_tensor<typename OutputProjection::UtccpOp>(
        copy_sfb.get_slice(0).partition_S(sfb_compact));

    CUTLASS_PRAGMA_NO_UNROLL
    for (int k_stage = 0; k_stage < kStages; ++k_stage) {
      int const event = kEventOffset + k_stage;
      int const stage = event % kPipelineStages;
      Sm100M3DecodeBarrier::wait(weight_full_barrier(storage, stage),
                                 Base::template full_phase<kPipelineStages>(event));
      OutputProjection::bind_tmem_base(tensors, tmem_base,
                                       event % OutputProjection::kScaleFactorBuffers);
      if (cute::elect_one_sync()) {
        OutputProjection::issue_utccp(src_sfa(cute::_, cute::_, cute::_, cute::_, stage),
                                      tensors.tmem_sfa);
        OutputProjection::issue_utccp(src_sfb(cute::_, cute::_, cute::_, cute::_, stage),
                                      tensors.tmem_sfb);
      }
      cutlass::arch::umma_arrive(tc_ready_barrier(storage, stage));
    }
  }

  template <bool Fc1, bool Independent, int Fc1Split = kFc1Split>
  CUTLASS_DEVICE static void run_tc_pipeline(Storage &storage, SmemOverlay overlay,
                                             int tc_warp_idx) {
    constexpr int kStages = Fc1 ? kFc1TotalKStages / Fc1Split : kFc2KStages;
    constexpr int kEventOffset = Fc1 || Independent ? 0 : kFc2EventOffset;
    auto tiled_mma = TiledMma{};
    auto tensors = make_scale_tensors(overlay, 0, 0);
    uint32_t const tmem_base = storage.tmem_state_ptr()[0];
    OutputProjection::bind_tmem_base(tensors, tmem_base, 0);

    auto a_layout_atom = SmemLayoutA{};
    auto b_layout_atom = SmemLayoutB{};
    auto a_staged_inner =
        cute::make_layout(cute::append(cute::take<0, 3>(cute::shape(a_layout_atom.layout_b())),
                                       cute::Int<kPipelineStages>{}),
                          cute::append(cute::take<0, 3>(cute::stride(a_layout_atom.layout_b())),
                                       cute::Int<Traits::kRawKvStageBytes>{}));
    auto b_staged_inner =
        cute::make_layout(cute::append(cute::take<0, 3>(cute::shape(b_layout_atom.layout_b())),
                                       cute::Int<kPipelineStages>{}),
                          cute::append(cute::take<0, 3>(cute::stride(b_layout_atom.layout_b())),
                                       cute::Int<kActivationStageBytes>{}));
    auto a_staged_layout = cute::make_composed_layout(a_layout_atom.layout_a(),
                                                      a_layout_atom.offset(), a_staged_inner);
    auto b_staged_layout = cute::make_composed_layout(b_layout_atom.layout_a(),
                                                      b_layout_atom.offset(), b_staged_inner);
    auto a_staged = cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<ElementA *>(overlay.weight_value_ptr(0))),
        a_staged_layout);
    auto b_staged = cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<ElementB *>(overlay.activation_value_ptr(0))),
        b_staged_layout);
    auto frag_a = TiledMma::make_fragment_A(a_staged);
    auto frag_b = TiledMma::make_fragment_B(b_staged);

    CUTLASS_PRAGMA_NO_UNROLL
    for (int k_stage = 0; k_stage < kStages; ++k_stage) {
      int const event = kEventOffset + k_stage;
      int const stage = event % kPipelineStages;
      Sm100M3DecodeBarrier::wait(tc_ready_barrier(storage, stage),
                                 Base::template full_phase<kPipelineStages>(event));
      OutputProjection::bind_tmem_base(tensors, tmem_base,
                                       event % OutputProjection::kScaleFactorBuffers);
      if (k_stage == 0) {
        OutputProjection::initialize_accumulator(tmem_base, tc_warp_idx);
        if (cute::elect_one_sync()) {
          cutlass::arch::ClusterBarrier::arrive(accumulator_ready_barrier(storage));
        }
        Sm100M3DecodeBarrier::wait(accumulator_ready_barrier(storage),
                                   (kEventOffset / kPipelineStages) & 1);
      }
      if (tc_warp_idx == 0) {
        CUTLASS_PRAGMA_UNROLL
        for (int k_block = 0; k_block < kMmaKBlocks; ++k_block) {
          // A single warp preserves the FP32 accumulation order in TMEM.
          OutputProjection::issue_mma_block(tensors, frag_a, frag_b, tiled_mma, k_block, stage,
                                            stage);
        }
      }
      cutlass::arch::umma_arrive(weight_empty_barrier(storage, stage));
    }
    cutlass::arch::umma_arrive(epilogue_full_barrier(storage));
  }
};

} // namespace cutlass::m3_decode::collective
