#pragma once

#include "deprecated/moe_tp4_mega_v0/kernel/include/sm100_m3_decode_shared_expert_mainloop.hpp"

namespace cutlass::m3_decode::collective {

template <class Traits>
struct Sm100M3DecodeSharedExpertEpilogue : Sm100M3DecodeSharedExpertMainloop<Traits> {
  using Base = Sm100M3DecodeSharedExpertMainloop<Traits>;
  using Base::epilogue_full_barrier;
  using Base::fc2_m_tile;
  using Base::kAccumulatorElements;
  using Base::kEpilogueWarps;
  using Base::kFc1Split;
  using Base::kFc2TmemDeallocBarrierId;
  using Base::kHiddenSize;
  using Base::kIntermediateSize;
  using Base::kMailboxSlots;
  using Base::kMidPayloadBytes;
  using Base::kMidStoreChannels;
  using Base::kTileM;
  using Base::kTileN;
  using Base::logical_owner_rank;
  using Base::logical_rank;
  using Base::mailbox_barrier;
  using Base::make_scale_tensors;
  using typename Base::ElementAccumulator;
  using typename Base::ElementOutput;
  using typename Base::OutputProjection;
  using typename Base::Params;
  using typename Base::SmemOverlay;
  using typename Base::Storage;
  using typename Base::TiledMma;
  CUTLASS_DEVICE static void store_remote_float(float value, float *address, uint64_t *barrier,
                                                int peer_rank) {
    uint32_t const remote_address =
        cute::set_block_rank(cute::cast_smem_ptr_to_uint(address), peer_rank);
    uint32_t const remote_barrier =
        cute::set_block_rank(cute::cast_smem_ptr_to_uint(barrier), peer_rank);
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];"
                 :
                 : "r"(remote_address), "f"(value), "r"(remote_barrier)
                 : "memory");
  }

  template <class CopyOp, class Tensor>
  CUTLASS_DEVICE static void load_tmem(uint32_t address, Tensor &destination) {
    using Registers = typename CopyOp::DRegisters;
    using Register = std::remove_extent_t<Registers>;
    constexpr int kRegisterCount = std::extent_v<Registers>;
    auto registers = cute::recast<Register>(destination);
    static_assert(cute::size(registers) == kRegisterCount);
    cute::detail::explode(CopyOp::copy, &address, cute::seq<0>{}, registers,
                          cute::make_seq<kRegisterCount>{});
  }

  CUTLASS_DEVICE static float warp_max(float value) {
    uint32_t const bits = __float_as_uint(value);
    return __uint_as_float(__reduce_max_sync(0xffffffffu, bits));
  }

  CUTLASS_DEVICE static uint8_t float_to_ue8m0_rp(float value) {
    uint32_t const magnitude = __float_as_uint(value) & 0x7fffffffu;
    uint32_t exponent = (magnitude + 0x7fffffu) >> 23;
    exponent = magnitude <= 0x400000u ? 0u : exponent;
    exponent = exponent > 254u ? 254u : exponent;
    return static_cast<uint8_t>(exponent);
  }

  CUTLASS_DEVICE static float ue8m0_to_inverse_scale(uint8_t value) {
    if (value == 0u) {
      return 0.0f;
    }
    uint32_t const inverse_exponent = 254u - static_cast<uint32_t>(value);
    return __uint_as_float(inverse_exponent << 23);
  }

  CUTLASS_DEVICE static int mid_scale_offset(int token, int scale_column) {
    int const column_block = scale_column / 4;
    int const column_in_block = scale_column % 4;
    return column_block * 512 + (token % 32) * 16 + (token / 32) * 4 + column_in_block;
  }

  template <int Fc1Split = kFc1Split>
  CUTLASS_DEVICE static void run_fc1_epilogue(Storage &storage, SmemOverlay overlay,
                                              int epilogue_thread) {
    Sm100M3DecodeBarrier::wait(epilogue_full_barrier(storage), 0);
    auto tensors = make_scale_tensors(overlay, 0, 0);
    OutputProjection::bind_tmem_base(tensors, storage.tmem_state_ptr()[0], 0);

    constexpr int kElementsPerGroup = kTileN / 2;
    constexpr int kGroupAccumulatorBits =
        kElementsPerGroup * cutlass::sizeof_bits<ElementAccumulator>::value;
    using TmemLoad =
        decltype(cute::TMEM::op_repeater<cute::SM100_TMEM_LOAD_32dp32b1x, kGroupAccumulatorBits>());
    int const epilogue_group = epilogue_thread / 128;
    int const local_epilogue_thread = epilogue_thread % 128;
    uint32_t const tmem_address =
        cute::raw_pointer_cast(tensors.acc.data()) + epilogue_group * kElementsPerGroup;
    auto rAcc =
        cute::make_tensor<ElementAccumulator>(cute::make_shape(cute::Int<kElementsPerGroup>{}));

    load_tmem<TmemLoad>(tmem_address, rAcc);
    cutlass::arch::fence_view_async_tmem_load();

    if constexpr (Fc1Split == 1) {
      float *bridge = overlay.bridge_ptr();
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < kElementsPerGroup; ++i) {
        int const element = epilogue_group * kElementsPerGroup + i;
        bridge[local_epilogue_thread + element * 128] = rAcc[i];
      }
      return;
    }

    int const rank = logical_rank();
    if (rank != 0) {
      int const mailbox_slot = rank - 1;
      float *mailbox = overlay.mailbox_ptr() + mailbox_slot * kAccumulatorElements;
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < kElementsPerGroup; ++i) {
        int const element = epilogue_group * kElementsPerGroup + i;
        store_remote_float(rAcc[i], mailbox + element * 128 + local_epilogue_thread,
                           mailbox_barrier(storage), logical_owner_rank());
      }
      return;
    }

    Sm100M3DecodeBarrier::wait(mailbox_barrier(storage), 0);
    CUTLASS_PRAGMA_UNROLL
    for (int sender = 0; sender < kMailboxSlots; ++sender) {
      float const *mailbox = overlay.mailbox_ptr() + sender * kAccumulatorElements;
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < kElementsPerGroup; ++i) {
        int const element = epilogue_group * kElementsPerGroup + i;
        rAcc[i] += mailbox[element * 128 + local_epilogue_thread];
      }
    }
    float *bridge = overlay.bridge_ptr();
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < kElementsPerGroup; ++i) {
      int const element = epilogue_group * kElementsPerGroup + i;
      bridge[local_epilogue_thread + element * 128] = rAcc[i];
    }
  }

  CUTLASS_DEVICE static void run_fc1_quant(Params const &params, SmemOverlay overlay,
                                           int thread_idx, int output_tile) {
    int const lane = thread_idx % cutlass::NumThreadsPerWarp;
    constexpr float kLimit = 7.0f;
    int const token = thread_idx / 64;
    if (token >= Traits::kMoeQueryTokens) {
      return;
    }
    int const local_channel = thread_idx % 64;
    int const output_channel = output_tile * 64 + local_channel;
    auto *mid = static_cast<uint8_t *>(params.shared_mid_ptr);
    auto *mid_sf = mid + kMidPayloadBytes;
    float *bridge = overlay.bridge_ptr();
    float gate = __bfloat162float(__float2bfloat16_rn(bridge[local_channel + token * kTileM]));
    float up = __bfloat162float(__float2bfloat16_rn(bridge[local_channel + 64 + token * kTileM]));
    gate = fminf(gate, kLimit);
    up = fminf(fmaxf(up, -kLimit), kLimit);
    float const sigmoid = 1.0f / (1.0f + __expf(-1.702f * gate));
    float const value = __bfloat162float(__float2bfloat16_rn(gate * sigmoid * (up + 1.0f)));
    float const absmax = warp_max(fabsf(value));
    uint8_t const scale = float_to_ue8m0_rp(absmax * (1.0f / 448.0f));
    float const inverse_scale = ue8m0_to_inverse_scale(scale);
    overlay.mid_store_payload_ptr()[token * kMidStoreChannels + local_channel] =
        __nv_cvt_float_to_fp8(value * inverse_scale, __NV_SATFINITE, __NV_E4M3);
    if (lane == 0) {
      mid_sf[mid_scale_offset(token, output_channel / 32)] = scale;
      asm volatile("fence.proxy.async.global;" : : : "memory");
    }
  }

  CUTLASS_DEVICE static void store_fc1_quant(Params const &params, SmemOverlay overlay,
                                             int output_tile) {
    cute::tma_store_fence();
    auto *mid = static_cast<uint8_t *>(params.shared_mid_ptr);
    CUTLASS_PRAGMA_UNROLL
    for (int token = 0; token < Traits::kMoeQueryTokens; ++token) {
      cute::SM90_BULK_COPY_S2G::copy(
          overlay.mid_store_payload_ptr() + token * kMidStoreChannels,
          mid + token * kIntermediateSize + output_tile * kMidStoreChannels, kMidStoreChannels);
    }
    cute::tma_store_arrive();
    cute::tma_store_wait<0>();
  }

  template <bool FreeTmem, bool DirectMtile = false, bool StoreOutput = true>
  CUTLASS_DEVICE static void run_fc2_epilogue(Storage &storage, Params const &params,
                                              SmemOverlay overlay, int epilogue_thread, int task_id,
                                              uint32_t phase) {
    auto tensors = make_scale_tensors(overlay, 0, 0);
    OutputProjection::bind_tmem_base(tensors, storage.tmem_state_ptr()[0], 0);

    int const m_tile = DirectMtile ? task_id : fc2_m_tile(task_id);
    if constexpr (!StoreOutput) {
      Sm100M3DecodeBarrier::wait(epilogue_full_barrier(storage), phase);
      return;
    }
    auto *output = static_cast<ElementOutput *>(params.residual_out_ptr);
    auto gC = cute::make_tensor(
        cute::make_gmem_ptr(output + m_tile * kTileM),
        cute::make_layout(cute::make_shape(cute::Int<kTileM>{}, cute::Int<kTileN>{}),
                          cute::make_stride(cute::Int<1>{}, cute::Int<kHiddenSize>{})));
    auto tiled_mma = TiledMma{};
    auto tCgC = tiled_mma.get_slice(0).partition_C(gC);
    constexpr int kAccColBits = kTileN * cutlass::sizeof_bits<ElementAccumulator>::value;
    auto tmem_load = cute::TMEM::op_repeater<cute::SM100_TMEM_LOAD_16dp256b1x, kAccColBits>();
    auto tiled_copy = cute::make_tmem_copy(tmem_load, tensors.acc);
    auto thr_copy = tiled_copy.get_slice(epilogue_thread);
    auto tmem_src = thr_copy.partition_S(tensors.acc);
    auto gmem_dst = thr_copy.partition_D(tCgC);
    auto rAcc = cute::make_tensor<ElementAccumulator>(cute::shape(gmem_dst));
    auto rOut = cute::make_tensor<ElementOutput>(cute::shape(gmem_dst));

    Sm100M3DecodeBarrier::wait(epilogue_full_barrier(storage), phase);
    cute::copy(tiled_copy, tmem_src, rAcc);
    cutlass::arch::fence_view_async_tmem_load();
    if constexpr (FreeTmem) {
      Sm100M3DecodeNamedBarrier::sync(kEpilogueWarps * cutlass::NumThreadsPerWarp,
                                      kFc2TmemDeallocBarrierId);
      if (epilogue_thread < cutlass::NumThreadsPerWarp) {
        cute::TMEM::Allocator1Sm allocator;
        uint32_t const tmem_base = __shfl_sync(0xffffffffu, storage.tmem_state_ptr()[0], 0, 32);
        allocator.free(tmem_base, Traits::kNumTmemCols);
      }
    }
    cutlass::NumericConverter<ElementOutput, ElementAccumulator> converter;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < cute::size(rAcc); ++i) {
      rOut[i] = converter(rAcc[i]);
    }
    if constexpr (Traits::kMoeQueryTokens == kTileN) {
      cute::copy(rOut, gmem_dst);
    } else {
      auto coordinates =
          cute::make_identity_tensor(cute::make_shape(cute::Int<kTileM>{}, cute::Int<kTileN>{}));
      auto mma_coordinates = tiled_mma.get_slice(0).partition_C(coordinates);
      auto thread_coordinates = thr_copy.partition_D(mma_coordinates);
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < cute::size(rOut); ++i) {
        if (cute::get<1>(thread_coordinates(i)) < Traits::kMoeQueryTokens) {
          gmem_dst(i) = rOut(i);
        }
      }
    }
  }
};

} // namespace cutlass::m3_decode::collective
