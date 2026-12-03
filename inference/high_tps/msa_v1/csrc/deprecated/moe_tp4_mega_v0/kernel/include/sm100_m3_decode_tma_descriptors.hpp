#pragma once

#include "deprecated/common/kernel/include/sm100_m3_decode_tma_common.hpp"
#include "deprecated/common/kernel/include/sm100_m3_decode_tma_descriptors.hpp"

namespace cutlass::m3_decode::collective {

template <class Traits>
cudaError_t M3DecodeMegaKernelParamsBuilder<Traits>::build_shared_expert_descs(
    const M3DecodeMegaKernelParams &src, TmaDescriptors &dst) {
  constexpr uint64_t kHiddenSize = 6144;
  constexpr uint64_t kIntermediateSize = 768;
  constexpr uint64_t kFc1Rows = 2 * kIntermediateSize;
  constexpr uint64_t kMidPayloadBytes = Traits::kMoeQueryTokens * kIntermediateSize;

  cudaError_t status =
      build_mxfp8_weight_descs(dst.shared_fc1_w, dst.shared_fc1_w_sf, src.shared_fc1_w_ptr,
                               src.shared_fc1_w_sf_ptr, kFc1Rows, kHiddenSize);
  if (status != cudaSuccess) {
    return status;
  }
  status = build_mxfp8_activation_descs(dst.shared_activation, dst.shared_activation_sf,
                                        src.shared_activation_ptr, src.shared_activation_sf_ptr,
                                        kHiddenSize);
  if (status != cudaSuccess) {
    return status;
  }
  status = build_mxfp8_weight_descs(dst.shared_fc2_w, dst.shared_fc2_w_sf, src.shared_fc2_w_ptr,
                                    src.shared_fc2_w_sf_ptr, kHiddenSize, kIntermediateSize);
  if (status != cudaSuccess) {
    return status;
  }
  auto *mid_payload = static_cast<uint8_t *>(src.shared_mid_ptr);
  return build_mxfp8_activation_descs(dst.shared_mid, dst.shared_mid_sf, mid_payload,
                                      mid_payload + kMidPayloadBytes, kIntermediateSize);
}

template <class Traits>
cudaError_t M3DecodeMegaKernelParamsBuilder<Traits>::build_routed_expert_fc1_descs(
    const M3DecodeMegaKernelParams &src, TmaDescriptors &dst) {
  constexpr uint64_t kExpertCount = 128;
  constexpr uint64_t kHiddenSize = 6144;
  constexpr uint64_t kFc1Rows = 1536;
  constexpr uint64_t kTileM = 128;
  constexpr uint64_t kTileK = 256;
  constexpr uint64_t kScaleVector = 16;
  constexpr uint64_t kScaleTileRows = 128;
  constexpr uint64_t kScaleTileColumns = kTileK / kScaleVector;
  constexpr uint64_t kScaleTileBytes = kScaleTileRows * kScaleTileColumns;
  constexpr uint64_t kWeightScaleTiles = (kFc1Rows / kTileM) * (kHiddenSize / kTileK);

  uint64_t weight_dim[3] = {kHiddenSize, kFc1Rows, kExpertCount};
  uint64_t weight_stride[2] = {kHiddenSize / 2, kFc1Rows * (kHiddenSize / 2)};
  uint32_t weight_box[3] = {static_cast<uint32_t>(kTileK), static_cast<uint32_t>(kTileM), 1u};
  cudaError_t status =
      encode_tma(dst.routed_fc1_w, Sm100M3DecodeTmaDtype::E2M1, 3, src.routed_fc1_w_ptr, weight_dim,
                 weight_stride, weight_box, CU_TENSOR_MAP_SWIZZLE_128B);
  if (status != cudaSuccess) {
    return status;
  }

  uint64_t activation_dim[2] = {kHiddenSize, Traits::kMoeQueryTokens};
  uint64_t activation_stride[1] = {kHiddenSize / 2};
  uint32_t activation_box[2] = {static_cast<uint32_t>(kTileK), 1u};
  status =
      encode_tma(dst.routed_activation, Sm100M3DecodeTmaDtype::E2M1, 2, src.routed_activation_ptr,
                 activation_dim, activation_stride, activation_box, CU_TENSOR_MAP_SWIZZLE_128B);
  if (status != cudaSuccess) {
    return status;
  }

  uint64_t weight_sf_dim[4] = {16u, kScaleTileRows, kWeightScaleTiles, kExpertCount};
  uint64_t weight_sf_stride[3] = {16u, kScaleTileBytes, kWeightScaleTiles * kScaleTileBytes};
  uint32_t scale_box[4] = {16u, static_cast<uint32_t>(kScaleTileRows), 1u, 1u};
  return encode_tma(dst.routed_fc1_w_sf, Sm100M3DecodeTmaDtype::E4M3, 4, src.routed_fc1_w_sf_ptr,
                    weight_sf_dim, weight_sf_stride, scale_box, CU_TENSOR_MAP_SWIZZLE_NONE);
}

template <class Traits>
cudaError_t M3DecodeMegaKernelParamsBuilder<Traits>::build_routed_expert_fc2_descs(
    const M3DecodeMegaKernelParams &src, TmaDescriptors &dst) {
  constexpr uint64_t kExpertCount = 128;
  constexpr uint64_t kActiveExpertBound = 32;
  constexpr uint64_t kTokenCount = 8;
  constexpr uint64_t kHiddenSize = 6144;
  constexpr uint64_t kIntermediateSize = 768;
  constexpr uint64_t kTileM = 128;
  constexpr uint64_t kTileKInner = 256;
  constexpr uint64_t kKGroups = 3;
  constexpr uint64_t kScaleVector = 16;
  constexpr uint64_t kScaleRows = 128;
  constexpr uint64_t kScaleGroupBytes = kScaleRows * (kTileKInner / kScaleVector);
  constexpr uint64_t kWeightScaleTiles = (kHiddenSize / kTileM) * kKGroups;

  uint64_t weight_dim[3] = {kIntermediateSize, kHiddenSize, kExpertCount};
  uint64_t weight_stride[2] = {kIntermediateSize / 2, kHiddenSize * (kIntermediateSize / 2)};
  uint32_t weight_box[3] = {static_cast<uint32_t>(kTileKInner), static_cast<uint32_t>(kTileM), 1u};
  cudaError_t status =
      encode_tma(dst.routed_fc2_w, Sm100M3DecodeTmaDtype::E2M1, 3, src.routed_fc2_w_ptr, weight_dim,
                 weight_stride, weight_box, CU_TENSOR_MAP_SWIZZLE_128B);
  if (status != cudaSuccess) {
    return status;
  }

  uint64_t mid_dim[4] = {kTileKInner, kTokenCount, kKGroups, kActiveExpertBound};
  uint64_t mid_stride[3] = {kIntermediateSize / 2, kTileKInner / 2,
                            kTokenCount * (kIntermediateSize / 2)};
  uint32_t mid_box[4] = {static_cast<uint32_t>(kTileKInner), static_cast<uint32_t>(kTokenCount),
                         static_cast<uint32_t>(kKGroups), 1u};
  status = encode_tma(dst.routed_mid, Sm100M3DecodeTmaDtype::E2M1, 4, src.routed_mid_ptr, mid_dim,
                      mid_stride, mid_box, CU_TENSOR_MAP_SWIZZLE_128B);
  if (status != cudaSuccess) {
    return status;
  }

  uint64_t weight_sf_dim[4] = {16u, kScaleRows, kWeightScaleTiles, kExpertCount};
  uint64_t weight_sf_stride[3] = {16u, kScaleGroupBytes, kWeightScaleTiles * kScaleGroupBytes};
  uint32_t weight_scale_box[4] = {16u, static_cast<uint32_t>(kScaleRows), 1u, 1u};
  status =
      encode_tma(dst.routed_fc2_w_sf, Sm100M3DecodeTmaDtype::E4M3, 4, src.routed_fc2_w_sf_ptr,
                 weight_sf_dim, weight_sf_stride, weight_scale_box, CU_TENSOR_MAP_SWIZZLE_NONE);
  if (status != cudaSuccess) {
    return status;
  }

  uint64_t mid_sf_dim[4] = {16u, kScaleRows, kKGroups, kActiveExpertBound};
  uint64_t mid_sf_stride[3] = {16u, kScaleGroupBytes, kKGroups * kScaleGroupBytes};
  uint32_t mid_scale_box[4] = {16u, static_cast<uint32_t>(kScaleRows),
                               static_cast<uint32_t>(kKGroups), 1u};
  return encode_tma(dst.routed_mid_sf, Sm100M3DecodeTmaDtype::E4M3, 4, src.routed_mid_sf_ptr,
                    mid_sf_dim, mid_sf_stride, mid_scale_box, CU_TENSOR_MAP_SWIZZLE_NONE);
}

template <class Traits>
cudaError_t
M3DecodeMegaKernelParamsBuilder<Traits>::build_moe_descs(const M3DecodeMegaKernelParams &src,
                                                         Sm100M3DecodeKernelParams<Traits> &dst) {
  cudaError_t status = build_shared_expert_descs(src, dst.tma);
  if (status != cudaSuccess) {
    return status;
  }
  status = build_routed_expert_fc1_descs(src, dst.tma);
  if (status != cudaSuccess) {
    return status;
  }
  return build_routed_expert_fc2_descs(src, dst.tma);
}

template <class Traits>
cudaError_t
M3DecodeMegaKernelParamsBuilder<Traits>::build_mega_moe(const M3DecodeMegaKernelParams &src,
                                                        Sm100M3DecodeKernelParams<Traits> &dst) {
  copy_common_params(src, dst);
  return build_moe_descs(src, dst);
}

} // namespace cutlass::m3_decode::collective
