#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <utility>

#include "common/kernel/include/m3_decode_output_projection_handoff.hpp"
#include "deprecated/common/api/validation.hpp"
#include "common/kernel/include/tp4_nvls_layout.hpp"
#include "deprecated/moe_tp4_mega_v0/api/validation.hpp"

namespace mega_atten::m3_decode {

void validate_shared_activation_args(const at::Tensor &q, const at::Tensor &shared_activation,
                                     const at::Tensor &shared_activation_sf,
                                     const at::Tensor &residual_in, const at::Tensor &residual_out,
                                     const at::Tensor &rms_weight,
                                     std::initializer_list<at::Tensor const *> disjoint_tensors) {
  int64_t const kTokenCount = q.dim() == 2 ? q.size(0) : 8;
  constexpr int64_t kHiddenSize = mega_atten::m3_decode::output_projection::kProblemM;
  constexpr int64_t kScaleVectorSize = 32;
  constexpr int64_t kScalePaddedRows = 128;
  constexpr int64_t kScalePaddedColumns = kHiddenSize / kScaleVectorSize;
  constexpr int64_t kScaleStorageSize = kScalePaddedRows * kScalePaddedColumns;

  TORCH_CHECK(shared_activation.defined() && shared_activation_sf.defined(),
              "m3_decode_megakernel requires shared_activation and shared_activation_sf");
  TORCH_CHECK(shared_activation.device() == q.device() &&
                  shared_activation_sf.device() == q.device(),
              "Shared activation outputs must be on the same device as q");
  TORCH_CHECK(shared_activation.scalar_type() == at::kFloat8_e4m3fn &&
                  shared_activation.dim() == 2 && shared_activation.size(0) == kTokenCount &&
                  shared_activation.size(1) == kHiddenSize && shared_activation.is_contiguous(),
              "shared_activation must be contiguous E4M3 [q_len, 6144]");
  TORCH_CHECK(shared_activation_sf.scalar_type() == at::kByte &&
                  shared_activation_sf.is_contiguous() &&
                  shared_activation_sf.numel() == kScaleStorageSize,
              "shared_activation_sf must be contiguous uint8 SWIZZLED_128x4 storage with ",
              kScaleStorageSize, " bytes");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(shared_activation.data_ptr()) & 15u) == 0u &&
                  (reinterpret_cast<uintptr_t>(shared_activation_sf.data_ptr()) & 15u) == 0u,
              "Shared activation outputs must be 16-byte aligned");
  TORCH_CHECK(!tensors_overlap(shared_activation, shared_activation_sf),
              "shared_activation and shared_activation_sf must be disjoint");
  for (at::Tensor const *output : {&shared_activation, &shared_activation_sf}) {
    TORCH_CHECK(!tensors_overlap(*output, residual_in) && !tensors_overlap(*output, residual_out) &&
                    !tensors_overlap(*output, rms_weight),
                "Shared activation outputs must be disjoint from residual and RMS weight tensors");
    for (at::Tensor const *tensor : disjoint_tensors) {
      TORCH_CHECK(
          !tensors_overlap(*output, *tensor),
          "Shared activation outputs must be disjoint from attention, projection, and Router "
          "tensors");
    }
  }
}

void validate_shared_expert_args(const at::Tensor &q, const at::Tensor &fc1_weight,
                                 const at::Tensor &fc1_weight_sf, const at::Tensor &mid,
                                 const at::Tensor &fc2_weight, const at::Tensor &fc2_weight_sf,
                                 const at::Tensor &shared_activation,
                                 const at::Tensor &shared_activation_sf,
                                 const at::Tensor &residual_out) {
  constexpr int64_t kHiddenSize = 6144;
  constexpr int64_t kIntermediateSize = 768;
  constexpr int64_t kFc1Rows = 2 * kIntermediateSize;
  int64_t const kTokens = q.dim() == 2 ? q.size(0) : 8;
  int64_t const kMidPayloadBytes = kTokens * kIntermediateSize;
  constexpr int64_t kMidScaleBytes = 128 * (kIntermediateSize / 32);

  for (at::Tensor const *tensor :
       {&fc1_weight, &fc1_weight_sf, &mid, &fc2_weight, &fc2_weight_sf}) {
    TORCH_CHECK(tensor->defined(), "fused Shared expert requires all FC1/FC2 tensors");
    TORCH_CHECK(tensor->device() == q.device(),
                "fused Shared expert tensors must be on the same device as q");
    TORCH_CHECK(tensor->is_contiguous(), "fused Shared expert tensors must be contiguous");
  }
  TORCH_CHECK(fc1_weight.scalar_type() == at::kFloat8_e4m3fn && fc1_weight.dim() == 2 &&
                  fc1_weight.size(0) == kFc1Rows && fc1_weight.size(1) == kHiddenSize &&
                  fc1_weight.stride(1) == 1,
              "shared_fc1_weight must be K-contiguous E4M3 [1536, 6144]");
  TORCH_CHECK(fc1_weight_sf.scalar_type() == at::kByte &&
                  fc1_weight_sf.numel() == kFc1Rows * (kHiddenSize / 32),
              "shared_fc1_weight_sf must contain 294912 uint8 scale bytes");
  TORCH_CHECK(mid.scalar_type() == at::kByte && mid.numel() == kMidPayloadBytes + kMidScaleBytes,
              "shared_mid must contain ", kMidPayloadBytes + kMidScaleBytes,
              " contiguous uint8 bytes");
  TORCH_CHECK(fc2_weight.scalar_type() == at::kFloat8_e4m3fn && fc2_weight.dim() == 2 &&
                  fc2_weight.size(0) == kHiddenSize && fc2_weight.size(1) == kIntermediateSize &&
                  fc2_weight.stride(1) == 1,
              "shared_fc2_weight must be K-contiguous E4M3 [6144, 768]");
  TORCH_CHECK(fc2_weight_sf.scalar_type() == at::kByte &&
                  fc2_weight_sf.numel() == kHiddenSize * (kIntermediateSize / 32),
              "shared_fc2_weight_sf must contain 147456 uint8 scale bytes");

  for (at::Tensor const *tensor :
       {&fc1_weight, &fc1_weight_sf, &mid, &fc2_weight, &fc2_weight_sf}) {
    TORCH_CHECK(!tensors_overlap(*tensor, shared_activation) &&
                    !tensors_overlap(*tensor, shared_activation_sf),
                "Shared expert inputs and mid must be disjoint from normalized activation");
  }
  for (at::Tensor const *tensor : {&fc1_weight, &fc1_weight_sf, &fc2_weight, &fc2_weight_sf}) {
    TORCH_CHECK(!tensors_overlap(mid, *tensor) && !tensors_overlap(residual_out, *tensor),
                "Shared expert outputs must be disjoint from FC weights and scales");
  }
  TORCH_CHECK(!tensors_overlap(mid, residual_out), "shared_mid and residual_out must be disjoint");
}

void validate_router_args(const at::Tensor &q, const at::Tensor &router_weight,
                          const at::Tensor &correction_bias, const at::Tensor &topk_indices,
                          const at::Tensor &topk_weights, const at::Tensor &residual_in,
                          const at::Tensor &residual_out, const at::Tensor &rms_weight,
                          std::initializer_list<at::Tensor const *> additional_inputs) {
  int64_t const kTokenCount = q.dim() == 2 ? q.size(0) : 8;
  constexpr int64_t kHiddenSize = mega_atten::m3_decode::output_projection::kProblemM;
  constexpr int64_t kExperts = 128;
  constexpr int64_t kTopK = 4;
  TORCH_CHECK(router_weight.defined() && correction_bias.defined() && topk_indices.defined() &&
                  topk_weights.defined(),
              "fused Router requires weight, correction bias, indices, and weights tensors");
  TORCH_CHECK(router_weight.device() == q.device() && correction_bias.device() == q.device() &&
                  topk_indices.device() == q.device() && topk_weights.device() == q.device(),
              "all fused Router tensors must be on the same device as q");
  TORCH_CHECK(router_weight.scalar_type() == at::kFloat && router_weight.dim() == 2 &&
                  router_weight.size(0) == kExperts && router_weight.size(1) == kHiddenSize &&
                  router_weight.is_contiguous(),
              "router_weight must be contiguous FP32 [128, 6144]");
  TORCH_CHECK(correction_bias.scalar_type() == at::kFloat && correction_bias.dim() == 1 &&
                  correction_bias.numel() == kExperts && correction_bias.is_contiguous(),
              "router_correction_bias must be contiguous FP32 [128]");
  TORCH_CHECK(topk_indices.scalar_type() == at::kInt && topk_indices.dim() == 2 &&
                  topk_indices.size(0) == kTokenCount && topk_indices.size(1) == kTopK &&
                  topk_indices.is_contiguous(),
              "router_topk_indices must be contiguous int32 [q_len, 4]");
  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat && topk_weights.dim() == 2 &&
                  topk_weights.size(0) == kTokenCount && topk_weights.size(1) == kTopK &&
                  topk_weights.is_contiguous(),
              "router_topk_weights must be contiguous FP32 [q_len, 4]");
  for (at::Tensor const *output : {&topk_indices, &topk_weights}) {
    TORCH_CHECK(
        !tensors_overlap(*output, router_weight) && !tensors_overlap(*output, correction_bias) &&
            !tensors_overlap(*output, residual_in) && !tensors_overlap(*output, residual_out) &&
            !tensors_overlap(*output, rms_weight),
        "Router outputs must be disjoint from Router and Post-Attention Norm inputs");
    for (at::Tensor const *input : additional_inputs) {
      TORCH_CHECK(!tensors_overlap(*output, *input),
                  "Router outputs must be disjoint from Attention and Output Projection inputs");
    }
  }
  TORCH_CHECK(!tensors_overlap(topk_indices, topk_weights),
              "Router indices and weights outputs must be disjoint");
  TORCH_CHECK(!tensors_overlap(router_weight, residual_out) &&
                  !tensors_overlap(correction_bias, residual_out),
              "Router inputs must be disjoint from residual_out");
}

void validate_routed_expert_fc1_args(
    const at::Tensor &q, const at::Tensor &active_expert_count, const at::Tensor &route_count,
    const at::Tensor &active_expert_ids, const at::Tensor &expert_route_offsets,
    const at::Tensor &route_token_ids, const at::Tensor &route_topk_ids,
    const at::Tensor &route_expert_ids, const at::Tensor &route_active_slots,
    const at::Tensor &route_scales, const at::Tensor &activation, const at::Tensor &activation_sf,
    const at::Tensor &fc1_weight, const at::Tensor &fc1_weight_sf, const at::Tensor &fc1_alpha,
    const at::Tensor &mid, const at::Tensor &mid_sf) {
  constexpr int64_t kRoutes = 32;
  constexpr int64_t kExperts = 128;
  constexpr int64_t kRouteTileN = 8;
  int64_t const token_count = q.dim() == 2 ? q.size(0) : 8;
  constexpr int64_t kHiddenSize = 6144;
  constexpr int64_t kIntermediateSize = 768;
  constexpr int64_t kFc1Rows = 2 * kIntermediateSize;
  auto validate_vector = [&](const at::Tensor &tensor, at::ScalarType dtype, int64_t elements,
                             const char *name) {
    TORCH_CHECK(
        tensor.defined() && tensor.device() == q.device() && tensor.scalar_type() == dtype &&
            tensor.is_contiguous() && tensor.numel() == elements,
        name, " must be a contiguous tensor with ", elements, " elements on the same device as q");
  };
  validate_vector(active_expert_count, at::kInt, 1, "routed_active_expert_count");
  validate_vector(route_count, at::kInt, 1, "routed_route_count");
  validate_vector(active_expert_ids, at::kInt, kRoutes, "routed_active_expert_ids");
  validate_vector(expert_route_offsets, at::kInt, kRoutes + 1, "routed_expert_route_offsets");
  validate_vector(route_token_ids, at::kInt, kRoutes, "routed_route_token_ids");
  validate_vector(route_topk_ids, at::kInt, kRoutes, "routed_route_topk_ids");
  validate_vector(route_expert_ids, at::kInt, kRoutes, "routed_route_expert_ids");
  validate_vector(route_active_slots, at::kInt, kRoutes, "routed_route_active_slots");
  validate_vector(route_scales, at::kFloat, kRoutes, "routed_route_scales");
  validate_vector(activation, at::kByte, token_count * (kHiddenSize / 2), "routed_activation");
  validate_vector(activation_sf, at::kByte, token_count * (kHiddenSize / 16),
                  "routed_activation_sf");
  validate_vector(fc1_weight, at::kByte, kExperts * kFc1Rows * (kHiddenSize / 2),
                  "routed_fc1_weight");
  TORCH_CHECK(fc1_weight_sf.defined() && fc1_weight_sf.device() == q.device() &&
                  is_fp8_byte_storage_tensor(fc1_weight_sf) && fc1_weight_sf.is_contiguous() &&
                  fc1_weight_sf.numel() == kExperts * kFc1Rows * (kHiddenSize / 16),
              "routed_fc1_weight_sf must contain the production blocked "
              "UE4M3 scale storage");
  validate_vector(fc1_alpha, at::kFloat, kExperts, "routed_fc1_alpha");
  validate_vector(mid, at::kByte, kRoutes * kRouteTileN * (kIntermediateSize / 2), "routed_mid");
  validate_vector(mid_sf, at::kByte, kRoutes * 128 * (kIntermediateSize / 16), "routed_mid_sf");

  std::array<at::Tensor const *, 13> outputs = {&active_expert_count,
                                                &route_count,
                                                &active_expert_ids,
                                                &expert_route_offsets,
                                                &route_token_ids,
                                                &route_topk_ids,
                                                &route_expert_ids,
                                                &route_active_slots,
                                                &route_scales,
                                                &activation,
                                                &activation_sf,
                                                &mid,
                                                &mid_sf};
  for (size_t lhs = 0; lhs < outputs.size(); ++lhs) {
    TORCH_CHECK(!tensors_overlap(*outputs[lhs], fc1_weight) &&
                    !tensors_overlap(*outputs[lhs], fc1_weight_sf) &&
                    !tensors_overlap(*outputs[lhs], fc1_alpha),
                "Routed Expert FC1 outputs must be disjoint from weights and alpha");
    for (size_t rhs = lhs + 1; rhs < outputs.size(); ++rhs) {
      TORCH_CHECK(!tensors_overlap(*outputs[lhs], *outputs[rhs]),
                  "Routed Expert FC1 output tensors must be pairwise disjoint");
    }
  }
}

void validate_routed_expert_fc2_args(const at::Tensor &q, const at::Tensor &fc2_weight,
                                     const at::Tensor &fc2_weight_sf, const at::Tensor &fc2_alpha) {
  constexpr int64_t kExperts = 128;
  constexpr int64_t kHiddenSize = 6144;
  constexpr int64_t kIntermediateSize = 768;
  TORCH_CHECK(fc2_weight.defined() && fc2_weight.device() == q.device() &&
                  fc2_weight.scalar_type() == at::kByte && fc2_weight.is_contiguous() &&
                  fc2_weight.numel() == kExperts * kHiddenSize * (kIntermediateSize / 2),
              "routed_fc2_weight must contain contiguous production NVFP4 weights");
  TORCH_CHECK(fc2_weight_sf.defined() && fc2_weight_sf.device() == q.device() &&
                  is_fp8_byte_storage_tensor(fc2_weight_sf) && fc2_weight_sf.is_contiguous() &&
                  fc2_weight_sf.numel() == kExperts * kHiddenSize * (kIntermediateSize / 16),
              "routed_fc2_weight_sf must contain production blocked UE4M3 scales");
  TORCH_CHECK(fc2_alpha.defined() && fc2_alpha.device() == q.device() &&
                  fc2_alpha.scalar_type() == at::kFloat && fc2_alpha.is_contiguous() &&
                  fc2_alpha.numel() == kExperts,
              "routed_fc2_alpha must be contiguous FP32 [128]");
}

} // namespace mega_atten::m3_decode
