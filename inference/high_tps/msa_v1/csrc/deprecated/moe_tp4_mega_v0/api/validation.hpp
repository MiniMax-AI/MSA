#pragma once

#include "deprecated/common/api/types.hpp"

namespace mega_atten::m3_decode {
void validate_shared_activation_args(at::Tensor const &q, at::Tensor const &shared_activation,
                                     at::Tensor const &shared_activation_sf,
                                     at::Tensor const &residual_in, at::Tensor const &residual_out,
                                     at::Tensor const &rms_weight,
                                     std::initializer_list<at::Tensor const *> disjoint_tensors);

void validate_shared_expert_args(at::Tensor const &q, at::Tensor const &fc1_weight,
                                 at::Tensor const &fc1_weight_sf, at::Tensor const &mid,
                                 at::Tensor const &fc2_weight, at::Tensor const &fc2_weight_sf,
                                 at::Tensor const &shared_activation,
                                 at::Tensor const &shared_activation_sf,
                                 at::Tensor const &residual_out);

void validate_router_args(at::Tensor const &q, at::Tensor const &router_weight,
                          at::Tensor const &correction_bias, at::Tensor const &topk_indices,
                          at::Tensor const &topk_weights, at::Tensor const &residual_in,
                          at::Tensor const &residual_out, at::Tensor const &rms_weight,
                          std::initializer_list<at::Tensor const *> additional_inputs);

void validate_routed_expert_fc1_args(
    at::Tensor const &q, at::Tensor const &active_expert_count, at::Tensor const &route_count,
    at::Tensor const &active_expert_ids, at::Tensor const &expert_route_offsets,
    at::Tensor const &route_token_ids, at::Tensor const &route_topk_ids,
    at::Tensor const &route_expert_ids, at::Tensor const &route_active_slots,
    at::Tensor const &route_scales, at::Tensor const &activation, at::Tensor const &activation_sf,
    at::Tensor const &fc1_weight, at::Tensor const &fc1_weight_sf, at::Tensor const &fc1_alpha,
    at::Tensor const &mid, at::Tensor const &mid_sf);

void validate_routed_expert_fc2_args(at::Tensor const &q, at::Tensor const &fc2_weight,
                                     at::Tensor const &fc2_weight_sf, at::Tensor const &fc2_alpha);

} // namespace mega_atten::m3_decode
