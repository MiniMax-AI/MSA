#pragma once

#include "deprecated/common/api/types.hpp"

namespace mega_atten::m3_decode {
std::tuple<at::Tensor, at::Tensor> run_m3_decode_megakernel_impl(
    at::Tensor q, at::Tensor k, at::Tensor v, PlanInfo &plan_info, int64_t topk,
    at::Tensor kv_indices, at::Tensor kv_block_indexes, at::Tensor k_scale_tensor,
    at::Tensor v_scale_tensor, std::optional<at::Tensor> out, std::optional<at::Tensor> out_sf,
    std::optional<float> sm_scale, std::optional<float> q_scale, std::optional<float> k_scale,
    std::optional<float> v_scale, std::optional<float> o_scale, at::Tensor output_projection_weight,
    at::Tensor output_projection_weight_sf, int64_t tp_unicast_ptr, int64_t tp_multicast_ptr,
    int64_t tp_rank, at::Tensor residual_in, at::Tensor residual_out, at::Tensor rms_weight,
    at::Tensor shared_activation, at::Tensor shared_activation_sf, at::Tensor shared_fc1_weight,
    at::Tensor shared_fc1_weight_sf, at::Tensor shared_mid, at::Tensor shared_fc2_weight,
    at::Tensor shared_fc2_weight_sf, at::Tensor router_weight, at::Tensor router_correction_bias,
    at::Tensor router_topk_indices, at::Tensor router_topk_weights,
    at::Tensor routed_active_expert_count, at::Tensor routed_route_count,
    at::Tensor routed_active_expert_ids, at::Tensor routed_expert_route_offsets,
    at::Tensor routed_route_token_ids, at::Tensor routed_route_topk_ids,
    at::Tensor routed_route_expert_ids, at::Tensor routed_route_active_slots,
    at::Tensor routed_route_scales, at::Tensor routed_activation, at::Tensor routed_activation_sf,
    at::Tensor routed_fc1_weight, at::Tensor routed_fc1_weight_sf, at::Tensor routed_fc1_alpha,
    at::Tensor routed_mid, at::Tensor routed_mid_sf, at::Tensor routed_fc2_weight,
    at::Tensor routed_fc2_weight_sf, at::Tensor routed_fc2_alpha,
    std::optional<at::Tensor> indexer_q, std::optional<at::Tensor> indexer_k,
    std::optional<at::Tensor> indexer_k_scale, std::optional<at::Tensor> indexer_page_table,
    AttentionProjectionInfo const &attention_projection, double rms_eps,
    bool router_gamma_prepacked, int64_t logical_q_len, int64_t wait_timeout_ns);

std::tuple<at::Tensor, at::Tensor> m3_decode_megakernel(
    at::Tensor q, at::Tensor k, at::Tensor v, PlanInfo &plan_info, int64_t topk,
    at::Tensor kv_indices, at::Tensor kv_block_indexes, at::Tensor k_scale_tensor,
    at::Tensor v_scale_tensor, std::optional<at::Tensor> out, std::optional<at::Tensor> out_sf,
    std::optional<float> sm_scale, std::optional<float> q_scale, std::optional<float> k_scale,
    std::optional<float> v_scale, std::optional<float> o_scale, at::Tensor output_projection_weight,
    at::Tensor output_projection_weight_sf, int64_t tp_unicast_ptr, int64_t tp_multicast_ptr,
    int64_t tp_rank, at::Tensor residual_in, at::Tensor residual_out, at::Tensor rms_weight,
    at::Tensor shared_activation, at::Tensor shared_activation_sf, at::Tensor shared_fc1_weight,
    at::Tensor shared_fc1_weight_sf, at::Tensor shared_mid, at::Tensor shared_fc2_weight,
    at::Tensor shared_fc2_weight_sf, at::Tensor router_weight, at::Tensor router_correction_bias,
    at::Tensor router_topk_indices, at::Tensor router_topk_weights,
    at::Tensor routed_active_expert_count, at::Tensor routed_route_count,
    at::Tensor routed_active_expert_ids, at::Tensor routed_expert_route_offsets,
    at::Tensor routed_route_token_ids, at::Tensor routed_route_topk_ids,
    at::Tensor routed_route_expert_ids, at::Tensor routed_route_active_slots,
    at::Tensor routed_route_scales, at::Tensor routed_activation, at::Tensor routed_activation_sf,
    at::Tensor routed_fc1_weight, at::Tensor routed_fc1_weight_sf, at::Tensor routed_fc1_alpha,
    at::Tensor routed_mid, at::Tensor routed_mid_sf, at::Tensor routed_fc2_weight,
    at::Tensor routed_fc2_weight_sf, at::Tensor routed_fc2_alpha,
    std::optional<at::Tensor> indexer_q, std::optional<at::Tensor> indexer_k,
    std::optional<at::Tensor> indexer_k_scale, std::optional<at::Tensor> indexer_page_table,
    AttentionProjectionInfo const &attention_projection, double rms_eps,
    bool router_gamma_prepacked, int64_t logical_q_len, int64_t wait_timeout_ns);

} // namespace mega_atten::m3_decode
