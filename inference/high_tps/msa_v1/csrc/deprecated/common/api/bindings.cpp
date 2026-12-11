// pybind11 bindings of the deprecated M3 decode MegaKernel entry points (MegaAttention and the
// whole-layer kernel). deprecated/common/backend.py loads this module as _msa_v1_m3_decode_cpp;
// PlanInfo is registered by the live host extension (common/api/bindings.cpp, _msa_v1_common_cpp).

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include "deprecated/attention_mega_v0/api/api.hpp"
#include "deprecated/common/api/support.hpp"
#include "deprecated/layer_tp4_mega/api/api.hpp"

namespace py = pybind11;
using namespace mega_atten::m3_decode;

static py::tuple py_m3_decode_megakernel(
    at::Tensor q, at::Tensor k, at::Tensor v, PlanInfo &plan_info, at::Tensor kv_indices,
    std::optional<at::Tensor> kv_block_indexes, at::Tensor k_scale_tensor,
    at::Tensor v_scale_tensor, at::Tensor output_projection_weight,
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
    std::optional<at::Tensor> attention_projection_input_norm_weight,
    std::optional<at::Tensor> attention_projection_weight,
    std::optional<at::Tensor> attention_projection_weight_sf,
    std::optional<at::Tensor> attention_projection_workspace_data,
    std::optional<at::Tensor> attention_projection_workspace_scale,
    std::optional<at::Tensor> attention_projection_grid_epoch,
    std::optional<at::Tensor> attention_projection_special_partial,
    std::optional<at::Tensor> attention_projection_special_epochs,
    std::optional<at::Tensor> attention_projection_positions,
    std::optional<at::Tensor> attention_projection_slot_mapping,
    std::optional<at::Tensor> attention_projection_q_norm_weight,
    std::optional<at::Tensor> attention_projection_k_norm_weight,
    std::optional<at::Tensor> attention_projection_qi_norm_weight,
    std::optional<at::Tensor> attention_projection_ki_norm_weight,
    std::optional<at::Tensor> attention_projection_cos_sin_cache,
    double attention_projection_input_norm_eps, double attention_projection_post_norm_eps,
    double attention_projection_ki_dequant_scale, int64_t topk, std::optional<at::Tensor> out,
    std::optional<at::Tensor> out_sf, std::optional<float> sm_scale, std::optional<float> q_scale,
    std::optional<float> k_scale, std::optional<float> v_scale, std::optional<float> o_scale,
    double rms_eps, bool router_weight_gamma_prepacked, int64_t logical_q_len,
    int64_t wait_timeout_ns) {
  auto tensor_or_empty = [](std::optional<at::Tensor> const &tensor) {
    return tensor.has_value() ? *tensor : at::Tensor{};
  };
  AttentionProjectionInfo const attention_projection{
      tensor_or_empty(attention_projection_input_norm_weight),
      tensor_or_empty(attention_projection_weight),
      tensor_or_empty(attention_projection_weight_sf),
      tensor_or_empty(attention_projection_workspace_data),
      tensor_or_empty(attention_projection_workspace_scale),
      tensor_or_empty(attention_projection_grid_epoch),
      tensor_or_empty(attention_projection_special_partial),
      tensor_or_empty(attention_projection_special_epochs),
      tensor_or_empty(attention_projection_positions),
      tensor_or_empty(attention_projection_slot_mapping),
      tensor_or_empty(attention_projection_q_norm_weight),
      tensor_or_empty(attention_projection_k_norm_weight),
      tensor_or_empty(attention_projection_qi_norm_weight),
      tensor_or_empty(attention_projection_ki_norm_weight),
      tensor_or_empty(attention_projection_cos_sin_cache),
      attention_projection_input_norm_eps,
      attention_projection_post_norm_eps,
      attention_projection_ki_dequant_scale};
  ::mega_atten::m3_decode::m3_decode_megakernel(
      q, k, v, plan_info, topk, kv_indices,
      kv_block_indexes.has_value() ? *kv_block_indexes : at::Tensor{}, k_scale_tensor,
      v_scale_tensor, out, out_sf, sm_scale, q_scale, k_scale, v_scale, o_scale,
      output_projection_weight, output_projection_weight_sf, tp_unicast_ptr, tp_multicast_ptr,
      tp_rank, residual_in, residual_out, rms_weight, shared_activation, shared_activation_sf,
      shared_fc1_weight, shared_fc1_weight_sf, shared_mid, shared_fc2_weight, shared_fc2_weight_sf,
      router_weight, router_correction_bias, router_topk_indices, router_topk_weights,
      routed_active_expert_count, routed_route_count, routed_active_expert_ids,
      routed_expert_route_offsets, routed_route_token_ids, routed_route_topk_ids,
      routed_route_expert_ids, routed_route_active_slots, routed_route_scales, routed_activation,
      routed_activation_sf, routed_fc1_weight, routed_fc1_weight_sf, routed_fc1_alpha, routed_mid,
      routed_mid_sf, routed_fc2_weight, routed_fc2_weight_sf, routed_fc2_alpha, indexer_q,
      indexer_k, indexer_k_scale, indexer_page_table, attention_projection, rms_eps,
      router_weight_gamma_prepacked, logical_q_len, wait_timeout_ns);
  return py::make_tuple(router_topk_indices, router_topk_weights, residual_out, shared_activation,
                        shared_activation_sf);
}

static py::tuple py_m3_decode_mega_atten(
    at::Tensor q, at::Tensor k, at::Tensor v, PlanInfo &plan_info, at::Tensor kv_indices,
    std::optional<at::Tensor> kv_block_indexes, at::Tensor k_scale_tensor,
    at::Tensor v_scale_tensor, at::Tensor output_projection_weight,
    at::Tensor output_projection_weight_sf, int64_t tp_unicast_ptr, int64_t tp_multicast_ptr,
    int64_t tp_rank, at::Tensor residual_in, at::Tensor attention_residual,
    at::Tensor post_attention_norm, at::Tensor rms_weight, std::optional<at::Tensor> indexer_q,
    std::optional<at::Tensor> indexer_k, std::optional<at::Tensor> indexer_k_scale,
    std::optional<at::Tensor> indexer_page_table,
    std::optional<at::Tensor> attention_projection_input_norm_weight,
    std::optional<at::Tensor> attention_projection_weight,
    std::optional<at::Tensor> attention_projection_weight_sf,
    std::optional<at::Tensor> attention_projection_workspace_data,
    std::optional<at::Tensor> attention_projection_workspace_scale,
    std::optional<at::Tensor> attention_projection_grid_epoch,
    std::optional<at::Tensor> attention_projection_special_partial,
    std::optional<at::Tensor> attention_projection_special_epochs,
    std::optional<at::Tensor> attention_projection_positions,
    std::optional<at::Tensor> attention_projection_slot_mapping,
    std::optional<at::Tensor> attention_projection_q_norm_weight,
    std::optional<at::Tensor> attention_projection_k_norm_weight,
    std::optional<at::Tensor> attention_projection_qi_norm_weight,
    std::optional<at::Tensor> attention_projection_ki_norm_weight,
    std::optional<at::Tensor> attention_projection_cos_sin_cache,
    double attention_projection_input_norm_eps, double attention_projection_post_norm_eps,
    double attention_projection_ki_dequant_scale, int64_t topk, std::optional<at::Tensor> out,
    std::optional<at::Tensor> out_sf, std::optional<float> sm_scale, std::optional<float> q_scale,
    std::optional<float> k_scale, std::optional<float> v_scale, std::optional<float> o_scale,
    double rms_eps, int64_t wait_timeout_ns, bool enable_placement) {
  auto tensor_or_empty = [](std::optional<at::Tensor> const &tensor) {
    return tensor.has_value() ? *tensor : at::Tensor{};
  };
  AttentionProjectionInfo const attention_projection{
      tensor_or_empty(attention_projection_input_norm_weight),
      tensor_or_empty(attention_projection_weight),
      tensor_or_empty(attention_projection_weight_sf),
      tensor_or_empty(attention_projection_workspace_data),
      tensor_or_empty(attention_projection_workspace_scale),
      tensor_or_empty(attention_projection_grid_epoch),
      tensor_or_empty(attention_projection_special_partial),
      tensor_or_empty(attention_projection_special_epochs),
      tensor_or_empty(attention_projection_positions),
      tensor_or_empty(attention_projection_slot_mapping),
      tensor_or_empty(attention_projection_q_norm_weight),
      tensor_or_empty(attention_projection_k_norm_weight),
      tensor_or_empty(attention_projection_qi_norm_weight),
      tensor_or_empty(attention_projection_ki_norm_weight),
      tensor_or_empty(attention_projection_cos_sin_cache),
      attention_projection_input_norm_eps,
      attention_projection_post_norm_eps,
      attention_projection_ki_dequant_scale};
  run_m3_decode_mega_atten_impl(
      q, k, v, plan_info, topk, kv_indices,
      kv_block_indexes.has_value() ? *kv_block_indexes : at::Tensor{}, k_scale_tensor,
      v_scale_tensor, out, out_sf, sm_scale, q_scale, k_scale, v_scale, o_scale,
      output_projection_weight, output_projection_weight_sf, tp_unicast_ptr, tp_multicast_ptr,
      tp_rank, residual_in, attention_residual, post_attention_norm, rms_weight, indexer_q,
      indexer_k, indexer_k_scale, indexer_page_table, attention_projection, rms_eps,
      wait_timeout_ns, enable_placement);
  return py::make_tuple(attention_residual, post_attention_norm);
}

PYBIND11_MODULE(_msa_v1_m3_decode_cpp, m) {
  m.doc() = "SM100/SM103 M3 decode MegaKernel C++ backend (deprecated)";

  m.def(
      "m3_decode_megakernel", &py_m3_decode_megakernel, py::arg("q"), py::arg("k"), py::arg("v"),
      py::arg("plan_info"), py::arg("kv_indices"), py::arg("kv_block_indexes"),
      py::arg("k_scale_tensor"), py::arg("v_scale_tensor"), py::arg("output_projection_weight"),
      py::arg("output_projection_weight_sf"), py::arg("tp_unicast_ptr"),
      py::arg("tp_multicast_ptr"), py::arg("tp_rank"), py::arg("residual_in"),
      py::arg("residual_out"), py::arg("rms_weight"), py::arg("shared_activation"),
      py::arg("shared_activation_sf"), py::arg("shared_fc1_weight"),
      py::arg("shared_fc1_weight_sf"), py::arg("shared_mid"), py::arg("shared_fc2_weight"),
      py::arg("shared_fc2_weight_sf"), py::arg("router_weight"), py::arg("router_correction_bias"),
      py::arg("router_topk_indices"), py::arg("router_topk_weights"),
      py::arg("routed_active_expert_count"), py::arg("routed_route_count"),
      py::arg("routed_active_expert_ids"), py::arg("routed_expert_route_offsets"),
      py::arg("routed_route_token_ids"), py::arg("routed_route_topk_ids"),
      py::arg("routed_route_expert_ids"), py::arg("routed_route_active_slots"),
      py::arg("routed_route_scales"), py::arg("routed_activation"), py::arg("routed_activation_sf"),
      py::arg("routed_fc1_weight"), py::arg("routed_fc1_weight_sf"), py::arg("routed_fc1_alpha"),
      py::arg("routed_mid"), py::arg("routed_mid_sf"), py::arg("routed_fc2_weight"),
      py::arg("routed_fc2_weight_sf"), py::arg("routed_fc2_alpha"),
      py::arg("indexer_q") = py::none(), py::arg("indexer_k") = py::none(),
      py::arg("indexer_k_scale") = py::none(), py::arg("indexer_page_table") = py::none(),
      py::arg("attention_projection_input_norm_weight") = py::none(),
      py::arg("attention_projection_weight") = py::none(),
      py::arg("attention_projection_weight_sf") = py::none(),
      py::arg("attention_projection_workspace_data") = py::none(),
      py::arg("attention_projection_workspace_scale") = py::none(),
      py::arg("attention_projection_grid_epoch") = py::none(),
      py::arg("attention_projection_special_partial") = py::none(),
      py::arg("attention_projection_special_epochs") = py::none(),
      py::arg("attention_projection_positions") = py::none(),
      py::arg("attention_projection_slot_mapping") = py::none(),
      py::arg("attention_projection_q_norm_weight") = py::none(),
      py::arg("attention_projection_k_norm_weight") = py::none(),
      py::arg("attention_projection_qi_norm_weight") = py::none(),
      py::arg("attention_projection_ki_norm_weight") = py::none(),
      py::arg("attention_projection_cos_sin_cache") = py::none(),
      py::arg("attention_projection_input_norm_eps") = 0.0,
      py::arg("attention_projection_post_norm_eps") = 0.0,
      py::arg("attention_projection_ki_dequant_scale") = 1.0, py::arg("topk") = 16,
      py::arg("out") = py::none(), py::arg("out_sf") = py::none(), py::arg("sm_scale") = py::none(),
      py::arg("q_scale") = py::none(), py::arg("k_scale") = py::none(),
      py::arg("v_scale") = py::none(), py::arg("o_scale") = py::none(), py::arg("rms_eps") = 1e-6,
      py::arg("router_weight_gamma_prepacked") = true, py::arg("logical_q_len") = 8,
      py::arg("wait_timeout_ns") = 0);

  m.def("m3_decode_mega_atten", &py_m3_decode_mega_atten, py::arg("q"), py::arg("k"), py::arg("v"),
        py::arg("plan_info"), py::arg("kv_indices"), py::arg("kv_block_indexes"),
        py::arg("k_scale_tensor"), py::arg("v_scale_tensor"), py::arg("output_projection_weight"),
        py::arg("output_projection_weight_sf"), py::arg("tp_unicast_ptr"),
        py::arg("tp_multicast_ptr"), py::arg("tp_rank"), py::arg("residual_in"),
        py::arg("attention_residual"), py::arg("post_attention_norm"), py::arg("rms_weight"),
        py::arg("indexer_q") = py::none(), py::arg("indexer_k") = py::none(),
        py::arg("indexer_k_scale") = py::none(), py::arg("indexer_page_table") = py::none(),
        py::arg("attention_projection_input_norm_weight") = py::none(),
        py::arg("attention_projection_weight") = py::none(),
        py::arg("attention_projection_weight_sf") = py::none(),
        py::arg("attention_projection_workspace_data") = py::none(),
        py::arg("attention_projection_workspace_scale") = py::none(),
        py::arg("attention_projection_grid_epoch") = py::none(),
        py::arg("attention_projection_special_partial") = py::none(),
        py::arg("attention_projection_special_epochs") = py::none(),
        py::arg("attention_projection_positions") = py::none(),
        py::arg("attention_projection_slot_mapping") = py::none(),
        py::arg("attention_projection_q_norm_weight") = py::none(),
        py::arg("attention_projection_k_norm_weight") = py::none(),
        py::arg("attention_projection_qi_norm_weight") = py::none(),
        py::arg("attention_projection_ki_norm_weight") = py::none(),
        py::arg("attention_projection_cos_sin_cache") = py::none(),
        py::arg("attention_projection_input_norm_eps") = 0.0,
        py::arg("attention_projection_post_norm_eps") = 0.0,
        py::arg("attention_projection_ki_dequant_scale") = 1.0, py::arg("topk") = 16,
        py::arg("out") = py::none(), py::arg("out_sf") = py::none(),
        py::arg("sm_scale") = py::none(), py::arg("q_scale") = py::none(),
        py::arg("k_scale") = py::none(), py::arg("v_scale") = py::none(),
        py::arg("o_scale") = py::none(), py::arg("rms_eps") = 1e-6, py::arg("wait_timeout_ns") = 0,
        py::arg("enable_placement") = false);
}
