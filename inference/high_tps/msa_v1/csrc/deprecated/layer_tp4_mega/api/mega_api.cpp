// m3_decode_api.cpp - C++ implementation of the M3 decode kernel API.
//
// Kernel calls go through tvm_ffi; tensor management uses ATen (libtorch).

#include <ATen/DLConvertor.h>
#include <ATen/cuda/CUDAContext.h>
#include <Python.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/function.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>
#include <optional>
#include <utility>

#include "deprecated/attention_mega_v0/api/validation.hpp"
#include "common/kernel/include/m3_decode_output_projection_handoff.hpp"
#include "deprecated/common/api/support.hpp"
#include "deprecated/common/api/validation.hpp"
#include "common/kernel/include/tp4_nvls_layout.hpp"
#include "deprecated/common/runtime/m3_decode_variant_manager.hpp"
#include "deprecated/layer_tp4_mega/api/api.hpp"
#include "deprecated/moe_tp4_mega_v0/api/validation.hpp"

namespace mega_atten::m3_decode {
std::tuple<at::Tensor, at::Tensor> run_m3_decode_megakernel_impl(
    at::Tensor q, at::Tensor k, at::Tensor v, PlanInfo &plan, int64_t topk, at::Tensor kv_indices,
    at::Tensor kv_block_indexes, at::Tensor k_scale_tensor, at::Tensor v_scale_tensor,
    std::optional<at::Tensor> out, std::optional<at::Tensor> out_sf, std::optional<float> sm_scale,
    std::optional<float> q_scale_opt, std::optional<float> k_scale_opt,
    std::optional<float> v_scale_opt, std::optional<float> o_scale_opt,
    at::Tensor output_projection_weight, at::Tensor output_projection_weight_sf,
    int64_t tp_unicast_ptr, int64_t tp_multicast_ptr, int64_t tp_rank, at::Tensor residual_in,
    at::Tensor residual_out, at::Tensor rms_weight, at::Tensor shared_activation,
    at::Tensor shared_activation_sf, at::Tensor shared_fc1_weight, at::Tensor shared_fc1_weight_sf,
    at::Tensor shared_mid, at::Tensor shared_fc2_weight, at::Tensor shared_fc2_weight_sf,
    at::Tensor router_weight, at::Tensor router_correction_bias, at::Tensor router_topk_indices,
    at::Tensor router_topk_weights, at::Tensor routed_active_expert_count,
    at::Tensor routed_route_count, at::Tensor routed_active_expert_ids,
    at::Tensor routed_expert_route_offsets, at::Tensor routed_route_token_ids,
    at::Tensor routed_route_topk_ids, at::Tensor routed_route_expert_ids,
    at::Tensor routed_route_active_slots, at::Tensor routed_route_scales,
    at::Tensor routed_activation, at::Tensor routed_activation_sf, at::Tensor routed_fc1_weight,
    at::Tensor routed_fc1_weight_sf, at::Tensor routed_fc1_alpha, at::Tensor routed_mid,
    at::Tensor routed_mid_sf, at::Tensor routed_fc2_weight, at::Tensor routed_fc2_weight_sf,
    at::Tensor routed_fc2_alpha, std::optional<at::Tensor> indexer_q,
    std::optional<at::Tensor> indexer_k, std::optional<at::Tensor> indexer_k_scale,
    std::optional<at::Tensor> indexer_page_table,
    AttentionProjectionInfo const &attention_projection, double rms_eps,
    bool router_gamma_prepacked, int64_t logical_q_len, int64_t wait_timeout_ns) {
  bool q8kv4 = (q.scalar_type() == at::kFloat8_e4m3fn || q.scalar_type() == at::kByte) &&
               k_scale_tensor.defined() && v_scale_tensor.defined();

  int64_t nnz_qo = q.size(0);
  int num_qo_heads = q.size(1);
  int head_dim_qk = q.size(2);
  int head_dim_vo = head_dim_qk;
  TORCH_CHECK(topk == 16,
              "m3_decode_megakernel requires sparse attention topK=16; got topK=", topk);
  TORCH_CHECK(logical_q_len >= 1 && logical_q_len <= 8,
              "m3_decode_megakernel requires logical Q in [1, 8]; got ", logical_q_len);
  TORCH_CHECK(wait_timeout_ns >= 0, "wait_timeout_ns must be non-negative; got ", wait_timeout_ns);
  bool const has_kv_block_indexes = kv_block_indexes.defined();
  bool const has_indexer_q = indexer_q.has_value() && indexer_q->defined();
  bool const has_indexer_k = indexer_k.has_value() && indexer_k->defined();
  bool const has_indexer_k_scale = indexer_k_scale.has_value() && indexer_k_scale->defined();
  bool const has_indexer_page_table =
      indexer_page_table.has_value() && indexer_page_table->defined();
  int const indexer_operand_count =
      static_cast<int>(has_indexer_q) + static_cast<int>(has_indexer_k) +
      static_cast<int>(has_indexer_k_scale) + static_cast<int>(has_indexer_page_table);
  TORCH_CHECK(indexer_operand_count == 4, "m3_decode_megakernel requires indexer_q, indexer_k, "
                                          "indexer_k_scale, and indexer_page_table");
  TORCH_CHECK(attention_projection.enabled(),
              "m3_decode_megakernel requires fused Attention Projection "
              "operands");
  TORCH_CHECK(kv_indices.defined() && k_scale_tensor.defined() && v_scale_tensor.defined(),
              "m3_decode_megakernel requires paged KV indices and KV scales");
  TORCH_CHECK(plan.kv_block_num == topk,
              "m3_decode_megakernel plan topK mismatch: plan topK=", plan.kv_block_num,
              ", run topK=", topk);
  if (has_kv_block_indexes) {
    TORCH_CHECK(kv_block_indexes.dim() == 3 && kv_block_indexes.size(2) == topk,
                "m3_decode_megakernel requires kv_block_indexes[..., topK] "
                "with topK=",
                topk, "; got shape ", kv_block_indexes.sizes());
  }
  int num_kv_heads = k.size(1);
  int page_size = k.size(2);

  TORCH_CHECK(indexer_q->device() == q.device() && is_fp8_byte_storage_tensor(*indexer_q) &&
                  indexer_q->is_contiguous() && indexer_q->dim() == 2 && indexer_q->size(0) == 8 &&
                  indexer_q->size(1) == 128,
              "indexer_q must be contiguous E4M3/uint8 [8, 128] on q.device");
  validate_paged_cache_args(q, k, v, k_scale_tensor, v_scale_tensor, *indexer_k, *indexer_k_scale);
  TORCH_CHECK(
      indexer_page_table->device() == q.device() && indexer_page_table->scalar_type() == at::kInt &&
          indexer_page_table->is_contiguous() && indexer_page_table->numel() >= kv_indices.size(1),
      "indexer_page_table must be contiguous int32 and cover every "
      "logical KV page");

  int64_t stream_int = reinterpret_cast<int64_t>(at::cuda::getCurrentCUDAStream().stream());

  int batch_size = plan.kv_segment_lens.size(0);
  float sm = sm_scale.has_value() ? *sm_scale : 1.0f / std::sqrt((float)head_dim_qk);
  float qs = q_scale_opt.value_or(1.0f);
  float ks = k_scale_opt.value_or(1.0f);
  float vs = v_scale_opt.value_or(1.0f);
  float os = o_scale_opt.value_or(1.0f);

  TORCH_CHECK(head_dim_vo % 32 == 0,
              "SM100 MXFP8 quantized attention output requires head_dim divisible by 32, got ",
              head_dim_vo);
  validate_output_projection_args(q, output_projection_weight, output_projection_weight_sf);
  validate_attention_projection_args(q, attention_projection);
  validate_tp_post_attention_norm_args(q, tp_unicast_ptr, tp_multicast_ptr, residual_in,
                                       residual_out, rms_weight, rms_eps);
  validate_shared_activation_args(
      q, shared_activation, shared_activation_sf, residual_in, residual_out, rms_weight,
      {&q, &k, &v, &kv_indices, &kv_block_indexes, &k_scale_tensor, &v_scale_tensor,
       &output_projection_weight, &output_projection_weight_sf, &router_weight,
       &router_correction_bias, &router_topk_indices, &router_topk_weights});
  validate_shared_expert_args(q, shared_fc1_weight, shared_fc1_weight_sf, shared_mid,
                              shared_fc2_weight, shared_fc2_weight_sf, shared_activation,
                              shared_activation_sf, residual_out);
  validate_routed_expert_fc1_args(
      q, routed_active_expert_count, routed_route_count, routed_active_expert_ids,
      routed_expert_route_offsets, routed_route_token_ids, routed_route_topk_ids,
      routed_route_expert_ids, routed_route_active_slots, routed_route_scales, routed_activation,
      routed_activation_sf, routed_fc1_weight, routed_fc1_weight_sf, routed_fc1_alpha, routed_mid,
      routed_mid_sf);
  validate_routed_expert_fc2_args(q, routed_fc2_weight, routed_fc2_weight_sf, routed_fc2_alpha);
  TORCH_CHECK(tp_rank >= 0 && tp_rank < tp4_nvls::kWorldSize,
              "Routed Expert FC2 AllReduce requires tp_rank in [0, 4); got ", tp_rank);
  uintptr_t const expected_output =
      static_cast<uintptr_t>(tp_unicast_ptr) + tp4_nvls::kNextHiddenOffset;
  TORCH_CHECK(reinterpret_cast<uintptr_t>(residual_out.data_ptr()) == expected_output,
              "residual_out must alias tp_workspace.next_hidden");
  validate_router_args(q, router_weight, router_correction_bias, router_topk_indices,
                       router_topk_weights, residual_in, residual_out, rms_weight,
                       {&q, &k, &v, &kv_indices, &kv_block_indexes, &k_scale_tensor,
                        &v_scale_tensor, &output_projection_weight, &output_projection_weight_sf,
                        &shared_activation, &shared_activation_sf});

  at::Tensor o;
  if (out.has_value() && out->defined()) {
    o = *out;
    TORCH_CHECK(o.scalar_type() == at::kFloat8_e4m3fn || o.scalar_type() == at::kByte,
                "SM100 MXFP8 quant-O output must be float8_e4m3fn or uint8 container, got ",
                o.scalar_type());
  } else {
    o = torch::empty({nnz_qo, num_qo_heads, head_dim_vo},
                     torch::TensorOptions().dtype(at::kFloat8_e4m3fn).device(q.device()));
  }

  at::Tensor o_sf;
  int64_t sf_size = compute_mxfp8_sf_size(nnz_qo, static_cast<int64_t>(num_qo_heads) * head_dim_vo);
  constexpr int64_t kOutputProjectionPaddedSfbBytes = 16 * 512;
  sf_size = std::max(sf_size, kOutputProjectionPaddedSfbBytes);
  if (out_sf.has_value() && out_sf->defined()) {
    o_sf = *out_sf;
    TORCH_CHECK(o_sf.scalar_type() == torch::kUInt8,
                "SM100 MXFP8 quant-O scale-factor output must be uint8, got ", o_sf.scalar_type());
    TORCH_CHECK(o_sf.numel() >= sf_size,
                "SM100 MXFP8 quant-O scale-factor output is too small: got ", o_sf.numel(),
                ", need at least ", sf_size);
  } else {
    o_sf = torch::empty({sf_size}, torch::TensorOptions().dtype(torch::kUInt8).device(q.device()));
  }
  TORCH_CHECK(
      !tensors_overlap(router_topk_indices, o) && !tensors_overlap(router_topk_indices, o_sf) &&
          !tensors_overlap(router_topk_weights, o) && !tensors_overlap(router_topk_weights, o_sf),
      "Router outputs must be disjoint from attention outputs");
  TORCH_CHECK(!tensors_overlap(router_weight, o) && !tensors_overlap(router_weight, o_sf) &&
                  !tensors_overlap(router_correction_bias, o) &&
                  !tensors_overlap(router_correction_bias, o_sf),
              "Router inputs must be disjoint from attention outputs");
  TORCH_CHECK(!tensors_overlap(shared_activation, o) && !tensors_overlap(shared_activation, o_sf) &&
                  !tensors_overlap(shared_activation_sf, o) &&
                  !tensors_overlap(shared_activation_sf, o_sf),
              "Shared activation outputs must be disjoint from attention outputs");

  auto &mgr = M3DecodeVariantManager::instance();

  int64_t run_kv_page_stride = kv_indices.dim() >= 2 ? kv_indices.size(1) : 0;

  auto call_m3_decode_variant = [&](const tvm::ffi::Function &variant_fn,
                                    bool use_uniform_full_page_kv_len = false) {
    variant_fn(
        torch_to_tvm(q), torch_to_tvm(k), torch_to_tvm(v), torch_to_tvm(plan.kv_segment_lens),
        tensor_or_null(o), tensor_or_null(o_sf), (double)sm, (double)qs, (double)ks, (double)vs,
        (double)os, torch_to_tvm(kv_indices), run_kv_page_stride, tensor_or_null(kv_block_indexes),
        torch_to_tvm(k_scale_tensor), torch_to_tvm(v_scale_tensor),
        torch_to_tvm(output_projection_weight), torch_to_tvm(output_projection_weight_sf),
        tensor_or_null(plan.output_projection_barrier), tp_unicast_ptr, tp_multicast_ptr, tp_rank,
        torch_to_tvm(residual_in), torch_to_tvm(residual_out), torch_to_tvm(residual_out),
        torch_to_tvm(rms_weight), torch_to_tvm(shared_activation),
        torch_to_tvm(shared_activation_sf), torch_to_tvm(shared_fc1_weight),
        torch_to_tvm(shared_fc1_weight_sf), torch_to_tvm(shared_mid),
        torch_to_tvm(shared_fc2_weight), torch_to_tvm(shared_fc2_weight_sf),
        torch_to_tvm(router_weight), torch_to_tvm(router_correction_bias),
        torch_to_tvm(router_topk_indices), torch_to_tvm(router_topk_weights),
        torch_to_tvm(routed_active_expert_count), torch_to_tvm(routed_route_count),
        torch_to_tvm(routed_active_expert_ids), torch_to_tvm(routed_expert_route_offsets),
        torch_to_tvm(routed_route_token_ids), torch_to_tvm(routed_route_topk_ids),
        torch_to_tvm(routed_route_expert_ids), torch_to_tvm(routed_route_active_slots),
        torch_to_tvm(routed_route_scales), torch_to_tvm(routed_activation),
        torch_to_tvm(routed_activation_sf), torch_to_tvm(routed_fc1_weight),
        torch_to_tvm(routed_fc1_weight_sf), torch_to_tvm(routed_fc1_alpha),
        torch_to_tvm(routed_mid), torch_to_tvm(routed_mid_sf), torch_to_tvm(routed_fc2_weight),
        torch_to_tvm(routed_fc2_weight_sf), torch_to_tvm(routed_fc2_alpha),
        torch_to_tvm(*indexer_q), torch_to_tvm(*indexer_k), torch_to_tvm(*indexer_k_scale),
        torch_to_tvm(*indexer_page_table), torch_to_tvm(attention_projection.input_norm_weight),
        torch_to_tvm(attention_projection.weight), torch_to_tvm(attention_projection.weight_sf),
        torch_to_tvm(attention_projection.workspace_data),
        torch_to_tvm(attention_projection.workspace_scale),
        torch_to_tvm(attention_projection.grid_epoch),
        torch_to_tvm(attention_projection.special_partial),
        torch_to_tvm(attention_projection.special_epochs),
        torch_to_tvm(attention_projection.positions),
        torch_to_tvm(attention_projection.slot_mapping),
        torch_to_tvm(attention_projection.q_norm_weight),
        torch_to_tvm(attention_projection.k_norm_weight),
        torch_to_tvm(attention_projection.qi_norm_weight),
        torch_to_tvm(attention_projection.ki_norm_weight),
        torch_to_tvm(attention_projection.cos_sin_cache), attention_projection.input_norm_eps,
        attention_projection.post_norm_eps, attention_projection.ki_dequant_scale, logical_q_len,
        wait_timeout_ns, rms_eps, use_uniform_full_page_kv_len, stream_int);
  };

  bool uniform_full_pages = !plan.kv_lens_cpu.empty();
  bool kv_len_ok = !plan.kv_lens_cpu.empty();
  int64_t expected_kv_len = run_kv_page_stride * page_size;
  bool scale_layout_ok = k_scale_tensor.defined() && v_scale_tensor.defined() &&
                         k_scale_tensor.dim() == 4 && v_scale_tensor.dim() == 4;
  if (uniform_full_pages) {
    for (int32_t kv_len : plan.kv_lens_cpu) {
      if (kv_len != expected_kv_len) {
        uniform_full_pages = false;
        break;
      }
    }
  }
  if (kv_len_ok) {
    for (int32_t kv_len : plan.kv_lens_cpu) {
      if (kv_len < 8 || kv_len > expected_kv_len) {
        kv_len_ok = false;
        break;
      }
    }
  }
  bool const production_candidate =
      q8kv4 && page_size == 128 && head_dim_qk == 128 && head_dim_vo == 128 && batch_size == 1 &&
      nnz_qo == 8 && kv_len_ok && scale_layout_ok && num_qo_heads == 16 && num_kv_heads == 1 &&
      plan.kv_block_num == 16 && run_kv_page_stride > 0 &&
      run_kv_page_stride <= tp4_nvls::kIndexerMaxPages;

  TORCH_CHECK(production_candidate, "input does not match the fixed m3_decode_megakernel domain: ",
              " production_candidate=", production_candidate, " q8kv4=", q8kv4,
              " page_size=", page_size, " head_dim_qk=", head_dim_qk, " head_dim_vo=", head_dim_vo,
              " q_tokens=", nnz_qo, " uniform_full_pages=", uniform_full_pages,
              " kv_len_ok=", kv_len_ok, " scale_layout_ok=", scale_layout_ok, " topk=", topk,
              " hq=", num_qo_heads, " hk=", num_kv_heads);

  int indexer_topk_items_per_thread = 0;
  bool wave_balanced_indexer_pages = false;
  int32_t const max_kv_len = *std::max_element(plan.kv_lens_cpu.begin(), plan.kv_lens_cpu.end());
  int const visible_pages = (max_kv_len + page_size - 1) / page_size;
  if (visible_pages > 4 * 1024) {
    indexer_topk_items_per_thread = 32;
  } else if (visible_pages > 2 * 1024) {
    indexer_topk_items_per_thread = 16;
  } else if (visible_pages > 1024) {
    indexer_topk_items_per_thread = 8;
  }
  if (indexer_topk_items_per_thread >= 16) {
    constexpr int kScoreProducerCtas = 144;
    constexpr int kNonProjectionCtas = 80;
    constexpr int kPagesPerScoreIteration = 4;
    int const base_pages = visible_pages - kNonProjectionCtas;
    int const page_remainder = base_pages % kScoreProducerCtas;
    int const score_iteration_capacity =
        ((visible_pages + kScoreProducerCtas * kPagesPerScoreIteration - 1) /
         (kScoreProducerCtas * kPagesPerScoreIteration)) *
        kPagesPerScoreIteration;
    int const score_iterations = score_iteration_capacity / kPagesPerScoreIteration;
    int const biased_page_ceiling = (base_pages + kScoreProducerCtas - 1) / kScoreProducerCtas + 1;
    bool const adds_score_iteration = biased_page_ceiling > score_iteration_capacity;
    if (indexer_topk_items_per_thread == 16) {
      wave_balanced_indexer_pages =
          adds_score_iteration && page_remainder >= 16 &&
          (score_iterations != 6 || page_remainder == 16 || page_remainder >= 53);
    } else {
      wave_balanced_indexer_pages =
          adds_score_iteration && score_iterations >= 13 && page_remainder >= 32;
    }
  }
  auto variant_fn = mgr.get_m3_decode_variant(router_gamma_prepacked, indexer_topk_items_per_thread,
                                              wave_balanced_indexer_pages, logical_q_len < 8,
                                              wait_timeout_ns > 0);
  call_m3_decode_variant(variant_fn, uniform_full_pages);

  return {o, o_sf};
}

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
    bool router_gamma_prepacked, int64_t logical_q_len, int64_t wait_timeout_ns) {
  ensure_initialized();
  return run_m3_decode_megakernel_impl(
      q, k, v, plan_info, topk, kv_indices, kv_block_indexes, k_scale_tensor, v_scale_tensor, out,
      out_sf, sm_scale, q_scale, k_scale, v_scale, o_scale, output_projection_weight,
      output_projection_weight_sf, tp_unicast_ptr, tp_multicast_ptr, tp_rank, residual_in,
      residual_out, rms_weight, shared_activation, shared_activation_sf, shared_fc1_weight,
      shared_fc1_weight_sf, shared_mid, shared_fc2_weight, shared_fc2_weight_sf, router_weight,
      router_correction_bias, router_topk_indices, router_topk_weights, routed_active_expert_count,
      routed_route_count, routed_active_expert_ids, routed_expert_route_offsets,
      routed_route_token_ids, routed_route_topk_ids, routed_route_expert_ids,
      routed_route_active_slots, routed_route_scales, routed_activation, routed_activation_sf,
      routed_fc1_weight, routed_fc1_weight_sf, routed_fc1_alpha, routed_mid, routed_mid_sf,
      routed_fc2_weight, routed_fc2_weight_sf, routed_fc2_alpha, indexer_q, indexer_k,
      indexer_k_scale, indexer_page_table, attention_projection, rms_eps, router_gamma_prepacked,
      logical_q_len, wait_timeout_ns);
}

} // namespace mega_atten::m3_decode
