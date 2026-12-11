"""Prepare checkpoint NVFP4 weights for FlashInfer's routed MoE kernel."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RoutedWeights:
    fc1: torch.Tensor
    fc1_scale: torch.Tensor
    fc2: torch.Tensor
    fc2_scale: torch.Tensor
    gate_scale: torch.Tensor
    mid_scale: torch.Tensor
    fc2_scale_scalar: torch.Tensor
    activation_scale: torch.Tensor
    beta: torch.Tensor
    clamp_limit: torch.Tensor
    alpha: torch.Tensor


@torch.no_grad()
def prepare_routed_weights(weights):
    """Perform the one-time TRT-LLM row permutation outside Graph capture."""
    from flashinfer import nvfp4_block_scale_interleave
    from flashinfer.fused_moe.core import (
        _maybe_get_cached_w3_w1_permute_indices,
        get_w2_permute_indices_with_cache,
    )

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("routed weight preparation is not allowed during capture")
    # FlashInfer's gated epilogue pairs up,gate; checkpoint rows are gate,up.
    fc1 = torch.cat(
        (weights.routed_fc1_weight[:, 768:], weights.routed_fc1_weight[:, :768]),
        dim=1,
    )
    fc1_sf = torch.cat(
        (weights.routed_fc1_weight_sf[:, 768:], weights.routed_fc1_weight_sf[:, :768]),
        dim=1,
    )
    cache = {}
    packed_fc1 = []
    packed_fc1_sf = []
    packed_fc2 = []
    packed_fc2_sf = []
    for expert in range(128):
        w1 = fc1[expert]
        s1 = fc1_sf[expert].view(torch.uint8)
        w2 = weights.routed_fc2_weight[expert]
        s2 = weights.routed_fc2_weight_sf[expert].view(torch.uint8)
        p1 = _maybe_get_cached_w3_w1_permute_indices(cache, w1, 128)
        p1s = _maybe_get_cached_w3_w1_permute_indices(
            cache, s1, 128, num_elts_per_sf=16
        )
        p2 = get_w2_permute_indices_with_cache(cache, w2, 128)
        p2s = get_w2_permute_indices_with_cache(cache, s2, 128, num_elts_per_sf=16)
        packed_fc1.append(w1[p1].contiguous())
        packed_fc1_sf.append(nvfp4_block_scale_interleave(s1[p1s].contiguous()))
        packed_fc2.append(w2[p2].contiguous())
        packed_fc2_sf.append(nvfp4_block_scale_interleave(s2[p2s].contiguous()))
    gate_scale = weights.routed_fc1_alpha.contiguous()
    return RoutedWeights(
        fc1=torch.stack(packed_fc1),
        fc1_scale=torch.stack(packed_fc1_sf).view(torch.float8_e4m3fn),
        fc2=torch.stack(packed_fc2),
        fc2_scale=torch.stack(packed_fc2_sf).view(torch.float8_e4m3fn),
        gate_scale=gate_scale,
        mid_scale=gate_scale,
        fc2_scale_scalar=weights.routed_fc2_alpha.contiguous(),
        activation_scale=torch.ones(1, dtype=torch.float32, device=gate_scale.device),
        beta=(1.0 / gate_scale).contiguous(),
        clamp_limit=(7.0 / gate_scale).contiguous(),
        alpha=torch.full_like(gate_scale, 1.702),
    )


def run_routed(hidden, logits, correction_bias, weights, factor, enable_pdl):
    from flashinfer import fp4_quantize
    from flashinfer.fused_moe import trtllm_fp4_block_scale_moe

    activation, scale = fp4_quantize(
        hidden,
        weights.activation_scale,
        is_sf_swizzled_layout=False,
        enable_pdl=enable_pdl,
    )
    result = trtllm_fp4_block_scale_moe(
        routing_logits=logits,
        routing_bias=correction_bias,
        hidden_states=activation,
        hidden_states_scale=scale.view(torch.float8_e4m3fn),
        gemm1_weights=weights.fc1,
        gemm1_weights_scale=weights.fc1_scale,
        gemm1_bias=None,
        gemm1_alpha=weights.alpha,
        gemm1_beta=weights.beta,
        gemm1_clamp_limit=weights.clamp_limit,
        gemm2_weights=weights.fc2,
        gemm2_weights_scale=weights.fc2_scale,
        gemm2_bias=None,
        output1_scale_scalar=weights.mid_scale,
        output1_scale_gate_scalar=weights.gate_scale,
        output2_scale_scalar=weights.fc2_scale_scalar,
        num_experts=128,
        top_k=4,
        n_group=1,
        topk_group=1,
        intermediate_size=768,
        local_expert_offset=0,
        local_num_experts=128,
        routed_scaling_factor=factor,
        routing_method_type=7,
        do_finalize=False,
        enable_pdl=enable_pdl,
    )
    routed, route_weights, mapping = result
    if route_weights.dtype == torch.float32:
        # FlashInfer's current FP32-logit wrapper allocates FP32 but the
        # TRT-LLM routing kernel stores contiguous BF16 weights.
        tokens = hidden.shape[0]
        route_weights = route_weights.view(torch.bfloat16).view(-1, 4)[:tokens]
    return routed, route_weights, mapping
