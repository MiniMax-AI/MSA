"""Bind the complete MiniMax-M3.1 layer to one persistent CUDA kernel."""

import torch

from inference.high_tps.msa_v1.attention.interface import AttentionConfig
from inference.high_tps.msa_v1.attention.plan import AttentionBuffers, AttentionCache
from inference.high_tps.msa_v1.deprecated.layer_tp4_mega.api import (
    m3_decode_megakernel,
    prepack_router_weight_gamma,
)
from inference.high_tps.msa_v1.deprecated.moe_tp4.communication import MoeTpContext
from inference.high_tps.msa_v1.deprecated.moe_tp4.interface import MoeConfig


def _allocate_scratch(device):
    """Allocate graph-stable MoE scratch for one physical eight-row request."""

    def empty(shape, dtype):
        return torch.empty(shape, dtype=dtype, device=device)

    buffers = {
        "shared_activation": empty((8, 6144), torch.float8_e4m3fn),
        "shared_activation_sf": empty(128 * 192, torch.uint8),
        "shared_mid": empty(8 * 768 + 128 * 24, torch.uint8),
        "router_topk_indices": empty((8, 4), torch.int32),
        "router_topk_weights": empty((8, 4), torch.float32),
        "routed_activation": empty((8, 3072), torch.uint8),
        "routed_activation_sf": empty((8, 384), torch.uint8),
        "routed_mid": empty((32, 8, 384), torch.uint8),
        "routed_mid_sf": empty((32, 128 * 48), torch.uint8),
        "routed_route_scales": empty(32, torch.float32),
    }
    for name, size in (
        ("active_expert_count", 1),
        ("route_count", 1),
        ("active_expert_ids", 32),
        ("expert_route_offsets", 33),
        ("route_token_ids", 32),
        ("route_topk_ids", 32),
        ("route_expert_ids", 32),
        ("route_active_slots", 32),
    ):
        buffers["routed_" + name] = empty(size, torch.int32)
    return buffers


class WholeKernel:
    def __init__(self, *, weights, tp_context, attention_config, moe_config):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "whole-kernel runner construction is not allowed during capture"
            )
        if not isinstance(attention_config, AttentionConfig) or not isinstance(
            moe_config, MoeConfig
        ):
            raise TypeError(
                "whole-kernel configs must use AttentionConfig and MoeConfig"
            )
        if (
            not isinstance(tp_context, MoeTpContext)
            or tp_context.mega_workspace is None
        ):
            raise TypeError("whole-kernel requires a mega-enabled MoeTpContext")
        attention_device = weights.attention.validate()
        moe_device = weights.moe.validate()
        if attention_device != moe_device or attention_device != tp_context.device:
            raise ValueError("weights and TP4 workspace must reside on the same device")
        if tp_context.closed:
            raise RuntimeError("TP4 context is closed")
        if torch.cuda.get_device_capability(attention_device) not in ((10, 0), (10, 3)):
            raise ValueError("whole-kernel requires SM100 or SM103")
        if attention_config.topk != 16:
            raise ValueError("whole-kernel requires sparse Attention topK=16")

        self.weights = weights
        self.tp_context = tp_context
        self.attention_config = attention_config
        self.moe_config = moe_config
        self.device = attention_device
        self._moe_arguments = weights.moe._mega_arguments(
            moe_config.routed_scaling_factor
        )
        self._moe_arguments["router_weight"] = prepack_router_weight_gamma(
            self._moe_arguments["router_weight"],
            weights.attention.post_attention_norm,
        )

    def prepare(
        self,
        *,
        q_len,
        layer_input,
        positions,
        slot_mapping,
        cos_sin_cache,
        cache,
        buffers,
        plan_info,
        output=None,
    ):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("whole-kernel preparation is not allowed during capture")
        if not 1 <= q_len <= 8:
            raise ValueError("whole-kernel requires logical Q in [1, 8]")
        if self.tp_context.closed:
            raise RuntimeError("TP4 context is closed")
        if not isinstance(cache, AttentionCache) or not isinstance(
            buffers, AttentionBuffers
        ):
            raise TypeError("cache and buffers must use Attention dataclasses")
        if (
            layer_input.shape != (8, 6144)
            or layer_input.dtype != torch.bfloat16
            or not layer_input.is_contiguous()
            or layer_input.device != self.device
        ):
            raise ValueError(
                "layer_input must be contiguous BF16 [8, 6144] on the weights' device"
            )
        if positions.shape != (8,) or slot_mapping.shape != (8,):
            raise ValueError("positions and slot_mapping must have physical shape [8]")
        workspace = self.tp_context.mega_workspace
        next_hidden = workspace.next_hidden
        if output is not None and (
            output.data_ptr() != next_hidden.data_ptr()
            or output.shape != next_hidden.shape
        ):
            raise ValueError("output must alias the TP4 workspace next_hidden")
        for tensor in (
            positions,
            slot_mapping,
            cos_sin_cache,
            *(getattr(cache, field) for field in cache.__dataclass_fields__),
            *(
                getattr(buffers, field)
                for field in buffers.__dataclass_fields__
                if field != "composed"
            ),
        ):
            if not isinstance(tensor, torch.Tensor) or tensor.device != self.device:
                raise ValueError("all bound tensors must reside on the weights' device")
        return WholeKernelPlan(
            runner=self,
            q_len=q_len,
            layer_input=layer_input,
            positions=positions,
            slot_mapping=slot_mapping,
            cos_sin_cache=cos_sin_cache,
            cache=cache,
            buffers=buffers,
            plan_info=plan_info,
            scratch=_allocate_scratch(self.device),
        )


class WholeKernelPlan:
    def __init__(
        self,
        *,
        runner,
        q_len,
        layer_input,
        positions,
        slot_mapping,
        cos_sin_cache,
        cache,
        buffers,
        plan_info,
        scratch,
    ):
        self.runner = runner
        self.q_len = q_len
        self.layer_input = layer_input
        self.positions = positions
        self.slot_mapping = slot_mapping
        self.cos_sin_cache = cos_sin_cache
        self.cache = cache
        self.buffers = buffers
        self.plan_info = plan_info
        self.scratch = scratch

    @torch.no_grad()
    def run(self):
        runner = self.runner
        if runner.tp_context.closed:
            raise RuntimeError("TP4 context is closed")
        if torch.cuda.current_device() != runner.device.index:
            raise RuntimeError("select the plan's CUDA device before execution")
        weights = runner.weights.attention
        config = runner.attention_config
        cache = self.cache
        buffers = self.buffers
        workspace = runner.tp_context.mega_workspace
        m3_decode_megakernel(
            buffers.q,
            cache.k,
            cache.v,
            self.plan_info,
            topk=config.topk,
            kv_indices=cache.kv_indices,
            kv_block_indexes=buffers.kv_block_indexes,
            k_scale_tensor=cache.k_scale,
            v_scale_tensor=cache.v_scale,
            output_projection_weight=weights.output_projection,
            output_projection_weight_sf=weights.output_projection_sf,
            tp_workspace=workspace,
            residual_in=self.layer_input,
            residual_out=workspace.next_hidden,
            rms_weight=weights.post_attention_norm,
            indexer_q=buffers.qi,
            indexer_k=cache.ki,
            indexer_k_scale=cache.ki_scale,
            indexer_page_table=cache.indexer_page_table,
            attention_projection_input_norm_weight=weights.input_norm,
            attention_projection_weight=weights.projection,
            attention_projection_weight_sf=weights.projection_sf,
            attention_projection_workspace_data=buffers.projection_data,
            attention_projection_workspace_scale=buffers.projection_scale,
            attention_projection_grid_epoch=buffers.projection_grid_epoch,
            attention_projection_special_partial=buffers.projection_special_partial,
            attention_projection_special_epochs=buffers.projection_special_epochs,
            attention_projection_positions=self.positions,
            attention_projection_slot_mapping=self.slot_mapping,
            attention_projection_q_norm_weight=weights.q_norm,
            attention_projection_k_norm_weight=weights.k_norm,
            attention_projection_qi_norm_weight=weights.qi_norm,
            attention_projection_ki_norm_weight=weights.ki_norm,
            attention_projection_cos_sin_cache=self.cos_sin_cache,
            attention_projection_input_norm_eps=config.input_norm_eps,
            attention_projection_post_norm_eps=config.head_norm_eps,
            attention_projection_ki_dequant_scale=config.ki_dequant_scale,
            router_weight_gamma_prepacked=True,
            logical_q_len=self.q_len,
            wait_timeout_s=config.wait_timeout_s,
            out=buffers.output,
            out_sf=buffers.output_scale,
            sm_scale=config.sm_scale,
            k_scale=config.k_dequant_scale,
            v_scale=config.v_dequant_scale,
            rms_eps=config.post_attention_norm_eps,
            **runner._moe_arguments,
            **self.scratch,
        )
        return workspace.next_hidden[-self.q_len :]
