"""MegaAttention kernel entry point (deprecated backend "mega_v0")."""

import math

import torch

from inference.high_tps.msa_v1.common.communication import Tp4AllReduceWorkspace
from inference.high_tps.msa_v1.deprecated.common.backend import _get_cpp


def m3_decode_mega_atten(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    plan_info,
    *,
    kv_indices: torch.Tensor,
    k_scale_tensor: torch.Tensor,
    v_scale_tensor: torch.Tensor,
    output_projection_weight: torch.Tensor,
    output_projection_weight_sf: torch.Tensor,
    tp_workspace: Tp4AllReduceWorkspace,
    residual_in: torch.Tensor,
    rms_weight: torch.Tensor,
    indexer_q: torch.Tensor,
    indexer_k: torch.Tensor,
    indexer_k_scale: torch.Tensor,
    indexer_page_table: torch.Tensor,
    attention_projection_input_norm_weight: torch.Tensor,
    attention_projection_weight: torch.Tensor,
    attention_projection_weight_sf: torch.Tensor,
    attention_projection_workspace_data: torch.Tensor,
    attention_projection_workspace_scale: torch.Tensor,
    attention_projection_grid_epoch: torch.Tensor,
    attention_projection_special_partial: torch.Tensor,
    attention_projection_special_epochs: torch.Tensor,
    attention_projection_positions: torch.Tensor,
    attention_projection_slot_mapping: torch.Tensor,
    attention_projection_q_norm_weight: torch.Tensor,
    attention_projection_k_norm_weight: torch.Tensor,
    attention_projection_qi_norm_weight: torch.Tensor,
    attention_projection_ki_norm_weight: torch.Tensor,
    attention_projection_cos_sin_cache: torch.Tensor,
    attention_residual: torch.Tensor | None = None,
    post_attention_norm: torch.Tensor | None = None,
    kv_block_indexes: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    out_sf: torch.Tensor | None = None,
    topk: int = 16,
    sm_scale: float | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    o_scale: float | None = None,
    rms_eps: float = 1e-6,
    attention_projection_input_norm_eps: float = 0.0,
    attention_projection_post_norm_eps: float = 0.0,
    attention_projection_ki_dequant_scale: float = 1.0,
    wait_timeout_s: float = 0.0,
    enable_placement: bool = False,
):
    """Run Projection, Indexer, Attention, OProj, and post-attention norm.

    ``wait_timeout_s`` has the meaning documented in
    :func:`inference.high_tps.msa_v1.deprecated.layer_tp4_mega.api.m3_decode_megakernel`.
    ``enable_placement=False`` requires canonical hardware cluster placement;
    enable it to adapt to non-canonical placement. The mode is fixed at capture.
    """

    if not isinstance(tp_workspace, Tp4AllReduceWorkspace):
        raise TypeError("tp_workspace must be a Tp4AllReduceWorkspace")
    if not tp_workspace.ready:
        raise RuntimeError("tp_workspace is not ready")
    if tp_workspace.device != q.device.index:
        raise ValueError("tp_workspace and q must use the same CUDA device")
    if tp_workspace.size < 562688:
        raise ValueError("MegaAttention requires at least 562688 workspace bytes")
    if topk != 16:
        raise ValueError(f"m3_decode_mega_atten requires topK=16, got {topk}")
    if not math.isfinite(wait_timeout_s) or wait_timeout_s < 0 or wait_timeout_s * 1e9 >= 2**63:
        raise ValueError("wait_timeout_s must be finite, non-negative and fit int64 nanoseconds")
    if type(enable_placement) is not bool:
        raise TypeError("enable_placement must be a bool")
    if torch.cuda.is_current_stream_capturing() and (
        attention_residual is None
        or post_attention_norm is None
        or out is None
        or out_sf is None
    ):
        raise RuntimeError(
            "all MegaAtten outputs must be allocated before CUDA Graph capture"
        )
    hidden_shape = (residual_in.shape[0], residual_in.shape[1])
    if attention_residual is None:
        attention_residual = torch.empty(
            hidden_shape, dtype=torch.bfloat16, device=residual_in.device
        )
    if post_attention_norm is None:
        post_attention_norm = torch.empty(
            hidden_shape, dtype=torch.bfloat16, device=residual_in.device
        )
    return _get_cpp().m3_decode_mega_atten(
        q,
        k,
        v,
        plan_info,
        kv_indices=kv_indices,
        kv_block_indexes=kv_block_indexes,
        k_scale_tensor=k_scale_tensor.view(torch.uint8),
        v_scale_tensor=v_scale_tensor.view(torch.uint8),
        output_projection_weight=output_projection_weight,
        output_projection_weight_sf=output_projection_weight_sf,
        tp_unicast_ptr=tp_workspace.unicast_ptr,
        tp_multicast_ptr=tp_workspace.multicast_ptr,
        tp_rank=tp_workspace.rank,
        residual_in=residual_in,
        attention_residual=attention_residual,
        post_attention_norm=post_attention_norm,
        rms_weight=rms_weight,
        indexer_q=indexer_q,
        indexer_k=indexer_k,
        indexer_k_scale=indexer_k_scale,
        indexer_page_table=indexer_page_table,
        attention_projection_input_norm_weight=attention_projection_input_norm_weight,
        attention_projection_weight=attention_projection_weight,
        attention_projection_weight_sf=attention_projection_weight_sf,
        attention_projection_workspace_data=attention_projection_workspace_data,
        attention_projection_workspace_scale=attention_projection_workspace_scale,
        attention_projection_grid_epoch=attention_projection_grid_epoch,
        attention_projection_special_partial=attention_projection_special_partial,
        attention_projection_special_epochs=attention_projection_special_epochs,
        attention_projection_positions=attention_projection_positions,
        attention_projection_slot_mapping=attention_projection_slot_mapping,
        attention_projection_q_norm_weight=attention_projection_q_norm_weight,
        attention_projection_k_norm_weight=attention_projection_k_norm_weight,
        attention_projection_qi_norm_weight=attention_projection_qi_norm_weight,
        attention_projection_ki_norm_weight=attention_projection_ki_norm_weight,
        attention_projection_cos_sin_cache=attention_projection_cos_sin_cache,
        attention_projection_input_norm_eps=float(attention_projection_input_norm_eps),
        attention_projection_post_norm_eps=float(attention_projection_post_norm_eps),
        attention_projection_ki_dequant_scale=float(
            attention_projection_ki_dequant_scale
        ),
        topk=topk,
        out=out,
        out_sf=out_sf,
        sm_scale=sm_scale,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        o_scale=o_scale,
        rms_eps=rms_eps,
        wait_timeout_ns=math.ceil(wait_timeout_s * 1e9),
        enable_placement=enable_placement,
    )
