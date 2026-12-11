"""Single-kernel Attention and MoE execution."""

import math

import torch

from inference.high_tps.msa_v1.deprecated.common.backend import _get_cpp
from inference.high_tps.msa_v1.common.communication import Tp4AllReduceWorkspace
from inference.high_tps.msa_v1.common.paged_cache import validate_paged_cache


def prepack_router_weight_gamma(
    router_weight: torch.Tensor, rms_weight: torch.Tensor
) -> torch.Tensor:
    """Fold ``1 + rms_weight`` into FP32 Router weights before decode."""

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "Router weight prepack is not allowed during CUDA Graph capture"
        )
    if (
        router_weight.dtype != torch.float32
        or router_weight.ndim != 2
        or tuple(router_weight.shape) != (128, 6144)
        or not router_weight.is_contiguous()
    ):
        raise ValueError("router_weight must be contiguous FP32 [128, 6144]")
    if (
        rms_weight.dtype != torch.bfloat16
        or rms_weight.ndim != 1
        or rms_weight.numel() != 6144
        or not rms_weight.is_contiguous()
    ):
        raise ValueError("rms_weight must be contiguous BF16 [6144]")
    if router_weight.device != rms_weight.device:
        raise ValueError("router_weight and rms_weight must be on the same device")
    return (router_weight * (1.0 + rms_weight.float()).unsqueeze(0)).contiguous()


def m3_decode_megakernel(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    plan_info,
    *,
    topk: int = 16,
    kv_indices: torch.Tensor,
    kv_block_indexes: torch.Tensor | None = None,
    k_scale_tensor: torch.Tensor,
    v_scale_tensor: torch.Tensor,
    output_projection_weight: torch.Tensor,
    output_projection_weight_sf: torch.Tensor,
    tp_workspace: Tp4AllReduceWorkspace,
    residual_in: torch.Tensor,
    rms_weight: torch.Tensor,
    shared_activation: torch.Tensor,
    shared_activation_sf: torch.Tensor,
    router_weight: torch.Tensor,
    router_correction_bias: torch.Tensor,
    shared_fc1_weight: torch.Tensor,
    shared_fc1_weight_sf: torch.Tensor,
    shared_mid: torch.Tensor,
    shared_fc2_weight: torch.Tensor,
    shared_fc2_weight_sf: torch.Tensor,
    residual_out: torch.Tensor | None = None,
    router_topk_indices: torch.Tensor | None = None,
    router_topk_weights: torch.Tensor | None = None,
    routed_active_expert_count: torch.Tensor,
    routed_route_count: torch.Tensor,
    routed_active_expert_ids: torch.Tensor,
    routed_expert_route_offsets: torch.Tensor,
    routed_route_token_ids: torch.Tensor,
    routed_route_topk_ids: torch.Tensor,
    routed_route_expert_ids: torch.Tensor,
    routed_route_active_slots: torch.Tensor,
    routed_route_scales: torch.Tensor,
    routed_activation: torch.Tensor,
    routed_activation_sf: torch.Tensor,
    routed_fc1_weight: torch.Tensor,
    routed_fc1_weight_sf: torch.Tensor,
    routed_fc1_alpha: torch.Tensor,
    routed_mid: torch.Tensor,
    routed_mid_sf: torch.Tensor,
    routed_fc2_weight: torch.Tensor,
    routed_fc2_weight_sf: torch.Tensor,
    routed_fc2_alpha: torch.Tensor,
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
    attention_projection_input_norm_eps: float = 0.0,
    attention_projection_post_norm_eps: float = 0.0,
    attention_projection_ki_dequant_scale: float = 1.0,
    router_weight_gamma_prepacked: bool = True,
    out=None,
    out_sf=None,
    sm_scale: float | None = None,
    q_scale: float | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    o_scale: float | None = None,
    rms_eps: float = 1e-6,
    logical_q_len: int = 8,
    wait_timeout_s: float = 0.0,
):
    """Run the M3 attention, Router, MoE, and TP4 decode path in one kernel.

    By default, ``router_weight`` must be produced by
    :func:`prepack_router_weight_gamma` with the same RMS weight. Pass
    ``router_weight_gamma_prepacked=False`` only for the raw-checkpoint baseline.

    ``shared_activation`` is contiguous E4M3 ``[8, 6144]``. Its
    ``shared_activation_sf`` contains exactly 24,576 E8M0 bytes in the
    ``SWIZZLED_128x4`` layout consumed by ``SharedFc12Mxfp8``.

    The production kernel always executes Shared FC1/FC2 and Routed FC1/FC2.
    ``routed_activation`` stores one token-major
    NVFP4 copy with 24,576 bytes. ``routed_activation_sf`` stores one
    token-major 3,072-byte scale copy.

    The returned ``residual_out`` aliases ``tp_workspace.next_hidden`` so the
    replicated reduction on each TP rank uniquely writes that rank's local
    ``next_hidden``.

    The production path always fuses Attention Projection and Indexer and uses
    sparse attention with ``topk=16``.

    ``logical_q_len`` selects the last 1..8 valid rows of the physical eight-row
    input. Routes from leading padded rows are excluded from MoE scheduling.

    ``k``, ``v``, ``k_scale_tensor``, ``v_scale_tensor``, ``indexer_k``, and
    ``indexer_k_scale`` follow the page-strided cache contract documented in
    :func:`validate_paged_cache`; the kernel writes the new rows selected by
    ``attention_projection_slot_mapping`` (slot = page * 128 + row) in place and
    never touches bytes between pages.

    ``wait_timeout_s`` > 0 bounds every wait on another CTA or TP rank: a wait
    still pending that many seconds after its block started prints
    ``M3_DECODE_WAIT_DEADLINE`` and traps, so a lost peer fails the launch
    (``cudaErrorLaunchFailure``) instead of spinning forever. It selects a
    separately compiled diagnostic variant. ``0``
    (default) disables the bound and uses the default variant.
    """

    if topk != 16:
        raise ValueError(f"m3_decode_megakernel requires attention topK=16, got {topk}")
    if not 1 <= logical_q_len <= 8:
        raise ValueError("logical_q_len must be in [1, 8]")
    if not math.isfinite(wait_timeout_s) or not 0 <= wait_timeout_s < (2**63 / 1e9):
        raise ValueError("wait_timeout_s must be finite, non-negative and fit int64 nanoseconds")
    indexer_operands = (
        indexer_q,
        indexer_k,
        indexer_k_scale,
        indexer_page_table,
    )
    if any(value is None for value in indexer_operands):
        raise ValueError(
            "indexer_q, indexer_k, indexer_k_scale, and indexer_page_table are required"
        )
    validate_paged_cache(
        k, v, k_scale_tensor, v_scale_tensor, indexer_k, indexer_k_scale
    )
    attention_projection_operands = (
        attention_projection_input_norm_weight,
        attention_projection_weight,
        attention_projection_weight_sf,
        attention_projection_workspace_data,
        attention_projection_workspace_scale,
        attention_projection_grid_epoch,
        attention_projection_special_partial,
        attention_projection_special_epochs,
        attention_projection_positions,
        attention_projection_slot_mapping,
        attention_projection_q_norm_weight,
        attention_projection_k_norm_weight,
        attention_projection_qi_norm_weight,
        attention_projection_ki_norm_weight,
        attention_projection_cos_sin_cache,
    )
    if any(value is None for value in attention_projection_operands):
        raise ValueError("all Attention Projection operands are required")
    if (
        shared_activation.dtype != torch.float8_e4m3fn
        or shared_activation.ndim != 2
        or tuple(shared_activation.shape) != (8, 6144)
        or not shared_activation.is_contiguous()
    ):
        raise ValueError("shared_activation must be contiguous E4M3 [8, 6144]")
    if (
        shared_activation_sf.dtype != torch.uint8
        or shared_activation_sf.numel() != 128 * (6144 // 32)
        or not shared_activation_sf.is_contiguous()
    ):
        raise ValueError(
            "shared_activation_sf must contain exactly 24576 contiguous uint8 bytes"
        )
    if shared_activation.device != q.device or shared_activation_sf.device != q.device:
        raise ValueError("Shared activation outputs and q must use the same device")
    if not isinstance(tp_workspace, Tp4AllReduceWorkspace):
        raise TypeError("tp_workspace must be a Tp4AllReduceWorkspace")
    if not tp_workspace.ready:
        raise RuntimeError("tp_workspace is not ready")
    if tp_workspace.size < 561408:
        raise ValueError(
            "fused Indexer requires a TP4 workspace of at least 561408 bytes"
        )
    if tp_workspace.device != q.device.index:
        raise ValueError("tp_workspace and q must be on the same CUDA device")
    workspace_output = tp_workspace.next_hidden
    if residual_out is None:
        residual_out = workspace_output
    elif residual_out.data_ptr() != workspace_output.data_ptr():
        raise ValueError("residual_out must alias tp_workspace.next_hidden")
    if torch.cuda.is_current_stream_capturing() and (
        out is None
        or out_sf is None
        or router_topk_indices is None
        or router_topk_weights is None
    ):
        raise RuntimeError(
            "out, out_sf, router_topk_indices, and "
            "router_topk_weights must be allocated before CUDA Graph capture"
        )
    token_count = residual_in.shape[0]
    if router_topk_indices is None:
        router_topk_indices = torch.empty(
            (token_count, 4), dtype=torch.int32, device=residual_in.device
        )
    if router_topk_weights is None:
        router_topk_weights = torch.empty(
            (token_count, 4), dtype=torch.float32, device=residual_in.device
        )
    return _get_cpp().m3_decode_megakernel(
        q,
        k,
        v,
        plan_info,
        topk=topk,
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
        residual_out=residual_out,
        rms_weight=rms_weight,
        shared_activation=shared_activation,
        shared_activation_sf=shared_activation_sf,
        shared_fc1_weight=shared_fc1_weight,
        shared_fc1_weight_sf=shared_fc1_weight_sf,
        shared_mid=shared_mid,
        shared_fc2_weight=shared_fc2_weight,
        shared_fc2_weight_sf=shared_fc2_weight_sf,
        router_weight=router_weight,
        router_correction_bias=router_correction_bias,
        router_topk_indices=router_topk_indices,
        router_topk_weights=router_topk_weights,
        routed_active_expert_count=routed_active_expert_count,
        routed_route_count=routed_route_count,
        routed_active_expert_ids=routed_active_expert_ids,
        routed_expert_route_offsets=routed_expert_route_offsets,
        routed_route_token_ids=routed_route_token_ids,
        routed_route_topk_ids=routed_route_topk_ids,
        routed_route_expert_ids=routed_route_expert_ids,
        routed_route_active_slots=routed_route_active_slots,
        routed_route_scales=routed_route_scales,
        routed_activation=routed_activation,
        routed_activation_sf=routed_activation_sf,
        routed_fc1_weight=routed_fc1_weight,
        routed_fc1_weight_sf=routed_fc1_weight_sf,
        routed_fc1_alpha=routed_fc1_alpha,
        routed_mid=routed_mid,
        routed_mid_sf=routed_mid_sf,
        routed_fc2_weight=routed_fc2_weight,
        routed_fc2_weight_sf=routed_fc2_weight_sf,
        routed_fc2_alpha=routed_fc2_alpha,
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
        router_weight_gamma_prepacked=bool(router_weight_gamma_prepacked),
        logical_q_len=logical_q_len,
        wait_timeout_ns=math.ceil(wait_timeout_s * 1e9),
        out=out,
        out_sf=out_sf,
        sm_scale=sm_scale,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        o_scale=o_scale,
        rms_eps=rms_eps,
    )
