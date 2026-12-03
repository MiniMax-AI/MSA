"""Public sparse attention forward entry point."""

from __future__ import annotations

from typing import Optional

import torch

from msa_v2.attention.interface import (
    sparse_attn_fp8_varlen_func,
    sparse_attn_varlen_func,
)


def forward(
    q: torch.Tensor,
    kv: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_kv: torch.Tensor,
    topk_length: torch.Tensor,
    fragment_indices: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    return_lse: bool = False,
    ignore_local_block: bool = False,
) -> (
    torch.Tensor
    | tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Run causal varlen attention for Dqk=256, Dv=192, Hq/Hkv=128/1.

    BF16 q/kv runs the training-capable path; float8_e4m3fn q/kv runs the
    FP8 prefill path (BF16 out, optional FP32 LSE, any batch size).
    ``ignore_local_block=True`` (requires ``return_lse=True``) returns
    ``(out, lse, nonlocal_lse)``. The additional FP32 ``[Tq, Hq]``
    natural-log LSE excludes each query's current 16-token block from the
    selected top-k set; empty sets yield ``-inf``. Both LSE outputs are
    non-differentiable. The attention output and backward use the full set.
    """

    if q.dtype == torch.float8_e4m3fn:
        return sparse_attn_fp8_varlen_func(
            q,
            kv,
            topk_indices,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_kv,
            fragment_indices=fragment_indices,
            topK_length=topk_length,
            sparse_block_size=16,
            softmax_scale=softmax_scale,
            return_lse=return_lse,
            head_dim_v=192,
            ignore_local_block=ignore_local_block,
        )

    return sparse_attn_varlen_func(
        q,
        kv,
        topk_indices,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_kv,
        fragment_indices=fragment_indices,
        topK_length=topk_length,
        sparse_block_size=16,
        softmax_scale=softmax_scale,
        return_lse=return_lse,
        head_dim_v=192,
        deterministic=False,
        ignore_local_block=ignore_local_block,
    )


__all__ = ["forward"]
