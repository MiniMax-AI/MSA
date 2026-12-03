"""Public sparse attention backward entry point."""

from __future__ import annotations

from typing import Optional

import torch

from msa_v2.attention.interface import sparse_attn_varlen_bwd_func


def backward(
    q: torch.Tensor,
    kv: torch.Tensor,
    dout: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_kv: torch.Tensor,
    topk_length: torch.Tensor,
    fragment_indices: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    dkv_accum: Optional[torch.Tensor] = None,
    max_seqlen_kv: Optional[int] = None,
    deterministic: bool = False,
    sparse_attn_p_mode: str = "",
    q_fp8: Optional[torch.Tensor] = None,
    kv_fp8: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run causal varlen backward for Dqk=256, Dv=192, Hq/Hkv=128/1.

    ``sparse_attn_p_mode="fp8"`` applies identity-STE probability QAT for
    the native FP8 forward. The differentiable Q/KV inputs are BF16 QDQ
    tensors; ``q_fp8`` and ``kv_fp8`` must be the exact E4M3 forward payloads.
    Deterministic mode orders dKV accumulation by global query index, including
    across contiguous fragments that share the same physical K prefix.
    """

    return sparse_attn_varlen_bwd_func(
        q,
        kv,
        dout,
        out,
        lse,
        topk_indices,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_kv,
        fragment_indices=fragment_indices,
        topK_length=topk_length,
        sparse_block_size=16,
        softmax_scale=softmax_scale,
        dkv_accum=dkv_accum,
        max_seqlen_k=max_seqlen_kv,
        deterministic=deterministic,
        sparse_attn_p_mode=sparse_attn_p_mode,
        q_fp8=q_fp8,
        kv_fp8=kv_fp8,
    )


__all__ = ["backward"]
