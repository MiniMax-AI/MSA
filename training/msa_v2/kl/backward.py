"""Public sparse KL backward entry point."""

from __future__ import annotations

from typing import Optional

import torch

from msa_v2.kl.interface import sparse_kl_bwd_cute


def backward(
    q: torch.Tensor,
    k: torch.Tensor,
    lse: torch.Tensor,
    qi: torch.Tensor,
    ki: torch.Tensor,
    lsei: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_length: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_kv: torch.Tensor,
    fragment_indices: Optional[torch.Tensor] = None,
    sm_scale: Optional[float] = None,
    sm_scale_i: Optional[float] = None,
    loss_coeff: float = 1.0,
    method: str = "2-k",
    deterministic: bool = False,
    ignore_local_block: bool = False,
    cu_seqlens_ki: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run true-varlen sparse KL backward.

    ``method="2-k"`` uses a temporary workspace for grouped key-gradient
    reduction. ``method="1-k"`` selects the original fused implementation.
    Pass ``cu_seqlens_ki`` for compact Indexer KI. KI and dKI then use
    physical center rows, one per four original tokens. Both methods support
    ``deterministic=True`` with compact KI. Omit ``cu_seqlens_ki`` for
    expanded-token KI, which requires ``method="1-k"`` for determinism.

    Set ``deterministic=True`` to make dQI and dKI bitwise reproducible for
    repeated launches on the same device and software build. Set
    ``ignore_local_block=True`` to exclude each query's current block from
    KL, paired with the nonlocal ``lse`` and ``lsei`` from
    ``attention.forward`` and ``indexer.forward`` with the same option.
    """

    return sparse_kl_bwd_cute(
        q,
        k,
        lse,
        qi,
        ki,
        lsei,
        topk_idx,
        topk_length,
        cu_seqlens_q,
        cu_seqlens_kv,
        sm_scale=sm_scale,
        sm_scale_i=sm_scale_i,
        loss_coeff=loss_coeff,
        method=method,
        deterministic=deterministic,
        fragment_indices=fragment_indices,
        ignore_local_block=ignore_local_block,
        cu_seqlens_ki=cu_seqlens_ki,
    )


__all__ = ["backward"]
