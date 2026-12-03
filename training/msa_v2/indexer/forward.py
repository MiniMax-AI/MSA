"""Public MSA indexer forward entry point."""

from __future__ import annotations

from typing import Optional

import torch

from msa_v2.indexer.interface import (
    IndexerForwardWorkspace,
    IndexerSchedule,
    indexer_gemm_topk,
)


def forward(
    qi: torch.Tensor,
    ki: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_kv: torch.Tensor,
    cu_seqlens_ki: Optional[torch.Tensor] = None,
    max_seqlen_q: int,
    max_seqlen_kv: int,
    sm_scale: float,
    fragment_indices: Optional[torch.Tensor] = None,
    schedule: Optional[IndexerSchedule] = None,
    score_capacity: Optional[int] = None,
    workspace: Optional[IndexerForwardWorkspace] = None,
    deterministic: bool = False,
    use_fp16_score: bool = False,
    ignore_local_block: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute indexer scores, selected blocks, and LSE statistics.

    With ``cu_seqlens_ki``, KI stores four compact centers per logical block16.
    Without it, KI stores one key per original token. ``cu_seqlens_kv`` stays
    in original token coordinates in both modes. Prepare a matching schedule
    before Graph capture and rebuild it whenever length, center-offset,
    or fragment metadata changes.

    Deterministic mode fixes score ties and output index ordering for both
    disjoint varlen inputs and shared-K fragments.
    Set ``use_fp16_score=True`` to store and rank K1 scores as FP16 while
    retaining FP32 accumulation and LSE statistics.
    With ``ignore_local_block=True``, top-k LSE excludes the query block for
    compressed-key KL supervision; attention indices and full LSE are unchanged.
    """

    return indexer_gemm_topk(
        qi,
        ki,
        cu_seqlens_q,
        cu_seqlens_kv,
        fragment_indices=fragment_indices,
        schedule=schedule,
        score_capacity=score_capacity,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_kv,
        sm_scale=sm_scale,
        init_blocks=0,
        local_blocks=1,
        causal=True,
        workspace=workspace,
        deterministic=deterministic,
        use_fp16_score=use_fp16_score,
        ignore_local_block=ignore_local_block,
        cu_seqlens_ki=cu_seqlens_ki,
    )


__all__ = ["forward"]
