"""Standalone Attention kernel API."""

import torch

from inference.high_tps.msa_v1.attention.plan import BatchPlanInfo
from inference.high_tps.msa_v1.common.backend import _get_cpp

MAX_BATCH = 32


def create_attention_plan(
    qo_segment_lens: torch.Tensor,
    kv_segment_lens: torch.Tensor,
    *,
    topk: int = 16,
    device=None,
):
    device_int = None
    if device is not None:
        device_int = (
            torch.device(device).index if not isinstance(device, int) else device
        )

    return _get_cpp()._m3_decode_plan(
        qo_segment_lens,
        kv_segment_lens,
        topk=topk,
        device=device_int,
    )


def create_batch_attention_plan(kv_segment_lens: torch.Tensor, *, device=None) -> BatchPlanInfo:
    """Per-request KV lengths of a ``B``-request call (``mega`` and ``composed``; ``1 <= B <= 32``).

    The returned plan holds a device int32 copy that every call reads, so the lengths may be
    updated in place between Graph replays.
    """
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("plan creation is not allowed during capture")
    if not isinstance(kv_segment_lens, torch.Tensor) or kv_segment_lens.dim() != 1:
        raise ValueError("kv_segment_lens must be a 1-D tensor of per-request KV lengths")
    if not 1 <= kv_segment_lens.numel() <= MAX_BATCH:
        raise ValueError(f"a batched Attention call serves 1..{MAX_BATCH} requests")
    if kv_segment_lens.is_floating_point() or kv_segment_lens.is_complex():
        raise ValueError("kv_segment_lens must hold integers")
    if int(kv_segment_lens.min().item()) < 8:
        raise ValueError("every request needs a KV length of at least 8 (its 8 physical rows)")
    if device is None:
        device = kv_segment_lens.device if kv_segment_lens.is_cuda else torch.cuda.current_device()
    index = device if isinstance(device, int) else torch.device(device).index
    index = torch.cuda.current_device() if index is None else index
    lens = kv_segment_lens.to(device=torch.device("cuda", index), dtype=torch.int32)
    return BatchPlanInfo(kv_segment_lens=lens.clone())
