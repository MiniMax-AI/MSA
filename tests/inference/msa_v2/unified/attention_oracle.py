"""FP64 sparse attention oracle for any batch, query and KV layout.

For row ``r`` (request ``b``, position ``pos``) the oracle attends over the
tokens of TopK slots ``[0, topk_length[r])``, each block contributing its tokens
``<= pos``. QK, softmax and PV run in FP64 from the dequantized cache values
(Q8KV8: the stored E4M3; Q8KV4: the NVFP4 dequant contract), with
``V = KV[..., 64:256]``. Rows without a live token are exact zeros.

The oracle reads tokens only through a reader ``(request, position) -> FP32
[..., 256]``: :func:`paged_reader` resolves logical positions through the page
table and the cache's own strides, :func:`flat_reader` through ``cu_seqlens_k``.
Neither touches kernel helpers or planned metadata.
"""

from __future__ import annotations

import math

import torch

from tests.inference.msa_v2.attention.q8kv8.gqa128.decode_utils import assert_tp1_decode_close
from tests.inference.msa_v2.unified.caches import AttentionCache, dequantize_nvfp4
from tests.inference.msa_v2.unified.metadata import (
    BLOCK_SIZE,
    PAGE_SIZE,
    TOPK_CAPACITY,
    StepMetadata,
)

DEFAULT_SM_SCALE = 1.0 / 16.0
HEAD_DIM_V = 192
VALUE_OFFSET = 64
# Same thresholds as the numerical-stress gate of today's kernels: a candidate
# whose error vs the oracle grows past these factors of the baseline's fails.
RMSE_SLACK = 1.10
RMSE_FLOOR = 1e-6
MAX_ABS_SLACK = 1.5
MAX_ABS_FLOOR = 1e-4


def paged_reader(step: StepMetadata, cache: AttentionCache):
    """Read logical tokens through ``step.page_table`` and the cache views."""

    table = step.page_table.long()

    def read(request: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
        page = table[request, position // PAGE_SIZE]
        return cache.tokens(page, position % PAGE_SIZE)

    return read


def flat_reader(step: StepMetadata, kv: torch.Tensor, kv_scale: torch.Tensor | None = None):
    """Read logical tokens of flat ``[total_k, 1, D]`` caches through ``cu_seqlens_k``."""

    starts = step.cu_seqlens_k.long()
    kv = kv.flatten(1)
    kv_scale = None if kv_scale is None else kv_scale.flatten(1)

    def read(request: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
        token = starts[request] + position
        if kv_scale is None:
            return kv[token].float()
        return dequantize_nvfp4(kv[token], kv_scale[token])

    return read


def attention_reference(
    q: torch.Tensor,
    read_tokens,
    topk_indices: torch.Tensor,
    topk_length: torch.Tensor,
    step: StepMetadata,
    *,
    sm_scale: float = DEFAULT_SM_SCALE,
    rows_per_chunk: int = 16,
    out_dtype: torch.dtype = torch.float32,
    return_lse: bool = False,
):
    """Return the FP64-computed output ``[R, H, 192]`` (stored as ``out_dtype``).

    With ``return_lse`` also returns the natural-log LSE ``[R, H]`` of the
    scaled scores (``-inf`` for rows without a live token).
    """

    total, heads = q.shape[0], q.shape[1]
    device = q.device
    out = torch.zeros((total, heads, HEAD_DIM_V), dtype=out_dtype, device=device)
    lse = torch.full((total, heads), -math.inf, dtype=torch.float64, device=device)
    offsets = torch.arange(BLOCK_SIZE, device=device)
    slots = torch.arange(TOPK_CAPACITY, device=device)
    for start in range(0, total, rows_per_chunk):
        stop = min(total, start + rows_per_chunk)
        request = step.rows.request[start:stop].long()
        limit = step.rows.position[start:stop].long()
        positions = (topk_indices[0, start:stop].long()[..., None] * BLOCK_SIZE + offsets).flatten(1)
        live = (slots[None, :] < topk_length[0, start:stop, None]).repeat_interleave(BLOCK_SIZE, -1)
        valid = live & (positions >= 0) & (positions <= limit[:, None])
        safe = torch.minimum(positions.clamp(min=0), limit[:, None])
        keys = read_tokens(request[:, None].expand_as(safe), safe).double()
        scores = torch.einsum("nhd,ntd->nht", q[start:stop].double(), keys) * sm_scale
        scores.masked_fill_(~valid[:, None, :], -math.inf)
        empty = ~valid.any(-1)
        scores[empty] = 0.0
        if return_lse:
            row_lse = torch.logsumexp(scores, dim=-1)
            row_lse[empty] = -math.inf
            lse[start:stop] = row_lse
        probabilities = torch.softmax(scores, dim=-1)
        probabilities[empty] = 0.0
        out[start:stop] = torch.einsum("nht,ntv->nhv", probabilities, keys[..., VALUE_OFFSET:]).to(out_dtype)
    return (out, lse) if return_lse else out


def attention_error(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    """Error metrics of a BF16 output against the oracle (full tensors)."""

    if actual.shape != expected.shape:
        raise AssertionError(f"output shape {tuple(actual.shape)} != oracle {tuple(expected.shape)}")
    a = actual.double().flatten()
    b = expected.double().flatten()
    delta = a - b
    if a.numel() == 0:
        return dict(max_abs=0.0, rmse=0.0, rel_rmse=0.0, mean_abs=0.0, large_rate=0.0, cosine=1.0, finite=True)
    norm_a, norm_b = a.square().sum(), b.square().sum()
    rms_b = b.square().mean().sqrt().item()
    rmse = delta.square().mean().sqrt().item()
    return dict(
        max_abs=delta.abs().max().item(),
        rmse=rmse,
        rel_rmse=rmse / rms_b if rms_b > 0 else float(rmse > 0),
        mean_abs=delta.abs().mean().item(),
        large_rate=(delta.abs() > 1.0 / 64.0).double().mean().item(),
        cosine=(a @ b / (norm_a * norm_b).sqrt()).item() if norm_a > 0 and norm_b > 0 else float(torch.equal(a, b)),
        finite=bool(torch.isfinite(actual.float()).all()),
    )


def assert_attention_close(actual: torch.Tensor, expected: torch.Tensor, *, context: str = "") -> dict:
    """Apply the TP1 attention acceptance gate; return the error metrics.

    The gate is the one today's TP1 decode tests use: elementwise
    ``atol=0.125, rtol=0.0625``, mean |error| <= 4e-3, fraction of |error| >
    1/64 <= 1.25%, finite output.
    """

    metrics = attention_error(actual, expected)
    try:
        assert_tp1_decode_close(actual, expected.float())
    except AssertionError as error:
        raise AssertionError(f"{context}: {error} ({metrics})") from None
    return metrics


def assert_empty_rows_zero(actual: torch.Tensor, topk_length: torch.Tensor, *, context: str = "") -> int:
    """Rows with ``topk_length == 0`` must hold positive-zero BF16 bits; return their count."""

    empty = topk_length.flatten() == 0
    bits = actual[empty].view(torch.uint16)
    assert torch.equal(bits, torch.zeros_like(bits)), f"{context}: empty rows must be exact zeros"
    return int(empty.sum())


def assert_error_not_worse(candidate: dict, baseline: dict, *, context: str = "") -> None:
    """Candidate error vs the oracle may not exceed the baseline kernel's on the same input."""

    rmse_limit = baseline["rmse"] * RMSE_SLACK + RMSE_FLOOR
    max_limit = baseline["max_abs"] * MAX_ABS_SLACK + MAX_ABS_FLOOR
    assert candidate["finite"], f"{context}: non-finite output"
    assert candidate["rmse"] <= rmse_limit, (
        f"{context}: RMSE {candidate['rmse']:.3e} > {RMSE_SLACK}x baseline {baseline['rmse']:.3e}"
    )
    assert candidate["max_abs"] <= max_limit, (
        f"{context}: max |error| {candidate['max_abs']:.3e} > {MAX_ABS_SLACK}x baseline {baseline['max_abs']:.3e}"
    )


__all__ = [
    "DEFAULT_SM_SCALE",
    "assert_attention_close",
    "assert_empty_rows_zero",
    "assert_error_not_worse",
    "attention_error",
    "attention_reference",
    "flat_reader",
    "paged_reader",
]
