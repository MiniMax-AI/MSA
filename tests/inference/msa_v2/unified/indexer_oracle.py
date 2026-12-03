"""Indexer oracle: block scores through the page table and exact top-128 selection.

Score of logical block ``blk`` for row ``r`` of request ``b``: the maximum over
16 index heads and the block's 4 centers of ``q . c * sm_scale * log2(e)``
(center ``c`` of ``blk`` lives at page ``page_table[b][blk // 8]``, row
``(blk % 8) * 4 + c``). Q8KV4 (E4M3 index Q): the E4M3 Q values and the
NVFP4-dequantized centers re-rounded to E4M3. Q4KV4 (BF16 index Q, quantized
inside the op): Q quantized to NVFP4 as sglang quantizes it and the exact NVFP4
center values, the operands of the block-scaled FP4 MMA. Scores are FP32
(TF32 off), the kernels' accumulation precision; :func:`fp64_score_deviation`
recomputes sampled rows in FP64 to bound the FP32 oracle's own error.

Selection of row ``r`` with ``V`` visible blocks: the forced blocks
``[0, init_blocks)`` and ``[V - local_blocks, V - 1)`` (sglang's, which it
scores ``+inf``), the frontier ``V - 1``, and the exact top of the other blocks of
``[0, V - 1)`` by score up to ``min(V, 128)`` in all, ties to the lower block
id; ascending, -1 padded; ``topk_length = min(V, 128)``. The defaults
``init_blocks=0, local_blocks=1`` force only the frontier.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from tests.inference.msa_v2.attention.correctness import fp32_matmul
from tests.inference.msa_v2.unified.caches import (
    CENTERS_PER_BLOCK,
    INDEX_ROWS_PER_PAGE,
    IndexCache,
    index_q_nvfp4_values,
)
from tests.inference.msa_v2.unified.metadata import BLOCK_SIZE, TOPK_CAPACITY, StepMetadata

DEFAULT_SM_SCALE = 128**-0.5
LOG2_E = math.log2(math.e)
SCORE_ATOL = 1e-4
SCORE_RTOL = 1e-4
FP64_ATOL = 1e-5
FP64_RTOL = 1e-5
INVALID_SCORE = -1.0e30
_SCORE_BUDGET_BYTES = 1 << 29


def score_stride(max_kv_len: int) -> int:
    """Row stride of the score surface: blocks of ``max_kv_len`` rounded up to 32."""

    return ((max_kv_len + BLOCK_SIZE - 1) // BLOCK_SIZE + 31) // 32 * 32


@dataclass(frozen=True)
class IndexerReference:
    scores: torch.Tensor
    visible_blocks: torch.Tensor
    topk_indices: torch.Tensor
    topk_length: torch.Tensor
    init_blocks: int = 0
    local_blocks: int = 1


def forced_blocks(
    visible_blocks: torch.Tensor, width: int, *, init_blocks: int = 0, local_blocks: int = 1
) -> torch.Tensor:
    """``[R, width]`` mask of each row's forced competitor blocks: ``[0, init_blocks)`` and
    ``[V - local_blocks, V - 1)`` within ``[0, V - 1)`` (the frontier ``V - 1`` is always selected)."""

    columns = torch.arange(width, device=visible_blocks.device)[None, :]
    frontier = visible_blocks.long()[:, None] - 1
    forced = (columns < init_blocks) | (columns >= frontier + 1 - local_blocks)
    return forced & (columns < frontier)


def _request_centers(
    cache: IndexCache, step: StepMetadata, request: int, blocks: int, *, exact: bool = False
) -> torch.Tensor:
    pages = (blocks * CENTERS_PER_BLOCK + INDEX_ROWS_PER_PAGE - 1) // INDEX_ROWS_PER_PAGE
    page_ids = step.page_table[request, :pages].long()
    return cache.centers(page_ids, exact=exact).flatten(0, 1)[: blocks * CENTERS_PER_BLOCK]


def is_q4kv4(q: torch.Tensor) -> bool:
    """BF16 index Q selects the Q4KV4 contract; E4M3 the Q8KV4 one."""

    return q.dtype == torch.bfloat16


def _q_values(q: torch.Tensor) -> torch.Tensor:
    return index_q_nvfp4_values(q) if is_q4kv4(q) else q.float()


def _row_scores(q_rows: torch.Tensor, centers: torch.Tensor, sm_scale: float) -> torch.Tensor:
    dot = torch.einsum("rhd,cd->rhc", q_rows, centers)
    best = dot.unflatten(-1, (-1, CENTERS_PER_BLOCK)).amax(-1).amax(1)
    return best * (sm_scale * LOG2_E)


def indexer_scores(
    q: torch.Tensor,
    cache: IndexCache,
    step: StepMetadata,
    *,
    sm_scale: float = DEFAULT_SM_SCALE,
    max_kv_len: int | None = None,
) -> torch.Tensor:
    """FP32 score surface ``[R, score_stride(max_kv_len)]``; slots ``>= V`` are ``-inf``."""

    stride = score_stride(step.max_kv_len if max_kv_len is None else max_kv_len)
    scores = torch.full((step.total_q, stride), -math.inf, dtype=torch.float32, device=q.device)
    visible = step.rows.visible_blocks.long()
    offsets = step.cu_seqlens_q.tolist()
    exact = is_q4kv4(q)
    with fp32_matmul():
        for request, (first, end) in enumerate(zip(offsets, offsets[1:])):
            if first == end:
                continue
            blocks = int(visible[end - 1])
            centers = _request_centers(cache, step, request, blocks, exact=exact)
            chunk = max(1, _SCORE_BUDGET_BYTES // (q.shape[1] * centers.shape[0] * 4))
            for start in range(first, end, chunk):
                stop = min(end, start + chunk)
                rows = _row_scores(_q_values(q[start:stop]), centers, sm_scale)
                columns = torch.arange(blocks, device=q.device)
                rows.masked_fill_(columns[None, :] >= visible[start:stop, None], -math.inf)
                scores[start:stop, :blocks] = rows
    return scores


def fp64_score_deviation(
    scores: torch.Tensor,
    q: torch.Tensor,
    cache: IndexCache,
    step: StepMetadata,
    *,
    sm_scale: float = DEFAULT_SM_SCALE,
    sample_rows: int = 64,
) -> float:
    """Recompute sampled rows in FP64; assert and return the worst relative deviation."""

    total = step.total_q
    if total == 0:
        return 0.0
    picks = sorted({0, total - 1, *torch.linspace(0, total - 1, sample_rows).long().tolist()})
    visible = step.rows.visible_blocks.long()
    worst = 0.0
    for row in picks:
        request = int(step.rows.request[row])
        blocks = int(visible[row]) - 1
        if blocks == 0:
            continue
        # The frontier block is always selected: only competitor scores matter.
        centers = _request_centers(cache, step, request, blocks, exact=is_q4kv4(q)).double()
        exact = _row_scores(_q_values(q[row : row + 1]).double(), centers, sm_scale)[0]
        got = scores[row, :blocks].double()
        deviation = (got - exact).abs()
        bound = FP64_ATOL + FP64_RTOL * exact.abs()
        assert bool((deviation <= bound).all()), f"FP32 oracle row {row} deviates from FP64"
        worst = max(worst, float((deviation / exact.abs().clamp(min=1e-30)).max()))
    return worst


def expected_selection(
    scores: torch.Tensor,
    visible_blocks: torch.Tensor,
    *,
    init_blocks: int = 0,
    local_blocks: int = 1,
    chunk_rows: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact selection of every row from a score surface ``[R, stride]``, forced blocks first.

    Returns ``(topk_indices [1, R, 128], topk_length [1, R])`` int32.
    """

    total, stride = scores.shape
    device = scores.device
    # Surfaces narrower than the selection (capacity < 2032 tokens) are padded:
    # padded slots sit past every frontier and are never taken.
    width = max(stride, TOPK_CAPACITY)
    indices = torch.full((total, TOPK_CAPACITY), -1, dtype=torch.int32, device=device)
    columns = torch.arange(width, device=device)
    slots = torch.arange(TOPK_CAPACITY - 1, device=device)
    for start in range(0, total, chunk_rows):
        stop = min(total, start + chunk_rows)
        frontier = visible_blocks[start:stop].long() - 1
        rows = torch.nn.functional.pad(scores[start:stop].float(), (0, width - stride), value=-math.inf)
        forced = forced_blocks(
            visible_blocks[start:stop], width, init_blocks=init_blocks, local_blocks=local_blocks
        )
        # The forced blocks are taken whatever the scores (an infinite score does not displace them); the
        # others fill the remaining slots by score. Stable sorts keep equal scores in block order (ties go
        # to the lower id), then move the excluded slots (forced, frontier and beyond) behind every
        # candidate, -inf scores included.
        excluded = (columns[None, :] >= frontier[:, None]) | forced
        order = torch.sort(-rows, dim=1, stable=True).indices
        order = order.gather(1, torch.sort(excluded.gather(1, order).to(torch.int8), dim=1, stable=True).indices)
        order = order[:, : TOPK_CAPACITY - 1]
        quota = frontier.clamp(max=TOPK_CAPACITY - 1) - forced.sum(1)
        taken = slots[None, :] < quota[:, None]
        chosen = torch.zeros((stop - start, width + 1), dtype=torch.bool, device=device)
        chosen.scatter_(1, torch.where(taken, order, width), True)
        chosen[:, :width] |= forced
        chosen.scatter_(1, frontier.clamp(min=0)[:, None], (frontier >= 0)[:, None])
        ids = torch.where(chosen[:, :width], columns[None, :], width).sort(dim=1).values[:, :TOPK_CAPACITY]
        indices[start:stop] = ids.masked_fill(ids == width, -1).to(torch.int32)
    lengths = visible_blocks.clamp(max=TOPK_CAPACITY).to(torch.int32)
    return indices.unsqueeze(0), lengths.unsqueeze(0)


def indexer_reference(
    q: torch.Tensor,
    cache: IndexCache,
    step: StepMetadata,
    *,
    sm_scale: float = DEFAULT_SM_SCALE,
    max_kv_len: int | None = None,
    init_blocks: int = 0,
    local_blocks: int = 1,
) -> IndexerReference:
    """Scores (unforced) and the exact selection with the given forced blocks."""

    scores = indexer_scores(q, cache, step, sm_scale=sm_scale, max_kv_len=max_kv_len)
    visible = step.rows.visible_blocks
    indices, lengths = expected_selection(scores, visible, init_blocks=init_blocks, local_blocks=local_blocks)
    return IndexerReference(scores, visible, indices, lengths, init_blocks, local_blocks)


def check_selection_structure(topk_indices, topk_length, visible_blocks) -> None:
    """Lengths, range, ascending order, frontier last and -1 padding of every row."""

    ids = topk_indices.reshape(-1, TOPK_CAPACITY).long()
    lengths = topk_length.flatten().long()
    visible = visible_blocks.long()
    assert torch.equal(lengths, visible.clamp(max=TOPK_CAPACITY)), "topk_length != min(V, 128)"
    slots = torch.arange(TOPK_CAPACITY, device=ids.device)[None, :]
    live = slots < lengths[:, None]
    assert bool((ids[~live] == -1).all()), "padding must be -1"
    assert bool(((ids >= 0) & (ids < visible[:, None]) | ~live).all()), "block outside [0, V)"
    rising = (ids[:, 1:] > ids[:, :-1]) | ~live[:, 1:]
    assert bool(rising.all()), "live prefix must be strictly ascending"
    last = ids.gather(1, (lengths - 1).clamp(min=0)[:, None]).flatten()
    assert torch.equal(last[lengths > 0], (visible - 1)[lengths > 0]), "frontier block must be last"


def check_selection_against_reference(
    topk_indices,
    reference: IndexerReference,
    *,
    atol: float = SCORE_ATOL,
    rtol: float = SCORE_RTOL,
    chunk_rows: int = 1024,
) -> int:
    """Selected sets may differ from the oracle's only within the score tolerance.

    Every forced block is selected. For every row with more than 128 visible
    blocks, the weakest selected unforced history block must not trail the
    strongest unselected competitor by more than the sum of both scores'
    tolerances. Returns the number of rows whose set differs from the
    oracle's exact selection (all within tolerance).
    """

    ids = topk_indices.reshape(-1, TOPK_CAPACITY).long()
    expected = reference.topk_indices.reshape(-1, TOPK_CAPACITY).long()
    visible = reference.visible_blocks.long()
    differing = 0
    for start in range(0, ids.shape[0], chunk_rows):
        stop = min(ids.shape[0], start + chunk_rows)
        rows = slice(start, stop)
        frontier = visible[rows] - 1
        scores = reference.scores[rows]
        columns = torch.arange(scores.shape[1], device=scores.device)
        forced = forced_blocks(
            visible[rows],
            scores.shape[1],
            init_blocks=reference.init_blocks,
            local_blocks=reference.local_blocks,
        )
        competitor = (columns[None, :] < frontier[:, None]) & ~forced
        # Padding (-1) lands in an extra column that is dropped afterwards.
        slot_ids = ids[rows].masked_fill(ids[rows] < 0, scores.shape[1])
        chosen = torch.zeros((stop - start, scores.shape[1] + 1), dtype=torch.bool, device=scores.device)
        chosen.scatter_(1, slot_ids, True)
        chosen = chosen[:, :-1]
        assert bool((chosen | ~forced).all()), "selection misses a forced block"
        history = chosen & competitor
        worst = scores.masked_fill(~history, math.inf).amin(1)
        best_missing = scores.masked_fill(chosen | ~competitor, -math.inf).amax(1)
        compete = visible[rows] > TOPK_CAPACITY
        allowance = 2 * atol + rtol * (worst.abs() + best_missing.abs())
        ok = ~compete | (best_missing <= worst + allowance)
        assert bool(ok.all()), "selection misses a higher-scoring block beyond tolerance"
        differing += int((ids[rows] != expected[rows]).any(1).sum())
    return differing


def check_score_surface(
    own_scores: torch.Tensor,
    reference: IndexerReference,
    *,
    invalid_value: float | None = INVALID_SCORE,
    atol: float = SCORE_ATOL,
    rtol: float = SCORE_RTOL,
) -> dict:
    """Compare a kernel's stored scores with the oracle on competitor slots ``[0, V - 1)``.

    The frontier block ``V - 1`` is always selected, so its score is not part
    of the contract (its centers may not be written yet); forced blocks must
    hold the sentinel (``invalid_value``, FP16 ``-inf``), which ranks them last
    for the selector that emits them itself. FP16 surfaces are compared after
    one widening;
    ``invalid_value`` (if not None) is the exact value required in slots
    ``>= V`` of the stored stride.
    """

    columns = torch.arange(own_scores.shape[1], device=own_scores.device)
    visible_blocks = reference.visible_blocks.long()[:, None]
    visible = columns[None, :] < visible_blocks
    width = min(own_scores.shape[1], reference.scores.shape[1])
    got = own_scores.float()[:, :width]
    want = reference.scores[:, :width]
    forced = forced_blocks(
        reference.visible_blocks, width, init_blocks=reference.init_blocks, local_blocks=reference.local_blocks
    )
    sentinel = INVALID_SCORE if invalid_value is None else invalid_value
    if own_scores.dtype == torch.float16:
        sentinel = -math.inf
    assert bool((got[forced] == sentinel).all()), "forced blocks must hold the sentinel"
    mask = (columns[None, :] < visible_blocks - 1)[:, :width] & ~forced
    error = (got - want).abs()[mask]
    bound = (atol + rtol * want.abs())[mask]
    assert bool(torch.isfinite(got[mask]).all()), "non-finite competitor score"
    assert bool((error <= bound).all()), "competitor score outside tolerance"
    if invalid_value is not None:
        fill = -math.inf if own_scores.dtype == torch.float16 else invalid_value
        assert bool((own_scores[~visible] == fill).all()), "invisible score slots must hold the sentinel"
    return dict(max_abs=float(error.max()) if error.numel() else 0.0, checked=int(mask.sum()))


__all__ = [
    "DEFAULT_SM_SCALE",
    "INVALID_SCORE",
    "IndexerReference",
    "check_score_surface",
    "check_selection_against_reference",
    "check_selection_structure",
    "expected_selection",
    "forced_blocks",
    "fp64_score_deviation",
    "indexer_reference",
    "indexer_scores",
    "is_q4kv4",
    "score_stride",
]
