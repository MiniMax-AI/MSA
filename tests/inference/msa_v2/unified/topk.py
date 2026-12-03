"""Attention TopK of the unified contract: generators, contract check, negatives.

Per row ``r`` with position ``pos``: ``topk_indices [1, R, 128]`` int32 holds
request-local logical 16-token blocks, unique, in any order, with the local
block ``pos // 16`` last; ``topk_length [1, R]`` (0..128) is the only authority
on the valid count, and entries at or past it are -1 here (kernels must not
read them). Length 0 rows must produce exact zero outputs.

Modes draw the history blocks from the causal range ``[0, pos // 16)``:

* ``uniform``: uniformly at random;
* ``local``: blocks 0-3 and the 32 blocks before the local block are always
  taken, the rest uniform (attention-sink + recency heavy);
* ``shared``: rows of one request in runs of 16 share a score field plus
  per-row noise, so neighbouring rows overlap by about 75%;
* ``mixed``: uniform history with lengths cycling through ``MIX_LENGTHS``.

``order`` arranges the history: ``score`` (descending draw score, i.e. random
block order), ``ascending`` (the real indexer's order) or ``descending``.
"""

from __future__ import annotations

import torch

from tests.inference.msa_v2.unified.metadata import TOPK_CAPACITY, StepMetadata

TOPK_MODES = ("uniform", "local", "shared", "mixed")
TOPK_ORDERS = ("score", "ascending", "descending")
MIX_LENGTHS = (0, 1, 2, 127, 128, 8, 17, 128, 96)
SHARED_NOISE = 1.6
SINK_BLOCKS = 4
RECENT_BLOCKS = 32
CORRUPTIONS = (
    "duplicate",
    "local_not_last",
    "future_block",
    "negative_block",
    "length_over_visible",
)
_SORT_SENTINEL = 1 << 30


def make_topk(
    step: StepMetadata,
    mode: str = "uniform",
    *,
    order: str = "score",
    seed: int = 0,
    chunk_rows: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(topk_indices [1, R, 128], topk_length [1, R])`` int32 on the step's device."""

    if mode not in TOPK_MODES:
        raise ValueError(f"mode must be one of {TOPK_MODES}")
    if order not in TOPK_ORDERS:
        raise ValueError(f"order must be one of {TOPK_ORDERS}")
    device = step.page_table.device
    total = step.total_q
    indices = torch.full((1, total, TOPK_CAPACITY), -1, dtype=torch.int32, device=device)
    lengths = torch.zeros((1, total), dtype=torch.int32, device=device)
    if total == 0:
        return indices, lengths
    generator = torch.Generator(device=device).manual_seed(
        (seed * 7919 + TOPK_MODES.index(mode)) & ((1 << 63) - 1)
    )
    local = step.rows.visible_blocks.long() - 1
    request = step.rows.request.long()
    if mode == "mixed":
        cycle = torch.tensor(MIX_LENGTHS, device=device)
        want = torch.minimum(cycle[torch.arange(total, device=device) % len(MIX_LENGTHS)], local + 1)
    else:
        want = torch.clamp(local + 1, max=TOPK_CAPACITY)
    slot = torch.arange(TOPK_CAPACITY, device=device)[None, :]
    for start in range(0, total, chunk_rows):
        stop = min(total, start + chunk_rows)
        rows_local = local[start:stop]
        width = max(1, int(rows_local.max()))
        columns = torch.arange(width, device=device)
        scores = torch.rand((stop - start, width), generator=generator, device=device)
        if mode == "shared":
            rows = torch.arange(start, stop, device=device)
            group = request[start:stop] * 1_000_003 + rows // 16
            _, inverse = torch.unique(group, return_inverse=True)
            field = torch.rand((int(inverse.max()) + 1, width), generator=generator, device=device)
            # Noise relative to the top-k margin keeps the overlap near 75%.
            scores = field[inverse] + SHARED_NOISE * (TOPK_CAPACITY / width) * scores
        if mode == "local":
            pinned = (columns[None, :] < SINK_BLOCKS) | (
                columns[None, :] >= rows_local[:, None] - RECENT_BLOCKS
            )
            scores = torch.where(pinned, scores + 2.0, scores)
        scores = scores.masked_fill(columns[None, :] >= rows_local[:, None], -1.0)
        k = min(TOPK_CAPACITY - 1, width)
        history = torch.full((stop - start, TOPK_CAPACITY - 1), -1, dtype=torch.int64, device=device)
        history[:, :k] = scores.topk(k, dim=-1).indices
        count = (want[start:stop] - 1).clamp(min=0)
        taken = slot[:, :-1] < count[:, None]
        if order != "score":
            keyed = history.masked_fill(~taken, _SORT_SENTINEL if order == "ascending" else -1)
            history = keyed.sort(dim=-1, descending=order == "descending").values
        out = torch.full((stop - start, TOPK_CAPACITY), -1, dtype=torch.int64, device=device)
        out[:, :-1] = history.masked_fill(~taken, -1)
        live = want[start:stop] > 0
        out.scatter_(1, count[:, None], torch.where(live, rows_local, -1)[:, None])
        indices[0, start:stop] = out.to(torch.int32)
        lengths[0, start:stop] = want[start:stop].to(torch.int32)
    return indices, lengths


def check_topk_contract(
    step: StepMetadata, topk_indices: torch.Tensor, topk_length: torch.Tensor
) -> None:
    """Assert the attention TopK contract for every row (padding is not checked)."""

    total = step.total_q
    assert tuple(topk_indices.shape) == (1, total, TOPK_CAPACITY), "topk_indices shape"
    assert tuple(topk_length.shape) == (1, total), "topk_length shape"
    if total == 0:
        return
    ids = topk_indices[0].long()
    lengths = topk_length[0].long()
    local = step.rows.visible_blocks.long() - 1
    assert bool(((lengths >= 0) & (lengths <= torch.clamp(local + 1, max=TOPK_CAPACITY))).all()), (
        "topk_length outside [0, min(visible blocks, 128)]"
    )
    slot = torch.arange(TOPK_CAPACITY, device=ids.device)[None, :]
    live = slot < lengths[:, None]
    last = slot == (lengths - 1)[:, None]
    assert bool((~last | (ids == local[:, None])).all()), "local block must be the last live entry"
    history = live & ~last
    assert bool((~history | ((ids >= 0) & (ids < local[:, None]))).all()), "history outside causal range"
    keyed = torch.where(live, ids, -1 - slot)
    ordered = keyed.sort(dim=-1).values
    assert bool((ordered[:, 1:] != ordered[:, :-1]).all()), "duplicate live block"


def corrupt_topk(
    step: StepMetadata,
    topk_indices: torch.Tensor,
    topk_length: torch.Tensor,
    kind: str,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return copies violating one contract rule in one row, and that row.

    The row is the first with enough live entries for ``kind``; validation
    entries (``validate_metadata``) must reject the result.
    """

    if kind not in CORRUPTIONS:
        raise ValueError(f"kind must be one of {CORRUPTIONS}")
    indices, lengths = topk_indices.clone(), topk_length.clone()
    need = {"duplicate": 3, "local_not_last": 2, "future_block": 2, "negative_block": 2}.get(kind, 0)
    host_lengths = lengths[0].tolist()
    local = (step.rows.visible_blocks.long() - 1).tolist()
    for row, length in enumerate(host_lengths):
        if kind == "length_over_visible":
            if length == min(local[row] + 1, TOPK_CAPACITY) and local[row] + 1 < TOPK_CAPACITY:
                lengths[0, row] = length + 1
                indices[0, row, length] = local[row]
                return indices, lengths, row
            continue
        if length < need:
            continue
        if kind == "duplicate":
            indices[0, row, 1] = indices[0, row, 0]
        elif kind == "local_not_last":
            first = indices[0, row, 0].clone()
            indices[0, row, 0] = indices[0, row, length - 1]
            indices[0, row, length - 1] = first
        elif kind == "future_block":
            indices[0, row, 0] = local[row] + 1
        else:
            indices[0, row, 0] = -1
        return indices, lengths, row
    raise ValueError(f"no row of this step can carry a {kind} corruption")


__all__ = [
    "CORRUPTIONS",
    "MIX_LENGTHS",
    "TOPK_MODES",
    "TOPK_ORDERS",
    "check_topk_contract",
    "corrupt_topk",
    "make_topk",
]
