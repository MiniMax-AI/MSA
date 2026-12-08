"""Offline, caller-owned Func plans for the batch-one tree indexer."""

from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
import torch

from msa_v2._common.aot_cache import compile_or_load
from msa_v2.indexer.interface import _call_compiled, _make_env_stream
from msa_v2.indexer_tree.plan_preprocess import (
    COMPACT_K_TILE,
    K_TILE,
    Q_TILE,
    MAX_K_LEN,
    TreePlanBlocks,
    TreePlanSchedule,
    TreePlanValidate,
)

_COMPILE_CACHE: dict[tuple, object] = {}


def _launch(stage, tensors, capability, *scalars, k_tile=None):
    args = (
        tuple(
            from_dlpack(t, assumed_align=4, enable_tvm_ffi=True).mark_layout_dynamic(
                leading_dim=t.ndim - 1
            )
            if t is not None
            else None
            for t in tensors
        )
        + scalars
    )
    key = (
        "tree_plan",
        stage.__name__,
        capability,
        tuple(t is None for t in tensors),
    ) + (() if k_tile is None else (k_tile,))
    if key not in _COMPILE_CACHE:
        op = stage() if k_tile is None else stage(k_tile)
        _COMPILE_CACHE[key] = compile_or_load(
            key,
            lambda: cute.compile(
                op, *args, _make_env_stream(), options="--enable-tvm-ffi"
            ),
            log_prefix="tree_plan",
        )
    _call_compiled(_COMPILE_CACHE[key], *args)


@dataclass(frozen=True)
class IndexerPlan:
    """Immutable metadata; tensors must not be mutated after compilation."""

    q_len: int
    k_len: int
    is_prefix: bool
    tile_counts: torch.Tensor
    tile_indices: torch.Tensor
    block_masks: torch.Tensor
    local_block_positions: torch.Tensor
    visible_counts: torch.Tensor
    candidate_counts: torch.Tensor
    candidate_indices: torch.Tensor | None
    cu_q: torch.Tensor
    cu_k: torch.Tensor
    task_batches: torch.Tensor
    task_queries: torch.Tensor
    # Compact slot of each (query, K tile)'s first visible block; None for prefix plans.
    slot_bases: torch.Tensor | None
    score_row_offsets: torch.Tensor
    score_capacity: int
    # KI holds one center per four tokens; K tiles cover 512 tokens.
    compressed_ki: bool = True

    @property
    def device(self) -> torch.device:
        return self.visible_counts.device


@torch.no_grad()
def compile_plan(
    arbitrary_func: torch.Tensor,
    q_len: int,
    kv_len: int | None = None,
    local_block_positions: torch.Tensor | None = None,
    *,
    compressed_ki: bool = True,
) -> IndexerPlan:
    """Validate and materialize a Func plan outside training and Graph capture.

    KI defaults to one center per four tokens. Pass compressed_ki=False for token KI.
    This explicit offline operation reads a validation summary on the host.
    Forward never reads device values on the host. Only visible metadata is retained;
    changing Func requires compiling a new plan.
    """
    kv_len = q_len if kv_len is None else kv_len
    if type(compressed_ki) is not bool:
        raise TypeError("compressed_ki must be a Python bool")
    if type(q_len) is not int or type(kv_len) is not int:
        raise TypeError("q_len and kv_len must be Python ints")
    if not 1 <= q_len <= kv_len <= MAX_K_LEN:
        raise ValueError("require 1 <= q_len <= kv_len <= 1048576")
    if arbitrary_func.dtype != torch.int32:
        raise TypeError("arbitrary_func must be int32")
    if not arbitrary_func.is_cuda or not arbitrary_func.is_contiguous():
        raise ValueError("arbitrary_func must be contiguous CUDA storage")
    if arbitrary_func.ndim != 4 or arbitrary_func.shape[:2] != (1, 1):
        raise ValueError("arbitrary_func must have shape [1,1,n_func,Q+padding]")
    n_func = arbitrary_func.shape[2]
    if n_func <= 0 or n_func % 2 != 1 or arbitrary_func.shape[3] < q_len + 256:
        raise ValueError("require positive odd n_func and at least Q+256 columns")
    device = arbitrary_func.device
    capability = torch.cuda.get_device_capability(device)
    if capability not in ((10, 0), (10, 3)):
        raise ValueError("tree indexer requires SM100 or SM103")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("compile_plan must run before CUDA Graph capture")
    if local_block_positions is not None:
        if (
            local_block_positions.dtype != torch.int32
            or local_block_positions.device != device
            or local_block_positions.shape != (q_len,)
            or not local_block_positions.is_contiguous()
        ):
            raise ValueError("local_block_positions must be contiguous CUDA int32 [Q]")

    def empty(shape):
        return torch.empty(shape, dtype=torch.int32, device=device)

    positions, visible, candidate_counts = (empty(q_len) for _ in range(3))
    k_tile = COMPACT_K_TILE if compressed_ki else K_TILE
    num_tiles = (kv_len + k_tile - 1) // k_tile
    num_q_tiles = (q_len + Q_TILE - 1) // Q_TILE
    cu_q, cu_k = empty(2), empty(2)
    batches, queries = empty(num_q_tiles), empty(num_q_tiles)
    summary = torch.zeros(2, dtype=torch.int32, device=device)
    func = arbitrary_func.view(n_func, -1)
    _launch(
        TreePlanValidate,
        (
            func,
            local_block_positions,
            positions,
            visible,
            candidate_counts,
            summary,
            cu_q,
            cu_k,
            batches,
            queries,
        ),
        capability,
        cutlass.Int32(kv_len),
    )
    error, max_candidates = summary.cpu().tolist()
    errors = (
        "",
        "local_block_positions must be in [0,kv_len)",
        "Func endpoints must be in [0,kv_len]",
        "Func interval begin must not exceed end",
        "nonempty Func intervals must be sorted by begin",
        "nonempty interval begins must be 16-token aligned",
        "only the local causal endpoint may be unaligned",
        "tree intervals must not extend beyond the local token",
        "each row must contain its local causal token",
    )
    if error:
        raise ValueError(errors[error])
    score_row_offsets = torch.zeros(q_len + 1, dtype=torch.int64, device=device)
    torch.cumsum(
        (candidate_counts.to(torch.int64) + 31) & ~31,
        dim=0,
        out=score_row_offsets[1:],
    )
    score_capacity = int(score_row_offsets[-1])
    masks = empty((q_len, num_tiles))
    tile_indices = empty((num_q_tiles, num_tiles))
    tile_counts = empty((num_q_tiles, 2))
    candidates = slot_bases = None
    if n_func != 1:
        candidates = empty((q_len, (max_candidates + 31) // 32 * 32))
        slot_bases = empty((q_len, num_tiles))
    _launch(
        TreePlanBlocks, (func, masks, candidates, slot_bases), capability, k_tile=k_tile
    )
    _launch(
        TreePlanSchedule,
        (masks, positions, tile_indices, tile_counts),
        capability,
        k_tile=k_tile,
    )
    return IndexerPlan(
        q_len,
        kv_len,
        n_func == 1,
        tile_counts,
        tile_indices,
        masks,
        positions.unsqueeze(0),
        visible,
        candidate_counts,
        candidates,
        cu_q,
        cu_k,
        batches,
        queries,
        slot_bases,
        score_row_offsets,
        score_capacity,
        compressed_ki,
    )
