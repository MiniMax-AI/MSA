"""Single-token TP16 sparse-attention decode layer (the MTP / NextN draft step): rank-0 indexer,
rank-1..15 attention."""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch

logger = logging.getLogger(__name__)

# Fixed geometry of the layer; the extension validates the same numbers.
WORLD_SIZE = 16
TOKENS = 1
HIDDEN = 7168
HIDDEN_GROUPS = HIDDEN // 32
HEAD_DIM = 256
VALUE_DIM = 192
ROPE_DIM = 64
TOP_K_BLOCKS = 128
INDEX_HEADS = 16
INDEX_DIM = 128
INDEX_CACHE_BYTES = INDEX_DIM // 2
INDEX_CACHE_SCALE_BYTES = INDEX_DIM // 16


def heads_of_rank(rank: int) -> int:
    """Attention heads served by an attention rank (16 index heads on rank 0)."""

    if rank == 0:
        return INDEX_HEADS
    return 9 if 1 <= rank <= 8 else 8


class IndexerAttentionDraftDecodeOutputs(NamedTuple):
    attn_out: torch.Tensor
    residual_out: torch.Tensor
    xq: torch.Tensor | None
    xq_scales: torch.Tensor | None
    xq_idx: torch.Tensor
    xq_idx_scales: torch.Tensor


def _check_tensor(
    value: torch.Tensor,
    name: str,
    dtype: torch.dtype,
    shape: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}")
    if value.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}, got {value.dtype}")
    if tuple(value.shape) != tuple(shape):
        raise ValueError(
            f"{name} must have shape {tuple(shape)}, got {tuple(value.shape)}"
        )
    if value.device != device:
        raise ValueError(f"{name} must live on {device}, got {value.device}")
    if not value.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return value


def _resolve_device(device: torch.device | int | str) -> torch.device:
    resolved = (
        torch.device("cuda", device)
        if isinstance(device, int)
        else torch.device(device)
    )
    if resolved.type != "cuda":
        raise ValueError(f"device must be a CUDA device, got {resolved}")
    if resolved.index is None:
        resolved = torch.device("cuda", torch.cuda.current_device())
    return resolved


class IndexerAttentionDraftDecodeTp16Wrapper:
    """One draft step (one token) per ``run()`` call on every rank.

    The single-token form of ``inference.high_tps.msa_v2.tp16.indexer_attention``: rank 0 runs the
    indexer (16 index heads, NVFP4 index cache, exact top-128 block selection published to
    the attention ranks); ranks 1..15 run attention over the selected blocks (9 heads on
    ranks 1..8, 8 heads on ranks 9..15) and the TP16 reduce-scatter/all-gather of the output
    projection. Every call appends one row (``past``) to the K cache of the attention ranks and
    to the index cache of rank 0; every rank receives the complete BF16 ``attn_out`` and
    ``residual_out`` of the token.

    ``plan()`` is collective on the default ``torch.distributed`` group and synchronizes
    the GPU; ``run()`` issues the step's kernel launches on the current stream (ranks 1..15
    fork one prefetch kernel onto a helper stream and join it back before returning) without
    host synchronization or allocation when every output is supplied.
    """

    def __init__(self) -> None:
        self._ext = None
        self._state = None
        self._device: torch.device | None = None
        self._rank = -1
        self._heads = 0
        self._cache_capacity = 0
        self._idx_lookahead = 0
        self._auxiliary_outputs = None

    # ------------------------------------------------------------------ plan
    def plan(
        self,
        *,
        rank: int,
        world_size: int,
        device: torch.device | int | str,
        cache_capacity: int,
        input_gamma: torch.Tensor,
        q_gamma: torch.Tensor | None = None,
        k_gamma: torch.Tensor | None = None,
        wq: torch.Tensor | None = None,
        wq_scales: torch.Tensor | None = None,
        wk: torch.Tensor | None = None,
        wk_scales: torch.Tensor | None = None,
        wo: torch.Tensor | None = None,
        wo_scales: torch.Tensor | None = None,
        idx_wq: torch.Tensor | None = None,
        idx_wq_scales: torch.Tensor | None = None,
        idx_wk: torch.Tensor | None = None,
        idx_wk_scales: torch.Tensor | None = None,
        idx_q_gamma: torch.Tensor | None = None,
        idx_k_gamma: torch.Tensor | None = None,
        idx_compress_query: torch.Tensor | None = None,
        idx_lookahead: int = 0,
    ) -> None:
        """Pack the weights of this rank and map the cross-rank arena (collective)."""

        if self._state is not None:
            raise RuntimeError(
                "plan() was already called; call close() before re-planning"
            )
        if not torch.distributed.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before plan()")
        if world_size != WORLD_SIZE or torch.distributed.get_world_size() != WORLD_SIZE:
            raise ValueError(
                f"world_size must be {WORLD_SIZE} and match the default process group"
            )
        if rank != torch.distributed.get_rank() or not 0 <= rank < WORLD_SIZE:
            raise ValueError(
                "rank must equal torch.distributed.get_rank() and lie in [0, 16)"
            )
        if int(cache_capacity) < TOKENS:
            raise ValueError(
                f"cache_capacity must be at least {TOKENS}, got {cache_capacity}"
            )
        if type(idx_lookahead) is not int or idx_lookahead not in (0, 1):
            raise ValueError("idx_lookahead must be 0 or 1")
        dev = _resolve_device(device)
        heads = heads_of_rank(rank)
        _check_tensor(input_gamma, "input_gamma", torch.bfloat16, (HIDDEN,), dev)

        attention_kwargs = {
            "q_gamma": q_gamma,
            "k_gamma": k_gamma,
            "wq": wq,
            "wq_scales": wq_scales,
            "wk": wk,
            "wk_scales": wk_scales,
            "wo": wo,
            "wo_scales": wo_scales,
        }
        indexer_kwargs = {
            "idx_wq": idx_wq,
            "idx_wq_scales": idx_wq_scales,
            "idx_wk": idx_wk,
            "idx_wk_scales": idx_wk_scales,
            "idx_q_gamma": idx_q_gamma,
            "idx_k_gamma": idx_k_gamma,
            "idx_compress_query": idx_compress_query,
        }
        if rank == 0:
            own, other, other_role = indexer_kwargs, attention_kwargs, "attention"
        else:
            own, other, other_role = attention_kwargs, indexer_kwargs, "indexer"
        for name, value in other.items():
            if value is not None:
                raise ValueError(
                    f"{name} is an {other_role} tensor; rank {rank} must pass None"
                )
        for name, value in own.items():
            if value is None:
                raise ValueError(f"{name} is required on rank {rank}")

        if rank == 0:
            _check_tensor(
                idx_wq, "idx_wq", torch.uint8, (INDEX_HEADS * INDEX_DIM, HIDDEN), dev
            )
            _check_tensor(
                idx_wq_scales,
                "idx_wq_scales",
                torch.uint8,
                (INDEX_HEADS * INDEX_DIM, HIDDEN_GROUPS),
                dev,
            )
            _check_tensor(idx_wk, "idx_wk", torch.uint8, (INDEX_DIM, HIDDEN), dev)
            _check_tensor(
                idx_wk_scales,
                "idx_wk_scales",
                torch.uint8,
                (INDEX_DIM, HIDDEN_GROUPS),
                dev,
            )
            _check_tensor(idx_q_gamma, "idx_q_gamma", torch.bfloat16, (INDEX_DIM,), dev)
            _check_tensor(idx_k_gamma, "idx_k_gamma", torch.bfloat16, (INDEX_DIM,), dev)
            _check_tensor(idx_compress_query, "idx_compress_query", torch.bfloat16, (INDEX_DIM,), dev)
        else:
            _check_tensor(q_gamma, "q_gamma", torch.bfloat16, (HEAD_DIM,), dev)
            _check_tensor(k_gamma, "k_gamma", torch.bfloat16, (HEAD_DIM,), dev)
            _check_tensor(wq, "wq", torch.uint8, (heads * HEAD_DIM, HIDDEN), dev)
            _check_tensor(
                wq_scales,
                "wq_scales",
                torch.uint8,
                (heads * HEAD_DIM, HIDDEN_GROUPS),
                dev,
            )
            _check_tensor(wk, "wk", torch.uint8, (HEAD_DIM, HIDDEN), dev)
            _check_tensor(
                wk_scales, "wk_scales", torch.uint8, (HEAD_DIM, HIDDEN_GROUPS), dev
            )
            _check_tensor(wo, "wo", torch.uint8, (HIDDEN, heads * VALUE_DIM), dev)
            _check_tensor(
                wo_scales,
                "wo_scales",
                torch.uint8,
                (HIDDEN, heads * VALUE_DIM // 32),
                dev,
            )

        from inference.high_tps.msa_v2._build import load_extension

        ext = load_extension("indexer_attention_q1", dev)
        if rank == 0:
            state = ext.plan_indexer(
                rank,
                world_size,
                dev.index,
                int(cache_capacity),
                input_gamma,
                idx_wq,
                idx_wq_scales,
                idx_wk,
                idx_wk_scales,
                idx_q_gamma,
                idx_k_gamma,
                idx_compress_query,
                idx_lookahead,
            )
        else:
            state = ext.plan_attention(
                rank,
                world_size,
                dev.index,
                int(cache_capacity),
                input_gamma,
                q_gamma,
                k_gamma,
                wq,
                wq_scales,
                wk,
                wk_scales,
                wo,
                wo_scales,
            )
        self._ext = ext
        self._state = state
        self._device = dev
        self._rank = rank
        self._heads = heads
        self._cache_capacity = int(cache_capacity)
        self._idx_lookahead = idx_lookahead
        self._auxiliary_outputs = (
            torch.empty((TOKENS, HIDDEN), dtype=torch.uint8, device=dev),
            torch.empty((TOKENS, HIDDEN_GROUPS), dtype=torch.uint8, device=dev),
            torch.empty((TOKENS, HIDDEN), dtype=torch.uint8, device=dev),
            torch.empty((TOKENS, HIDDEN_GROUPS), dtype=torch.uint8, device=dev),
        )
        logger.debug(
            "planned inference.high_tps.msa_v2.tp16.indexer_attention_q1 rank %d (%s) on %s, cache_capacity=%d",
            rank,
            "indexer" if rank == 0 else f"attention x{heads}",
            dev,
            self._cache_capacity,
        )

    # ------------------------------------------------------------------- run
    def run(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        *,
        past: int | torch.Tensor,
        past_max: int | None = None,
        positions: torch.Tensor,
        rope: torch.Tensor,
        cache: torch.Tensor | None = None,
        idx_cache: torch.Tensor | None = None,
        idx_cache_scales: torch.Tensor | None = None,
        idx_tail: torch.Tensor | None = None,
        x_idx: torch.Tensor | None = None,
        idx_force_begin: int,
        idx_force_end: int,
        attn_out: torch.Tensor | None = None,
        residual_out: torch.Tensor | None = None,
        xq: torch.Tensor | None = None,
        xq_scales: torch.Tensor | None = None,
        xq_idx: torch.Tensor | None = None,
        xq_idx_scales: torch.Tensor | None = None,
    ) -> IndexerAttentionDraftDecodeOutputs:
        """Run one draft step (one token) on this rank.

        Passing every output tensor makes the call allocation-free and CUDA-Graph
        capturable; ``None`` outputs are allocated eagerly. ``xq``/``xq_scales`` are
        optional outputs and must be passed together.

        ``past`` is either a Python int (captured by value into a graph) or an int32 ``[1]``
        CUDA tensor on the wrapper device that the kernels read at launch (graph-replayable);
        the tensor form requires ``past_max``, the upper bound of the device value, which is
        checked against ``cache_capacity`` and selects the indexer image.
        """

        if self._state is None or self._ext is None or self._device is None:
            raise RuntimeError("run() requires a planned wrapper; call plan() first")
        if self._state["closed"]:
            raise RuntimeError("run() after close(); call plan() again")
        dev = self._device
        if isinstance(past, torch.Tensor):
            if past_max is None:
                raise ValueError("past_max is required when past is a device tensor")
            _check_tensor(past, "past", torch.int32, (1,), dev)
            past_bound = int(past_max)
        else:
            if past_max is not None:
                raise ValueError("past_max applies only to the device-tensor form of past")
            past = past_bound = int(past)
        if past_bound < 0 or past_bound + TOKENS > self._cache_capacity:
            raise ValueError(
                f"past (past_max in the tensor form) must satisfy 0 <= past and past + {TOKENS} <= "
                f"cache_capacity ({self._cache_capacity}), got {past_bound}"
            )
        idx_force_begin = int(idx_force_begin)
        idx_force_end = int(idx_force_end)
        if (
            idx_force_begin < 0
            or idx_force_end < 1
            or idx_force_begin + idx_force_end > TOP_K_BLOCKS
        ):
            raise ValueError(
                "idx_force_begin >= 0 and idx_force_end >= 1 with "
                f"idx_force_begin + idx_force_end <= {TOP_K_BLOCKS}"
            )
        _check_tensor(x, "x", torch.bfloat16, (TOKENS, HIDDEN), dev)
        _check_tensor(residual, "residual", torch.bfloat16, (TOKENS, HIDDEN), dev)
        _check_tensor(positions, "positions", torch.int64, (TOKENS,), dev)
        if not isinstance(rope, torch.Tensor) or rope.dtype != torch.float32:
            raise TypeError("rope must be an FP32 torch.Tensor")
        if rope.dim() != 2 or rope.shape[1] != ROPE_DIM or rope.shape[0] < 1:
            raise ValueError(
                f"rope must have shape [rows >= 1, {ROPE_DIM}], got {tuple(rope.shape)}"
            )
        if rope.device != dev or not rope.is_contiguous():
            raise ValueError(f"rope must be contiguous on {dev}")

        if x_idx is not None:
            _check_tensor(x_idx, "x_idx", torch.bfloat16, (TOKENS, HIDDEN), dev)
        if self._rank == 0 and self._idx_lookahead and x_idx is None:
            raise ValueError("idx_lookahead=1 requires x_idx")
        cap = self._cache_capacity
        nbc = (cap + 15) // 16
        if self._rank == 0:
            if cache is not None:
                raise ValueError(
                    "rank 0 (indexer) does not take cache; "
                    "pass idx_cache and idx_cache_scales"
                )
            if idx_cache is None or idx_cache_scales is None:
                raise ValueError(
                    "rank 0 (indexer) requires idx_cache and idx_cache_scales"
                )
            _check_tensor(
                idx_cache, "idx_cache", torch.uint8, (nbc, 4, INDEX_CACHE_BYTES), dev
            )
            _check_tensor(
                idx_cache_scales,
                "idx_cache_scales",
                torch.uint8,
                (nbc, 4, INDEX_CACHE_SCALE_BYTES),
                dev,
            )
        else:
            if idx_cache is not None or idx_cache_scales is not None:
                raise ValueError(
                    "ranks 1..15 (attention) do not take idx_cache/idx_cache_scales"
                )
            if cache is None:
                raise ValueError("ranks 1..15 (attention) require cache")
            _check_tensor(cache, "cache", torch.uint8, (cap, 1, HEAD_DIM), dev)

        if self._rank == 0:
            if idx_tail is None:
                raise ValueError("rank 0 requires idx_tail")
            _check_tensor(idx_tail, "idx_tail", torch.bfloat16, (32, INDEX_DIM), dev)
        elif idx_tail is not None:
            raise ValueError("attention ranks do not take idx_tail")

        if attn_out is None:
            attn_out = torch.empty((TOKENS, HIDDEN), dtype=torch.bfloat16, device=dev)
        else:
            _check_tensor(attn_out, "attn_out", torch.bfloat16, (TOKENS, HIDDEN), dev)
        if residual_out is None:
            residual_out = torch.empty(
                (TOKENS, HIDDEN), dtype=torch.bfloat16, device=dev
            )
        else:
            _check_tensor(
                residual_out, "residual_out", torch.bfloat16, (TOKENS, HIDDEN), dev
            )
        if (xq is None) != (xq_scales is None):
            raise ValueError("xq and xq_scales must be passed together")
        if xq is not None:
            _check_tensor(xq, "xq", torch.uint8, (TOKENS, HIDDEN), dev)
            _check_tensor(
                xq_scales, "xq_scales", torch.uint8, (TOKENS, HIDDEN_GROUPS), dev
            )

        if (xq_idx is None) != (xq_idx_scales is None):
            raise ValueError("xq_idx and xq_idx_scales must be passed together")
        if xq is None:
            xq, xq_scales = self._auxiliary_outputs[:2]
        if xq_idx is None:
            xq_idx, xq_idx_scales = self._auxiliary_outputs[2:]
        _check_tensor(xq_idx, "xq_idx", torch.uint8, (TOKENS, HIDDEN), dev)
        _check_tensor(xq_idx_scales, "xq_idx_scales", torch.uint8, (TOKENS, HIDDEN_GROUPS), dev)

        self._ext.run(
            self._state,
            past,
            past_max,
            x,
            residual,
            positions,
            rope,
            cache,
            idx_cache,
            idx_cache_scales,
            idx_force_begin,
            idx_force_end,
            attn_out,
            residual_out,
            xq,
            xq_scales,
            idx_tail,
            x_idx,
            xq_idx,
            xq_idx_scales,
        )
        return IndexerAttentionDraftDecodeOutputs(attn_out, residual_out, xq, xq_scales, xq_idx, xq_idx_scales)

    # ----------------------------------------------------------------- close
    def close(self) -> None:
        """Unmap the cross-rank arena (collective, idempotent)."""

        if self._state is None or self._ext is None:
            return
        self._ext.close(self._state)
        self._state = None
        self._auxiliary_outputs = None

    # ------------------------------------------------------------ properties
    @property
    def device(self) -> torch.device:
        if self._device is None:
            raise RuntimeError("the wrapper is not planned")
        return self._device

    @property
    def heads(self) -> int:
        return self._heads

    @property
    def cache_capacity(self) -> int:
        return self._cache_capacity

    @property
    def retained_bytes(self) -> int:
        """Plan-owned device bytes of this rank (weight pages and cloned vectors)."""

        return int(self._state["retained_bytes"]) if self._state is not None else 0

    @property
    def arena_bytes(self) -> int:
        """Mapped fabric arena bytes of this rank."""

        return int(self._state["arena_bytes"]) if self._state is not None else 0


__all__ = [
    "IndexerAttentionDraftDecodeOutputs",
    "IndexerAttentionDraftDecodeTp16Wrapper",
    "heads_of_rank",
]
