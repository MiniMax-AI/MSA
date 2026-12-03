"""TP16 dense attention decode layer at ONE token per step (the plain, non-speculative decode row): eight query
heads and the replicated K / V head on every rank."""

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
VALUE_DIM = 256
ROPE_DIM = 64
HEADS_PER_RANK = 8
OPROJ_K = HEADS_PER_RANK * VALUE_DIM


class DenseAttentionDecodeQ1Outputs(NamedTuple):
    attn_out: torch.Tensor
    residual_out: torch.Tensor
    xq: torch.Tensor | None
    xq_scales: torch.Tensor | None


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


class DenseAttentionDecodeQ1Tp16Wrapper:
    """One persistent kernel launch per rank per single-token decode step.

    Every rank runs the same kernel for its eight query heads (heads ``8 * rank .. 8 * rank + 7``
    of the 128) and the single K / V head, whose projection weights and E4M3 caches are
    replicated on every rank: input RMSNorm and MXFP8 quantization, the Q / K / V projections,
    Q / K RMSNorm and RoPE, the K and V cache append, dense causal attention over the whole
    history, the MXFP8 output projection and the TP16 reduce-scatter / all-gather of the
    output. Every rank receives the complete BF16 ``attn_out`` and ``residual_out``.

    ``plan()`` is collective on the default ``torch.distributed`` group and synchronizes
    the GPU; ``run()`` launches exactly one kernel on the current stream without host
    synchronization or allocation when every output is supplied.
    """

    def __init__(self) -> None:
        self._ext = None
        self._state = None
        self._device: torch.device | None = None
        self._rank = -1
        self._cache_capacity = 0

    # ------------------------------------------------------------------ plan
    def plan(
        self,
        *,
        rank: int,
        world_size: int,
        device: torch.device | int | str,
        cache_capacity: int,
        input_gamma: torch.Tensor,
        q_gamma: torch.Tensor,
        k_gamma: torch.Tensor,
        wq: torch.Tensor,
        wq_scales: torch.Tensor,
        wk: torch.Tensor,
        wk_scales: torch.Tensor,
        wv: torch.Tensor,
        wv_scales: torch.Tensor,
        wo: torch.Tensor,
        wo_scales: torch.Tensor,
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
        dev = _resolve_device(device)
        _check_tensor(input_gamma, "input_gamma", torch.bfloat16, (HIDDEN,), dev)
        _check_tensor(q_gamma, "q_gamma", torch.bfloat16, (HEAD_DIM,), dev)
        _check_tensor(k_gamma, "k_gamma", torch.bfloat16, (HEAD_DIM,), dev)
        _check_tensor(wq, "wq", torch.uint8, (HEADS_PER_RANK * HEAD_DIM, HIDDEN), dev)
        _check_tensor(
            wq_scales,
            "wq_scales",
            torch.uint8,
            (HEADS_PER_RANK * HEAD_DIM, HIDDEN_GROUPS),
            dev,
        )
        _check_tensor(wk, "wk", torch.uint8, (HEAD_DIM, HIDDEN), dev)
        _check_tensor(wk_scales, "wk_scales", torch.uint8, (HEAD_DIM, HIDDEN_GROUPS), dev)
        _check_tensor(wv, "wv", torch.uint8, (VALUE_DIM, HIDDEN), dev)
        _check_tensor(wv_scales, "wv_scales", torch.uint8, (VALUE_DIM, HIDDEN_GROUPS), dev)
        _check_tensor(wo, "wo", torch.uint8, (HIDDEN, OPROJ_K), dev)
        _check_tensor(wo_scales, "wo_scales", torch.uint8, (HIDDEN, OPROJ_K // 32), dev)

        from inference.high_tps.msa_v2._build import load_extension

        ext = load_extension("dense_attention_q1", dev)
        state = ext.plan(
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
            wv,
            wv_scales,
            wo,
            wo_scales,
        )
        self._ext = ext
        self._state = state
        self._device = dev
        self._rank = rank
        self._cache_capacity = int(cache_capacity)
        logger.debug(
            "planned inference.high_tps.msa_v2.tp16.dense_attention_q1 rank %d on %s, cache_capacity=%d",
            rank,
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
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        attn_out: torch.Tensor | None = None,
        residual_out: torch.Tensor | None = None,
        xq: torch.Tensor | None = None,
        xq_scales: torch.Tensor | None = None,
    ) -> DenseAttentionDecodeQ1Outputs:
        """Run one decode step of ONE token on this rank.

        Passing every output tensor makes the call allocation-free and CUDA-Graph
        capturable; ``None`` outputs are allocated eagerly. ``xq``/``xq_scales`` are
        optional outputs and must be passed together.

        ``past`` is either a Python int (captured by value into a graph) or an int32 ``[1]``
        CUDA tensor on the wrapper device that the kernel reads at launch (graph-replayable;
        the attention body is then selected on the device from that value); the tensor form
        requires ``past_max``, the upper bound of the device value, which is checked against
        ``cache_capacity``.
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
        cap = self._cache_capacity
        _check_tensor(k_cache, "k_cache", torch.uint8, (cap, 1, HEAD_DIM), dev)
        _check_tensor(v_cache, "v_cache", torch.uint8, (cap, 1, VALUE_DIM), dev)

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

        self._ext.run(
            self._state,
            past,
            past_max,
            x,
            residual,
            positions,
            rope,
            k_cache,
            v_cache,
            attn_out,
            residual_out,
            xq,
            xq_scales,
        )
        return DenseAttentionDecodeQ1Outputs(attn_out, residual_out, xq, xq_scales)

    # ----------------------------------------------------------------- close
    def close(self) -> None:
        """Unmap the cross-rank arena (collective, idempotent)."""

        if self._state is None or self._ext is None:
            return
        self._ext.close(self._state)
        self._state = None

    # ------------------------------------------------------------ properties
    @property
    def device(self) -> torch.device:
        if self._device is None:
            raise RuntimeError("the wrapper is not planned")
        return self._device

    @property
    def heads(self) -> int:
        """Query heads served by every rank."""

        return HEADS_PER_RANK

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
    "DenseAttentionDecodeQ1Outputs",
    "DenseAttentionDecodeQ1Tp16Wrapper",
]
