"""Python wrapper of the TP16 draft-step head kernel (one selected row per step).

``plan()`` is collective (all 16 ranks, default ``torch.distributed`` group): it packs
this rank's lm_head shard into kernel pages, allocates the per-rank fabric arena and maps
the peers. ``run()`` issues one kernel launch on the current stream per draft step and is
CUDA-Graph capturable when every output tensor is preallocated by the caller. ``close()``
is collective and releases the arenas.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch

logger = logging.getLogger(__name__)

# Fixed geometry of the layer (mirrors m3_abi.h).
HIDDEN = 7168
WORLD_SIZE = 16
VOCAB = 200064
VOCAB_PAD = 64
VOCAB_PADDED = -(-VOCAB // VOCAB_PAD) * VOCAB_PAD  # 200064
VOCAB_SHARD = VOCAB_PADDED // WORLD_SIZE  # 12504 rows of lm_head per rank

_PLAN_TENSORS: dict[str, tuple[torch.dtype, tuple[int, ...]]] = {
    "norm_gamma": (torch.bfloat16, (HIDDEN,)),
    "lm_head_shard": (torch.bfloat16, (VOCAB_SHARD, HIDDEN)),
}
_ROW_SHAPE = (1, HIDDEN)


class HeadDraftDecodeOutputs(NamedTuple):
    """Outputs of one draft step: int32 [1] id, BF16 [1, 7168] normalized row, FP32 [1] logit."""

    token: torch.Tensor
    hidden_norm: torch.Tensor
    top_logit: torch.Tensor


def _check_tensor(
    tensor: torch.Tensor,
    name: str,
    dtype: torch.dtype,
    shape: tuple[int, ...],
    device: torch.device,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}, got {tensor.dtype}")
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name} must have shape {shape}, got {tuple(tensor.shape)}")
    if tensor.device != device:
        raise ValueError(f"{name} must live on {device}, got {tensor.device}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _resolve_device(device: torch.device | int | str) -> torch.device:
    if isinstance(device, int):
        resolved = torch.device("cuda", device)
    else:
        resolved = torch.device(device)
    if resolved.type != "cuda":
        raise ValueError(f"device must be a CUDA device, got {resolved}")
    if resolved.index is None:
        resolved = torch.device("cuda", torch.cuda.current_device())
    return resolved


class HeadDraftDecodeTp16Wrapper:
    """TP16 draft-step head for one selected row on 16 SM103 GPUs.

    ``plan()`` once per model, ``run()`` once per draft step. Computation per step (BF16
    layer boundary) on the row ``r = row_sel - 1`` of ``x``:
    ``hidden_norm = B(RN(RN(z rs) RN(1 + gamma)))`` with ``z = RN(FP32(x[r]) + FP32(residual))``
    and ``rs = (mean(z^2) + 1e-6)^-1/2``, the BF16 logits of the 200064-wide vocabulary against
    this rank's 12504-row lm_head shard, and the global argmax (value descending, smaller id
    on ties) merged across the 16 ranks inside the kernel.
    """

    def __init__(self) -> None:
        self._state: dict | None = None
        self._extension = None
        self._device: torch.device | None = None
        self._rank = -1

    # ------------------------------------------------------------------ lifecycle
    def plan(
        self,
        *,
        rank: int,
        world_size: int,
        device: torch.device | int | str,
        norm_gamma: torch.Tensor,
        lm_head_shard: torch.Tensor,
    ) -> None:
        """Pack the lm_head shard and exchange the fabric arena (collective, synchronizing).

        ``norm_gamma`` is cloned and ``lm_head_shard`` (rows ``[12504 r, 12504 r + 12504)`` of
        ``lm_head.weight`` for rank ``r``) is re-laid out into this module's kernel pages; the
        caller may release its tensors afterwards. Re-plan after any weight change.
        """

        if self._state is not None:
            raise RuntimeError("plan() called twice; call close() before re-planning")
        if not torch.distributed.is_initialized():
            raise RuntimeError(
                "torch.distributed must be initialized before plan()"
            )
        if world_size != WORLD_SIZE:
            raise ValueError(f"world_size must be {WORLD_SIZE}")
        if torch.distributed.get_world_size() != WORLD_SIZE:
            raise ValueError(f"the process group must have world size {WORLD_SIZE}")
        if not 0 <= rank < WORLD_SIZE or torch.distributed.get_rank() != rank:
            raise ValueError(
                f"rank must match the process-group rank in [0, {WORLD_SIZE})"
            )
        resolved = _resolve_device(device)
        tensors = {"norm_gamma": norm_gamma, "lm_head_shard": lm_head_shard}
        for name, tensor in tensors.items():
            dtype, shape = _PLAN_TENSORS[name]
            _check_tensor(tensor, name, dtype, shape, resolved)

        from inference.high_tps.msa_v2._build import load_extension

        extension = load_extension("head_draft_q1", resolved)
        with torch.cuda.device(resolved):
            state = extension.plan(
                rank,
                world_size,
                resolved.index,
                *(tensors[name] for name in _PLAN_TENSORS),
            )
        self._extension = extension
        self._state = state
        self._device = resolved
        self._rank = rank
        logger.debug(
            "high_tps.head_draft_q1 planned on rank %d (%s): %d retained, %d arena bytes",
            rank,
            resolved,
            state["retained_bytes"],
            state["arena_bytes"],
        )

    def close(self) -> None:
        """Release the fabric arenas (collective, idempotent)."""

        if self._state is None:
            return
        state, self._state = self._state, None
        assert self._extension is not None
        self._extension.close(state)

    # ------------------------------------------------------------------ per step
    def run(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        row_sel: torch.Tensor,
        *,
        token: torch.Tensor | None = None,
        hidden_norm: torch.Tensor | None = None,
        top_logit: torch.Tensor | None = None,
    ) -> HeadDraftDecodeOutputs:
        """Run one draft step (one kernel launch on the current stream).

        ``x`` is BF16 [rows, 7168] with ``rows >= 1`` (the candidate rows of the draft step,
        identical on every rank), ``residual`` BF16 [1, 7168] (the all-zero row in the draft
        step) and ``row_sel`` an int32 [1] device word selecting row ``row_sel - 1`` of ``x``
        (clamped into ``[1, rows]`` on the device; read at every call, so a captured graph
        follows its current value). Outputs are allocated when not provided (not graph-safe);
        with all three provided the call is allocation-free and CUDA-Graph capturable.
        Consecutive calls must be ordered by the stream: no programmatic dependency between
        calls of this wrapper.
        """

        if self._state is None:
            raise RuntimeError("run() requires a planned wrapper (call plan())")
        assert self._device is not None and self._extension is not None
        device = self._device
        bf16 = torch.bfloat16
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
        if x.dtype != bf16:
            raise TypeError(f"x must have dtype {bf16}, got {x.dtype}")
        if x.dim() != 2 or x.shape[0] < 1 or x.shape[1] != HIDDEN:
            raise ValueError(f"x must have shape (rows >= 1, {HIDDEN}), got {tuple(x.shape)}")
        if x.device != device:
            raise ValueError(f"x must live on {device}, got {x.device}")
        if not x.is_contiguous():
            raise ValueError("x must be contiguous")
        _check_tensor(residual, "residual", bf16, _ROW_SHAPE, device)
        _check_tensor(row_sel, "row_sel", torch.int32, (1,), device)
        if token is None:
            token = torch.empty((1,), dtype=torch.int32, device=device)
        if hidden_norm is None:
            hidden_norm = torch.empty(_ROW_SHAPE, dtype=bf16, device=device)
        if top_logit is None:
            top_logit = torch.empty((1,), dtype=torch.float32, device=device)
        _check_tensor(token, "token", torch.int32, (1,), device)
        _check_tensor(hidden_norm, "hidden_norm", bf16, _ROW_SHAPE, device)
        _check_tensor(top_logit, "top_logit", torch.float32, (1,), device)
        self._extension.run(
            self._state,
            x,
            residual,
            row_sel,
            token,
            hidden_norm,
            top_logit,
        )
        return HeadDraftDecodeOutputs(token, hidden_norm, top_logit)

    # ------------------------------------------------------------------ properties
    @property
    def device(self) -> torch.device:
        if self._device is None:
            raise RuntimeError("wrapper is not planned")
        return self._device

    @property
    def rank(self) -> int:
        if self._state is None:
            raise RuntimeError("wrapper is not planned")
        return self._rank

    @property
    def retained_bytes(self) -> int:
        """Plan-owned device bytes of this rank (lm_head pages and the cloned norm weight)."""

        if self._state is None:
            raise RuntimeError("wrapper is not planned")
        return int(self._state["retained_bytes"])

    @property
    def arena_bytes(self) -> int:
        """Mapped fabric arena bytes of this rank."""

        if self._state is None:
            raise RuntimeError("wrapper is not planned")
        return int(self._state["arena_bytes"])


__all__ = ["HeadDraftDecodeOutputs", "HeadDraftDecodeTp16Wrapper"]
