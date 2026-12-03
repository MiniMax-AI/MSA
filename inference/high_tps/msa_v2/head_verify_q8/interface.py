"""Python wrapper of the verify-step head kernel (eight rows per step) on 16 or 8 ranks.

``plan()`` is collective (all ranks of the default ``torch.distributed`` group): it packs
this rank's lm_head shard into kernel pages, allocates the per-rank arena and maps the
peers. ``run()`` issues one short chain of three dependent launches on the current
stream per verify step and is CUDA-Graph capturable when every output tensor is
preallocated by the caller. ``close()`` is collective and releases the arenas.

Two forms, two builds of the same sources: :class:`HeadVerifyDecodeTp16Wrapper` on 16 ranks
(``head_verify_q8``: 12504 vocab rows per rank, fabric-mapped arenas) and
:class:`HeadVerifyDecodeTp8Wrapper` on the 8 GPUs of one node (``head_verify_q8_tp8``: 25008
rows per rank, CUDA-IPC-mapped arenas, a persistent grid of 148 CTAs that needs at least 148
SMs).
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch

logger = logging.getLogger(__name__)

# Fixed geometry of the layer (mirrors m3_abi.h).
TOKENS = 8
HIDDEN = 7168
WORLD_SIZE = 16
WORLD_SIZES = (16, 8)  # the group sizes of the two forms
VOCAB = 200064
VOCAB_PAD = 64
VOCAB_PADDED = -(-VOCAB // VOCAB_PAD) * VOCAB_PAD  # 200064
VOCAB_SHARD = VOCAB_PADDED // WORLD_SIZE  # 12504 rows of lm_head per rank (16 ranks)
_EXTENSIONS = {16: "head_verify_q8", 8: "head_verify_q8_tp8"}


def vocab_shard(world_size: int) -> int:
    """lm_head rows of one rank: rows ``[shard r, shard (r + 1))`` of ``lm_head.weight`` belong to rank ``r``."""

    if world_size not in WORLD_SIZES:
        raise ValueError(f"world_size must be one of {WORLD_SIZES}, got {world_size}")
    return VOCAB_PADDED // world_size


def _plan_tensors(world_size: int) -> dict[str, tuple[torch.dtype, tuple[int, ...]]]:
    return {
        "norm_gamma": (torch.bfloat16, (HIDDEN,)),
        "lm_head_shard": (torch.bfloat16, (vocab_shard(world_size), HIDDEN)),
    }


_ACTIVATION_SHAPE = (TOKENS, HIDDEN)


class HeadVerifyDecodeOutputs(NamedTuple):
    """Outputs of one verify step: int32 [8] ids, int32 [1] accept length, BF16 [8, 7168], FP32 [8]."""

    target_predict: torch.Tensor
    accept_len: torch.Tensor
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


class _HeadVerifyDecode:
    """Verify-step head for 8 rows on ``_WORLD_SIZE`` SM103 GPUs (one build per group size).

    ``plan()`` once per model, ``run()`` once per verify step. Computation per step (BF16
    layer boundary): ``hidden_norm = B(RN(RN(z rs) RN(1 + gamma)))`` with
    ``z = RN(FP32(hidden) + FP32(residual))`` and ``rs = (mean(z^2) + 1e-6)^-1/2``, the BF16
    logits of the 200064-wide vocabulary against this rank's lm_head shard (12504 rows on
    16 ranks, 25008 on 8), the global argmax per row (value descending, smaller id on ties)
    merged across the ranks inside the kernels, and ``accept_len`` = the override when
    positive, else one plus the number of leading ``draft_tokens[1..7]`` equal to
    ``target_predict[0..6]``.
    """

    _WORLD_SIZE = 0  # the group size of the form
    _MIN_SMS = 0  # SMs the form's persistent grid needs (0: no fixed grid)

    def __init__(self) -> None:
        self._state: dict | None = None
        self._extension = None
        self._device: torch.device | None = None
        self._rank = -1
        self._world_size = 0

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
        """Pack the lm_head shard and exchange the arena (collective, synchronizing).

        ``norm_gamma`` is cloned and ``lm_head_shard`` (rows ``[shard r, shard (r + 1))`` of
        ``lm_head.weight`` for rank ``r``, ``shard = vocab_shard(world_size)``) is re-laid out
        into kernel pages; the caller may release its tensors afterwards. Re-plan after any
        weight change.
        """

        if self._state is not None:
            raise RuntimeError("plan() called twice; call close() before re-planning")
        if not torch.distributed.is_initialized():
            raise RuntimeError(
                "torch.distributed must be initialized before plan()"
            )
        if world_size != self._WORLD_SIZE:
            raise ValueError(f"{type(self).__name__} runs on {self._WORLD_SIZE} ranks, got world_size {world_size}")
        if torch.distributed.get_world_size() != world_size:
            raise ValueError(f"the process group must have world size {world_size}")
        if not 0 <= rank < world_size or torch.distributed.get_rank() != rank:
            raise ValueError(
                f"rank must match the process-group rank in [0, {world_size})"
            )
        resolved = _resolve_device(device)
        if self._MIN_SMS:
            # Agreed on every rank before the collective arena exchange, so no rank is left waiting in it.
            sms = torch.cuda.get_device_properties(resolved).multi_processor_count
            error = None if sms >= self._MIN_SMS else f"{resolved} has {sms} SMs; the kernels need at least {self._MIN_SMS}"
            errors: list[str | None] = [None] * world_size
            torch.distributed.all_gather_object(errors, error)
            for r, e in enumerate(errors):
                if e is not None:
                    raise RuntimeError(f"plan() failed on rank {r}: {e}")
        plan_tensors = _plan_tensors(world_size)
        tensors = {"norm_gamma": norm_gamma, "lm_head_shard": lm_head_shard}
        for name, tensor in tensors.items():
            dtype, shape = plan_tensors[name]
            _check_tensor(tensor, name, dtype, shape, resolved)

        from inference.high_tps.msa_v2._build import load_extension

        extension = load_extension(_EXTENSIONS[world_size], resolved)
        with torch.cuda.device(resolved):
            state = extension.plan(
                rank,
                world_size,
                resolved.index,
                *(tensors[name] for name in plan_tensors),
            )
        self._extension = extension
        self._state = state
        self._device = resolved
        self._rank = rank
        self._world_size = world_size
        logger.debug(
            "high_tps.%s planned on rank %d (%s): %d retained, %d arena bytes",
            _EXTENSIONS[world_size],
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
        hidden: torch.Tensor,
        residual: torch.Tensor,
        draft_tokens: torch.Tensor,
        accept_override: torch.Tensor,
        *,
        target_predict: torch.Tensor | None = None,
        accept_len: torch.Tensor | None = None,
        hidden_norm: torch.Tensor | None = None,
        top_logit: torch.Tensor | None = None,
    ) -> HeadVerifyDecodeOutputs:
        """Run one verify step (three dependent launches on the current stream).

        ``hidden`` and ``residual`` are BF16 [8, 7168] (the ``hidden_states`` and
        ``residual_out`` of the last layer, identical on every rank); ``draft_tokens`` is
        int32 [8] = ``[bonus, d1 .. d7]`` and ``accept_override`` an int32 [1] device word
        (0 = greedy compare, k in [1, 8] = accept exactly k); both are read on the device.
        Outputs are allocated when not provided (not graph-safe); with all four provided
        the call is allocation-free and CUDA-Graph capturable.
        """

        if self._state is None:
            raise RuntimeError("run() requires a planned wrapper (call plan())")
        assert self._device is not None and self._extension is not None
        device = self._device
        bf16, act = torch.bfloat16, _ACTIVATION_SHAPE
        _check_tensor(hidden, "hidden", bf16, act, device)
        _check_tensor(residual, "residual", bf16, act, device)
        _check_tensor(draft_tokens, "draft_tokens", torch.int32, (TOKENS,), device)
        _check_tensor(accept_override, "accept_override", torch.int32, (1,), device)
        if target_predict is None:
            target_predict = torch.empty((TOKENS,), dtype=torch.int32, device=device)
        if accept_len is None:
            accept_len = torch.empty((1,), dtype=torch.int32, device=device)
        if hidden_norm is None:
            hidden_norm = torch.empty(act, dtype=bf16, device=device)
        if top_logit is None:
            top_logit = torch.empty((TOKENS,), dtype=torch.float32, device=device)
        _check_tensor(target_predict, "target_predict", torch.int32, (TOKENS,), device)
        _check_tensor(accept_len, "accept_len", torch.int32, (1,), device)
        _check_tensor(hidden_norm, "hidden_norm", bf16, act, device)
        _check_tensor(top_logit, "top_logit", torch.float32, (TOKENS,), device)
        self._extension.run(
            self._state,
            hidden,
            residual,
            draft_tokens,
            accept_override,
            target_predict,
            accept_len,
            hidden_norm,
            top_logit,
        )
        return HeadVerifyDecodeOutputs(target_predict, accept_len, hidden_norm, top_logit)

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
    def world_size(self) -> int:
        if self._state is None:
            raise RuntimeError("wrapper is not planned")
        return self._world_size

    @property
    def retained_bytes(self) -> int:
        """Plan-owned device bytes of this rank (lm_head pages and the cloned norm weight)."""

        if self._state is None:
            raise RuntimeError("wrapper is not planned")
        return int(self._state["retained_bytes"])

    @property
    def arena_bytes(self) -> int:
        """Mapped arena bytes of this rank."""

        if self._state is None:
            raise RuntimeError("wrapper is not planned")
        return int(self._state["arena_bytes"])


class HeadVerifyDecodeTp16Wrapper(_HeadVerifyDecode):
    """Verify-step head for 8 rows on 16 SM103 GPUs (12504 lm_head rows per rank)."""

    _WORLD_SIZE = 16


class HeadVerifyDecodeTp8Wrapper(_HeadVerifyDecode):
    """Verify-step head for 8 rows on the 8 SM103 GPUs of one node (25008 lm_head rows per rank).

    Its kernels run a persistent grid of 148 CTAs: ``plan()`` refuses, on every rank, a device
    with fewer than 148 SMs.
    """

    _WORLD_SIZE = 8
    _MIN_SMS = 148


__all__ = ["HeadVerifyDecodeOutputs", "HeadVerifyDecodeTp16Wrapper", "HeadVerifyDecodeTp8Wrapper", "vocab_shard"]
