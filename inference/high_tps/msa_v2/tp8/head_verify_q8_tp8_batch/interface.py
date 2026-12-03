"""Python wrapper of the batched verify-step head kernel (eight rows per request, 2 .. 64 requests per call) on the 8 ranks
of one node of 8 SM103 GPUs.

``plan()`` is collective (all ranks of the default ``torch.distributed`` group): it packs
this rank's lm_head shard into the GEMM's weight blocks, allocates the per-rank arena and maps the
peers through CUDA IPC. ``run()`` issues one short chain of three dependent launches on the
current stream per verify step and is CUDA-Graph capturable when every output tensor is
preallocated by the caller. ``close()`` is collective and releases the arenas.

Every rank holds 25008 vocab rows; the build (``head_verify_q8_tp8_batch``: 148 CTAs, a request
table of up to 64 requests per call) streams the shard as one tensor-core GEMM over the call's rows.
A call works on the rows ``[0, 8 B)`` of its capacity-sized buffers, ``B`` the device word
``num_requests``; row ``8 b + j`` belongs to request ``slots[b]``, whose id indexes ``draft_tokens``,
``accept_override`` and ``accept_len``. Every row's result is the same whatever the other rows of the
call. A step of one request is served by the single-request head
(``inference.high_tps.msa_v2.head_verify_q8.HeadVerifyDecodeTp8Wrapper``).
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch

logger = logging.getLogger(__name__)

# Fixed geometry of the layer (mirrors m3_abi.h).
TOKENS = 8
HIDDEN = 7168
WORLD_SIZE = 8
VOCAB = 200064
VOCAB_PAD = 64
VOCAB_PADDED = -(-VOCAB // VOCAB_PAD) * VOCAB_PAD  # 200064
VOCAB_SHARD = VOCAB_PADDED // WORLD_SIZE  # 25008 rows of lm_head per rank
MAX_REQUESTS = 64  # requests per call of the build (M3_HEAD_BCAP)
MIN_REQUESTS = 2  # a step of one request is served by the single-request head
_MIN_SMS = 148  # the kernels' persistent grid (M3_GRID): one CTA per SM
_EXTENSION = "head_verify_q8_tp8_batch"


def _check_world_size(world_size: int) -> int:
    if world_size != WORLD_SIZE:
        raise ValueError(f"the batched head is built for {WORLD_SIZE} ranks on one node, got world size {world_size}")
    return world_size


def vocab_shard(world_size: int) -> int:
    """lm_head rows of one rank: rows ``[shard r, shard (r + 1))`` of ``lm_head.weight`` belong to rank ``r``."""

    return VOCAB_PADDED // _check_world_size(world_size)


def max_requests(world_size: int) -> int:
    """Requests one call of the build serves at most (64)."""

    _check_world_size(world_size)
    return MAX_REQUESTS


def _plan_tensors(world_size: int) -> dict[str, tuple[torch.dtype, tuple[int, ...]]]:
    return {
        "norm_gamma": (torch.bfloat16, (HIDDEN,)),
        "lm_head_shard": (torch.bfloat16, (vocab_shard(world_size), HIDDEN)),
    }


class HeadVerifyDecodeOutputs(NamedTuple):
    """Outputs of one verify step: int32 [rows] ids, int32 [requests] accept lengths, BF16 [rows, 7168], FP32 [rows]."""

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


def _plan_problems(
    rank: int, world_size: int, device: torch.device | int | str, tensors: dict[str, torch.Tensor]
) -> list[str]:
    """This rank's reasons why ``plan`` cannot run (empty when it can); no collective."""

    problems = []
    if torch.distributed.get_world_size() != world_size:
        problems.append(f"the process group has {torch.distributed.get_world_size()} ranks; the batched head needs "
                        f"{world_size}")
    if not 0 <= rank < world_size or torch.distributed.get_rank() != rank:
        problems.append(f"rank {rank} is not this process's rank {torch.distributed.get_rank()} in [0, {world_size})")
    try:
        resolved = _resolve_device(device)
    except ValueError as error:
        return problems + [str(error)]
    try:
        sms = torch.cuda.get_device_properties(resolved).multi_processor_count
    except (AssertionError, RuntimeError) as error:  # raised on this rank alone: report it, do not skip the agreement
        return problems + [f"{resolved}: {error}"]
    if sms < _MIN_SMS:
        problems.append(f"{resolved} has {sms} SMs; the kernels need at least {_MIN_SMS}")
    plan_tensors = _plan_tensors(world_size)
    for name, tensor in tensors.items():
        dtype, shape = plan_tensors[name]
        try:
            _check_tensor(tensor, name, dtype, shape, resolved)
        except (TypeError, ValueError) as error:
            problems.append(str(error))
    return problems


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


class HeadVerifyDecodeTp8BatchWrapper:
    """Batched verify-step head for eight rows per request on the 8 SM103 GPUs of one node.

    ``plan()`` once per model, ``run()`` once per verify step. Computation per row (BF16
    layer boundary): ``hidden_norm = B(RN(RN(z rs) RN(1 + gamma)))`` with
    ``z = RN(FP32(hidden) + FP32(residual))`` and ``rs = (mean(z^2) + 1e-6)^-1/2``, the BF16
    logits of the 200064-wide vocabulary against this rank's 25008-row lm_head shard, the
    global argmax per row (value descending, smaller id on ties) merged across the ranks
    inside the kernels, and per request ``accept_len`` = the override when positive, else one
    plus the number of leading ``draft_tokens[1..7]`` equal to the request's
    ``target_predict[0..6]``.
    """

    def __init__(self) -> None:
        self._state: dict | None = None
        self._extension = None
        self._device: torch.device | None = None
        self._rank = -1
        self._world_size = 0
        self._max_requests = MAX_REQUESTS

    # ------------------------------------------------------------------ lifecycle
    def plan(
        self,
        *,
        rank: int,
        world_size: int,
        device: torch.device | int | str,
        norm_gamma: torch.Tensor,
        lm_head_shard: torch.Tensor,
        max_requests: int | None = None,
    ) -> None:
        """Pack the lm_head shard and exchange the arena (collective, synchronizing).

        ``norm_gamma`` is cloned and ``lm_head_shard`` (rows ``[shard r, shard (r + 1))`` of
        ``lm_head.weight`` for rank ``r``, ``shard = vocab_shard(8)``) is re-laid out
        into the GEMM's weight blocks; the caller may release its tensors afterwards. Re-plan after any
        weight change. ``max_requests`` is the requests the caller serves per call (2 .. 64,
        default 64): it sizes the buffers ``run()`` takes.

        ``world_size`` and ``max_requests`` are checked first (``ValueError``; every rank passes the
        same values). Before its first collective every rank then checks the process group (8 ranks,
        ``rank`` is this process's rank), its GPU (at least 148 SMs) and the two tensors; one
        all_gather_object combines the results, and every rank raises ``RuntimeError`` when any
        rank failed. The extension agrees on its own rank-local steps (weight packing, kernel
        residency, arena allocation) the same way before the arena exchange.
        """

        if self._state is not None:
            raise RuntimeError("plan() called twice; call close() before re-planning")
        if not torch.distributed.is_initialized():
            raise RuntimeError(
                "torch.distributed must be initialized before plan()"
            )
        _check_world_size(world_size)
        if max_requests is None:
            max_requests = MAX_REQUESTS
        if not MIN_REQUESTS <= max_requests <= MAX_REQUESTS:
            raise ValueError(f"max_requests must lie in [{MIN_REQUESTS}, {MAX_REQUESTS}]; a step of one request is served "
                             f"by inference.high_tps.msa_v2.head_verify_q8.HeadVerifyDecodeTp8Wrapper")
        plan_tensors = _plan_tensors(world_size)
        tensors = {"norm_gamma": norm_gamma, "lm_head_shard": lm_head_shard}
        # Agreed on every rank before the collective arena exchange, so no rank is left waiting in it.
        errors: list[list[str] | None] = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(errors, _plan_problems(rank, world_size, device, tensors))
        failed = [(r, e) for r, e in enumerate(errors) if e]
        if failed:
            raise RuntimeError(f"plan() failed its checks on rank(s) {[r for r, _ in failed]}: "
                               + " | ".join(f"rank {r}: {'; '.join(e)}" for r, e in failed))
        resolved = _resolve_device(device)

        from inference.high_tps.msa_v2._build import load_extension

        extension = load_extension(_EXTENSION, resolved)
        if int(extension.MAX_REQUESTS) != MAX_REQUESTS:
            raise RuntimeError(f"the {_EXTENSION} build serves {extension.MAX_REQUESTS} requests per call; "
                               f"expected {MAX_REQUESTS}")
        with torch.cuda.device(resolved):
            state = extension.plan(
                rank,
                world_size,
                resolved.index,
                *(tensors[name] for name in plan_tensors),
                int(max_requests),
            )
        self._extension = extension
        self._state = state
        self._device = resolved
        self._rank = rank
        self._world_size = world_size
        self._max_requests = int(max_requests)
        logger.debug(
            "high_tps.%s planned on rank %d (%s): %d retained, %d arena bytes",
            _EXTENSION,
            rank,
            resolved,
            state["retained_bytes"],
            state["arena_bytes"],
        )

    def close(self) -> None:
        """Release the arena mappings (collective, idempotent)."""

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
        num_requests: torch.Tensor,
        slots: torch.Tensor,
        rows_cap: int | None = None,
        target_predict: torch.Tensor | None = None,
        accept_len: torch.Tensor | None = None,
        hidden_norm: torch.Tensor | None = None,
        top_logit: torch.Tensor | None = None,
    ) -> HeadVerifyDecodeOutputs:
        """Run one verify step (three dependent launches on the current stream).

        With ``R = max_requests`` of the wrapper and ``N = 8 R``: ``hidden`` and ``residual`` are BF16
        [N, 7168] (the ``hidden_states`` and ``residual_out`` of the last layer over the step's rows,
        identical on every rank); ``draft_tokens`` is int32 [8 R] = ``[bonus, d1 .. d7]`` per request
        id (or the table's [R, 8] plane) and ``accept_override`` int32 [R] per request id (0 =
        greedy compare, k in [1, 8] = accept exactly k). ``num_requests`` (int32 [1], the requests ``B``
        of the call, 2 .. R) and ``slots`` (int32 [R], the request id of the rows ``[8 b, 8 b + 8)``)
        are device words; ``rows_cap`` (a multiple of 8 with ``8 B <= rows_cap <= N`` and
        ``rows_cap >= 16``) sets the launch grids (default ``N``). All of them are read on the device.
        Outputs (``target_predict`` int32 [N] by row, ``accept_len`` int32 [R] by request id,
        ``hidden_norm`` [N, 7168], ``top_logit`` fp32 [N]) are allocated when not provided (not
        graph-safe); with all four provided the call is allocation-free and CUDA-Graph capturable.
        """

        if self._state is None:
            raise RuntimeError("run() requires a planned wrapper (call plan())")
        assert self._device is not None and self._extension is not None
        device = self._device
        R = self.max_requests
        rows = TOKENS * R
        bf16, act = torch.bfloat16, (rows, HIDDEN)
        _check_tensor(hidden, "hidden", bf16, act, device)
        _check_tensor(residual, "residual", bf16, act, device)
        if draft_tokens.dim() == 2:  # the request table's [R, 8] plane
            _check_tensor(draft_tokens, "draft_tokens", torch.int32, (R, TOKENS), device)
            draft_tokens = draft_tokens.view(-1)
        else:
            _check_tensor(draft_tokens, "draft_tokens", torch.int32, (TOKENS * R,), device)
        _check_tensor(accept_override, "accept_override", torch.int32, (R,), device)
        _check_tensor(num_requests, "num_requests", torch.int32, (1,), device)
        _check_tensor(slots, "slots", torch.int32, (R,), device)
        rows_cap = rows if rows_cap is None else int(rows_cap)
        low = TOKENS * MIN_REQUESTS
        if rows_cap % TOKENS or not low <= rows_cap <= rows:
            raise ValueError(f"rows_cap must be a multiple of {TOKENS} in [{low}, {rows}]")
        if target_predict is None:
            target_predict = torch.empty((rows,), dtype=torch.int32, device=device)
        if accept_len is None:
            accept_len = torch.empty((R,), dtype=torch.int32, device=device)
        if hidden_norm is None:
            hidden_norm = torch.empty(act, dtype=bf16, device=device)
        if top_logit is None:
            top_logit = torch.empty((rows,), dtype=torch.float32, device=device)
        _check_tensor(target_predict, "target_predict", torch.int32, (rows,), device)
        _check_tensor(accept_len, "accept_len", torch.int32, (R,), device)
        _check_tensor(hidden_norm, "hidden_norm", bf16, act, device)
        _check_tensor(top_logit, "top_logit", torch.float32, (rows,), device)
        self._extension.run(
            self._state,
            hidden,
            residual,
            draft_tokens,
            accept_override,
            num_requests,
            slots,
            rows_cap,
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
    def max_requests(self) -> int:
        """Requests the planned wrapper serves per call (2 .. 64)."""

        if self._state is None:
            raise RuntimeError("wrapper is not planned")
        return self._max_requests

    @property
    def retained_bytes(self) -> int:
        """Plan-owned device bytes of this rank (the lm_head weight blocks, the cloned norm weight and the split-K
        partial scratch of the shard GEMM)."""

        if self._state is None:
            raise RuntimeError("wrapper is not planned")
        return int(self._state["retained_bytes"])

    @property
    def arena_bytes(self) -> int:
        """Mapped arena bytes of this rank."""

        if self._state is None:
            raise RuntimeError("wrapper is not planned")
        return int(self._state["arena_bytes"])


__all__ = ["MAX_REQUESTS", "MIN_REQUESTS", "WORLD_SIZE", "HeadVerifyDecodeOutputs", "HeadVerifyDecodeTp8BatchWrapper",
           "max_requests", "vocab_shard"]
