"""Python wrapper of the single-token TP16 NextN glue kernel (the MTP / NextN draft chain).

``plan()`` is collective (all 16 ranks, default ``torch.distributed`` group): it packs
this rank's eh_proj slice into kernel pages, clones the two norm weights, keeps a reference
to the embedding table, allocates the per-rank fabric arena and maps the peers. ``run()``
issues one kernel launch on the current stream per call and is CUDA-Graph capturable when
the output tensor is preallocated by the caller. ``close()`` is collective and releases the
arenas.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch

logger = logging.getLogger(__name__)

# Fixed geometry of the layer (mirrors m3_abi.h).
TOKENS = 1
HIDDEN = 7168
PROJ_K = 2 * HIDDEN  # 14336: eh_proj K = [enorm(e) | hnorm(prev_hidden)]
WORLD_SIZE = 16
OWNER_ROWS = HIDDEN // WORLD_SIZE  # 448 output rows of eh_proj (= columns of h) per rank

_PLAN_TENSORS: dict[str, tuple[torch.dtype, tuple[int, ...]]] = {
    "enorm_gamma": (torch.bfloat16, (HIDDEN,)),
    "hnorm_gamma": (torch.bfloat16, (HIDDEN,)),
    "eh_proj_shard": (torch.bfloat16, (OWNER_ROWS, PROJ_K)),
}
_ACTIVATION_SHAPE = (TOKENS, HIDDEN)


class NextnGlueDraftDecodeOutputs(NamedTuple):
    """Output of one glue call: the BF16 [1, 7168] NextN layer input, identical on every rank."""

    h: torch.Tensor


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


def _check_table(tensor: torch.Tensor, device: torch.device) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"embed_table must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype != torch.bfloat16:
        raise TypeError(f"embed_table must have dtype torch.bfloat16, got {tensor.dtype}")
    if tensor.dim() != 2 or tensor.shape[1] != HIDDEN or tensor.shape[0] < 1:
        raise ValueError(
            f"embed_table must have shape (V, {HIDDEN}) with V >= 1, got {tuple(tensor.shape)}"
        )
    if tensor.device != device:
        raise ValueError(f"embed_table must live on {device}, got {tensor.device}")
    if not tensor.is_contiguous():
        raise ValueError("embed_table must be contiguous")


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


class NextnGlueDraftDecodeTp16Wrapper:
    """TP16 NextN glue for one row on 16 SM103 GPUs (the draft chain).

    ``plan()`` once per model, ``run()`` once per draft step. Computation per call (BF16
    layer boundary): ``e = embed_table[tokens[0]]`` (zero when ``positions[0] == 0``),
    ``a = B(RN(RN(e rs_e) RN(1 + enorm_gamma)))`` and
    ``b = B(RN(RN(prev_hidden rs_h) RN(1 + hnorm_gamma)))`` with
    ``rs = (mean(v^2) + 1e-6)^-1/2`` of each row, and ``h = B([a | b] . eh_proj^T)``
    accumulated in FP32 over the complete K = 14336; rank ``r`` computes the columns
    ``[448 r, 448 r + 448)`` and the kernels all-gather the BF16 slices.
    """

    def __init__(self) -> None:
        self._state: dict | None = None
        self._extension = None
        self._device: torch.device | None = None
        self._rank = -1
        self._vocab_size = 0

    # ------------------------------------------------------------------ lifecycle
    def plan(
        self,
        *,
        rank: int,
        world_size: int,
        device: torch.device | int | str,
        embed_table: torch.Tensor,
        enorm_gamma: torch.Tensor,
        hnorm_gamma: torch.Tensor,
        eh_proj_shard: torch.Tensor,
    ) -> None:
        """Pack the eh_proj slice and exchange the fabric arena (collective, synchronizing).

        ``enorm_gamma`` / ``hnorm_gamma`` are cloned and ``eh_proj_shard`` (rows
        ``[448 r, 448 r + 448)`` of ``eh_proj.weight`` for rank ``r``) is re-laid out into
        kernel pages; the caller may release those tensors afterwards. ``embed_table`` is
        read in place (not copied) and must stay allocated and unchanged until ``close()``.
        Re-plan after any weight change.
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
        _check_table(embed_table, resolved)
        tensors = {
            "enorm_gamma": enorm_gamma,
            "hnorm_gamma": hnorm_gamma,
            "eh_proj_shard": eh_proj_shard,
        }
        for name, tensor in tensors.items():
            dtype, shape = _PLAN_TENSORS[name]
            _check_tensor(tensor, name, dtype, shape, resolved)

        from inference.high_tps.msa_v2._build import load_extension

        extension = load_extension("nextn_glue_q1", resolved)
        with torch.cuda.device(resolved):
            state = extension.plan(
                rank,
                world_size,
                resolved.index,
                embed_table,
                *(tensors[name] for name in _PLAN_TENSORS),
            )
        self._extension = extension
        self._state = state
        self._device = resolved
        self._rank = rank
        self._vocab_size = int(embed_table.shape[0])
        logger.debug(
            "high_tps.nextn_glue_q1 planned on rank %d (%s): %d retained, %d arena bytes",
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
        tokens: torch.Tensor,
        prev_hidden: torch.Tensor,
        positions: torch.Tensor,
        *,
        h: torch.Tensor | None = None,
    ) -> NextnGlueDraftDecodeOutputs:
        """Run one glue call (one kernel launch on the current stream).

        ``tokens`` is int32 [1] (the id in ``[0, V)``, identical on every rank), ``prev_hidden``
        BF16 [1, 7168] (the post-norm hidden row of the previous draft step, identical on every
        rank) and ``positions`` int64 [1] (only the predicate ``positions[0] == 0`` is used); all
        three are read on the device. ``h`` is allocated when not provided (not graph-safe);
        with ``h`` provided the call is allocation-free and CUDA-Graph capturable.
        """

        if self._state is None:
            raise RuntimeError("run() requires a planned wrapper (call plan())")
        assert self._device is not None and self._extension is not None
        device = self._device
        _check_tensor(tokens, "tokens", torch.int32, (TOKENS,), device)
        _check_tensor(prev_hidden, "prev_hidden", torch.bfloat16, _ACTIVATION_SHAPE, device)
        _check_tensor(positions, "positions", torch.int64, (TOKENS,), device)
        if h is None:
            h = torch.empty(_ACTIVATION_SHAPE, dtype=torch.bfloat16, device=device)
        _check_tensor(h, "h", torch.bfloat16, _ACTIVATION_SHAPE, device)
        self._extension.run(self._state, tokens, prev_hidden, positions, h)
        return NextnGlueDraftDecodeOutputs(h)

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
    def vocab_size(self) -> int:
        """Row count ``V`` of the planned embedding table."""

        if self._state is None:
            raise RuntimeError("wrapper is not planned")
        return self._vocab_size

    @property
    def retained_bytes(self) -> int:
        """Plan-owned device bytes of this rank (eh_proj pages and the two cloned norm weights)."""

        if self._state is None:
            raise RuntimeError("wrapper is not planned")
        return int(self._state["retained_bytes"])

    @property
    def arena_bytes(self) -> int:
        """Mapped fabric arena bytes of this rank."""

        if self._state is None:
            raise RuntimeError("wrapper is not planned")
        return int(self._state["arena_bytes"])


__all__ = ["NextnGlueDraftDecodeOutputs", "NextnGlueDraftDecodeTp16Wrapper"]
