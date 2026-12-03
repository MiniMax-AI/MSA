"""Python wrapper of the TP16 dense MLP decode kernel at ONE token per step (the plain decode row).

``plan()`` is collective (all 16 ranks, default ``torch.distributed`` group): it packs
this rank's gate / up and down weight slices into kernel pages, allocates the per-rank
fabric arena and maps the peers. ``run()`` launches one kernel on the current stream per
decode step and is CUDA-Graph capturable when every output tensor is preallocated by the
caller. ``close()`` is collective and releases the arenas.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch

logger = logging.getLogger(__name__)

# Fixed geometry of the layer (mirrors m3_abi.h).
TOKENS = 1
HIDDEN = 7168
HIDDEN_GROUPS = HIDDEN // 32  # 224 MXFP8 groups per hidden row
WORLD_SIZE = 16
INTERMEDIATE = 14336  # dense intermediate size F
INTERMEDIATE_SLICE = INTERMEDIATE // WORLD_SIZE  # 896: this rank's contiguous F slice
INTERMEDIATE_SLICE_GROUPS = INTERMEDIATE_SLICE // 32  # 28

_PLAN_TENSORS: dict[str, tuple[torch.dtype, tuple[int, ...]]] = {
    "norm_weight": (torch.bfloat16, (HIDDEN,)),
    "gate_up": (torch.uint8, (2 * INTERMEDIATE_SLICE, HIDDEN)),
    "gate_up_scales": (torch.uint8, (2 * INTERMEDIATE_SLICE, HIDDEN_GROUPS)),
    "down": (torch.uint8, (HIDDEN, INTERMEDIATE_SLICE)),
    "down_scales": (torch.uint8, (HIDDEN, INTERMEDIATE_SLICE_GROUPS)),
}
_ACTIVATION_SHAPE = (TOKENS, HIDDEN)


class DenseMlpDecodeQ1Outputs(NamedTuple):
    """Outputs of one decode step: three BF16 [1, 7168] tensors."""

    hidden_states: torch.Tensor
    residual_out: torch.Tensor
    output: torch.Tensor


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


class DenseMlpDecodeQ1Tp16Wrapper:
    """TP16 dense MLP decode layer for ONE token on 16 SM103 GPUs.

    ``plan()`` once per model, ``run()`` once per decode step. Computation per step
    (BF16 layer boundary): ``residual_out = B(attn_out + residual)``, Gemma RMSNorm and
    MXFP8 quantization of the normalized rows, the MXFP8 gate / up projection of this
    rank's contiguous 896-wide slice of the 14336-wide intermediate dimension, the
    SwiGLU activation (one BF16 rounding), the MXFP8 down projection over the slice (one
    BF16 rounding per rank partial), the TP16 FP32 reduce-scatter / all-gather,
    ``hidden_states`` and ``output = B(hidden_states + residual_out)`` complete on every
    rank.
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
        norm_weight: torch.Tensor,
        gate_up: torch.Tensor,
        gate_up_scales: torch.Tensor,
        down: torch.Tensor,
        down_scales: torch.Tensor,
    ) -> None:
        """Pack the weight slices and exchange the fabric arena (collective, synchronizing).

        ``norm_weight`` is cloned and the two weight slices are re-laid out into kernel
        pages; the caller may release its tensors afterwards. Re-plan after any weight
        change.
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
        tensors = {
            "norm_weight": norm_weight,
            "gate_up": gate_up,
            "gate_up_scales": gate_up_scales,
            "down": down,
            "down_scales": down_scales,
        }
        for name, tensor in tensors.items():
            dtype, shape = _PLAN_TENSORS[name]
            _check_tensor(tensor, name, dtype, shape, resolved)

        from inference.high_tps.msa_v2._build import load_extension

        extension = load_extension("dense_mlp_q1", resolved)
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
            "high_tps.dense_mlp_q1 planned on rank %d (%s): %d retained, %d arena bytes",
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
        attn_out: torch.Tensor,
        residual: torch.Tensor,
        *,
        hidden_states: torch.Tensor | None = None,
        residual_out: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
    ) -> DenseMlpDecodeQ1Outputs:
        """Run one decode step (one kernel launch on the current stream).

        ``attn_out`` and ``residual`` are BF16 [1, 7168] (the attention output and the
        attention ``residual_out`` of this step). Outputs are allocated when not
        provided (not graph-safe); with all three provided the call is allocation-free
        and CUDA-Graph capturable.
        """

        if self._state is None:
            raise RuntimeError("run() requires a planned wrapper (call plan())")
        assert self._device is not None and self._extension is not None
        device = self._device
        bf16, act = torch.bfloat16, _ACTIVATION_SHAPE
        _check_tensor(attn_out, "attn_out", bf16, act, device)
        _check_tensor(residual, "residual", bf16, act, device)
        if hidden_states is None:
            hidden_states = torch.empty(act, dtype=bf16, device=device)
        if residual_out is None:
            residual_out = torch.empty(act, dtype=bf16, device=device)
        if output is None:
            output = torch.empty(act, dtype=bf16, device=device)
        _check_tensor(hidden_states, "hidden_states", bf16, act, device)
        _check_tensor(residual_out, "residual_out", bf16, act, device)
        _check_tensor(output, "output", bf16, act, device)
        self._extension.run(
            self._state,
            attn_out,
            residual,
            hidden_states,
            residual_out,
            output,
        )
        return DenseMlpDecodeQ1Outputs(hidden_states, residual_out, output)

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
        """Plan-owned device bytes of this rank (weight pages and the cloned norm weight)."""

        if self._state is None:
            raise RuntimeError("wrapper is not planned")
        return int(self._state["retained_bytes"])

    @property
    def arena_bytes(self) -> int:
        """Mapped fabric arena bytes of this rank."""

        if self._state is None:
            raise RuntimeError("wrapper is not planned")
        return int(self._state["arena_bytes"])


__all__ = ["DenseMlpDecodeQ1Outputs", "DenseMlpDecodeQ1Tp16Wrapper"]
