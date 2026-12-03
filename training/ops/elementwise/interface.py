"""Public API of the die-local elementwise operators: validation, chunk-queue planning and compile cache."""

from __future__ import annotations

import struct
from typing import Optional

import cutlass
import torch
from cutlass import BFloat16, Float32, Int32, Int64

from ops.common import die_queue
from ops.common.die_queue import DieQueueWorkspace
from ops.elementwise import cast as cast_kernels
from ops.elementwise import nvfp4_dequant as dequant_kernels
from ops.elementwise import residual_add as add_kernels

WIDENING_CASTS = {
    (torch.float8_e4m3fn, torch.bfloat16): (cutlass.Float8E4M3FN, BFloat16),
    (torch.bfloat16, torch.float32): (BFloat16, Float32),
}
NVFP4_E4M3_MAX_VALUES = (448, 256)
ELEMENT_MULTIPLE = 16
MAX_DEQUANT_HIDDEN = 1 << 30
_ADD_VECTOR_ELEMS = add_kernels.VECTOR_ELEMS
_DEQUANT_VECTOR_ELEMS = dequant_kernels.VECTOR_ELEMS


def _fp32(value: float) -> float:
    """``value`` rounded to the nearest FP32 number."""
    return struct.unpack("f", struct.pack("f", value))[0]


def _check_workspace(workspace: DieQueueWorkspace) -> None:
    if not isinstance(workspace, DieQueueWorkspace):
        raise TypeError("workspace must be a DieQueueWorkspace")


def _check_dense(tensor: torch.Tensor, name: str, dtype: torch.dtype, workspace: DieQueueWorkspace) -> None:
    """CUDA tensor of ``dtype`` on the workspace device, contiguous, 16-byte aligned, numel a multiple of 16."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    workspace.check_device(tensor, name)
    if tensor.dtype != dtype:
        raise TypeError(f"{name} must be {dtype}, got {tensor.dtype}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    if tensor.data_ptr() % 16:
        raise ValueError(f"{name} must have 16-byte aligned storage")
    if tensor.numel() % ELEMENT_MULTIPLE:
        raise ValueError(f"{name} must have a multiple of {ELEMENT_MULTIPLE} elements, got {tensor.numel()}")


def _output(
    out: Optional[torch.Tensor], shape: torch.Size, dtype: torch.dtype, device: torch.device, workspace
) -> torch.Tensor:
    """``out`` after validation, or a new tensor from the current allocator."""
    if out is None:
        return torch.empty(shape, dtype=dtype, device=device)
    _check_dense(out, "out", dtype, workspace)
    if out.shape != shape:
        raise ValueError(f"out has shape {tuple(out.shape)}, expected {tuple(shape)}")
    return out


def _check_out_without_grad(out: Optional[torch.Tensor], *inputs: Optional[torch.Tensor]) -> None:
    if out is not None and torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in inputs):
        raise RuntimeError("out= does not support automatic differentiation; pass out=None or run under no_grad")


def _queue_arguments(out: torch.Tensor, workspace: DieQueueWorkspace, ctas_per_sm: int) -> tuple:
    """Chunk-queue kernel arguments for the output ``out``, including the grid size."""
    queues = die_queue.plan_chunk_queues(out)
    return (
        queues.offset_elems,
        queues.tickets_0,
        queues.tickets_1,
        queues.first_stripe_0,
        queues.first_stripe_1,
        queues.chunks_per_stripe,
        queues.skip_0,
        queues.skip_1,
        die_queue.grid_size(queues, workspace.sm_count * ctas_per_sm),
    )


def _queue_fakes() -> tuple:
    return (Int64(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0), Int32(0))


def _cast_kernel(capability: tuple[int, int], src: type[cutlass.Numeric], dst: type[cutlass.Numeric]):
    def build():
        kernel = cast_kernels.WideningCast(src, dst)
        return (
            kernel,
            die_queue.fake_vectors(kernel.storage_dtype, kernel.vector_elems),
            die_queue.fake_vectors(dst, kernel.vector_elems),
            die_queue.fake_flat(Int32, die_queue.SM_TABLE_SIZE),
            die_queue.fake_flat(Int32, die_queue.COUNTER_WORDS),
            *_queue_fakes(),
            die_queue.fake_stream(),
        )

    return die_queue.compile_cached(("widening_cast", capability, src, dst), build)


def _add_kernel(capability: tuple[int, int], three_inputs: bool):
    def build():
        return (
            add_kernels.ResidualAdd(three_inputs),
            die_queue.fake_vectors(BFloat16, _ADD_VECTOR_ELEMS),
            die_queue.fake_vectors(BFloat16, _ADD_VECTOR_ELEMS),
            die_queue.fake_vectors(BFloat16, _ADD_VECTOR_ELEMS) if three_inputs else None,
            die_queue.fake_vectors(BFloat16, _ADD_VECTOR_ELEMS),
            die_queue.fake_flat(Int32, die_queue.SM_TABLE_SIZE),
            die_queue.fake_flat(Int32, die_queue.COUNTER_WORDS),
            *_queue_fakes(),
            die_queue.fake_stream(),
        )

    return die_queue.compile_cached(("residual_add", capability, three_inputs), build)


def _dequant_kernel(capability: tuple[int, int], has_row_scale: bool):
    def build():
        return (
            dequant_kernels.Nvfp4RowDequant(has_row_scale),
            die_queue.fake_flat(Int32),
            die_queue.fake_flat(cutlass.Uint8, assumed_align=1),
            die_queue.fake_flat(Float32, 1, assumed_align=4),
            die_queue.fake_flat(Float32, assumed_align=4) if has_row_scale else None,
            die_queue.fake_vectors(BFloat16, _DEQUANT_VECTOR_ELEMS),
            die_queue.fake_flat(Int32, die_queue.SM_TABLE_SIZE),
            die_queue.fake_flat(Int32, die_queue.COUNTER_WORDS),
            Float32(0.0),
            Int64(0),
            Int64(0),
            Int64(0),
            *_queue_fakes(),
            die_queue.fake_stream(),
        )

    return die_queue.compile_cached(("nvfp4_dequant_rows", capability, has_row_scale), build)


# ---------------------------------------------------------------------------------------------------------------------
# Widening cast
# ---------------------------------------------------------------------------------------------------------------------


def _widening_cast(
    x: torch.Tensor, dtype: torch.dtype, out: Optional[torch.Tensor], workspace: DieQueueWorkspace
) -> torch.Tensor:
    _check_workspace(workspace)
    pair = WIDENING_CASTS.get((getattr(x, "dtype", None), dtype))
    if pair is None:
        supported = ", ".join(f"{src} -> {dst}" for src, dst in WIDENING_CASTS)
        raise ValueError(f"unsupported cast {getattr(x, 'dtype', None)} -> {dtype}; supported: {supported}")
    _check_dense(x, "x", x.dtype, workspace)
    out = _output(out, x.shape, dtype, x.device, workspace)
    if out.numel() == 0:
        return out
    src, dst = pair
    vector_elems = cast_kernels.VECTOR_BYTES * 8 // dst.width
    source = x.view(torch.uint8) if src.width == 8 else x
    with die_queue.device_context(x.device):
        kernel = _cast_kernel(workspace.capability, src, dst)
        kernel(
            source.view(-1, vector_elems),
            out.view(-1, vector_elems),
            workspace.sm_table,
            workspace.counters,
            *_queue_arguments(out, workspace, cast_kernels.CTAS_PER_SM),
        )
    return out


class _WideningCastFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dtype, workspace):
        ctx.input_dtype = x.dtype
        return _widening_cast(x, dtype, None, workspace)

    @staticmethod
    def backward(ctx, grad):
        return grad.to(ctx.input_dtype), None, None


def widening_cast(
    x: torch.Tensor,
    dtype: torch.dtype,
    *,
    out: Optional[torch.Tensor] = None,
    workspace: DieQueueWorkspace,
) -> torch.Tensor:
    """``x.to(dtype)`` for the exact widenings ``float8_e4m3fn -> bfloat16`` and ``bfloat16 -> float32``.

    ``x`` must be contiguous, 16-byte aligned and hold a multiple of 16 elements. The result (a new tensor, or
    ``out``: contiguous, 16-byte aligned, ``x.shape``, ``dtype``) is bitwise equal to ``x.to(dtype)``. The gradient
    is ``grad.to(x.dtype)``, as for ``Tensor.to``; ``out=`` is not differentiable.
    """
    _check_out_without_grad(out, x)
    if out is not None:
        return _widening_cast(x, dtype, out, workspace)
    return _WideningCastFunction.apply(x, dtype, workspace)


# ---------------------------------------------------------------------------------------------------------------------
# Residual add
# ---------------------------------------------------------------------------------------------------------------------


def _residual_add(
    a: torch.Tensor,
    b: torch.Tensor,
    c: Optional[torch.Tensor],
    out: Optional[torch.Tensor],
    workspace: DieQueueWorkspace,
) -> torch.Tensor:
    _check_workspace(workspace)
    operands = (("a", a), ("b", b)) if c is None else (("a", a), ("b", b), ("c", c))
    for name, tensor in operands:
        _check_dense(tensor, name, torch.bfloat16, workspace)
        if tensor.shape != a.shape:
            raise ValueError(f"{name} has shape {tuple(tensor.shape)}, a has {tuple(a.shape)}")
    out = _output(out, a.shape, torch.bfloat16, a.device, workspace)
    if out.numel() == 0:
        return out
    with die_queue.device_context(a.device):
        kernel = _add_kernel(workspace.capability, c is not None)
        kernel(
            a.view(-1, _ADD_VECTOR_ELEMS),
            b.view(-1, _ADD_VECTOR_ELEMS),
            None if c is None else c.view(-1, _ADD_VECTOR_ELEMS),
            out.view(-1, _ADD_VECTOR_ELEMS),
            workspace.sm_table,
            workspace.counters,
            *_queue_arguments(out, workspace, add_kernels.CTAS_PER_SM),
        )
    return out


class _ResidualAddFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, c, workspace):
        ctx.three_inputs = c is not None
        return _residual_add(a, b, c, None, workspace)

    @staticmethod
    def backward(ctx, grad):
        return grad, grad, (grad if ctx.three_inputs else None), None


def residual_add(
    a: torch.Tensor,
    b: torch.Tensor,
    c: Optional[torch.Tensor] = None,
    *,
    out: Optional[torch.Tensor] = None,
    workspace: DieQueueWorkspace,
) -> torch.Tensor:
    """``(a + b) + c`` (or ``a + b``) of equally shaped BF16 tensors with PyTorch's roundings: each add in FP32,
    rounded once to BF16, so the result is bitwise ``a + b [+ c]``. Operands (and ``out``) must be contiguous,
    16-byte aligned and hold a multiple of 16 elements. The gradient passes unchanged to every operand; ``out=`` is
    not differentiable."""
    _check_out_without_grad(out, a, b, c)
    if out is not None:
        return _residual_add(a, b, c, out, workspace)
    return _ResidualAddFunction.apply(a, b, c, workspace)


# ---------------------------------------------------------------------------------------------------------------------
# NVFP4 row-wise dequantization
# ---------------------------------------------------------------------------------------------------------------------


def nvfp4_dequant_rows(
    data: torch.Tensor,
    scales: torch.Tensor,
    amax: torch.Tensor,
    *,
    e4m3_max: int = 448,
    row_scale: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    workspace: DieQueueWorkspace,
) -> torch.Tensor:
    """BF16 ``[rows, H]`` from row-wise NVFP4: ``bf16(e2m1 * ((fp32(scale) * amax) / (6 * e4m3_max)))`` per element,
    then ``bf16(fp32(value) * row_scale[row])`` when ``row_scale`` is given.

    Args:
        data: uint8 ``[rows, H / 2]``, contiguous, 16-byte aligned; the low nibble holds the even element.
        scales: uint8 or float8_e4m3fn ``[>= rows, H / 16]`` with row stride ``H / 16`` (one E4M3 scale per 16
            elements of a row, unswizzled).
        amax: FP32 global amax, one element.
        e4m3_max: 448 or 256, the E4M3 maximum the quantizer used; ``1 / (6 * e4m3_max)`` is rounded to FP32 on the
            host.
        row_scale: optional contiguous FP32 ``[rows]``.
        out: optional BF16 ``[rows, H]`` result tensor, contiguous and 16-byte aligned (default: a new tensor).
        workspace: a :class:`DieQueueWorkspace` on the data's device.
    """
    _check_workspace(workspace)
    if not isinstance(data, torch.Tensor) or data.dtype != torch.uint8 or data.dim() != 2:
        raise TypeError("data must be a 2-D uint8 tensor")
    workspace.check_device(data, "data")
    rows, hidden = data.shape[0], 2 * data.shape[1]
    if hidden % 16 or not 0 < hidden < MAX_DEQUANT_HIDDEN:
        raise ValueError(f"H = 2 * data.shape[1] must be a multiple of 16 in [16, {MAX_DEQUANT_HIDDEN}), got {hidden}")
    if not data.is_contiguous() or data.data_ptr() % 16:
        raise ValueError("data must be contiguous with 16-byte aligned storage")
    if not isinstance(scales, torch.Tensor) or scales.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise TypeError("scales must be a uint8 or float8_e4m3fn tensor")
    workspace.check_device(scales, "scales")
    if scales.dim() != 2 or scales.shape[1] != hidden // 16 or scales.shape[0] < rows or not scales.is_contiguous():
        raise ValueError(f"scales must be a contiguous [>= {rows}, {hidden // 16}] tensor, got {tuple(scales.shape)}")
    if not isinstance(amax, torch.Tensor) or amax.dtype != torch.float32 or amax.numel() != 1:
        raise TypeError("amax must be an FP32 tensor with one element")
    workspace.check_device(amax, "amax")
    if e4m3_max not in NVFP4_E4M3_MAX_VALUES:
        raise ValueError(f"e4m3_max must be one of {NVFP4_E4M3_MAX_VALUES}, got {e4m3_max}")
    if row_scale is not None:
        if not isinstance(row_scale, torch.Tensor) or row_scale.dtype != torch.float32:
            raise TypeError("row_scale must be an FP32 tensor")
        workspace.check_device(row_scale, "row_scale")
        if tuple(row_scale.shape) != (rows,) or not row_scale.is_contiguous():
            raise ValueError(f"row_scale must be a contiguous tensor of shape [{rows}]")
    out = _output(out, torch.Size((rows, hidden)), torch.bfloat16, data.device, workspace)
    if rows == 0:
        return out
    with die_queue.device_context(data.device):
        kernel = _dequant_kernel(workspace.capability, row_scale is not None)
        kernel(
            data.view(torch.int32).view(-1),
            scales.view(torch.uint8).view(-1),
            amax.view(1),
            row_scale,
            out.view(-1, _DEQUANT_VECTOR_ELEMS),
            workspace.sm_table,
            workspace.counters,
            _fp32(1.0 / (6.0 * e4m3_max)),
            hidden,
            *dequant_kernels.row_division_magic(hidden),
            *_queue_arguments(out, workspace, dequant_kernels.CTAS_PER_SM),
        )
    return out
