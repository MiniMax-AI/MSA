"""Host constants and checks shared by the MSA v2 attention entry points.

A leaf module: it imports no other attention module, so the public interface
and every private backend can use it without importing each other.
"""

from __future__ import annotations

from typing import Optional

import cutlass.cute as cute
import torch

HEAD_DIM = 256
HEAD_DIM_V = 192
SPARSE_BLOCK_SIZE = 16
TOPK_CAPACITY = 128


def _make_fake_tensor(dtype, shape, *, stride_order, assumed_align: int = 16):
    return cute.runtime.make_fake_compact_tensor(
        dtype,
        shape,
        stride_order=stride_order,
        assumed_align=assumed_align,
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _normalize_cuda_device(device: torch.device) -> torch.device:
    device = torch.device(device)
    _require(device.type == "cuda", f"device must be CUDA, got {device}")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def _check_cuda_contiguous(
    tensor: torch.Tensor,
    *,
    name: str,
    reference: Optional[torch.Tensor] = None,
    alignment: Optional[int] = None,
    canonical_stride: bool = False,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    _require(tensor.is_cuda, f"{name} must be a CUDA tensor")
    _require(tensor.is_contiguous(), f"{name} must be contiguous")
    if canonical_stride:
        expected_stride = []
        running_stride = 1
        for extent in reversed(tensor.shape):
            expected_stride.append(running_stride)
            running_stride *= int(extent)
        expected_stride.reverse()
        _require(
            tuple(tensor.stride()) == tuple(expected_stride),
            f"{name} must use canonical contiguous strides "
            f"{tuple(expected_stride)}, got {tuple(tensor.stride())}",
        )
    if reference is not None:
        _require(
            tensor.device == reference.device, f"{name} must be on {reference.device}"
        )
    if alignment is not None:
        _require(
            tensor.data_ptr() % alignment == 0,
            f"{name} must be {alignment}-byte aligned",
        )
