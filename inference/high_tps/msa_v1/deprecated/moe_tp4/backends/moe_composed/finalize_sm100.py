"""CuTe DSL routed-and-shared MoE finalize for SM100 and SM103."""

from __future__ import annotations

from functools import cache

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda

_HIDDEN_SIZE = 6144
_TOP_K = 4
_CHANNELS_PER_CTA = 256
_CHANNEL_CTAS = _HIDDEN_SIZE // _CHANNELS_PER_CTA


class FinalizeSm100:
    def __init__(self, tokens: int, enable_pdl: bool = True):
        self.tokens = tokens
        self.enable_pdl = enable_pdl

    @cute.jit
    def __call__(
        self,
        routed: cute.Tensor,
        mapping: cute.Tensor,
        weights: cute.Tensor,
        shared: cute.Tensor,
        output: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(routed, mapping, weights, shared, output).launch(
            grid=(_CHANNEL_CTAS, self.tokens, 1),
            block=(_CHANNELS_PER_CTA, 1, 1),
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        routed: cute.Tensor,
        mapping: cute.Tensor,
        weights: cute.Tensor,
        shared: cute.Tensor,
        output: cute.Tensor,
    ):
        token = cute.arch.block_idx()[1]
        channel = (
            cute.arch.block_idx()[0] * _CHANNELS_PER_CTA + cute.arch.thread_idx()[0]
        )
        if self.enable_pdl:
            cute.arch.griddepcontrol_wait()
        total = cutlass.Float32(0.0)
        for index in cutlass.range_constexpr(_TOP_K):
            row = (mapping.iterator + token * _TOP_K + index).load()
            if row >= 0:
                scale = (weights.iterator + token * _TOP_K + index).load()
                value = (routed.iterator + row * routed.stride[0] + channel).load()
                total = scale.to(cutlass.Float32) * value.to(cutlass.Float32) + total
        shared_value = (shared.iterator + token * _HIDDEN_SIZE + channel).load()
        total = total + shared_value.to(cutlass.Float32)
        (output.iterator + token * _HIDDEN_SIZE + channel).store(
            total.to(cutlass.BFloat16)
        )
        if self.enable_pdl:
            cute.arch.griddepcontrol_launch_dependents()


@cache
def _compiled_kernel(
    tokens: int,
    architecture: tuple[int, int],
    device_index: int,
    enable_pdl: bool,
):
    if architecture not in ((10, 0), (10, 3)):
        raise ValueError("finalize requires SM100 or SM103")
    if not 1 <= tokens <= 8:
        raise ValueError("finalize requires Q in [1, 8]")
    from cutlass.cute.runtime import from_dlpack, make_fake_stream

    device = torch.device("cuda", device_index)
    routed = torch.empty(
        (tokens * _TOP_K, _HIDDEN_SIZE), device=device, dtype=torch.bfloat16
    )
    mapping = torch.empty((tokens * _TOP_K,), device=device, dtype=torch.int32)
    weights = torch.empty((tokens, _TOP_K), device=device, dtype=torch.bfloat16)
    shared = torch.empty((tokens, _HIDDEN_SIZE), device=device, dtype=torch.bfloat16)
    output = torch.empty_like(shared)
    return cute.compile(
        FinalizeSm100(tokens, enable_pdl=enable_pdl),
        from_dlpack(routed, assumed_align=16).mark_layout_dynamic(),
        from_dlpack(mapping, assumed_align=16).mark_layout_dynamic(),
        from_dlpack(weights, assumed_align=16).mark_layout_dynamic(),
        from_dlpack(shared, assumed_align=16).mark_layout_dynamic(),
        from_dlpack(output, assumed_align=16).mark_layout_dynamic(),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def get_finalize_kernel(
    routed: torch.Tensor,
    mapping: torch.Tensor,
    weights: torch.Tensor,
    shared: torch.Tensor,
    output: torch.Tensor,
    *,
    enable_pdl: bool = True,
):
    """Compile outside Graph capture and return a model-specific finalize callable."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "finalize JIT compilation is not allowed during Graph capture"
        )
    if type(enable_pdl) is not bool:
        raise TypeError("enable_pdl must be bool")
    tokens = shared.shape[0]
    if not 1 <= tokens <= 8:
        raise ValueError("finalize requires Q in [1, 8]")
    if (
        routed.dtype != torch.bfloat16
        or routed.ndim != 2
        or routed.shape[1] < _HIDDEN_SIZE
    ):
        raise ValueError("routed must be BF16 [rows, hidden>=6144]")
    if mapping.dtype != torch.int32 or mapping.numel() != tokens * _TOP_K:
        raise ValueError("mapping must have Q*4 int32 entries")
    if weights.dtype != torch.bfloat16 or weights.shape != (tokens, _TOP_K):
        raise ValueError("weights must be BF16 [Q, 4]")
    if shared.dtype != torch.bfloat16 or shared.shape != (tokens, _HIDDEN_SIZE):
        raise ValueError("shared must be BF16 [Q, 6144]")
    if output.dtype != torch.bfloat16 or output.shape != shared.shape:
        raise ValueError("output must be BF16 [Q, 6144]")
    tensors = (routed, mapping, weights, shared, output)
    if not all(tensor.is_cuda and tensor.is_contiguous() for tensor in tensors):
        raise ValueError("finalize tensors must be contiguous CUDA tensors")
    if len({tensor.device for tensor in tensors}) != 1:
        raise ValueError("finalize tensors must share a CUDA device")
    architecture = torch.cuda.get_device_capability(shared.device)
    return _compiled_kernel(tokens, architecture, shared.device.index, enable_pdl)
