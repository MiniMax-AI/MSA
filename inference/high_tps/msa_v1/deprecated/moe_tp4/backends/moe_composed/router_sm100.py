"""CuTe DSL BF16-input, FP32-weight Router for SM100 and SM103."""

from __future__ import annotations

from functools import cache

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cutlass.utils import SmemAllocator

_HIDDEN_SIZE = 6144
_NUM_EXPERTS = 128
_THREADS = 128
_VALUES_PER_THREAD = 8


@cute.jit
def _warp_sum(value: cutlass.Float32) -> cutlass.Float32:
    for shift in cutlass.range_constexpr(5):
        value = value + cute.arch.shuffle_sync_bfly(value, 1 << shift)
    return value


class RouterSm100:
    def __init__(self, tokens: int, threads: int = _THREADS, enable_pdl: bool = True):
        if threads not in (128, 256):
            raise ValueError("Router threads must be 128 or 256")
        self.tokens = tokens
        self.threads = threads
        self.enable_pdl = enable_pdl
        self.k_iterations = _HIDDEN_SIZE // (threads * _VALUES_PER_THREAD)
        self.k_unroll = self.k_iterations if tokens <= 4 else 1

    @cute.jit
    def __call__(
        self,
        hidden: cute.Tensor,
        weight: cute.Tensor,
        logits: cute.Tensor,
        stream: cuda.CUstream,
    ):
        self.kernel(hidden, weight, logits).launch(
            grid=(_NUM_EXPERTS, 1, 1),
            block=(self.threads, 1, 1),
            smem=max(256, self.tokens * (self.threads // 32) * 4),
            stream=stream,
            use_pdl=self.enable_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        hidden: cute.Tensor,
        weight: cute.Tensor,
        logits: cute.Tensor,
    ):
        expert = cute.arch.block_idx()[0]
        thread = cute.arch.thread_idx()[0]
        lane = thread % 32
        warp = thread // 32
        partial = cute.make_rmem_tensor(cute.make_layout(self.tokens), cutlass.Float32)
        for token in cutlass.range_constexpr(self.tokens):
            partial[token] = cutlass.Float32(0.0)

        for iteration in cutlass.range(0, self.k_iterations, 1, unroll=self.k_unroll):
            offset = iteration * (self.threads * _VALUES_PER_THREAD) + thread * 8
            weight_ptr = weight.iterator + expert * _HIDDEN_SIZE + offset
            weight_lo = cute.make_tensor(weight_ptr, cute.make_layout(4)).load()
            weight_hi = cute.make_tensor(weight_ptr + 4, cute.make_layout(4)).load()
            if self.enable_pdl:
                if iteration == 0:
                    cute.arch.griddepcontrol_wait()
            for token in cutlass.range_constexpr(self.tokens):
                hidden_ptr = hidden.iterator + token * _HIDDEN_SIZE + offset
                values = (
                    cute.make_tensor(hidden_ptr, cute.make_layout(8))
                    .load()
                    .to(cutlass.Float32)
                )
                for element in cutlass.range_constexpr(4):
                    partial[token] = (
                        values[element] * weight_lo[element] + partial[token]
                    )
                    partial[token] = (
                        values[element + 4] * weight_hi[element] + partial[token]
                    )

        allocator = SmemAllocator()
        warp_partials = allocator.allocate_tensor(
            element_type=cutlass.Float32,
            layout=cute.make_layout(
                (self.tokens, self.threads // 32), stride=(self.threads // 32, 1)
            ),
            byte_alignment=16,
            swizzle=None,
        )
        for token in cutlass.range_constexpr(self.tokens):
            warp_total = _warp_sum(partial[token])
            if lane == 0:
                warp_partials[token, warp] = warp_total
        cute.arch.sync_threads()

        if thread < self.tokens:
            total = warp_partials[thread, 0]
            for other_warp in cutlass.range_constexpr(1, self.threads // 32):
                total = total + warp_partials[thread, other_warp]
            output_ptr = logits.iterator + thread * _NUM_EXPERTS + expert
            output_ptr.store(total)
        if self.enable_pdl:
            cute.arch.griddepcontrol_launch_dependents()


@cache
def _compiled_kernel(
    tokens: int,
    architecture: tuple[int, int],
    device_index: int,
    threads: int,
    enable_pdl: bool,
):
    if architecture not in ((10, 0), (10, 3)):
        raise ValueError("Router requires SM100 or SM103")
    if not 1 <= tokens <= 8:
        raise ValueError("Router requires Q in [1, 8]")
    from cutlass.cute.runtime import from_dlpack, make_fake_stream

    device = torch.device("cuda", device_index)
    hidden = torch.empty((tokens, _HIDDEN_SIZE), device=device, dtype=torch.bfloat16)
    weight = torch.empty(
        (_NUM_EXPERTS, _HIDDEN_SIZE), device=device, dtype=torch.float32
    )
    logits = torch.empty((tokens, _NUM_EXPERTS), device=device, dtype=torch.float32)
    return cute.compile(
        RouterSm100(tokens, threads=threads, enable_pdl=enable_pdl),
        from_dlpack(hidden, assumed_align=16).mark_layout_dynamic(),
        from_dlpack(weight, assumed_align=16).mark_layout_dynamic(),
        from_dlpack(logits, assumed_align=16).mark_layout_dynamic(),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def get_router_kernel(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    logits: torch.Tensor,
    *,
    threads: int = _THREADS,
    enable_pdl: bool = True,
):
    """Compile outside capture and return the callable Router specialization."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Router JIT compilation is not allowed during Graph capture")
    if threads not in (128, 256) or type(enable_pdl) is not bool:
        raise ValueError(
            "Router threads must be 128 or 256 and enable_pdl must be bool"
        )
    if (
        hidden.dtype != torch.bfloat16
        or hidden.ndim != 2
        or hidden.shape[1] != _HIDDEN_SIZE
    ):
        raise ValueError("hidden must be BF16 [Q, 6144]")
    if weight.dtype != torch.float32 or weight.shape != (_NUM_EXPERTS, _HIDDEN_SIZE):
        raise ValueError("weight must be FP32 [128, 6144]")
    if logits.dtype != torch.float32 or logits.shape != (hidden.shape[0], _NUM_EXPERTS):
        raise ValueError("logits must be FP32 [Q, 128]")
    if not (hidden.is_cuda and weight.is_cuda and logits.is_cuda):
        raise ValueError("Router tensors must be CUDA tensors")
    if not (
        hidden.is_contiguous() and weight.is_contiguous() and logits.is_contiguous()
    ):
        raise ValueError("Router tensors must be contiguous")
    if not (hidden.device == weight.device == logits.device):
        raise ValueError("Router tensors must share a device")
    architecture = torch.cuda.get_device_capability(hidden.device)
    return _compiled_kernel(
        hidden.shape[0], architecture, hidden.device.index, threads, enable_pdl
    )
