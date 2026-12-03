"""Fused score + exact TopK windows of the Q4KV4 batch indexer (plan layer).

``PagedIndexer`` plans every Q4KV4 row window with the two-kernel route (a score
GEMM that writes the dense score surface, then the TopK kernel). Before it binds
the window's schedule it asks the fused extend kernel
(``q4kv4.fused_extend_plan.plan_launch``) whether it takes the window's score
launch. The claim depends on host plan facts only (device, score family, score
dtype, grid, task count), never on a KV length or on score content, so
it stays valid when ``refresh`` changes the lengths. A taken window keeps the
two-kernel route's row window, family, task table and grid, and runs one fused
launch that scores the rows and writes their exact top-128 blocks itself: no
score surface is written and the TopK kernel is not launched.
``run(select=False)`` keeps the two-kernel score launch, which writes the
surface.

The claim names a window runner class, built at plan from a :class:`WindowView`,
whose ``bind(q, k_cache, k_scale, sm_scale)`` returns the launch callable of one
layer's inputs, and the sizes of two int32 device buffers: ``zero`` (one per
window, zeroed with a stream memset at ``plan`` and at every ``refresh``, so a
refresh captured in a CUDA Graph zeroes it in the graph; the kernel leaves it
zero after every complete call) and ``scratch`` (never zeroed; shared by the
windows of one wrapper, which run in order on one stream).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import cuda.bindings.driver as cuda
import torch

# Smallest buffer (words): every bound tensor is a valid 16-byte view.
_MIN_WORDS = 4


@dataclass(frozen=True)
class WindowBuffers:
    """Device buffer sizes of one claimed window, in int32 words (see the module docstring)."""

    zero_words: int = 0
    scratch_words: int = 0


@dataclass(frozen=True)
class FusedLaunch:
    """The fused kernel's claim on a window's score launch (returned by ``plan_launch``)."""

    make_runner: Callable
    buffers: WindowBuffers = WindowBuffers()


@dataclass(frozen=True)
class LaunchContext:
    """Host plan facts of one Q4KV4 row window (plan-signature values only).

    There is no host KV length: ``seq_lens`` change in place at refresh, so
    everything that depends on them is computed on the device.
    """

    launch: object
    arch: tuple
    score_dtype: torch.dtype
    scale_split: bool
    forced: tuple
    q4_panel: int
    rows: int
    num_tasks: int

    @property
    def fp16(self) -> bool:
        return self.score_dtype == torch.float16


@dataclass
class WindowView:
    """What a window runner is built from: the plan facts, the window's ``zero`` and ``scratch``
    buffers, the bound schedule tables (``e_tasks``, ``persist``, ...), the window's ``row_visible``
    view, its ``(topk_idx, topk_length)`` output views and the flat page-table view."""

    ctx: LaunchContext
    device: torch.device
    zero: torch.Tensor
    scratch: torch.Tensor
    tables: dict
    row_visible: torch.Tensor
    outputs: tuple
    page_flat: torch.Tensor


def segment_words(layout) -> int:
    """int32 words of a buffer holding ``layout`` = ``[(name, elements, torch dtype), ...]``, each segment
    starting 16-byte aligned (see :func:`carve`)."""

    words = 0
    for _, elements, dtype in layout:
        nbytes = int(elements) * torch.empty((), dtype=dtype).element_size()
        words += -(-nbytes // 16) * 4
    return words


def carve(buffer: torch.Tensor, layout) -> dict:
    """Typed views ``{name: tensor}`` of the int32 ``buffer``, in ``layout`` order, each 16-byte
    aligned (the buffer starts 16-byte aligned). Size the buffer with :func:`segment_words`."""

    out, offset = {}, 0
    for name, elements, dtype in layout:
        size = torch.empty((), dtype=dtype).element_size()
        nbytes = int(elements) * size
        words = -(-nbytes // 16) * 4
        if offset + words > buffer.numel():
            raise ValueError(f"buffer too small for segment {name}")
        out[name] = buffer[offset : offset + words].view(dtype)[: int(elements)]
        offset += words
    return out


def window_tasks(task_queries: int, q_lens, q_starts, window) -> int:
    """Tasks of the window's score launch (the schedule skeleton's count)."""

    r0, r1 = window
    tasks = 0
    for b in range(len(q_lens)):
        lo = max(r0 - q_starts[b], 0)
        hi = min(r1 - q_starts[b], q_lens[b])
        if hi > lo:
            tasks += -(-(hi - lo) // task_queries)
    return tasks


def _memset32(tensor: torch.Tensor, words: int, device: torch.device) -> None:
    """Zero ``words`` int32 of ``tensor`` with cuMemsetD32Async on the current stream (capturable)."""

    if words <= 0:
        return
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device).cuda_stream
        (err,) = cuda.cuMemsetD32Async(cuda.CUdeviceptr(tensor.data_ptr()), 0, words, cuda.CUstream(stream))
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuMemsetD32Async failed: {err}")


def _pool_buffer(pool: dict, name: str, words: int, device: torch.device) -> torch.Tensor:
    """int32 storage of at least ``words`` from ``pool``; capacities only grow."""

    words = max(int(words), _MIN_WORDS)
    current = pool.get(name)
    if current is None or current.device != device or current.numel() < words:
        current = torch.zeros(words, dtype=torch.int32, device=device)
        pool[name] = current
    return current


def claim_window(ctx: LaunchContext) -> Optional[FusedLaunch]:
    """The fused kernel's claim on the window's score launch, or None (host only, before the schedule is bound)."""

    # Imported here: the plan module imports ``_backend``, which imports this module.
    from inference.msa_v2.indexer.q4kv4 import fused_extend_plan

    return fused_extend_plan.plan_launch(ctx)


class WindowFusion:
    """The claimed window's buffers and runner."""

    def __init__(self, ctx: LaunchContext, claim: FusedLaunch, *, device, data_pool: dict, shared_pool: dict,
                 tables: dict, row_visible: torch.Tensor, outputs: tuple, page_flat: torch.Tensor):
        self.device = device
        b = claim.buffers
        self._zero_words = b.zero_words
        self._zero = _pool_buffer(data_pool, "fused_zero", b.zero_words, device)[: max(b.zero_words, _MIN_WORDS)]
        scratch = _pool_buffer(shared_pool, "fused_scratch", b.scratch_words, device)[
            : max(b.scratch_words, _MIN_WORDS)
        ]
        view = WindowView(ctx=ctx, device=device, zero=self._zero, scratch=scratch, tables=tables,
                          row_visible=row_visible, outputs=outputs, page_flat=page_flat)
        with torch.cuda.device(device):
            self.runner = claim.make_runner(view)

    def reset(self) -> None:
        """Zero the window's ``zero`` buffer (current stream; capturable)."""

        _memset32(self._zero, self._zero_words, self.device)

    def bind(self, q: torch.Tensor, k_cache: torch.Tensor, k_scale: torch.Tensor, sm_scale: float) -> Callable:
        """Launch callable of one layer's inputs (validated by the caller)."""

        with torch.cuda.device(self.device):
            return self.runner.bind(q, k_cache, k_scale, sm_scale)


__all__ = [
    "FusedLaunch",
    "LaunchContext",
    "WindowBuffers",
    "WindowFusion",
    "WindowView",
    "carve",
    "claim_window",
    "segment_words",
    "window_tasks",
]
