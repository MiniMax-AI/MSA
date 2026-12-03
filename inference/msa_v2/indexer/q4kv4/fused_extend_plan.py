"""Fused extend kernel of the Q4KV4 batch indexer: plan facts, buffers and launch of one row window.

``_fused_topk`` asks this module after the two-kernel plan of a window is fixed. On SM103 it takes the score launch
of a row window with FP16 scores whose two-kernel plan uses the 32-query family and that has at least ``min_fused_tasks``
tasks (``ceil(grid / 2)``, and ``FT >= grid``). Every condition is a plan-signature fact (device, family, score dtype, grid, task
count), never a KV length or score content. Windows, schedule and grid stay the two-kernel route's;
``select=False`` runs keep the two-kernel score kernel (it writes the score surface).

The window runs :class:`FusedExtendWindow`: ``fused_extend.Q4FusedExtendSm103`` reads the window's schedule tables
(``e_tasks``, ``persist``, ``row_visible``) and writes ``topk_idx`` / ``topk_length`` itself (no score surface). Its
buffers:

* ``zero`` (per window; zeroed at plan and at every refresh, the kernel leaves it zero):
  ``counter[num_tasks * 32 + 2 * grid * 32]`` int32 (row counters, then the two-level tree's group counters,
  one per publish slot and row) and ``gate[num_tasks * 32]`` uint32 keys;
* ``scratch`` (shared by the windows of one wrapper; reached only after ``griddepcontrol.wait``): publish slots
  ``pub[2 * grid * 32 * PAIR_CAPACITY]`` uint32 keys (a two-piece task's cut or a sorted 128-key list) and
  ``pub_count[2 * grid * 32]`` int32.

Both sizes depend on the plan's task count and grid (the plan's stream SM count) only.
"""

from __future__ import annotations

import torch
from cutlass import Float32, Int32

from inference.msa_v2.common.aot_cache import compile_or_load
from inference.msa_v2.indexer import _fused_topk
from inference.msa_v2.indexer._backend import _page_view
from inference.msa_v2.indexer._fused_topk import FusedLaunch, WindowBuffers
from inference.msa_v2.indexer._runtime import (
    COMPACT_PAGE_SIZE,
    INDEX_DIM,
    INDEX_HEADS,
    PACKED_DIM,
    SCALE_DIM,
    as_dynamic_tensor,
)

FUSED_KEY = "q4kv4_paged_fused_topk_extend"
TASK_QUERIES = 32
ROWS_PER_TASK = 32
# Cost-balanced range overhead per task segment (fused_extend.SEGMENT_COST).
SEGMENT_COST = 16
# Keys of one publish slot (fused_extend.PAIR_CAPACITY).
PAIR_CAPACITY = 192
# Largest persistent grid of the kernel: the two-level row merge puts one piece group per lane.
MAX_GRID = 256
_compile_cache: dict = {}


def zero_layout(ctx) -> list:
    rows = max(int(ctx.num_tasks), 1) * ROWS_PER_TASK
    group_counters = 2 * int(ctx.launch.grid_x) * ROWS_PER_TASK
    return [("counter", rows + group_counters, torch.int32), ("gate", rows, torch.int32)]


def scratch_layout(ctx) -> list:
    slots = 2 * int(ctx.launch.grid_x) * ROWS_PER_TASK
    return [("pub", slots * PAIR_CAPACITY, torch.int32), ("pub_count", slots, torch.int32)]


def min_fused_tasks(grid: int) -> int:
    """Smallest task count claimed by the fused kernel (at least half the persistent grid, and ``FT >= grid``)."""
    grid = int(grid)
    return max(1, -(-grid // SEGMENT_COST), (grid + 1) // 2)


def plan_launch(ctx):
    if ctx.launch is None or ctx.q4_panel != TASK_QUERIES or tuple(ctx.arch) != (10, 3) or not ctx.fp16:
        return None
    grid = int(ctx.launch.grid_x)
    if grid > MAX_GRID:
        return None
    if ctx.num_tasks < min_fused_tasks(grid):
        return None
    return FusedLaunch(
        make_runner=FusedExtendWindow,
        buffers=WindowBuffers(
            zero_words=_fused_topk.segment_words(zero_layout(ctx)),
            scratch_words=_fused_topk.segment_words(scratch_layout(ctx)),
        ),
    )


def _compiled_fused(key, args, *, scale_split, forced):
    compiled = _compile_cache.get(key)
    if compiled is None:

        def _do_compile():
            import cutlass.cute as cute

            from inference.msa_v2.indexer.q4kv4.fused_extend import PAIR_CAPACITY as KERNEL_PAIR
            from inference.msa_v2.indexer.q4kv4.fused_extend import Q4FusedExtendSm103

            assert KERNEL_PAIR == PAIR_CAPACITY

            kernel = Q4FusedExtendSm103(scale_split=scale_split, init_blocks=forced[0], local_blocks=forced[1])
            fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(kernel, *args, fake_stream, options="--enable-tvm-ffi")

        compiled = compile_or_load(key, _do_compile, log_prefix=FUSED_KEY)
        _compile_cache[key] = compiled
    return compiled


class FusedExtendWindow:
    """Window runner of one 32-query window: the fused score + exact TopK launch."""

    def __init__(self, view) -> None:
        ctx = view.ctx
        self._view = view
        self._ctx = ctx
        zero = _fused_topk.carve(view.zero, zero_layout(ctx))
        scratch = _fused_topk.carve(view.scratch, scratch_layout(ctx))
        self._state = dict(counter=zero["counter"], gate=zero["gate"], pub=scratch["pub"],
                           pub_count=scratch["pub_count"])
        self._tasks = int(ctx.num_tasks)
        self._grid = int(ctx.launch.grid_x)

    def bind(self, q, k_cache, k_scale, sm_scale: float):
        """Launch arguments and compiled kernel of one binding (inputs validated by PagedIndexer)."""
        ctx, view = self._ctx, self._view
        st = self._state
        top_idx, top_len = view.outputs
        page_bytes = COMPACT_PAGE_SIZE * PACKED_DIM
        scale_page_bytes = COMPACT_PAGE_SIZE * SCALE_DIM
        args = (
            as_dynamic_tensor(q.view(ctx.rows * INDEX_HEADS, INDEX_DIM)),
            as_dynamic_tensor(_page_view(k_cache, page_bytes)),
            as_dynamic_tensor(_page_view(k_scale, scale_page_bytes)),
            as_dynamic_tensor(view.page_flat),
            as_dynamic_tensor(view.tables["e_tasks"]),
            as_dynamic_tensor(view.tables["persist"]),
            as_dynamic_tensor(view.row_visible),
            as_dynamic_tensor(top_idx),
            # Q4 windows may start on any row: topk_length is written with scalar stores.
            as_dynamic_tensor(top_len, assumed_align=4),
            as_dynamic_tensor(st["counter"]),
            as_dynamic_tensor(st["gate"]),
            as_dynamic_tensor(st["pub"]),
            as_dynamic_tensor(st["pub_count"]),
            Int32(self._tasks),
            Int32(self._grid),
            Float32(float(sm_scale)),
            Int32(k_cache.stride(0)),
            Int32(k_scale.stride(0) * k_scale.element_size()),
        )
        key = (
            FUSED_KEY,
            tuple(ctx.arch),
            ("scale_split", bool(ctx.scale_split)),
            ("forced", *ctx.forced),
        )
        with torch.cuda.device(view.device):
            compiled = _compiled_fused(key, args, scale_split=bool(ctx.scale_split), forced=tuple(ctx.forced))

        def launch():
            compiled(*args)

        return launch
