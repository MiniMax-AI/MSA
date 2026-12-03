"""Format-independent paged backend of the TP1 batch indexer.

``PagedIndexer`` scores and selects the query rows of one row window of a batch
of requests over per-request page tables with any page strides, with either the
Q8KV4 score kernel (E4M3 Q) or the Q4KV4 score kernel (BF16 Q, quantized in each
run) over the same compact NVFP4 index cache. The batch wrapper
(:mod:`inference.msa_v2.indexer.interface`) owns one instance per row window.
"""

from __future__ import annotations

import functools
from collections import OrderedDict

import cutlass
from cutlass import Float32, Int32
import torch

from inference.msa_v2.indexer import _fused_topk
from inference.msa_v2.indexer.common.score_occupancy import device_capacity, stream_sm_count
from inference.msa_v2.indexer.common.schedule import K_DEQUANT_PAGE_ALIGN
from inference.msa_v2.indexer._runtime import (
    COMPACT_PAGE_SIZE,
    INDEX_DIM,
    INDEX_HEADS,
    MAX_SCORE_ELEMENTS,
    PACKED_DIM,
    PAGE_SIZE,
    SCALE_DIM,
    TOPK_CAPACITY,
    as_dynamic_tensor,
    canonical_cuda_device,
    check_cuda_tensor,
    is_capturing,
    kv_block_stride,
    max_kv_blocks_for,
    positive_int,
    stream_context,
)
from inference.msa_v2.indexer.q8kv4.interface import (
    _ScheduleState,
    _ScorePlan,
    _bind_schedule,
    _compiled_forward,
    _forward_key,
    _plan_score,
    _score_planner,
)

# Persistent K dequant grid: CTAs per SM striding over the page list.
_K_DEQUANT_CTAS_PER_SM = 4


# Construction-time options of the Q4KV4 score kernel that callers may set
# through ``PagedIndexer(q4_options=...)``, all bools: ``short_decode``
# selects the single-range one-query pipeline.
Q4_OPTION_KEYS = frozenset({"short_decode"})


def check_q4_options(kv_format: str, q4_options) -> dict:
    """Validate one instance's Q4KV4 kernel options and return them as a dict.

    The options are construction-time constants of the Q4 score kernel and
    join its compile key; they are rejected for any other ``kv_format``.
    ``False`` values are type-checked and dropped, as if they were omitted.
    """

    options = dict(q4_options or {})
    if options and kv_format != "q4kv4":
        raise ValueError("q4_options apply only to kv_format='q4kv4'")
    unknown = sorted(set(options) - Q4_OPTION_KEYS)
    if unknown:
        raise ValueError(f"unknown q4_options {unknown}; allowed: {sorted(Q4_OPTION_KEYS)}")
    for name in sorted(Q4_OPTION_KEYS):
        if name in options:
            if not isinstance(options[name], bool):
                raise ValueError(f"q4_options {name} must be a bool")
            if not options[name]:
                options.pop(name)
    return options


def _q4_option_items(options: dict) -> tuple:
    """Hashable, order-independent form of ``q4_options`` for cache keys."""

    return tuple(sorted(options.items()))


@functools.lru_cache(maxsize=None)
def _q4_planner(scale_split: bool, fp16_score: bool, q4_options: tuple = ()):
    from inference.msa_v2.indexer.q4kv4.score import Q4IndexerGemmSm100

    return Q4IndexerGemmSm100(
        scale_split=scale_split,
        score_dtype=cutlass.Float16 if fp16_score else cutlass.Float32,
        **dict(q4_options),
    )


def _page_view(tensor: torch.Tensor, page_words: int) -> torch.Tensor:
    """``[pages, page_words]`` view of a paged tensor (page stride kept). The kernels address pages from
    the base pointer with 64-bit offsets; two dimensions keep each extent 32-bit for pools above 2 GiB."""

    return torch.as_strided(tensor, (tensor.shape[0], page_words), (tensor.stride(0), 1), tensor.storage_offset())


class PagedIndexer:
    """Multi-request Q8KV4 indexer over per-request page tables (internal).

    One instance per stream or CUDA Graph; the unified indexer wrapper owns
    it. ``plan`` reads only the host ``cu_seqlens_q`` and sizes, builds the
    score task skeleton on the host, and launches the device schedule kernel,
    which reads ``seq_lens`` / ``page_table`` on device. ``refresh`` re-runs
    only the schedule kernel (same plan signature; lengths or pages changed
    in place), which keeps captured graphs valid. ``run`` launches the
    indexer without host reads or allocation; every layer of a step runs on
    the same plan. ``seq_lens`` and ``page_table`` must stay allocated and
    unchanged from ``plan`` / ``refresh`` until the runs that consume them
    have finished.

    Score surface: ``score`` [rows, round_up(ceil(max_kv_len / 16), 32)]
    FP32 (or FP16), row r of request b for its query i = r - cu_q[b], which
    sees V = (seq_lens[b] - q_len_b + i) // 16 + 1 blocks. Row slots
    [0, V - 1) hold scores, except the forced blocks [0, init_blocks) and
    [V - local_blocks, V - 1), which hold the sentinel; slot V - 1 (the
    frontier block, always selected) holds an unspecified value (the
    sentinel when local_blocks > 1); [V, E_b) hold the sentinel (-1e30; FP16
    -inf) with
    E_b = min(stride, round_up(ceil(seq_lens[b] / 16), 32)); slots at or
    beyond E_b are not written. The surface is written by ``run(select=False)``
    and by ``select=True`` runs of windows without a fused kernel (below). The
    selection ``topk_idx`` / ``topk_length`` [rows, 128] / [rows] holds the
    exact top-128 blocks of every row (all V blocks when V <= 128): the forced
    blocks, the frontier and the best-scoring others.

    A Q4KV4 plan with ``skip_full_rows`` (off by default; the batch wrapper's
    Q4KV4 path turns it on) does not score rows that the selection takes
    whole. The score kernel processes a row window's requests in tasks of
    consecutive query rows; a task whose last row has V <= 128 (at most 2048
    visible tokens; then so do its other rows) is not scored, and every row
    of it holds the sentinel in all of [0, E_b) (slots at or beyond E_b are
    not written). Every other row holds the surface above, bitwise as without
    the option, and the selection is bitwise the same. Whether a task is
    skipped is decided on the device from ``seq_lens`` by every plan and
    ``refresh``, so it follows lengths that change under a captured graph.
    Such a plan rejects ``run(select=False)``, which needs the complete
    surface.

    Fused windows (Q4KV4, ``plan`` only): after the two-kernel plan of the
    window is fixed (window, family, task table and grid unchanged), a fused
    score + exact TopK kernel may take its score launch (``_fused_topk``).
    The claim depends on host plan facts only, so it is made before the
    schedule is bound; a claimed window's schedule keeps every task (as the
    fused kernel reads it), and the requested ``skip_full_rows`` still makes
    ``run(select=False)`` raise. Its ``select=True`` runs launch the fused kernel, which writes
    the selection and not the score surface; its ``select=False`` runs keep
    the two-kernel score launch. ``refresh`` also zeroes the fused kernel's
    counters. ``plan_ragged`` windows keep the two-kernel route: their
    per-request query lengths are known on the device only.
    """

    # Bound launch arguments kept per distinct (q, k_cache, k_scale, sm_scale,
    # select): one per layer of a step.
    _MAX_BINDINGS = 512

    def __init__(
        self,
        device: torch.device,
        *,
        kv_format: str = "q8kv4",
        scale_order: str = "split",
        use_fp16_score: bool = False,
        init_blocks: int = 0,
        local_blocks: int = 1,
        workspace: dict[str, torch.Tensor] | None = None,
        q4_options: dict | None = None,
    ) -> None:
        """``init_blocks`` / ``local_blocks``: blocks every row selects ahead
        of its scores, its first ``init_blocks`` and last ``local_blocks``
        visible blocks (``local_blocks >= 1``: the frontier block; at most 128
        in all). ``workspace`` (optional) is a pool of the score surface and
        K dequant buffers shared by instances whose runs execute in order on one
        stream (the row windows of one wrapper): every kernel of a run writes
        them only after waiting for the previous run's kernels. ``q4_options``
        (``kv_format="q4kv4"`` only) are construction-time options of the Q4
        score kernel, keys in ``Q4_OPTION_KEYS``; they join its compile key."""
        if kv_format not in ("q8kv4", "q4kv4"):
            raise ValueError("kv_format must be 'q8kv4' or 'q4kv4'")
        self._kv_format = kv_format
        self._q4_options = check_q4_options(kv_format, q4_options)
        if scale_order not in ("split", "natural"):
            raise ValueError("scale_order must be 'split' or 'natural'")
        if type(use_fp16_score) is not bool:
            raise TypeError("use_fp16_score must be a bool")
        if not all(type(v) is int for v in (init_blocks, local_blocks)):
            raise TypeError("init_blocks and local_blocks must be ints")
        if not (init_blocks >= 0 and local_blocks >= 1 and init_blocks + local_blocks <= TOPK_CAPACITY):
            raise ValueError(
                f"forced blocks need init_blocks >= 0, local_blocks >= 1 and at most {TOPK_CAPACITY} in all"
            )
        self._forced = (init_blocks, local_blocks)
        self.device = canonical_cuda_device(device)
        self._scale_split = scale_order == "split"
        self._score_dtype = torch.float16 if use_fp16_score else torch.float32
        self._capability = torch.cuda.get_device_capability(self.device)
        with torch.cuda.device(self.device):
            self._device_capacity = device_capacity()
        if kv_format == "q4kv4":
            self._planner = _q4_planner(
                self._scale_split, use_fp16_score, _q4_option_items(self._q4_options)
            )
        else:
            self._planner = _score_planner(
                self.device.index, True, self._scale_split, use_fp16_score
            )
        self._schedule = _ScheduleState(self.device, paged=True)
        self._workspace: dict[str, torch.Tensor] = {} if workspace is None else workspace
        self._data: dict[str, torch.Tensor] = {}
        self._compiled = None
        self._fusion = None
        self._bindings: OrderedDict = OrderedDict()
        self._skip_full_rows = False

    def plan(
        self,
        cu_seqlens_q,
        seq_lens: torch.Tensor,
        page_table: torch.Tensor,
        *,
        max_kv_len: int | None = None,
        row_window: tuple[int, int] | None = None,
        max_kv_blocks: int | None = None,
        outputs: tuple[torch.Tensor, torch.Tensor] | None = None,
        stream_sms: int | None = None,
        skip_full_rows: bool = False,
    ) -> None:
        """Plan the requests of ``cu_seqlens_q`` (host [B+1]) over ``page_table``.

        ``max_kv_len`` (default ``page_table.shape[1] * 128``) sizes the score
        rows and K dequant slots. ``row_window`` (r0, r1) restricts the plan to
        query rows [r0, r1), whose scores land in surface rows r - r0; the
        window's score surface must hold fewer than ``MAX_SCORE_ELEMENTS``
        elements. ``max_kv_blocks`` overrides the TopK bitmap tier (default:
        the tier of ``max_kv_len``). ``outputs`` (optional) are caller-owned
        contiguous int32 views ``(topk_idx [r1 - r0, 128], topk_length
        [r1 - r0])`` the runs write instead of instance-owned buffers.
        ``stream_sms`` (``kv_format="q4kv4"`` only) is the current stream's
        one-CTA-per-SM capacity; a caller that plans several row windows
        queries it once (``stream_sm_count``) and passes it to each, and by
        default it is queried here. ``skip_full_rows`` (``kv_format="q4kv4"``
        only) leaves the rows the selection takes whole unscored (see the
        class docstring); the plan then serves only ``run(select=True)``.
        """
        if is_capturing(self.device):
            raise RuntimeError("plan() must be called outside CUDA Graph capture")
        if type(skip_full_rows) is not bool:
            raise TypeError("skip_full_rows must be a bool")
        if skip_full_rows and self._kv_format != "q4kv4":
            raise ValueError("skip_full_rows applies only to kv_format='q4kv4'")
        cu_q = [int(v) for v in (cu_seqlens_q.tolist() if hasattr(cu_seqlens_q, "tolist") else cu_seqlens_q)]
        batch = len(cu_q) - 1
        if batch < 1 or cu_q[0] != 0 or any(b < a for a, b in zip(cu_q, cu_q[1:])):
            raise ValueError("cu_seqlens_q must be non-decreasing from 0 with B + 1 entries")
        for name, tensor in (("seq_lens", seq_lens), ("page_table", page_table)):
            if tensor.device != self.device or tensor.dtype != torch.int32:
                raise ValueError(f"{name} must be int32 on {self.device}")
        if seq_lens.shape != (batch,) or not seq_lens.is_contiguous():
            raise ValueError("seq_lens must be a contiguous [B] tensor")
        if page_table.ndim != 2 or page_table.shape[0] != batch or page_table.stride(1) != 1:
            raise ValueError("page_table must be [B, max_pages] with unit column stride")
        if max_kv_len is None:
            max_kv_len = page_table.shape[1] * PAGE_SIZE
        max_kv_len = positive_int("max_kv_len", max_kv_len)
        rows = cu_q[-1]
        r0, r1 = row_window if row_window is not None else (0, rows)
        if not 0 <= r0 <= r1 <= rows:
            raise ValueError("row_window must lie within the plan's rows")
        stride = kv_block_stride(max_kv_len)
        if max(r1 - r0, 1) * stride >= MAX_SCORE_ELEMENTS:
            raise ValueError(
                f"the score surface of rows [{r0}, {r1}) x {stride} blocks exceeds "
                f"{MAX_SCORE_ELEMENTS} elements; plan a smaller row_window"
            )
        if outputs is not None:
            idx_out, len_out = outputs
            for name, tensor, shape in (
                ("topk_idx", idx_out, (max(r1 - r0, 1), TOPK_CAPACITY)),
                ("topk_length", len_out, (max(r1 - r0, 1),)),
            ):
                if (
                    tensor.device != self.device
                    or tensor.dtype != torch.int32
                    or tuple(tensor.shape) != shape
                    or not tensor.is_contiguous()
                ):
                    raise ValueError(f"outputs {name} must be a contiguous int32 {shape} tensor on {self.device}")
        if max_kv_blocks is None:
            max_kv_blocks = max_kv_blocks_for(max_kv_len)
        q_lens = tuple(b - a for a, b in zip(cu_q, cu_q[1:]))
        if self._q4_options.get("short_decode", False) and max(q_lens, default=0) > 1:
            raise ValueError("short_decode requires at most one query per request")
        q_starts = tuple(cu_q[:-1])
        window_q = tuple(
            max(0, min(r1, q_starts[b] + q_lens[b]) - max(r0, q_starts[b]))
            for b in range(batch)
        )
        if self._kv_format == "q4kv4":
            if stream_sms is None:
                stream_sms = stream_sm_count(self.device)
            launch = self._planner.plan(window_q, stream_sms)
            self._q4_panel = launch.task_queries
            requests = tuple(b for b, q in enumerate(window_q) if q > 0)
            plan = _ScorePlan(None, (), launch, requests, (), True)
        else:
            plan = _plan_score(
                self._planner,
                window_q,
                stride,
                paged=True,
                allow_cluster_select=max_kv_blocks <= 4096 and (r0, r1) == (0, rows),
            )
        # A fused kernel claims the window on host plan facts before the bind:
        # a claimed window's schedule keeps every task in its table (bound
        # without skip_full_rows), as the fused kernel reads it. The requested
        # skip_full_rows still decides whether run(select=False) is rejected.
        fused_ctx = claim = None
        if self._kv_format == "q4kv4" and r1 > r0:
            fused_ctx = _fused_topk.LaunchContext(
                launch=plan.main,
                arch=tuple(self._capability),
                score_dtype=self._score_dtype,
                scale_split=self._scale_split,
                forced=self._forced,
                q4_panel=self._q4_panel,
                rows=rows,
                num_tasks=_fused_topk.window_tasks(plan.main.task_queries, q_lens, q_starts, (r0, r1)),
            )
            claim = _fused_topk.claim_window(fused_ctx)
        # K dequant slot of one request: its pages up to the capacity, in whole
        # K_DEQUANT_PAGE_ALIGN-page tiles.
        cap_pages = -(-max_kv_len // PAGE_SIZE)
        ext_cap_pages = -(-cap_pages // K_DEQUANT_PAGE_ALIGN) * K_DEQUANT_PAGE_ALIGN
        with torch.cuda.device(self.device):
            self._page_view = torch.as_strided(
                page_table,
                ((batch - 1) * page_table.stride(0) + page_table.shape[1],),
                (1,),
                page_table.storage_offset(),
            )
            bound = _bind_schedule(
                self._schedule,
                self._planner,
                plan,
                q_lens=q_lens,
                q_starts=q_starts,
                seq_lens=seq_lens,
                cu_q_words=cu_q,
                page_table_flat=self._page_view,
                page_row_stride=page_table.stride(0),
                stride=stride,
                ext_cap_pages=ext_cap_pages,
                row_window=(r0, r1),
                skip_full_rows=skip_full_rows and claim is None,
            )
            self._cu_q = bound.tensors["cu_q"]
            score_rows = max(r1 - r0, 1)
            self._score = self._data_buffer(
                self._workspace, "score", score_rows * stride, self._score_dtype
            ).view(-1)[: score_rows * stride].view(score_rows, stride)
            if outputs is not None:
                self._topk_idx, self._topk_len = outputs
            else:
                self._topk_idx = self._data_buffer(
                    self._data, "topk_idx", score_rows * TOPK_CAPACITY, torch.int32
                )[: score_rows * TOPK_CAPACITY].view(score_rows, TOPK_CAPACITY)
                self._topk_len = self._data_buffer(
                    self._data, "topk_len", score_rows, torch.int32
                )[:score_rows]
            k_rows = len(plan.k_dequant_slots) * ext_cap_pages * COMPACT_PAGE_SIZE
            self._k_e4m3 = self._data_buffer(
                self._workspace, "k_e4m3", max(k_rows, 128) * INDEX_DIM, torch.float8_e4m3fn
            )[: max(k_rows, 128) * INDEX_DIM].view(max(k_rows, 128), INDEX_DIM)
            compiled = self._schedule.compiled_schedule(bound.schedule_args)
            with stream_context(self.device):
                compiled(*bound.schedule_args)
            if r1 > r0:
                torch.clamp(
                    bound.tensors["row_visible"][: r1 - r0],
                    min=0,
                    max=TOPK_CAPACITY,
                    out=self._topk_len[: r1 - r0],
                )
            fusion = None
            if claim is not None:
                fusion = _fused_topk.WindowFusion(
                    fused_ctx,
                    claim,
                    device=self.device,
                    data_pool=self._data,
                    shared_pool=self._workspace,
                    tables=dict(bound.tensors),
                    row_visible=bound.tensors["row_visible"][: r1 - r0],
                    outputs=(self._topk_idx, self._topk_len),
                    page_flat=self._page_view,
                )
                fusion.reset()
        self._fusion = fusion
        self._plan = plan
        self._bound_schedule = bound
        self._skip_full_rows = skip_full_rows
        self._rows = rows
        self._window = (r0, r1)
        self._batch = batch
        self._max_q = max(q_lens)
        self._max_kv_blocks = max_kv_blocks
        self._seq_lens = seq_lens
        self._k_dequant_grid = (
            min(
                _K_DEQUANT_CTAS_PER_SM * self._device_capacity[0],
                max(len(plan.k_dequant_slots) * ext_cap_pages, 1),
            )
            if plan.k_dequant_slots
            else 0
        )
        self._compiled = None
        self._bindings.clear()

    def plan_ragged(
        self,
        batch_size: int,
        max_q_len: int,
        cu_seqlens_q: torch.Tensor,
        seq_lens: torch.Tensor,
        page_table: torch.Tensor,
        *,
        max_kv_len: int | None = None,
        row_window: tuple[int, int] | None = None,
        total_rows: int | None = None,
        max_kv_blocks: int | None = None,
        outputs: tuple[torch.Tensor, torch.Tensor] | None = None,
        stream_sms: int | None = None,
        skip_full_rows: bool = False,
    ) -> None:
        """Plan fixed-capacity dynamic ragged requests over device ``cu_seqlens_q`` ``[B + 1]``.

        Every replay may vary per-request query lengths in ``[0, max_q_len]``
        and total active rows in ``[0, total_rows]`` without host reads: call
        :meth:`refresh` after updating ``cu_seqlens_q``, ``seq_lens`` and
        ``page_table`` in place on the device. Ragged windows keep the
        two-kernel route (no fused kernel takes them).
        """
        if is_capturing(self.device):
            raise RuntimeError("plan_ragged() must be called outside CUDA Graph capture")
        if type(skip_full_rows) is not bool:
            raise TypeError("skip_full_rows must be a bool")
        if skip_full_rows and self._kv_format != "q4kv4":
            raise ValueError("skip_full_rows applies only to kv_format='q4kv4'")
        batch = positive_int("batch_size", batch_size)
        max_q_len = positive_int("max_q_len", max_q_len)
        if self._q4_options.get("short_decode", False) and max_q_len > 1:
            raise ValueError("short_decode requires at most one query per request")
        for name, tensor in (
            ("cu_seqlens_q", cu_seqlens_q),
            ("seq_lens", seq_lens),
            ("page_table", page_table),
        ):
            if tensor.device != self.device or tensor.dtype != torch.int32:
                raise ValueError(f"{name} must be int32 on {self.device}")
        if cu_seqlens_q.shape != (batch + 1,) or not cu_seqlens_q.is_contiguous():
            raise ValueError("cu_seqlens_q must be a contiguous [B + 1] tensor")
        if seq_lens.shape != (batch,) or not seq_lens.is_contiguous():
            raise ValueError("seq_lens must be a contiguous [B] tensor")
        if page_table.ndim != 2 or page_table.shape[0] != batch or page_table.stride(1) != 1:
            raise ValueError("page_table must be [B, max_pages] with unit column stride")
        if max_kv_len is None:
            max_kv_len = page_table.shape[1] * PAGE_SIZE
        max_kv_len = positive_int("max_kv_len", max_kv_len)
        rows = batch * max_q_len if total_rows is None else positive_int("total_rows", total_rows)
        r0, r1 = row_window if row_window is not None else (0, rows)
        if not 0 <= r0 <= r1 <= rows:
            raise ValueError("row_window must lie within total_rows")
        stride = kv_block_stride(max_kv_len)
        score_rows = max(r1 - r0, 1)
        if score_rows * stride >= MAX_SCORE_ELEMENTS:
            raise ValueError(
                f"the score surface of rows [{r0}, {r1}) x {stride} blocks exceeds "
                f"{MAX_SCORE_ELEMENTS} elements; plan a smaller row_window"
            )
        if outputs is not None:
            idx_out, len_out = outputs
            for name, tensor, shape in (
                ("topk_idx", idx_out, (score_rows, TOPK_CAPACITY)),
                ("topk_length", len_out, (score_rows,)),
            ):
                if (
                    tensor.device != self.device
                    or tensor.dtype != torch.int32
                    or tuple(tensor.shape) != shape
                    or not tensor.is_contiguous()
                ):
                    raise ValueError(
                        f"outputs {name} must be a contiguous int32 {shape} tensor on {self.device}"
                    )
        if max_kv_blocks is None:
            max_kv_blocks = max_kv_blocks_for(max_kv_len)
        effective_max_q = min(max_q_len, score_rows)
        window_q = (effective_max_q,) * batch
        if self._kv_format == "q4kv4":
            if stream_sms is None:
                stream_sms = stream_sm_count(self.device)
            launch = self._planner.plan(window_q, stream_sms)
            self._q4_panel = launch.task_queries
            plan = _ScorePlan(None, (), launch, tuple(range(batch)), (), True)
        else:
            plan = _plan_score(
                self._planner,
                window_q,
                stride,
                paged=True,
                allow_cluster_select=False,
            )
        cap_pages = -(-max_kv_len // PAGE_SIZE)
        ext_cap_pages = -(-cap_pages // K_DEQUANT_PAGE_ALIGN) * K_DEQUANT_PAGE_ALIGN
        with torch.cuda.device(self.device):
            self._page_view = torch.as_strided(
                page_table,
                ((batch - 1) * page_table.stride(0) + page_table.shape[1],),
                (1,),
                page_table.storage_offset(),
            )
            self._cu_q = cu_seqlens_q
            bound = _bind_schedule(
                self._schedule,
                self._planner,
                plan,
                q_lens=window_q,
                q_starts=(0,) * batch,
                seq_lens=seq_lens,
                cu_seqlens_q=self._cu_q,
                page_table_flat=self._page_view,
                page_row_stride=page_table.stride(0),
                stride=stride,
                ext_cap_pages=ext_cap_pages,
                row_window=(r0, r1),
                skip_full_rows=skip_full_rows,
                ragged_max_q_len=effective_max_q,
            )
            self._score = self._data_buffer(
                self._workspace, "score", score_rows * stride, self._score_dtype
            ).view(-1)[: score_rows * stride].view(score_rows, stride)
            if outputs is not None:
                self._topk_idx, self._topk_len = outputs
            else:
                self._topk_idx = self._data_buffer(
                    self._data, "topk_idx", score_rows * TOPK_CAPACITY, torch.int32
                )[: score_rows * TOPK_CAPACITY].view(score_rows, TOPK_CAPACITY)
                self._topk_len = self._data_buffer(
                    self._data, "topk_len", score_rows, torch.int32
                )[:score_rows]
            k_rows = len(plan.k_dequant_slots) * ext_cap_pages * COMPACT_PAGE_SIZE
            self._k_e4m3 = self._data_buffer(
                self._workspace, "k_e4m3", max(k_rows, 128) * INDEX_DIM, torch.float8_e4m3fn
            )[: max(k_rows, 128) * INDEX_DIM].view(max(k_rows, 128), INDEX_DIM)
            compiled = self._schedule.compiled_schedule(bound.schedule_args)
            with stream_context(self.device):
                compiled(*bound.schedule_args)
            if r1 > r0:
                torch.clamp(
                    bound.tensors["row_visible"][: r1 - r0],
                    min=0,
                    max=TOPK_CAPACITY,
                    out=self._topk_len[: r1 - r0],
                )
        self._fusion = None
        self._plan = plan
        self._bound_schedule = bound
        self._skip_full_rows = skip_full_rows
        self._rows = rows
        self._window = (r0, r1)
        self._batch = batch
        self._max_q = max_q_len
        self._max_kv_blocks = max_kv_blocks
        self._seq_lens = seq_lens
        self._k_dequant_grid = (
            min(
                _K_DEQUANT_CTAS_PER_SM * self._device_capacity[0],
                max(len(plan.k_dequant_slots) * ext_cap_pages, 1),
            )
            if plan.k_dequant_slots
            else 0
        )
        self._compiled = None
        self._bindings.clear()

    def release(self) -> None:
        """Drop the last plan's references for an idle instance.

        Releases the bound Q/KV launch arguments and the plan's views of the
        caller's metadata and the shared workspace; the schedule tables and
        owned buffers stay for the next ``plan`` / ``plan_ragged``, which must
        precede any further ``run`` or ``refresh``.
        """
        self._bindings.clear()
        self._compiled = None
        self._fusion = None
        self._plan = None
        self._bound_schedule = None
        self._seq_lens = None
        self._page_view = None
        self._cu_q = None
        self._score = None
        self._topk_idx = None
        self._topk_len = None
        self._k_e4m3 = None

    def _data_buffer(self, pool: dict, name: str, elements: int, dtype) -> torch.Tensor:
        """Storage from ``pool`` (owned outputs or the shared workspace); capacities only grow."""
        current = pool.get(name)
        if (
            current is None
            or current.device != self.device
            or current.numel() < elements
            or current.dtype != dtype
        ):
            current = torch.empty(elements, dtype=dtype, device=self.device)
            pool[name] = current
        return current

    def refresh(self) -> None:
        """Re-run the schedule kernel for changed lengths or page mappings.

        Allowed under CUDA Graph capture; the plan signature is unchanged.
        """
        bound = self._bound_schedule
        compiled = self._schedule.compiled_schedule(bound.schedule_args)
        r0, r1 = self._window
        with torch.cuda.device(self.device):
            with stream_context(self.device):
                compiled(*bound.schedule_args)
            if r1 > r0:
                torch.clamp(
                    bound.tensors["row_visible"][: r1 - r0],
                    min=0,
                    max=TOPK_CAPACITY,
                    out=self._topk_len[: r1 - r0],
                )
        if self._fusion is not None:
            # The fused kernel's counters are zeroed with a stream memset
            # (recorded with the refresh when it is captured).
            self._fusion.reset()

    @property
    def score(self) -> torch.Tensor:
        """Dense score surface of the score GEMM (see the class docstring).

        A ``select=True`` run of a fused window does not write it."""
        return self._score

    def run(
        self,
        q: torch.Tensor,
        k_cache: torch.Tensor,
        k_scale: torch.Tensor,
        *,
        sm_scale: float | None = None,
        select: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score (and with ``select`` pick the TopK of) the planned rows.

        ``q`` [rows, 16, 128] contiguous (E4M3 for Q8KV4, BF16 for Q4KV4);
        ``k_cache`` [P, 32, 64] u8 with
        strides (page stride, 64, 1); ``k_scale`` split [P, 2, 32, 4] u8
        (page stride, 128, 4, 1) or natural [P, 32, 8] E4M3 (page stride, 8,
        1), per the instance's ``scale_order``. Page strides are multiples of
        16 bytes. ``rows`` is the plan's row count (its row window's, which
        also indexes the outputs). Returns ``(topk_idx [1, rows, 128],
        topk_length [1, rows])``. A plan with ``skip_full_rows`` raises
        ``ValueError`` for ``select=False``.

        Cache launch arguments are bound once per distinct ``(k_cache, k_scale,
        sm_scale, select)`` and kept until the next ``plan``; ``q`` may be any
        contiguous 16-byte-aligned ``[rows, 16, 128]`` tensor, including a
        fresh allocation per call or a CUDA Graph private-pool buffer during
        capture. Warm up the execution path eagerly before capture; new Q/KV
        buffers with compatible layouts may then be bound during capture without
        adding their bindings to the eager cache.
        """
        if sm_scale is None:
            sm_scale = INDEX_DIM**-0.5
        sm_scale = float(sm_scale)
        select = bool(select)
        if not select and self._skip_full_rows:
            raise ValueError(
                "run(select=False) needs the complete score surface; this plan uses skip_full_rows"
            )
        rows = self._rows
        q_dtype = torch.bfloat16 if self._kv_format == "q4kv4" else torch.float8_e4m3fn
        if q.shape != (rows, INDEX_HEADS, INDEX_DIM) or q.dtype != q_dtype:
            raise ValueError(f"q must be [rows, 16, 128] {q_dtype}")
        check_cuda_tensor(q, name="q", device=self.device)
        key = (
            _tensor_key(k_cache),
            _tensor_key(k_scale),
            sm_scale,
            select,
        )
        q_key = _tensor_key(q)
        entry = self._bindings.get(key)
        if select and self._fusion is not None:
            # Fused window: the kernel's launch arguments include Q, so a new Q
            # buffer rebinds them (host only).
            if entry is None or entry[0] != q_key:
                if entry is None:
                    self._check_cache(k_cache, k_scale)
                launch = self._fusion.bind(q, k_cache, k_scale, sm_scale)
                if not is_capturing(self.device):
                    if entry is None and len(self._bindings) >= self._MAX_BINDINGS:
                        self._bindings.popitem(last=False)
                    self._bindings[key] = (q_key, launch)
            else:
                launch = entry[1]
            with stream_context(self.device):
                launch()
            return self._topk_idx.unsqueeze(0), self._topk_len.unsqueeze(0)
        if entry is None:
            q_cute, tail_args = self._bind(q, k_cache, k_scale, sm_scale, select)
            if not is_capturing(self.device):
                if len(self._bindings) >= self._MAX_BINDINGS:
                    self._bindings.popitem(last=False)
                self._bindings[key] = (q_key, q_cute, tail_args)
        else:
            last_q_key, q_cute, tail_args = entry
            if q_key != last_q_key:
                q_cute = as_dynamic_tensor(q.view(rows * INDEX_HEADS, INDEX_DIM))
                if not is_capturing(self.device):
                    self._bindings[key] = (q_key, q_cute, tail_args)
        with stream_context(self.device):
            self._compiled(q_cute, *tail_args)
        return self._topk_idx.unsqueeze(0), self._topk_len.unsqueeze(0)

    def _check_cache(self, k_cache: torch.Tensor, k_scale: torch.Tensor) -> None:
        """Validate one layer's K cache and K scale views."""
        page_bytes = COMPACT_PAGE_SIZE * PACKED_DIM
        if (
            k_cache.dtype != torch.uint8
            or k_cache.ndim != 3
            or tuple(k_cache.shape[1:]) != (COMPACT_PAGE_SIZE, PACKED_DIM)
            or k_cache.stride()[1:] != (PACKED_DIM, 1)
            or k_cache.stride(0) % 16
            or k_cache.stride(0) < page_bytes
        ):
            raise ValueError("k_cache must be [P, 32, 64] u8 with strides (16k, 64, 1)")
        if self._scale_split:
            ok = (
                k_scale.dtype == torch.uint8
                and k_scale.ndim == 4
                and tuple(k_scale.shape[1:]) == (2, COMPACT_PAGE_SIZE, 4)
                and k_scale.stride()[1:] == (4 * COMPACT_PAGE_SIZE, 4, 1)
            )
        else:
            ok = (
                k_scale.dtype == torch.float8_e4m3fn
                and k_scale.ndim == 3
                and tuple(k_scale.shape[1:]) == (COMPACT_PAGE_SIZE, SCALE_DIM)
                and k_scale.stride()[1:] == (SCALE_DIM, 1)
            )
        if not ok or k_scale.shape[0] != k_cache.shape[0] or k_scale.stride(0) % 16:
            raise ValueError("k_scale layout does not match the instance's scale order")
        for name, tensor in (("k_cache", k_cache), ("k_scale", k_scale)):
            if tensor.device != self.device or tensor.data_ptr() % 16:
                raise ValueError(f"{name} must be 16-byte aligned on {self.device}")

    def _bind(self, q, k_cache, k_scale, sm_scale: float, select: bool) -> tuple:
        """Validate one layer's inputs and build its launch arguments."""
        rows = self._rows
        r0, r1 = self._window
        page_bytes = COMPACT_PAGE_SIZE * PACKED_DIM
        self._check_cache(k_cache, k_scale)
        scale_page_bytes = COMPACT_PAGE_SIZE * SCALE_DIM
        bound = self._bound_schedule
        t = {name: as_dynamic_tensor(tensor) for name, tensor in bound.tensors.items()}
        s = bound.scalars
        run_topk = 1 if select and self._plan.run_topk else 0
        if self._kv_format == "q4kv4":
            # Q4 row windows may start on any row (they end at query-class
            # boundaries as well as at the score budget), so the window's
            # topk_length view is only 4-byte aligned; the selector writes it
            # with scalar stores.
            topk_len_cute = as_dynamic_tensor(self._topk_len, assumed_align=4)
        else:
            topk_len_cute = as_dynamic_tensor(self._topk_len)
        cute_tensors = (
            as_dynamic_tensor(q.view(rows * INDEX_HEADS, INDEX_DIM)),
            as_dynamic_tensor(self._k_e4m3),
            as_dynamic_tensor(_page_view(k_cache, page_bytes)),
            as_dynamic_tensor(_page_view(k_scale, scale_page_bytes)),
            as_dynamic_tensor(self._page_view),
            as_dynamic_tensor(self._score),
            as_dynamic_tensor(self._cu_q),
            t["cu_k"],
            as_dynamic_tensor(self._topk_idx),
            topk_len_cute,
            t["d_work"],
            t["e_work"],
            t["e_tasks"],
            t["persist"],
            t["k_dequant_pages"],
            t["k_dequant_count"],
            as_dynamic_tensor(bound.tensors["row_visible"][: max(r1 - r0, 1)]),
        )
        runtime_args = (
            s["decode_variant"],
            s["decode_grid_x"],
            s["decode_grid_y"],
            s["variant"],
            s["grid_x"],
            s["grid_y"],
            s["num_tasks"],
            Int32(self._k_dequant_grid),
            Int32(run_topk if r1 > r0 else 0),
            Int32(self._batch),
            Int32(self._max_q),
            Int32(max(r1 - r0, 1)),
            Float32(sm_scale),
            Int32(0),
            Int32(k_cache.stride(0)),
            Int32(k_scale.stride(0) * k_scale.element_size()),
        )
        key = _forward_key(
            self._capability,
            self._device_capacity,
            self._score_dtype,
            self._max_kv_blocks,
            True,
            self._scale_split,
            self._forced,
        )
        q4_options = dict(self._q4_options)
        if self._kv_format == "q4kv4":
            # The score grid is runtime. The SM count is retained only for TopK,
            # which still generates architecture-capacity-specific code.
            key = ("sm100_inference_indexer_q4kv4_paged_zero_lse", key[1],
                   ("topk_sm_count", self._device_capacity[0]), str(torch.bfloat16), *key[4:])
            if self._q4_panel != 1:
                key = (*key, ("q4_panel", self._q4_panel))
            if q4_options:
                key = (*key, ("q4_opts", _q4_option_items(q4_options)))
        # The kernels read their device's limits when they are constructed:
        # compile with the plan's device current, like the plan itself.
        with torch.cuda.device(self.device):
            self._compiled = _compiled_forward(
                key,
                (*cute_tensors, *runtime_args),
                max_kv_blocks=self._max_kv_blocks,
                score_dtype=self._score_dtype,
                paged=True,
                scale_split=self._scale_split,
                forced=self._forced,
                kv_format=self._kv_format,
                q4_panel=self._q4_panel if self._kv_format == "q4kv4" else 1,
                q4_options=(q4_options or None) if self._kv_format == "q4kv4" else None,
            )
        return cute_tensors[0], (*cute_tensors[1:], *runtime_args)


def _tensor_key(tensor: torch.Tensor) -> tuple:
    """Identity of a bound input: storage address and view."""
    return (tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype)
