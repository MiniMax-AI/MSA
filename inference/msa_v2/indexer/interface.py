"""One TP1 indexer entry point for decode, verify, extend and prefill.

``BatchIndexerWithPagedKVCacheWrapper`` scores and selects the exact top-128
blocks of every query row of a batch of requests, whatever their query
lengths (0, 1, odd, a verify window or a prefill chunk, mixed in one batch)
and KV lengths (up to 1M tokens), over a paged compact NVFP4 index cache. The
caller never states whether a step is decode or prefill. The default Q8KV4
backend and ``kv_format="q4kv4"`` accept the same batches.

``plan`` receives host ``cu_seqlens_q`` ``[B + 1]`` (the only host-read
metadata), device ``seq_lens`` ``[B]`` (KV length of each request including
its current query tokens) and a device ``page_table`` ``[B, max_pages]`` of
128-token pages. Replanning with the same ``cu_seqlens_q``, page-table width,
capacity, scale and score budget refreshes the plan in place on the device, so
CUDA Graphs captured from it stay valid while ``seq_lens`` and the page table
change. Steps whose score surface (one row of ``ceil(max_kv_len / 16)`` blocks
per query row) exceeds ``max_score_bytes`` are scored and selected in
consecutive row windows within that budget. A Q4KV4 window additionally never
spans requests of different query classes (at most 16 queries, or more), so
its boundary may fall on any row; see ``plan``.

``run`` receives one layer: index Q ``[total_q, 16, 128]`` (E4M3 for Q8KV4,
BF16 for Q4KV4, whose NVFP4 quantization is included in the run), packed E2M1
centers ``k_cache`` ``[pages, 32, 64]`` uint8 and their E4M3 scales in
sglang's split order ``[pages, 2, 32, 4]`` uint8 or the natural order
``[pages, 32, 8]``, each a view with any 16-byte-multiple page stride. It
returns ``topk_indices`` ``[1, total_q, 128]`` (each row's selected blocks in
ascending order, so the row's local block comes last, ``-1`` padding) and
``topk_length`` ``[1, total_q]`` = ``min(visible blocks, 128)``, the TopK
contract of the attention wrapper. A row with ``V`` visible blocks always
selects its first ``init_blocks`` and last ``local_blocks`` blocks (sglang's
forced blocks; the defaults are the M4 checkpoint's ``sparse_init_block``
and ``sparse_local_block``) and fills the rest by score. The outputs are plan-owned and rewritten
by the next ``run``. ``run`` performs no host synchronization or allocation;
every layer of a step runs once eagerly after ``plan``, after which a CUDA
Graph may capture runs over any of them.
"""

import itertools
from typing import Optional

import torch

from inference.msa_v2.metadata.interface import (
    check_cu_seqlens_q,
    launch_prepare_ragged_metadata,
)
from inference.msa_v2._debug_validate import debug_validate_enabled
from inference.msa_v2.indexer._backend import PagedIndexer, check_q4_options
from inference.msa_v2.indexer.common.score_occupancy import stream_sm_count
from inference.msa_v2.indexer._runtime import (
    MAX_SCORE_ELEMENTS,
    TOPK_MAX_KV_TOKENS,
    canonical_cuda_device,
    kv_block_stride,
    positive_int,
)

PAGE_SIZE = 128
BLOCK_SIZE = 16
TOPK_CAPACITY = 128
INDEX_HEADS = 16
INDEX_DIM = 128
CENTER_ROWS_PER_PAGE = PAGE_SIZE // BLOCK_SIZE * 4
# Default bound of the score surface one row window keeps in device memory.
DEFAULT_MAX_SCORE_BYTES = 1 << 30
# Default forced blocks (sparse_init_block / sparse_local_block of the M4 checkpoint).
DEFAULT_INIT_BLOCKS = 1
DEFAULT_LOCAL_BLOCKS = 9
# Q4KV4 row windows keep requests of at most this many queries (decode and
# verify) apart from longer ones (extend and prefill): the Q4 score kernel is
# built per window for the largest query count in the window, and a window
# mixing both classes would run its decode requests in the widest configuration.
Q4_CLASS_MAX_DECODE_Q = 16
# Windows the class split may add beyond the budget split before the plan
# falls back to the budget split alone (each window is one more schedule,
# score and selection launch).
Q4_CLASS_WINDOW_SLACK = 8


def _class_segments(q_lens, q_starts) -> list[tuple[int, int, int]]:
    """Maximal runs of consecutive requests of one query class, as ``(row_a, row_b, cls)``.

    ``cls`` is 0 for requests of at most ``Q4_CLASS_MAX_DECODE_Q`` queries and
    1 otherwise. Requests without rows do not split a run. The runs tile
    ``[0, rows)`` in order.
    """

    segments: list[tuple[int, int, int]] = []
    for b, q in enumerate(q_lens):
        if q == 0:
            continue
        cls = 0 if q <= Q4_CLASS_MAX_DECODE_Q else 1
        if segments and segments[-1][2] == cls:
            segments[-1] = (segments[-1][0], q_starts[b] + q, cls)
        else:
            segments.append((q_starts[b], q_starts[b] + q, cls))
    return segments


def _budget_windows(rows: int, window_rows: int) -> list[tuple[int, int]]:
    """Row windows of at most ``window_rows`` rows tiling ``[0, rows)`` in order."""

    return [(r0, min(rows, r0 + window_rows)) for r0 in range(0, rows, window_rows)]


def _q4_row_windows(q_lens, q_starts, rows: int, window_rows: int) -> list[tuple[int, int]]:
    """Q4KV4 row windows: the budget split applied within every query-class run.

    Falls back to the plain budget split when the class boundaries would add
    more than ``Q4_CLASS_WINDOW_SLACK`` windows; each window's kernel is then
    sized for the largest request in it.
    """

    windows = [
        (r0, min(row_b, r0 + window_rows))
        for row_a, row_b, _ in _class_segments(q_lens, q_starts)
        for r0 in range(row_a, row_b, window_rows)
    ]
    if len(windows) > -(-rows // window_rows) + Q4_CLASS_WINDOW_SLACK:
        return _budget_windows(rows, window_rows)
    return windows


class BatchIndexerWithPagedKVCacheWrapper:
    """TP1 (16 index heads) exact top-128 block selection over any batch of requests."""

    def __init__(
        self,
        *,
        kv_format: str = "q8kv4",
        scale_order: str = "split",
        use_fp16_score: bool = False,
        init_blocks: int = DEFAULT_INIT_BLOCKS,
        local_blocks: int = DEFAULT_LOCAL_BLOCKS,
        q4_options: Optional[dict] = None,
        workspace: Optional[dict] = None,
    ) -> None:
        """``init_blocks`` / ``local_blocks``: the first and last visible blocks every row selects ahead of its
        scores (``local_blocks >= 1`` covers the row's own block; at most 128 in all). ``q4_options``
        (``kv_format="q4kv4"`` only): construction-time options of the Q4 score kernel, passed to every
        row window's indexer (see ``PagedIndexer``). ``workspace`` shares the score surface and Stage A
        storage with other wrappers that never run concurrently (one wrapper per CUDA Graph of a stream);
        without it the wrapper keeps its own, reused across plans."""

        if kv_format not in ("q8kv4", "q4kv4"):
            raise ValueError("kv_format must be 'q8kv4' or 'q4kv4'")
        self._kv_format = kv_format
        self._q4_options = check_q4_options(kv_format, q4_options)
        if scale_order not in ("split", "natural"):
            raise ValueError("scale_order must be 'split' or 'natural'")
        if not all(type(v) is int for v in (init_blocks, local_blocks)):
            raise TypeError("init_blocks and local_blocks must be ints")
        if not (init_blocks >= 0 and local_blocks >= 1 and init_blocks + local_blocks <= TOPK_CAPACITY):
            raise ValueError(
                f"forced blocks need init_blocks >= 0, local_blocks >= 1 and at most {TOPK_CAPACITY} in all"
            )
        self._scale_order = scale_order
        self._use_fp16_score = bool(use_fp16_score)
        self._forced = dict(init_blocks=init_blocks, local_blocks=local_blocks)
        self._signature = None
        self._workspace = {} if workspace is None else workspace
        self._inners: list[PagedIndexer] = []
        self._inner_pool: list[PagedIndexer] = []
        self._pool_device: Optional[torch.device] = None
        self._state = {}

    def _acquire_inners(self, device: torch.device, count: int) -> list[PagedIndexer]:
        """The first ``count`` pooled row-window indexers; the rest are released.

        Idle windows keep their schedule tables and owned buffers but drop the
        previous plan's bound Q tensors and views of its metadata and the
        shared workspace, so a step with fewer windows keeps no earlier
        activations alive. ``device`` is canonicalized; a new device starts a
        new pool.
        """
        target_device = canonical_cuda_device(device)
        if self._pool_device != target_device:
            self._inner_pool = []
            self._pool_device = target_device
        while len(self._inner_pool) < count:
            self._inner_pool.append(
                PagedIndexer(
                    target_device,
                    kv_format=self._kv_format,
                    scale_order=self._scale_order,
                    use_fp16_score=self._use_fp16_score,
                    workspace=self._workspace,
                    q4_options=self._q4_options or None,
                    **self._forced,
                )
            )
        for idle in self._inner_pool[count:]:
            idle.release()
        return self._inner_pool[:count]

    @property
    def page_table(self) -> Optional[torch.Tensor]:
        """Plan-owned ``[B, max_pages]`` int32 page table, or ``None`` when unplanned."""
        return self._state.get("page_table")

    @property
    def topk_length(self) -> Optional[torch.Tensor]:
        """Plan-owned ``[1, rows]`` int32 selected block counts, or ``None`` when unplanned."""
        lengths = self._state.get("topk_length")
        return None if lengths is None else lengths.unsqueeze(0)

    def plan(
        self,
        cu_seqlens_q: torch.Tensor,
        seq_lens: torch.Tensor,
        page_table: torch.Tensor,
        *,
        max_kv_len: Optional[int] = None,
        sm_scale: Optional[float] = None,
        max_score_bytes: Optional[int] = None,
    ) -> None:
        """Own one step's request metadata (outside CUDA Graph capture).

        ``max_kv_len`` bounds every request's KV length (default: the page
        table's capacity, at most 1M tokens) and sizes the score surface and
        the selection tier; pass the serving context length.
        ``max_score_bytes`` (default 1 GiB) bounds the score surface held at
        once: larger steps run in consecutive row windows of at most
        ``max_score_bytes / (score bytes x ceil(max_kv_len / 16))`` rows,
        rounded down to a multiple of 4 (at least 4 rows). With
        ``kv_format="q4kv4"`` a window also ends where the requests change
        query class (at most ``Q4_CLASS_MAX_DECODE_Q`` queries, or more), so
        each window's score kernel is sized for its own class; such a boundary
        may fall on any row. When the class boundaries would add more than
        ``Q4_CLASS_WINDOW_SLACK`` windows beyond the budget split, the plan
        falls back to the budget split alone.

        The first plan on a device queries device occupancy, and with
        ``kv_format="q4kv4"`` every plan that is not an in-place refresh
        reads the current stream's SM count from the driver (no kernel is
        compiled for it); a device or stream that cannot be queried raises
        ``RuntimeError``.

        A plan rewrites the device tables and workspace that the previous
        plan's runs read: call it on the stream of those runs, or after they
        complete.
        """

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("plan() must be called outside CUDA Graph capture")
        q_lens = check_cu_seqlens_q(cu_seqlens_q)
        batch = len(q_lens)
        for name, tensor, dims in (("seq_lens", seq_lens, 1), ("page_table", page_table, 2)):
            if not tensor.is_cuda or tensor.dtype != torch.int32 or tensor.dim() != dims:
                raise ValueError(f"{name} must be a {dims}-D int32 CUDA tensor")
        if seq_lens.shape[0] != batch or page_table.shape[0] != batch:
            raise ValueError("seq_lens and page_table must have one row per request")
        capacity = page_table.shape[1] * PAGE_SIZE
        if max_kv_len is None:
            max_kv_len = min(capacity, TOPK_MAX_KV_TOKENS)
        if not 0 < int(max_kv_len) <= min(capacity, TOPK_MAX_KV_TOKENS):
            raise ValueError(f"max_kv_len must be in [1, min(page table capacity, {TOPK_MAX_KV_TOKENS})]")
        scale = INDEX_DIM**-0.5 if sm_scale is None else float(sm_scale)
        budget = DEFAULT_MAX_SCORE_BYTES if max_score_bytes is None else int(max_score_bytes)
        if budget <= 0:
            raise ValueError("max_score_bytes must be positive")
        signature = (tuple(q_lens), tuple(page_table.shape), seq_lens.device, int(max_kv_len), scale, budget)
        if signature == self._signature:
            # Same plan: refresh the snapshots and the device task tables in place.
            self._state["seq_lens"].copy_(seq_lens)
            self._state["page_table"].copy_(page_table)
            for inner in self._inners:
                inner.refresh()
            self._debug_validate()
            return
        self._signature = None
        rows = sum(q_lens)
        device = seq_lens.device
        stride = kv_block_stride(int(max_kv_len))
        score_bytes = 2 if self._use_fp16_score else 4
        # Budget windows start on 4-row boundaries so every window's topk_length view stays 16-byte
        # aligned (a Q4KV4 class boundary may fall on any row; that backend binds the view 4-byte aligned).
        window_rows = min(budget // (score_bytes * stride), (MAX_SCORE_ELEMENTS - 1) // stride) // 4 * 4
        window_rows = max(4, window_rows)
        self._state = dict(
            q_lens=tuple(q_lens),
            scale=scale,
            max_kv_len=int(max_kv_len),
            seq_lens=seq_lens.clone(),
            page_table=page_table.contiguous().clone(),
            topk_indices=torch.empty((rows, TOPK_CAPACITY), dtype=torch.int32, device=device),
            topk_length=torch.empty((rows,), dtype=torch.int32, device=device),
        )
        self._inners = []
        if self._kv_format == "q4kv4":
            # Class-separated windows: a function of q_lens and the budget, both in the signature.
            q_starts = list(itertools.accumulate(q_lens, initial=0))[:-1]
            windows = _q4_row_windows(q_lens, q_starts, rows, window_rows)
        else:
            windows = _budget_windows(rows, window_rows)
        # The Q4KV4 score kernel sizes its grid from the stream's SM capacity: one driver read serves
        # every row window of the plan.
        stream_sms = stream_sm_count(device) if self._kv_format == "q4kv4" and windows else None
        # Row windows run in order on one stream and share one score surface and K dequant workspace.
        inners = self._acquire_inners(device, len(windows))
        for inner, (r0, r1) in zip(inners, windows):
            inner.plan(
                cu_seqlens_q,
                self._state["seq_lens"],
                self._state["page_table"],
                max_kv_len=int(max_kv_len),
                row_window=(r0, r1),
                outputs=(self._state["topk_indices"][r0:r1], self._state["topk_length"][r0:r1]),
                stream_sms=stream_sms,
                # Q4KV4: rows whose selection takes every visible block are not
                # scored (the wrapper returns only the selection).
                skip_full_rows=self._kv_format == "q4kv4",
            )
            self._inners.append(inner)
        self._signature = signature
        self._debug_validate()

    def refresh(
        self,
        seq_lens: torch.Tensor,
        page_table: Optional[torch.Tensor] = None,
    ) -> None:
        """Refresh a static-query-layout plan on device (zero host sync, CUDA-Graph safe)."""

        if self._signature is None or self._state.get("ragged", False):
            raise RuntimeError("plan() must be called before refresh()")
        state = self._state
        device = state["seq_lens"].device
        expected_seq = tuple(state["seq_lens"].shape)
        if (
            not isinstance(seq_lens, torch.Tensor)
            or seq_lens.device != device
            or seq_lens.dtype != torch.int32
            or tuple(seq_lens.shape) != expected_seq
        ):
            raise ValueError(f"seq_lens must be an int32 {expected_seq} tensor on {device}")
        if page_table is not None:
            expected_pt = tuple(state["page_table"].shape)
            if (
                not isinstance(page_table, torch.Tensor)
                or page_table.device != device
                or page_table.dtype != torch.int32
                or tuple(page_table.shape) != expected_pt
            ):
                raise ValueError(f"page_table must be an int32 {expected_pt} tensor on {device}")
            if page_table.data_ptr() != state["page_table"].data_ptr():
                state["page_table"].copy_(page_table)
        if seq_lens.data_ptr() != state["seq_lens"].data_ptr():
            state["seq_lens"].copy_(seq_lens)
        for inner in self._inners:
            inner.refresh()
        self._debug_validate()

    def plan_ragged(
        self,
        batch_size: int,
        max_rows: int,
        max_q_len: int,
        page_table: torch.Tensor,
        *,
        max_kv_len: Optional[int] = None,
        sm_scale: Optional[float] = None,
        max_score_bytes: Optional[int] = None,
    ) -> None:
        """Own a fixed-capacity ragged plan (outside CUDA Graph capture).

        ``batch_size``, ``max_rows`` and ``max_q_len`` decouple the request slot
        count from the total query-row buffer capacity ``max_rows``. Each replay
        calls :meth:`refresh_ragged` with device ``cu_seqlens_q`` ``[B + 1]``
        (``0 <= q_b <= max_q_len``, ``cu_seqlens_q[B] <= max_rows``) and device
        ``seq_lens`` ``[B]`` without host synchronization. Ghost rows past
        ``cu_seqlens_q[B]`` write ``topk_indices = -1`` and ``topk_length = 0``.
        Like :meth:`plan`, call it on the stream of the previous plan's runs or
        after they complete.
        """

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("plan_ragged() must be called outside CUDA Graph capture")
        batch_size = positive_int("batch_size", batch_size)
        max_rows = positive_int("max_rows", max_rows)
        max_q_len = positive_int("max_q_len", max_q_len)
        if not isinstance(page_table, torch.Tensor) or not page_table.is_cuda or page_table.dtype != torch.int32 or page_table.dim() != 2:
            raise ValueError("page_table must be a 2-D int32 CUDA tensor")
        if page_table.shape[0] != batch_size or page_table.shape[1] < 1:
            raise ValueError("page_table must have shape [batch_size, max_pages >= 1]")
        capacity = page_table.shape[1] * PAGE_SIZE
        if max_kv_len is None:
            max_kv_len = min(capacity, TOPK_MAX_KV_TOKENS)
        if not 0 < int(max_kv_len) <= min(capacity, TOPK_MAX_KV_TOKENS):
            raise ValueError(f"max_kv_len must be in [1, min(page table capacity, {TOPK_MAX_KV_TOKENS})]")
        scale = INDEX_DIM**-0.5 if sm_scale is None else float(sm_scale)
        budget = DEFAULT_MAX_SCORE_BYTES if max_score_bytes is None else int(max_score_bytes)
        if budget <= 0:
            raise ValueError("max_score_bytes must be positive")
        device = page_table.device
        signature = (
            "ragged",
            batch_size,
            max_rows,
            max_q_len,
            tuple(page_table.shape),
            device,
            int(max_kv_len),
            scale,
            budget,
        )
        if signature == self._signature:
            if page_table.data_ptr() != self._state["page_table"].data_ptr():
                self._state["page_table"].copy_(page_table)
            return
        self._signature = None
        stride = kv_block_stride(int(max_kv_len))
        score_bytes = 2 if self._use_fp16_score else 4
        window_rows = min(budget // (score_bytes * stride), (MAX_SCORE_ELEMENTS - 1) // stride) // 4 * 4
        window_rows = max(4, window_rows)
        self._state = dict(
            ragged=True,
            batch_size=batch_size,
            max_rows=max_rows,
            max_q_len=max_q_len,
            scale=scale,
            max_kv_len=int(max_kv_len),
            cu_seqlens_q=torch.zeros((batch_size + 1,), dtype=torch.int32, device=device),
            seq_lens=torch.zeros((batch_size,), dtype=torch.int32, device=device),
            page_table=page_table.contiguous().clone(),
            topk_indices=torch.full((max_rows, TOPK_CAPACITY), -1, dtype=torch.int32, device=device),
            topk_length=torch.zeros((max_rows,), dtype=torch.int32, device=device),
        )
        self._inners = []
        windows = _budget_windows(max_rows, window_rows)
        stream_sms = stream_sm_count(device) if self._kv_format == "q4kv4" and windows else None
        inners = self._acquire_inners(device, len(windows))
        for inner, (r0, r1) in zip(inners, windows):
            inner.plan_ragged(
                batch_size,
                max_q_len,
                self._state["cu_seqlens_q"],
                self._state["seq_lens"],
                self._state["page_table"],
                max_kv_len=int(max_kv_len),
                row_window=(r0, r1),
                total_rows=max_rows,
                outputs=(self._state["topk_indices"][r0:r1], self._state["topk_length"][r0:r1]),
                stream_sms=stream_sms,
            )
            self._inners.append(inner)
        self._signature = signature

    def refresh_ragged(
        self,
        cu_seqlens_q: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
        page_table: Optional[torch.Tensor] = None,
        *,
        q_lens: Optional[torch.Tensor] = None,
        prefix_lens: Optional[torch.Tensor] = None,
        num_reqs: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Refresh a :meth:`plan_ragged` plan on device (zero host sync, CUDA-Graph safe).

        Accepts either ``(cu_seqlens_q, seq_lens, page_table=None)`` directly or
        per-request ``q_lens`` together with ``seq_lens`` or ``prefix_lens`` and
        optional ``num_reqs``. Returns ``(cu_seqlens_q, seq_lens)`` views owned by
        the plan.
        """

        if self._signature is None or not self._state.get("ragged", False):
            raise RuntimeError("plan_ragged() must be called before refresh_ragged()")
        state = self._state
        batch = state["batch_size"]
        device = state["seq_lens"].device
        if q_lens is not None:
            if cu_seqlens_q is not None:
                raise ValueError("pass either cu_seqlens_q or q_lens, not both")
            launch_prepare_ragged_metadata(
                q_lens,
                seq_lens=seq_lens,
                prefix_lens=prefix_lens,
                num_reqs=num_reqs,
                out_cu_seqlens_q=state["cu_seqlens_q"],
                out_seq_lens=state["seq_lens"],
            )
        else:
            if prefix_lens is not None or num_reqs is not None:
                raise ValueError("prefix_lens and num_reqs require q_lens")
            if cu_seqlens_q is None or seq_lens is None:
                raise ValueError("pass (cu_seqlens_q, seq_lens) or q_lens=...")
            for name, tensor, expected in (
                ("cu_seqlens_q", cu_seqlens_q, (batch + 1,)),
                ("seq_lens", seq_lens, (batch,)),
            ):
                if (
                    not isinstance(tensor, torch.Tensor)
                    or tensor.device != device
                    or tensor.dtype != torch.int32
                    or tuple(tensor.shape) != expected
                ):
                    raise ValueError(f"{name} must be an int32 {expected} tensor on {device}")
            if cu_seqlens_q.data_ptr() != state["cu_seqlens_q"].data_ptr():
                state["cu_seqlens_q"].copy_(cu_seqlens_q)
            if seq_lens.data_ptr() != state["seq_lens"].data_ptr():
                state["seq_lens"].copy_(seq_lens)
        if page_table is not None:
            expected_pt = tuple(state["page_table"].shape)
            if (
                not isinstance(page_table, torch.Tensor)
                or page_table.device != device
                or page_table.dtype != torch.int32
                or tuple(page_table.shape) != expected_pt
            ):
                raise ValueError(f"page_table must be an int32 {expected_pt} tensor on {device}")
            if page_table.data_ptr() != state["page_table"].data_ptr():
                state["page_table"].copy_(page_table)
        for inner in self._inners:
            inner.refresh()
        self._debug_validate()
        return state["cu_seqlens_q"], state["seq_lens"]

    def _debug_validate(self) -> None:
        if debug_validate_enabled():
            self.validate_metadata()

    def validate_metadata(self, *, k_cache: Optional[torch.Tensor] = None) -> None:
        """Check the plan's KV lengths and the pages they reach (one host synchronization, outside capture)."""

        if self._signature is None:
            raise RuntimeError("plan() must be called before validate_metadata()")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("validate_metadata() must be called outside CUDA Graph capture")
        state = self._state
        seq = state["seq_lens"].to(torch.int64)
        table = state["page_table"].to(torch.int64)
        checks = []
        if state.get("ragged", False):
            cu_q = state["cu_seqlens_q"].to(torch.int64)
            q_sizes = cu_q[1:] - cu_q[:-1]
            checks.extend(
                [
                    (
                        (cu_q[0] == 0) & (q_sizes >= 0).all() & (cu_q[-1] <= state["max_rows"]),
                        "cu_seqlens_q must start at 0, be non-decreasing and fit max_rows",
                    ),
                    (
                        (q_sizes <= state["max_q_len"]).all(),
                        "per-request query counts must fit max_q_len",
                    ),
                ]
            )
        else:
            q_sizes = torch.tensor(state["q_lens"], dtype=torch.int64, device=seq.device)
        live = q_sizes > 0
        checks.append(
            (
                (~live | ((seq >= q_sizes) & (seq <= state["max_kv_len"]))).all(),
                "seq_lens must hold every query row of its request and fit max_kv_len",
            )
        )
        # Every page holding a visible block of a request with query rows must be mapped.
        used = torch.arange(table.shape[1], device=seq.device)[None, :] * PAGE_SIZE < seq[:, None]
        used &= live[:, None]
        mapped = table >= 0
        if k_cache is not None:
            mapped &= table < k_cache.shape[0]
        checks.append(((~used | mapped).all(), "page_table must map every visible page into the index cache"))
        passed = torch.stack([predicate for predicate, _ in checks]).cpu().tolist()
        for ok, (_, message) in zip(passed, checks):
            if not ok:
                raise ValueError(message)

    def run(self, q: torch.Tensor, k_cache: torch.Tensor, k_scale: torch.Tensor):
        """Select one layer's TopK with the current plan; returns ``(topk_indices, topk_length)``."""

        if self._signature is None:
            raise RuntimeError("plan() must be called before run()")
        for inner in self._inners:
            inner.run(q, k_cache, k_scale, sm_scale=self._state["scale"])
        return self._state["topk_indices"].unsqueeze(0), self._state["topk_length"].unsqueeze(0)
