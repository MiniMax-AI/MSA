"""M4 Q8KV4 inference indexer with Zero LSE and compact index K.

Hq=16, Hkv=1, D=128, logical block16, four centers per block, TopK128.
Q is E4M3 [rows,16,128]. Packed NVFP4 K holds 32 center rows per 128-token
page ([pages, 32, 64] u8, even channel in the low nibble) with one E4M3 scale
per 16 channels, either in the natural order [pages, 32, 8] or in the sglang
split order [pages, 2, 32, 4] (row r's scales of K step s at byte
s * 128 + r * 4 of the page).

``InferenceIndexerRunner`` is the single-request interface over contiguous
logical pages. The score planner and schedule binding below also serve the paged
backend (:mod:`inference.msa_v2.indexer._backend`), which launches row windows
of many requests over per-request page tables.

Lengths and TopK IDs remain in original-token units. A visible block's score
is the maximum scaled QK over its four centers and sixteen query heads,
without a learned LSE correction. Scores retain the positive log2(e) factor;
the frontier block is forced and emitted last by the shared selector.
Scores are computed in FP32 and stored as FP32 by default; ``use_fp16_score``
rounds each final score once to FP16 and selection ranks the stored values.

The caller supplies centers pooled from BF16 index K before quantization.
Construction/plan own reusable bounded storage. Each run recomputes dequant,
block scores and exact TopK from the current tensors, with no mutable global
workspace. Warm bindings before CUDA Graph capture; one runner per stream.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import cutlass
from cutlass import Float32, Int32
import cutlass.cute as cute
import torch

from inference.msa_v2.common.aot_cache import compile_or_load
from inference.msa_v2.indexer.common.score_occupancy import device_capacity
from inference.msa_v2.indexer.common.schedule import (
    PERSIST_WORDS,
    SEGMENT_MAX_ENTRIES,
    SKEL_WORDS,
    TASK_WORDS,
    WORK_WORDS,
    IndexerScheduleSm100,
    ScheduleMode,
)
from inference.msa_v2.indexer._runtime import (
    BLOCK_SIZE,
    CENTROIDS_PER_BLOCK,
    COMPACT_PAGE_SIZE,
    INDEX_DIM,
    INDEX_HEADS,
    PACKED_DIM,
    PAGE_SIZE,
    SCALE_DIM,
    DenseScoreIndexerRunner,
    IndexerShapePlan,
    ScoreLaunch,
    ScoreVariant,
    as_dynamic_tensor,
    check_cuda_tensor,
    stream_context,
)
from inference.msa_v2.indexer.q8kv4.score_topk import (
    InferenceIndexerForwardSm100,
)
from inference.msa_v2.indexer.q8kv4.score import (
    InferenceIndexerGemmSm100,
)

# Queries of the narrowest score task (one eight-query panel).
_MIN_TASK_QUERIES = 8

_compile_cache: dict[tuple, object] = {}


@functools.lru_cache(maxsize=None)
def _score_planner(
    device_index: int, paged: bool, scale_split: bool, fp16_score: bool
) -> InferenceIndexerGemmSm100:
    """Host-side schedule chooser of one compiled configuration (no device state)."""

    with torch.cuda.device(device_index):
        return InferenceIndexerGemmSm100(
            use_pdl=True,
            score_dtype=cutlass.Float16 if fp16_score else cutlass.Float32,
            early_tmem_release=True,
            paged=paged,
            scale_split=scale_split,
        )


@dataclass(frozen=True)
class _ScorePlan:
    """Host schedule of one plan: up to two score launches and their requests.

    ``decode`` covers the decode requests (at most sixteen queries each) of
    a paged plan; ``main`` covers the extend requests, or the single request
    of a contiguous plan. ``k_dequant_slots`` maps each request whose launch
    reads E4M3 tiles to its workspace slot.
    """

    decode: ScoreLaunch | None
    decode_requests: tuple[int, ...]
    main: ScoreLaunch | None
    main_requests: tuple[int, ...]
    k_dequant_slots: tuple[tuple[int, int], ...]
    run_topk: bool


def _plan_score(
    planner: InferenceIndexerGemmSm100,
    q_lens: tuple[int, ...],
    stride: int,
    *,
    paged: bool,
    allow_cluster_select: bool,
) -> _ScorePlan:
    requests = tuple(b for b, q in enumerate(q_lens) if q > 0)
    if not paged:
        launch = None
        if allow_cluster_select:
            launch = planner.plan_cluster_select(q_lens, stride)
        if launch is None:
            launch = planner.plan_tiled(q_lens, stride)
        slots = ((0, 0),) if launch.k_dequant else ()
        return _ScorePlan(None, (), launch, requests, slots, not launch.cluster_select)
    decode_requests = tuple(
        b for b in requests if q_lens[b] <= InferenceIndexerGemmSm100.DECODE_MAX_QUERIES
    )
    extend_requests = tuple(b for b in requests if b not in decode_requests)
    decode = None
    main = None
    if decode_requests:
        decode_q = tuple(q_lens[b] for b in decode_requests)
        if allow_cluster_select and not extend_requests:
            decode = planner.plan_cluster_select(decode_q, stride)
        if decode is None:
            decode = planner.plan_decode(decode_q, stride)
    if extend_requests:
        main = planner.plan_tiled(tuple(q_lens[b] for b in extend_requests), stride)
    k_dequant_requests = ()
    if decode is not None and decode.k_dequant:
        k_dequant_requests += decode_requests
    if main is not None and main.k_dequant:
        k_dequant_requests += extend_requests
    slots = tuple((b, slot) for slot, b in enumerate(sorted(k_dequant_requests)))
    run_topk = not (decode is not None and decode.cluster_select)
    return _ScorePlan(decode, decode_requests, main, extend_requests, slots, run_topk)


def _skeleton(
    launch: ScoreLaunch,
    requests: tuple[int, ...],
    q_lens: tuple[int, ...],
    q_starts: tuple[int, ...],
    slots: dict[int, int],
    row_window: tuple[int, int],
) -> tuple[list[int], list[int]]:
    """Host task rows of one launch: (b, panel) tasks in request order.

    Tasks cover the request rows inside ``row_window``; score rows are
    relative to the window start. Returns (skeleton words, segment offsets).
    """
    words: list[int] = []
    segs = [0]
    r0, r1 = row_window
    for b in requests:
        lo = max(r0 - q_starts[b], 0)
        hi = min(r1 - q_starts[b], q_lens[b])
        tasks = 0
        for q_begin in range(lo, hi, launch.task_queries):
            words += [b, q_starts[b], q_starts[b] - r0, q_begin, hi, q_lens[b],
                      slots.get(b, -1), 0]
            tasks += 1
        if tasks:
            segs.append(segs[-1] + tasks)
    return words, segs


def _ragged_skeleton(
    launch: ScoreLaunch,
    batch: int,
    max_q_len: int,
    slots: dict[int, int],
    window_rows: int,
) -> tuple[list[int], list[int]]:
    """Host task slots of one dynamic ragged launch (``SKEL_SEQ_Q = -1``).

    The schedule kernel resolves each slot's query bounds on device from
    ``cu_seqlens_q`` intersected with the plan's ``row_window``.
    """
    panels = -(-min(max_q_len, max(window_rows, 1)) // launch.task_queries)
    words: list[int] = []
    segs = [0]
    for b in range(batch):
        k_slot = slots.get(b, -1)
        for p in range(panels):
            words += [b, 0, 0, p * launch.task_queries, 0, -1, k_slot, 0]
            segs.append(segs[-1] + 1)
    return words, segs


class _ScheduleState:
    """Device work tables of one plan and the schedule kernel that fills them.

    Capacities only grow; a plan whose tables fit keeps every allocation, so
    graphs captured against the same plan signature stay valid when the
    schedule is re-run for new lengths or page tables.
    """

    def __init__(self, device: torch.device, *, paged: bool):
        self.device = device
        self.paged = paged
        self._buffers: dict[str, torch.Tensor] = {}
        self._schedule_key = ("q8kv4_indexer_schedule", torch.cuda.get_device_capability(device), paged)

    def buffer(self, name: str, words: int) -> torch.Tensor:
        words = max(int(words), 4)
        current = self._buffers.get(name)
        if current is None or current.numel() < words:
            current = torch.zeros(words, dtype=torch.int32, device=self.device)
            self._buffers[name] = current
        return current

    def load_many(
        self, items: tuple[tuple[str, list[int] | tuple[int, ...], int], ...]
    ) -> dict[str, torch.Tensor]:
        """Upload ``(name, words, capacity)`` host int32 tables into their buffers.

        All tables share one pinned staging tensor and are copied without
        blocking the host. The staging tensor is released on return: the
        caching host allocator reuses it only after the copies complete on the
        stream that issued them, so no pinned block outlives that stream.
        """
        targets: dict[str, torch.Tensor] = {}
        spans: list[tuple[torch.Tensor, int]] = []
        packed: list[int] = []
        for name, words, capacity in items:
            n = len(words)
            target = self.buffer(name, max(capacity, n))
            targets[name] = target
            if n:
                spans.append((target, n))
                packed.extend(words)
        if spans:
            # Pinned + non_blocking: a pageable upload would wait for the stream.
            staged = torch.tensor(packed, dtype=torch.int32, pin_memory=True)
            offset = 0
            for target, n in spans:
                target[:n].copy_(staged[offset : offset + n], non_blocking=True)
                offset += n
        return targets

    def compiled_schedule(self, args):
        compiled = _compile_cache.get(self._schedule_key)
        if compiled is None:

            def _do_compile():
                kernel = IndexerScheduleSm100(paged=self.paged)
                fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
                return cute.compile(kernel, *args, fake_stream, options="--enable-tvm-ffi")

            compiled = compile_or_load(
                self._schedule_key, _do_compile, log_prefix="q8kv4_indexer_schedule"
            )
            _compile_cache[self._schedule_key] = compiled
        return compiled


def _family_scalars(
    planner: InferenceIndexerGemmSm100, launch: ScoreLaunch | None, segs: list[int]
) -> list:
    if launch is None:
        return [Int32(0), Int32(0), Int32(ScheduleMode.NONE), Int32(1), Int32(128),
                Int32(1), Int32(0), Int32(1)]
    ctas = launch.grid_x
    if launch.mode == ScheduleMode.PERSISTENT:
        ctas = launch.grid_x // planner._variants[launch.variant].cta_group_size
    return [
        Int32(segs[-1]),
        Int32(len(segs) - 1),
        Int32(launch.mode),
        Int32(launch.task_queries),
        Int32(launch.tile_centers),
        Int32(launch.grid_y),
        Int32(ctas),
        Int32(max(launch.target, 1)),
    ]


def _work_words(launch: ScoreLaunch | None, tasks: int) -> int:
    if launch is None:
        return 0
    if launch.mode == ScheduleMode.PERSISTENT:
        return 0
    if launch.mode == ScheduleMode.SEGMENTED:
        return launch.grid_x * launch.grid_y * SEGMENT_MAX_ENTRIES * WORK_WORDS
    return launch.grid_x * launch.grid_y * WORK_WORDS


@dataclass(frozen=True)
class _BoundSchedule:
    """Schedule-kernel arguments and the forward's plan scalars of one plan."""

    schedule_args: tuple
    tensors: dict
    scalars: dict


def _bind_schedule(
    state: _ScheduleState,
    planner: InferenceIndexerGemmSm100,
    plan: _ScorePlan,
    *,
    q_lens: tuple[int, ...],
    q_starts: tuple[int, ...],
    seq_lens: torch.Tensor,
    cu_seqlens_q: torch.Tensor | None = None,
    cu_q_words: list[int] | tuple[int, ...] | None = None,
    page_table_flat: torch.Tensor,
    page_row_stride: int,
    stride: int,
    ext_cap_pages: int,
    row_window: tuple[int, int],
    capacity_tasks: int = 0,
    capacity_work: int = 0,
    capacity_rows: int = 0,
    skip_full_rows: bool = False,
    ragged_max_q_len: int | None = None,
) -> _BoundSchedule:
    """``skip_full_rows``: tasks of the persistent family whose rows all have
    at most TopK visible blocks compute no K tiles (see the schedule kernel);
    the score GEMM writes only the sentinel over their rows."""
    slots = dict(plan.k_dequant_slots)
    window_len = row_window[1] - row_window[0]
    d_words: list[int] = []
    d_segs = [0]
    if plan.decode is not None:
        if ragged_max_q_len is None:
            d_words, d_segs = _skeleton(
                plan.decode, plan.decode_requests, q_lens, q_starts, slots, row_window
            )
        else:
            d_words, d_segs = _ragged_skeleton(
                plan.decode, len(q_lens), ragged_max_q_len, slots, window_len
            )
    e_words: list[int] = []
    e_segs = [0]
    if plan.main is not None:
        if ragged_max_q_len is None:
            e_words, e_segs = _skeleton(
                plan.main, plan.main_requests, q_lens, q_starts, slots, row_window
            )
        else:
            e_words, e_segs = _ragged_skeleton(
                plan.main, len(q_lens), ragged_max_q_len, slots, window_len
            )
    d_tasks, e_tasks = d_segs[-1], e_segs[-1]
    batch = len(q_lens)
    k_dequant_words = [w for pair in plan.k_dequant_slots for w in pair]
    upload_items: list[tuple[str, list[int] | tuple[int, ...], int]] = [
        ("d_skel", d_words, capacity_tasks * SKEL_WORDS),
        ("d_segs", d_segs, batch + 1),
        ("e_skel", e_words, capacity_tasks * SKEL_WORDS),
        ("e_segs", e_segs, batch + 1),
        ("k_dequant_reqs", k_dequant_words, 2),
    ]
    if cu_q_words is not None:
        upload_items.append(("cu_q", cu_q_words, batch + 1))
    loaded = state.load_many(tuple(upload_items))
    if cu_seqlens_q is None:
        cu_seqlens_q = loaded["cu_q"]
    tensors = dict(
        cu_k=state.buffer("cu_k", batch + 1),
        d_skel=loaded["d_skel"],
        d_segs=loaded["d_segs"],
        d_tasks=state.buffer("d_tasks", max(capacity_tasks, d_tasks) * TASK_WORDS),
        d_work=state.buffer(
            "d_work", max(capacity_work, _work_words(plan.decode, d_tasks))
        ),
        e_skel=loaded["e_skel"],
        e_segs=loaded["e_segs"],
        e_tasks=state.buffer("e_tasks", max(capacity_tasks, e_tasks) * TASK_WORDS),
        e_work=state.buffer("e_work", max(capacity_work, _work_words(plan.main, e_tasks))),
        persist=state.buffer(
            "persist",
            (plan.main.grid_x if plan.main is not None else 1) * PERSIST_WORDS,
        ),
        k_dequant_reqs=loaded["k_dequant_reqs"],
        k_dequant_pages=state.buffer(
            "k_dequant_pages", 2 * len(plan.k_dequant_slots) * ext_cap_pages
        ),
        k_dequant_count=state.buffer("k_dequant_count", 4),
        row_visible=state.buffer(
            "row_visible", max(capacity_rows, row_window[1] - row_window[0])
        ),
    )
    if "cu_q" in loaded:
        tensors["cu_q"] = loaded["cu_q"]
    t = {name: as_dynamic_tensor(tensor) for name, tensor in tensors.items()}
    schedule_args = (
        as_dynamic_tensor(seq_lens),
        as_dynamic_tensor(page_table_flat),
        t["cu_k"],
        t["d_skel"],
        t["d_segs"],
        t["d_tasks"],
        t["d_work"],
        t["e_skel"],
        t["e_segs"],
        t["e_tasks"],
        t["e_work"],
        t["persist"],
        t["k_dequant_reqs"],
        t["k_dequant_pages"],
        t["k_dequant_count"],
        as_dynamic_tensor(cu_seqlens_q),
        t["row_visible"],
        Int32(row_window[0]),
        Int32(row_window[1] - row_window[0]),
        Int32(batch),
        Int32(page_row_stride),
        Int32(stride),
        Int32(ext_cap_pages),
        Int32(len(plan.k_dequant_slots)),
        *_family_scalars(planner, plan.decode, d_segs),
        *_family_scalars(planner, plan.main, e_segs),
        Int32(1 if skip_full_rows else 0),
    )
    scalars = dict(
        decode_variant=Int32(plan.decode.variant if plan.decode else ScoreVariant.NONE),
        decode_grid_x=Int32(plan.decode.grid_x if plan.decode else 1),
        decode_grid_y=Int32(plan.decode.grid_y if plan.decode else 1),
        variant=Int32(plan.main.variant if plan.main else ScoreVariant.NONE),
        grid_x=Int32(plan.main.grid_x if plan.main else 1),
        grid_y=Int32(plan.main.grid_y if plan.main else 1),
        num_tasks=Int32(e_tasks),
        run_topk=Int32(int(plan.run_topk)),
    )
    return _BoundSchedule(schedule_args, tensors, scalars)


@dataclass(frozen=True)
class InferenceIndexerWorkspace:
    """Per-shape device buffers owned by one runner.

    ``topk_score`` [q_len, kv_block_stride] is the dense block score written by
    the score GEMM as FP32 (slots at or beyond the row's visible blocks are
    exactly -1.0e30) or FP16 (those slots are -inf); ``topk_idx`` [q_len, 128]
    i32 and ``topk_length`` [q_len] i32 are the selection written by TopK.
    ``k_e4m3`` [ceil(kv_len / 16) * 4, 128] is the K dequant workspace of the
    score GEMM: plans whose score GEMM dequantizes the centers itself (launches
    whose low-latency score schedule gives every CTA a few K tiles) leave it
    unwritten.
    """

    topk_score: torch.Tensor
    topk_idx: torch.Tensor
    topk_length: torch.Tensor
    k_e4m3: torch.Tensor


def _forward_key(capability, capacity, score_dtype, max_kv_blocks, paged, scale_split, forced=(0, 1)):
    key = (
        "sm100_inference_indexer_q8kv4_compact4_zero_lse",
        capability,
        capacity,
        str(torch.float8_e4m3fn),
        str(score_dtype),
        max_kv_blocks,
        ("paged", paged),
        ("scale_split", scale_split),
    )
    # Forced blocks join the key only when there are any besides the frontier.
    return key if tuple(forced) == (0, 1) else (*key, ("forced", *forced))


def _compiled_forward(key, args, *, max_kv_blocks, score_dtype, paged, scale_split, forced=(0, 1), kv_format="q8kv4", q4_panel=1, q4_options=None):
    compiled = _compile_cache.get(key)
    if compiled is None:

        def _do_compile():
            forward_type = InferenceIndexerForwardSm100
            options = {"paged": paged}
            if kv_format == "q4kv4":
                from inference.msa_v2.indexer.q4kv4.score_topk import InferenceIndexerQ4ForwardSm100
                forward_type = InferenceIndexerQ4ForwardSm100
                kernel_options = dict(q4_options or {})
                if (q4_options or {}).get("short_decode", False):
                    from inference.msa_v2.indexer.q4kv4.score_topk import InferenceIndexerQ4ShortDecodeSm100
                    forward_type = InferenceIndexerQ4ShortDecodeSm100
                capability = key[1]
                options = {"sm103": capability[0] == 10 and capability[1] >= 3,
                           "task_queries": q4_panel,
                           "q4_options": kernel_options or None}
            kernel = forward_type(
                max_kv_blocks=max_kv_blocks,
                score_dtype=(
                    cutlass.Float16 if score_dtype == torch.float16 else cutlass.Float32
                ),
                scale_split=scale_split,
                init_blocks=forced[0],
                local_blocks=forced[1],
                **options,
            )
            fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                kernel, *args, fake_stream, options="--enable-tvm-ffi"
            )

        compiled = compile_or_load(
            key, _do_compile, log_prefix="sm100_inference_indexer_q8kv4_compact4_zero_lse"
        )
        _compile_cache[key] = compiled
    return compiled


class InferenceIndexerRunner(DenseScoreIndexerRunner):
    """Caller-owned, single-flight bs=1 runner with reusable GPU capacity.

    ``q_capacity`` and ``kv_capacity`` fix all backing allocations. ``plan``
    selects an active shape within those capacities and never reallocates.
    Call ``run`` once with the exact input tensors before CUDA Graph capture,
    ordered on the capture stream. Their storage and layout must then remain
    stable. Construction/``plan`` and the first ``run`` must be ordered on one
    stream or by the caller. A shape-changing ``plan``
    invalidates every graph captured from the old plan; planning the same
    valid shape is a no-op. Finish all prior work before changing shape, keep
    the runner alive until its launches and graphs have finished, and use a
    distinct runner for every concurrent stream or graph.
    """

    def __init__(
        self,
        q_len: int,
        kv_len: int,
        device: torch.device,
        *,
        q_capacity: int | None = None,
        kv_capacity: int | None = None,
        use_fp16_score: bool = False,
    ) -> None:
        super().__init__(
            q_len,
            kv_len,
            device,
            q_capacity=q_capacity,
            kv_capacity=kv_capacity,
            use_fp16_score=use_fp16_score,
        )
        self._k_e4m3_storage = torch.empty(
            (
                ((self.kv_capacity + BLOCK_SIZE - 1) // BLOCK_SIZE)
                * CENTROIDS_PER_BLOCK,
                INDEX_DIM,
            ),
            dtype=torch.float8_e4m3fn,
            device=self.device,
        )
        # The score GEMM bakes the SM and co-resident CTA-pair counts into its
        # grids and schedule thresholds, so they join the compile key.
        with torch.cuda.device(self.device):
            self._device_capacity = device_capacity()
        self._planner = _score_planner(
            self.device.index, False, False, self._score_dtype == torch.float16
        )
        self._seq_lens = torch.zeros((1,), dtype=torch.int32, device=self.device)
        self._schedule = _ScheduleState(self.device, paged=False)
        # Work tables sized for every shape within the capacities: tasks of
        # the narrowest panel, and per launch at most max(one wave of CTAs,
        # max_wave_splits splits per task) or one cluster per task.
        max_tasks = -(-self.q_capacity // _MIN_TASK_QUERIES)
        self._capacity_tasks = max_tasks
        self._capacity_work = WORK_WORDS * max(
            2 * self._device_capacity[0],
            16 * max_tasks,
        )
        self._bound_schedule: _BoundSchedule | None = None
        self.plan(q_len, kv_len)

    def _make_workspace(self, shape: IndexerShapePlan) -> InferenceIndexerWorkspace:
        return InferenceIndexerWorkspace(
            **self._output_views(shape),
            k_e4m3=self._k_e4m3_storage[
                : ((shape.kv_len + BLOCK_SIZE - 1) // BLOCK_SIZE) * CENTROIDS_PER_BLOCK
            ],
        )

    def plan(self, q_len: int, kv_len: int) -> None:
        """Select an active shape and rebuild its score schedule on device.

        See ``DenseScoreIndexerRunner.plan``; the schedule kernel runs on the
        current stream after the shape's lengths are written.
        """
        previous = self._shape
        super().plan(q_len, kv_len)
        if self._shape == previous and self._bound_schedule is not None:
            return
        shape = self._require_plan()
        with torch.cuda.device(self.device):
            self._seq_lens.fill_(shape.kv_len)
            plan = _plan_score(
                self._planner,
                (shape.q_len,),
                shape.kv_block_stride,
                paged=False,
                allow_cluster_select=shape.max_kv_blocks <= 4096,
            )
            bound = _bind_schedule(
                self._schedule,
                self._planner,
                plan,
                q_lens=(shape.q_len,),
                q_starts=(0,),
                seq_lens=self._seq_lens,
                cu_seqlens_q=self.cu_q,
                page_table_flat=self._seq_lens,
                page_row_stride=0,
                stride=shape.kv_block_stride,
                ext_cap_pages=0,
                row_window=(0, shape.q_len),
                capacity_tasks=self._capacity_tasks,
                capacity_work=self._capacity_work,
                capacity_rows=self.q_capacity,
            )
            compiled = self._schedule.compiled_schedule(bound.schedule_args)
            with stream_context(self.device):
                compiled(*bound.schedule_args)
        self._bound_schedule = bound
        self._score_plan = plan

    def _bind(
        self,
        qi: torch.Tensor,
        k_packed: torch.Tensor,
        k_scale: torch.Tensor,
        sm_scale: float,
    ) -> None:
        shape = self._require_plan()
        if (
            qi.shape != (shape.q_len, INDEX_HEADS, INDEX_DIM)
            or qi.dtype != torch.float8_e4m3fn
        ):
            raise ValueError("qi must be [q_len, 16, 128] float8_e4m3fn")
        required_pages = (shape.kv_len + PAGE_SIZE - 1) // PAGE_SIZE
        if k_packed.dtype != torch.uint8:
            raise TypeError("k_packed must be uint8")
        if (
            k_packed.ndim != 4
            or tuple(k_packed.shape[1:]) != (1, COMPACT_PAGE_SIZE, PACKED_DIM)
            or k_packed.shape[0] < required_pages
        ):
            raise ValueError(
                "k_packed must be [num_pages, 1, 32, 64] with enough pages for kv_len"
            )
        if k_scale.dtype != torch.float8_e4m3fn:
            raise TypeError("k_scale must be float8_e4m3fn")
        if (
            k_scale.ndim != 4
            or tuple(k_scale.shape[1:]) != (1, COMPACT_PAGE_SIZE, SCALE_DIM)
            or k_scale.shape[0] != k_packed.shape[0]
        ):
            raise ValueError("k_scale must be [num_pages, 1, 32, 8] and match k_packed")
        for name, tensor in (
            ("qi", qi),
            ("k_packed", k_packed),
            ("k_scale", k_scale),
        ):
            check_cuda_tensor(tensor, name=name, device=self.device)

        ws = self._workspace
        bound = self._bound_schedule
        assert ws is not None and bound is not None
        t = {name: as_dynamic_tensor(tensor) for name, tensor in bound.tensors.items()}
        plan = self._score_plan
        # Slot layout matches InferenceIndexerForwardSm100.__call__.
        cute_tensors = (
            as_dynamic_tensor(qi.view(shape.q_len * INDEX_HEADS, INDEX_DIM)),
            as_dynamic_tensor(ws.k_e4m3),
            as_dynamic_tensor(k_packed),
            as_dynamic_tensor(k_scale),
            as_dynamic_tensor(self._seq_lens),
            as_dynamic_tensor(ws.topk_score),
            as_dynamic_tensor(self.cu_q),
            t["cu_k"],
            as_dynamic_tensor(ws.topk_idx),
            as_dynamic_tensor(ws.topk_length),
            t["d_work"],
            t["e_work"],
            t["e_tasks"],
            t["persist"],
            t["k_dequant_pages"],
            t["k_dequant_count"],
            t["row_visible"],
        )
        s = bound.scalars
        runtime_args = (
            s["decode_variant"],
            s["decode_grid_x"],
            s["decode_grid_y"],
            s["variant"],
            s["grid_x"],
            s["grid_y"],
            s["num_tasks"],
            Int32(1 if plan.k_dequant_slots else 0),
            s["run_topk"],
            Int32(1),
            Int32(shape.q_len),
            Int32(shape.q_len),
            Float32(sm_scale),
            Int32(
                ((shape.kv_len + BLOCK_SIZE - 1) // BLOCK_SIZE)
                * CENTROIDS_PER_BLOCK
                * SCALE_DIM
            ),
            Int32(0),
            Int32(0),
        )
        key = _forward_key(
            self._capability,
            self._device_capacity,
            self._score_dtype,
            shape.max_kv_blocks,
            False,
            False,
        )
        self._compiled = _compiled_forward(
            key,
            (*cute_tensors, *runtime_args),
            max_kv_blocks=shape.max_kv_blocks,
            score_dtype=self._score_dtype,
            paged=False,
            scale_split=False,
        )
        self._cute_tensors = cute_tensors
        self._runtime_args = runtime_args
        self._bound_inputs = (qi, k_packed, k_scale, float(sm_scale))

    def _unplan(self) -> None:
        super()._unplan()
        self._bound_schedule = None

    def run(
        self,
        qi: torch.Tensor,
        k_packed: torch.Tensor,
        k_scale: torch.Tensor,
        *,
        sm_scale: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run Q8KV4 dequant, score, and selection on the current stream.

        K dequant: page-major NVFP4 ``k_packed`` [num_pages, 1, 32, 64]
        and per-group E4M3 ``k_scale`` [num_pages, 1, 32, 8] are dequantized
        into the E4M3 centers the score GEMM reads, either by a separate kernel
        into ``self.workspace.k_e4m3`` [ceil(kv_len / 16) * 4, 128] or, when
        the low-latency score schedule gives every CTA a few K tiles, inside
        the score GEMM. The score GEMM computes the E4M3 block scores and TopK
        selects the exact top-128 blocks. All device launches are captured
        together under CUDA Graph.

        Returns ``(topk_idx [1, q_len, 128] i32, topk_length [1, q_len] i32)``;
        the dense ``topk_score`` is ``self.workspace.topk_score``.
        """
        return self._run((qi, k_packed, k_scale), sm_scale)

    def close(self) -> None:
        """Release owned tensors after all launches and captured graphs finish."""

        super().close()
        self._k_e4m3_storage = None
        self._schedule = None
        self._seq_lens = None


__all__ = ["InferenceIndexerRunner"]
