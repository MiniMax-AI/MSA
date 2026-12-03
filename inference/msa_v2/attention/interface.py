"""Public interfaces for MSA v2 inference attention.

``BatchAttentionWithPagedKVCacheWrapper`` is the one TP1 sparse-attention
entry point for decode, verify, extend and prefill. It takes a batch of
requests with any query length (0, 1, odd, a verify window or a prefill
chunk, mixed in one batch) and any KV length, and chooses the kernel from the
batch shape. The caller never states whether a step is decode or prefill.

Its ``plan`` receives host ``cu_seqlens_q`` ``[B + 1]``, device ``seq_lens``
``[B]`` (KV length of each request including its current query tokens) and
either a device ``page_table`` ``[B, max_pages]`` of 128-token pages or, for
one contiguous KV sequence per request, host ``cu_seqlens_k`` ``[B + 1]``. No
plan reads device metadata back to the host. Replanning with the same ``cu_seqlens_q``, page
table width, KV format and scale refreshes the plan in place, so CUDA Graphs
captured from it stay valid while ``seq_lens`` and the page table change.

Its ``run`` receives one layer: E4M3 Q ``[total_q, 128, 256]``, the KV cache
(E4M3 ``[pages, 128, 256]``; packed NVFP4 ``[pages, 128, 128]`` with E4M3
``kv_scale`` ``[pages, 128, 16]``; flat caches ``[total_k, 1, ...]``), logical
TopK ``[1, total_q, 128]`` and ``topk_length`` ``[1, total_q]``, and returns the
BF16 output ``[total_q, 128, 192]``. It performs no host synchronization or
allocation and can be captured after one eager warmup.

The module also exposes a TP1 variable-length prefill function. Q uses E4M3;
the planned KV format is E4M3 or packed NVFP4. QK/PV accumulators and
online-softmax state use FP32; outputs use BF16. The value vector is
``kv[..., 64:256]`` (Dv=192), while QK
uses the full 256-element vector.

These entry points validate their inputs and select a backend (``_dispatch``);
the kernels and their compile, plan and launch helpers live in the private
``q8kv8.gqa128`` and ``q8kv4.gqa128`` subpackages.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from inference.msa_v2._debug_validate import debug_validate_enabled
from inference.msa_v2.common.device_limits import device_limits, device_sm_count
from inference.msa_v2.metadata.interface import (
    check_cu_seqlens_q,
    launch_prepare_ragged_metadata,
    prepare_ragged_metadata,
)
from inference.msa_v2.attention._dispatch import (
    select_family,
    select_flat_prefill_splits,
)
from inference.msa_v2.attention.preprocess.interface import (
    RowMetadata,
    alloc_aligned_e4m3_q,
    cast_bf16_q_to_e4m3,
    pack_row_slot_topk,
)
from inference.msa_v2.attention._runtime import (
    HEAD_DIM,
    HEAD_DIM_V,
    SPARSE_BLOCK_SIZE,
    TOPK_CAPACITY,
    _check_cuda_contiguous,
    _normalize_cuda_device,
    _require,
)
from inference.msa_v2.attention.q8kv4.gqa128.interface import _Q8Kv4AttentionBackend, _upload
from inference.msa_v2.attention.q8kv8.gqa128.interface import (
    PREFILL_QHEAD_PER_KV,
    TP1_DECODE_BLOCKS_PER_PAGE,
    TP1_DECODE_PAGE_SIZE,
    TP1_DECODE_Q_HEADS,
    TP1_DECODE_QKV_ALIGNMENT,
    _compile_prefill,
    _compile_smallq_prefill,
    _compile_tp1_decode,
    _flat_prefill_dynamic_rows,
    _launch_paged_prefill,
    _launch_prefill,
    _launch_tp1_decode,
    _select_tp1_decode_variant,
    _tp1_decode_contiguous_pages,
    _tp1_single_query_decode,
    tp1_decode_variant_shape,
)


def _validate_common_inputs(
    q: torch.Tensor,
    kv: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_length: torch.Tensor,
    *,
    q_heads: int,
) -> None:
    _require(q.dtype == torch.float8_e4m3fn, f"q must be float8_e4m3fn, got {q.dtype}")
    _require(
        kv.dtype == torch.float8_e4m3fn, f"kv must be float8_e4m3fn, got {kv.dtype}"
    )
    _require(
        q.dim() == 3 and q.shape[1] == q_heads and q.shape[2] == HEAD_DIM,
        f"q must be [total_q, {q_heads}, {HEAD_DIM}], got {tuple(q.shape)}",
    )
    _require(
        kv.dim() == 3 and kv.shape[1] == 1 and kv.shape[2] == HEAD_DIM,
        f"kv must be [total_k, 1, {HEAD_DIM}], got {tuple(kv.shape)}",
    )
    total_q = q.shape[0]
    _require(
        topk_indices.dtype == torch.int32
        and tuple(topk_indices.shape) == (1, total_q, TOPK_CAPACITY),
        "topk_indices must be int32 [1, total_q, "
        f"{TOPK_CAPACITY}], got {topk_indices.dtype} {tuple(topk_indices.shape)}",
    )
    _require(
        topk_length.dtype == torch.int32 and tuple(topk_length.shape) == (1, total_q),
        f"topk_length must be int32 [1, total_q], got {topk_length.dtype} "
        f"{tuple(topk_length.shape)}",
    )
    for name, tensor in (
        ("q", q),
        ("kv", kv),
        ("topk_indices", topk_indices),
        ("topk_length", topk_length),
    ):
        _require(tensor.is_contiguous(), f"{name} must be contiguous")
        _require(tensor.is_cuda, f"{name} must be a CUDA tensor")
        _require(
            tensor.device == q.device,
            f"{name} must live on {q.device}, got {tensor.device}",
        )


def sparse_attn_fp8_prefill_func(
    q: torch.Tensor,
    kv: torch.Tensor,
    topk_indices: torch.Tensor,
    *,
    topk_length: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    return_lse: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Launch FP8 sparse prefill attention with automatic small-Q dispatch.

    Single-sequence serving is the default: when ``cu_seqlens_q``/
    ``cu_seqlens_k`` are omitted they become ``[0, total_q]`` / ``[0,
    total_k]`` and the scheduler's single-sequence direct tile map is used.
    The query block is the trailing ``total_q`` tokens of the KV sequence
    (bottom-right causal). ``topk_indices``/``topk_length`` are head-major
    (``[1, total_q, 128]`` / ``[1, total_q]``).
    """

    _validate_common_inputs(
        q, kv, topk_indices, topk_length, q_heads=PREFILL_QHEAD_PER_KV
    )
    if (cu_seqlens_q is None) != (cu_seqlens_k is None):
        raise ValueError("cu_seqlens_q and cu_seqlens_k must be provided together")
    if cu_seqlens_q is None:
        # Single sequence: [0, total_q] / [0, total_k], filled on device so the
        # call needs no pageable H2D copy and stays CUDA Graph capturable.
        cu_seqlens_q = torch.zeros(2, dtype=torch.int32, device=q.device)
        cu_seqlens_k = torch.zeros(2, dtype=torch.int32, device=q.device)
        cu_seqlens_q[1].fill_(q.shape[0])
        cu_seqlens_k[1].fill_(kv.shape[0])
    for name, tensor in (
        ("cu_seqlens_q", cu_seqlens_q),
        ("cu_seqlens_k", cu_seqlens_k),
    ):
        _require(
            tensor.dtype == torch.int32 and tensor.dim() == 1 and tensor.is_cuda,
            f"{name} must be a 1-D int32 CUDA tensor",
        )
    _require(
        cu_seqlens_q.shape == cu_seqlens_k.shape,
        "cu_seqlens_q and cu_seqlens_k must have the same shape",
    )
    batch = int(cu_seqlens_q.shape[0]) - 1
    _require(batch > 0, "cumulative lengths must describe at least one request")
    for name, tensor in (
        ("cu_seqlens_q", cu_seqlens_q),
        ("cu_seqlens_k", cu_seqlens_k),
    ):
        _check_cuda_contiguous(tensor, name=name, reference=q, alignment=4)
    single_sequence_direct_map = batch == 1
    _require(
        topk_indices.data_ptr() % 16 == 0,
        "topk_indices must be 16-byte aligned (top-k rows are loaded with 128-bit vectors)",
    )
    if out is None:
        out = torch.empty(
            (q.shape[0], PREFILL_QHEAD_PER_KV, HEAD_DIM_V),
            dtype=torch.bfloat16,
            device=q.device,
        )
    else:
        _require(
            out.dtype == torch.bfloat16
            and tuple(out.shape) == (q.shape[0], PREFILL_QHEAD_PER_KV, HEAD_DIM_V)
            and out.is_contiguous(),
            "out must be a contiguous bf16 [total_q, 128, 192] tensor",
        )
    lse = (
        torch.empty(
            (q.shape[0], PREFILL_QHEAD_PER_KV),
            dtype=torch.float32,
            device=q.device,
        )
        if return_lse
        else None
    )
    if softmax_scale is None:
        softmax_scale = HEAD_DIM**-0.5
    _require(
        math.isfinite(softmax_scale) and softmax_scale > 0,
        "softmax_scale must be positive and finite",
    )
    for name, tensor in (("q", q), ("kv", kv), ("out", out)):
        _check_cuda_contiguous(
            tensor, name=name, reference=q, alignment=16, canonical_stride=True
        )
    splits = select_flat_prefill_splits(q, kv, out, batch, return_lse)
    compiled = (
        _compile_smallq_prefill(
            q.device,
            splits=splits,
            single_sequence_direct_map=single_sequence_direct_map,
        )
        if splits
        else _compile_prefill(
            q.device,
            return_lse=return_lse,
            single_sequence_direct_map=single_sequence_direct_map,
            dynamic_rows=_flat_prefill_dynamic_rows(q),
        )
    )
    _launch_prefill(
        compiled,
        splits,
        q,
        kv,
        topk_indices,
        topk_length,
        cu_seqlens_q,
        cu_seqlens_k,
        out,
        float(softmax_scale),
        lse,
    )
    if return_lse:
        return out, lse
    return out


class BatchPrefillWithRaggedKVCacheWrapper:
    """Reusable TP1 Q8KV4 attention on a flat, variable-length KV cache.

    ``plan`` takes one step's host (CPU int32) cumulative lengths, chooses an
    eligible native path, compiles, uploads the per-row metadata, and
    allocates all workspace and the default output on ``device`` (the current
    CUDA device by default). It reads nothing back from the device and must
    run outside graph capture.
    A plan that takes the decode kernels chooses its variant from the
    device's co-resident cluster counts (``device_limits``), which the first
    such plan on a device reads. The plan sizes its launches for the whole device: it assumes that its process
    has the device to itself.
    ``run`` receives the current layer's TopK and data plus optional
    caller-owned output; one plan serves every layer of the step. TopK
    contents follow the caller contract; ``validate_metadata`` checks them.
    Complete an eager warmup before capture. Finish outstanding work before
    replanning and recapture graphs afterwards. Instances are single-flight.
    """

    def __init__(self) -> None:
        self._backend = None

    def plan(
        self,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        *,
        sm_scale: Optional[float] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("plan() must be called outside CUDA Graph capture")
        self._backend = None
        backend = _Q8Kv4AttentionBackend(device)
        backend.plan(
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            sm_scale=sm_scale,
        )
        self._backend = backend

    def validate_metadata(
        self, topk_indices: torch.Tensor, topk_length: torch.Tensor
    ) -> None:
        """Check one layer's TopK against the plan; one host synchronization."""
        if self._backend is None:
            raise RuntimeError("plan() must be called before validate_metadata()")
        self._backend.validate_metadata(topk_indices, topk_length)

    def run(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_length: torch.Tensor,
        *,
        kv_scale: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run with E4M3 Q, packed NVFP4 KV, E4M3 scales and BF16 output."""
        if self._backend is None:
            raise RuntimeError("plan() must be called before run()")
        if debug_validate_enabled():
            self._backend.validate_metadata(topk_indices, topk_length)
        return self._backend.run(
            q, kv_cache, kv_scale, topk_indices, topk_length, out=out
        )


def _validate_topk_rows(topk_indices, topk_length, rows: RowMetadata, page_table=None, kv_pages=None) -> None:
    """Check one layer's TopK and the plan's KV lengths row by row; one host synchronization.

    Every row's KV length must hold its request's query rows (and fit the
    page table); every live TopK entry must be a unique causal block of the
    row's request and the last live entry the row's local block; on a paged
    plan the pages they select must be mapped (and below ``kv_pages``).
    """

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("validate_metadata() must be called outside CUDA Graph capture")
    total = rows.num_rows
    if tuple(topk_indices.shape) != (1, total, TOPK_CAPACITY) or tuple(topk_length.shape) != (1, total):
        raise ValueError(f"topk_indices/topk_length must be [1, {total}, {TOPK_CAPACITY}] / [1, {total}]")
    if not total:
        return
    device = rows.row_request.device
    counts = topk_length[0].to(torch.int64)
    blocks = topk_indices[0].to(torch.int64)
    visible = rows.row_visible_blocks.to(torch.int64)
    kv_len = rows.row_kv_len.to(torch.int64)
    live = torch.arange(TOPK_CAPACITY, device=device)[None, :] < counts[:, None]
    causal = ~live | ((blocks >= 0) & (blocks < visible[:, None]))
    last = blocks.gather(1, (counts - 1).clamp(min=0, max=TOPK_CAPACITY - 1)[:, None]).squeeze(1)
    ordered = torch.where(live, blocks, torch.full_like(blocks, -1)).sort(dim=1).values
    duplicate = (ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)
    capacity = torch.iinfo(torch.int32).max if page_table is None else page_table.shape[1] * TP1_DECODE_PAGE_SIZE
    checks = [
        (
            ((kv_len > rows.row_offset_from_end) & (kv_len <= capacity)).all(),
            "seq_lens must hold every query row of its request and fit the page table",
        ),
        (((counts >= 0) & (counts <= TOPK_CAPACITY)).all(), f"topk_length must be between 0 and {TOPK_CAPACITY}"),
        (causal.all(), "live TopK blocks must be causal blocks of the row's request"),
        (((counts == 0) | (last == visible - 1)).all(), "the last live TopK block must be the row's local block"),
        ((~duplicate).all(), "live TopK blocks must be unique per row"),
    ]
    if page_table is not None:
        selected = live & causal
        page = torch.div(torch.where(selected, blocks, 0), TP1_DECODE_BLOCKS_PER_PAGE, rounding_mode="floor")
        page = page.clamp(max=page_table.shape[1] - 1)
        physical = page_table.to(torch.int64).index_select(0, rows.row_request.to(torch.int64)).gather(1, page)
        mapped = physical >= 0
        if kv_pages is not None:
            mapped &= physical < kv_pages
        checks.append(((~selected | mapped).all(), "pages selected by TopK must be pages of the KV cache"))
    passed = torch.stack([predicate for predicate, _ in checks]).cpu().tolist()
    for ok, (_, message) in zip(passed, checks):
        if not ok:
            raise ValueError(message)


TOPK_MODES = ("paged_logical", "global_blocks", "row_packed")
ROW_PACKED_PAGES = TOPK_CAPACITY * SPARSE_BLOCK_SIZE // TP1_DECODE_PAGE_SIZE

_SHARED_IDENTITY_PAGE_TABLES: dict[tuple[int, int], torch.Tensor] = {}
_SHARED_ROW_PACKED_PAGE_TABLES: dict[int, torch.Tensor] = {}
_SHARED_ARANGE_I32: dict[int, torch.Tensor] = {}
_SHARED_FULL128_I32: dict[int, torch.Tensor] = {}
_RETIRED_SHARED_TABLES: list[torch.Tensor] = []


def _shared_identity_page_table(
    device: torch.device, batch_size: int, num_kv_pages: int
) -> torch.Tensor:
    dev = _normalize_cuda_device(device)
    key = (dev.index, int(num_kv_pages))
    table = _SHARED_IDENTITY_PAGE_TABLES.get(key)
    if table is None or table.shape[0] < batch_size:
        if table is not None:
            _RETIRED_SHARED_TABLES.append(table)
        alloc_batch = max(batch_size, 64)
        table = (
            torch.arange(num_kv_pages, dtype=torch.int32, device=dev)
            .unsqueeze(0)
            .expand(alloc_batch, num_kv_pages)
            .contiguous()
        )
        _SHARED_IDENTITY_PAGE_TABLES[key] = table
    return table[:batch_size]


def _shared_row_packed_page_table(device: torch.device, rows: int) -> torch.Tensor:
    dev = _normalize_cuda_device(device)
    need = max(rows, 1)
    table = _SHARED_ROW_PACKED_PAGE_TABLES.get(dev.index)
    if table is None or table.shape[0] < need:
        if table is not None:
            _RETIRED_SHARED_TABLES.append(table)
        alloc_rows = max(need, 64)
        table = (
            torch.arange(
                alloc_rows * ROW_PACKED_PAGES, dtype=torch.int32, device=dev
            )
            .view(alloc_rows, ROW_PACKED_PAGES)
            .contiguous()
        )
        _SHARED_ROW_PACKED_PAGE_TABLES[dev.index] = table
    return table[:need]


def _shared_arange_i32(device: torch.device, length: int) -> torch.Tensor:
    dev = _normalize_cuda_device(device)
    if length <= 0:
        return torch.empty((0,), dtype=torch.int32, device=dev)
    buf = _SHARED_ARANGE_I32.get(dev.index)
    if buf is None or buf.shape[0] < length:
        if buf is not None:
            _RETIRED_SHARED_TABLES.append(buf)
        alloc_len = max(length, 256)
        buf = torch.arange(alloc_len, dtype=torch.int32, device=dev)
        _SHARED_ARANGE_I32[dev.index] = buf
    return buf[:length]


def _shared_full128_i32(device: torch.device, length: int) -> torch.Tensor:
    dev = _normalize_cuda_device(device)
    if length <= 0:
        return torch.empty((0,), dtype=torch.int32, device=dev)
    buf = _SHARED_FULL128_I32.get(dev.index)
    if buf is None or buf.shape[0] < length:
        if buf is not None:
            _RETIRED_SHARED_TABLES.append(buf)
        alloc_len = max(length, 256)
        buf = torch.full((alloc_len,), TOPK_CAPACITY, dtype=torch.int32, device=dev)
        _SHARED_FULL128_I32[dev.index] = buf
    return buf[:length]


class BatchAttentionWithPagedKVCacheWrapper:
    """TP1 (128 query heads) sparse attention over any batch of requests."""

    def __init__(self) -> None:
        self._route = None
        self._topk_mode: Optional[str] = None
        self._signature = None
        self._inner = None
        self._rows: Optional[RowMetadata] = None
        self._state = {}

    @property
    def route(self) -> Optional[str]:
        """Active execution route (e.g. ``'decode_rows'``, ``'paged_rows'``), or ``None``."""
        return self._route

    @property
    def topk_mode(self) -> Optional[str]:
        """Active TopK addressing mode (``'paged_logical'``, ``'global_blocks'`` or ``'row_packed'``), or ``None``."""
        return self._topk_mode

    @property
    def page_table(self) -> Optional[torch.Tensor]:
        """Plan-owned ``[B, max_pages]`` int32 page table when ``topk_mode='paged_logical'`` paged, else ``None``."""
        if self._topk_mode != "paged_logical":
            return None
        return self._state.get("page_table")

    @staticmethod
    def supports_topk_mode(
        q_lens,
        topk_mode: str = "paged_logical",
        *,
        kv_dtype: torch.dtype = torch.float8_e4m3fn,
        device: Optional[torch.device | str | int] = None,
        capacity: Optional[int] = None,
    ) -> bool:
        """Whether ``BatchAttentionWithPagedKVCacheWrapper`` supports ``topk_mode`` for ``q_lens`` on ``device``."""
        if topk_mode not in TOPK_MODES:
            raise ValueError(f"topk_mode must be one of {TOPK_MODES}, got {topk_mode!r}")
        if kv_dtype not in (torch.float8_e4m3fn, torch.uint8):
            raise ValueError("kv_dtype must be torch.float8_e4m3fn or torch.uint8")
        q_tuple = tuple(int(q) for q in q_lens)
        if any(q < 0 for q in q_tuple):
            raise ValueError("q_lens entries must be nonnegative")
        if topk_mode == "paged_logical":
            return True
        if kv_dtype != torch.float8_e4m3fn:
            return False
        if topk_mode == "row_packed":
            return True
        if torch.cuda.is_available():
            dev = _normalize_cuda_device(
                torch.device("cuda") if device is None else torch.device(device)
            )
            sm_count = device_sm_count(dev)
            capability = torch.cuda.get_device_capability(dev)
        else:
            sm_count, capability = 0, (10, 0)
        return select_family(q_tuple, kv_dtype, sm_count, capability, capacity=capacity) == "q8kv8_decode"

    def plan(
        self,
        cu_seqlens_q: torch.Tensor,
        seq_lens: torch.Tensor,
        page_table: Optional[torch.Tensor] = None,
        *,
        cu_seqlens_k: Optional[torch.Tensor] = None,
        kv_dtype: torch.dtype = torch.float8_e4m3fn,
        sm_scale: Optional[float] = None,
        max_kv_len: Optional[int] = None,
        topk_mode: str = "paged_logical",
        num_kv_pages: Optional[int] = None,
        total_k: Optional[int] = None,
    ) -> None:
        """Own one step's request metadata (outside CUDA Graph capture).

        ``total_k`` (host integer, optional) bounds this step's KV lengths
        summed over the requests, each rounded up to 128-token pages. Only a
        Q8KV4 paged plan that runs the prefill kernels uses it, to size its
        E4M3 workspace; every other plan ignores it.

        ``topk_mode`` selects the KV addressing contract:
        * ``'paged_logical'`` (default): ``topk_indices`` holds per-request logical
          16-token block IDs translated via ``page_table`` (or flat ``cu_seqlens_k``).
        * ``'global_blocks'``: ``kv_cache`` is a pool of ``num_kv_pages`` 128-token
          E4M3 pages and ``topk_indices`` holds direct pool block IDs ``0 .. num_kv_pages * 8 - 1``;
          requires no caller ``page_table`` and runs when :meth:`supports_topk_mode` is true.
        * ``'row_packed'``: ``kv_cache`` holds 128 packed 16-token E4M3 blocks per query
          row and ``run`` accepts either explicit slot indices ``[0, 128)`` with ``topk_length``
          or per-slot block tags ``slot_block_ids`` (``-1`` for empty slots, ``topk_length=None``,
          optional ``row_seq_lens``).
        """

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("plan() must be called outside CUDA Graph capture")
        if topk_mode not in TOPK_MODES:
            raise ValueError(f"topk_mode must be one of {TOPK_MODES}, got {topk_mode!r}")
        if kv_dtype not in (torch.float8_e4m3fn, torch.uint8):
            raise ValueError("kv_dtype must be torch.float8_e4m3fn or torch.uint8")
        q_lens = check_cu_seqlens_q(cu_seqlens_q)
        scale = HEAD_DIM**-0.5 if sm_scale is None else float(sm_scale)
        if topk_mode != "paged_logical":
            if page_table is not None or cu_seqlens_k is not None:
                raise ValueError(f"topk_mode={topk_mode!r} does not accept page_table or cu_seqlens_k")
            if kv_dtype != torch.float8_e4m3fn:
                raise ValueError(f"topk_mode={topk_mode!r} requires kv_dtype=torch.float8_e4m3fn")
            if (
                not isinstance(seq_lens, torch.Tensor)
                or not seq_lens.is_cuda
                or seq_lens.dtype != torch.int32
                or tuple(seq_lens.shape) != (len(q_lens),)
            ):
                raise ValueError(f"seq_lens must be a 1-D int32 CUDA tensor of shape ({len(q_lens)},)")
            if topk_mode == "global_blocks":
                if isinstance(num_kv_pages, bool) or not isinstance(num_kv_pages, int) or num_kv_pages <= 0:
                    raise ValueError("topk_mode='global_blocks' requires a positive integer num_kv_pages")
                if sum(q_lens) > 0 and not self.supports_topk_mode(
                    q_lens, "global_blocks", kv_dtype=kv_dtype, device=seq_lens.device
                ):
                    raise ValueError(
                        "topk_mode='global_blocks' is not supported for this query layout on this device; "
                        "query supports_topk_mode() first"
                    )
                signature = (
                    "global_blocks",
                    tuple(q_lens),
                    kv_dtype,
                    scale,
                    int(num_kv_pages),
                    seq_lens.device,
                )
                if signature == self._signature and self._refresh(seq_lens, None, None):
                    return
                self._signature = None
                self._route = None
                self._topk_mode = None
                self._inner = None
                self._state = {}
                pages = _shared_identity_page_table(
                    seq_lens.device, max(len(q_lens), 1), int(num_kv_pages)
                )
                if sum(q_lens) > 0:
                    self._plan_decode_rows(seq_lens, pages, q_lens, scale, clone_page_table=False)
                else:
                    self._plan_paged_rows(cu_seqlens_q, seq_lens, pages, q_lens, scale, clone_page_table=False)
                self._state["num_kv_pages"] = int(num_kv_pages)
                self._topk_mode = "global_blocks"
                self._signature = signature
                return
            if num_kv_pages is not None:
                raise ValueError("num_kv_pages applies only to topk_mode='global_blocks'")
            signature = (
                "row_packed",
                tuple(q_lens),
                kv_dtype,
                scale,
                seq_lens.device,
            )
            if signature == self._signature and self._refresh(seq_lens, None, None):
                return
            self._signature = None
            self._route = None
            self._topk_mode = None
            self._inner = None
            self._state = {}
            self._plan_row_packed(cu_seqlens_q, seq_lens, q_lens, scale)
            self._topk_mode = "row_packed"
            self._signature = signature
            return

        if num_kv_pages is not None:
            raise ValueError("num_kv_pages applies only to topk_mode='global_blocks'")
        paged = page_table is not None
        if paged == (cu_seqlens_k is not None):
            raise ValueError("pass exactly one of page_table and cu_seqlens_k")
        signature = (
            tuple(q_lens),
            kv_dtype,
            scale,
            tuple(page_table.shape) if paged else None,
            seq_lens.device,
            max_kv_len,
            total_k,
        )
        if signature == self._signature and self._refresh(seq_lens, page_table, cu_seqlens_k):
            return
        self._signature = None
        self._route = None
        self._topk_mode = None
        self._inner = None
        self._state = {}
        if not paged:
            self._plan_flat(cu_seqlens_q, seq_lens, cu_seqlens_k, kv_dtype, scale)
        else:
            sms = device_sm_count(seq_lens.device)
            capacity = page_table.shape[1] * TP1_DECODE_PAGE_SIZE if max_kv_len is None else max_kv_len
            # The Q8KV4 backend sizes its paged regions on the capacity rounded
            # up to whole pages; cost the families on that same capacity.
            capacity = -(-capacity // TP1_DECODE_PAGE_SIZE) * TP1_DECODE_PAGE_SIZE
            capability = torch.cuda.get_device_capability(seq_lens.device)
            family = select_family(q_lens, kv_dtype, sms, capability, capacity=capacity)
            if family == "q8kv8_decode":
                self._plan_decode_rows(seq_lens, page_table, q_lens, scale)
            elif family == "q8kv8_prefill":
                self._plan_paged_rows(cu_seqlens_q, seq_lens, page_table, q_lens, scale)
            else:
                self._inner = _Q8Kv4AttentionBackend(seq_lens.device)
                self._state = dict(
                    cu_q=cu_seqlens_q.clone(), scale=scale, max_kv_len=max_kv_len, total_k=total_k
                )
                self._route = family
                self._plan_q8kv4(seq_lens, page_table)
        self._topk_mode = "paged_logical"
        self._signature = signature

    def _plan_q8kv4(self, seq_lens, page_table) -> None:
        """Plan the Q8KV4 backend; a same-signature replan refreshes its snapshots in place."""

        state = self._state
        if self._route == "q8kv4_decode":
            self._inner.plan_paged(page_table, seq_lens, cu_seqlens_q=state["cu_q"], sm_scale=state["scale"])
        else:
            self._inner.plan_paged_prefill(
                state["cu_q"],
                seq_lens,
                page_table,
                max_kv_len=state["max_kv_len"],
                sm_scale=state["scale"],
                total_k=state["total_k"],
            )

    def _refresh(self, seq_lens, page_table, cu_seqlens_k) -> bool:
        del cu_seqlens_k
        if self._route in ("paged_rows", "decode_rows"):
            if page_table is not None:
                if self._topk_mode != "paged_logical":
                    raise ValueError(f"page_table is not accepted when topk_mode={self._topk_mode!r}")
                if page_table.data_ptr() != self._state["page_table"].data_ptr():
                    self._state["page_table"].copy_(page_table)
            self._rows.refresh(seq_lens)
            return True
        if self._route in ("q8kv4_decode", "q8kv4_prefill"):
            if page_table is None:
                return False
            self._plan_q8kv4(seq_lens, page_table)
            return True
        return False

    def refresh(
        self,
        seq_lens: torch.Tensor,
        page_table: Optional[torch.Tensor] = None,
        *,
        cu_seqlens_k: Optional[torch.Tensor] = None,
    ) -> None:
        """Refresh a static-query-layout paged plan in place (CUDA-Graph safe for Q8KV8)."""

        if self._route is None or self._state.get("ragged", False):
            raise RuntimeError("plan() must be called before refresh()")
        if self._route in ("paged_rows", "decode_rows"):
            device = self._rows.row_request.device
            batch = self._rows.batch_size
            if (
                not isinstance(seq_lens, torch.Tensor)
                or seq_lens.device != device
                or seq_lens.dtype != torch.int32
                or tuple(seq_lens.shape) != (batch,)
            ):
                raise ValueError(f"seq_lens must be an int32 ({batch},) tensor on {device}")
            if page_table is not None:
                if self._topk_mode != "paged_logical":
                    raise ValueError(f"page_table is not accepted when topk_mode={self._topk_mode!r}")
                expected_pt = tuple(self._state["page_table"].shape)
                if (
                    not isinstance(page_table, torch.Tensor)
                    or page_table.device != device
                    or page_table.dtype != torch.int32
                    or tuple(page_table.shape) != expected_pt
                ):
                    raise ValueError(f"page_table must be an int32 {expected_pt} tensor on {device}")
        if not self._refresh(seq_lens, page_table, cu_seqlens_k):
            raise RuntimeError(f"refresh() is not supported on route {self._route!r}")

    def plan_ragged(
        self,
        batch_size: int,
        max_rows: int,
        max_q_len: int,
        page_table: Optional[torch.Tensor] = None,
        *,
        kv_dtype: torch.dtype = torch.float8_e4m3fn,
        sm_scale: Optional[float] = None,
        max_kv_len: Optional[int] = None,
        topk_mode: str = "paged_logical",
        num_kv_pages: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        """Own a fixed-capacity Q8KV8 ragged plan (outside CUDA Graph capture).

        ``batch_size``, ``max_rows`` and ``max_q_len`` size the per-row metadata
        and default output independently of ``batch_size * max_q_len``. Each
        replay calls :meth:`refresh_ragged` without host synchronization.
        """

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("plan_ragged() must be called outside CUDA Graph capture")
        if topk_mode not in TOPK_MODES:
            raise ValueError(f"topk_mode must be one of {TOPK_MODES}, got {topk_mode!r}")
        if kv_dtype != torch.float8_e4m3fn:
            raise ValueError("plan_ragged currently supports kv_dtype=torch.float8_e4m3fn")
        for name, value in (("batch_size", batch_size), ("max_rows", max_rows), ("max_q_len", max_q_len)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if max_kv_len is not None and (
            isinstance(max_kv_len, bool) or not isinstance(max_kv_len, int) or max_kv_len <= 0
        ):
            raise ValueError("max_kv_len must be a positive integer")
        scale = HEAD_DIM**-0.5 if sm_scale is None else float(sm_scale)

        if topk_mode == "paged_logical":
            if num_kv_pages is not None:
                raise ValueError("num_kv_pages applies only to topk_mode='global_blocks'")
            if (
                not isinstance(page_table, torch.Tensor)
                or not page_table.is_cuda
                or page_table.dtype != torch.int32
                or page_table.dim() != 2
                or page_table.shape[0] != batch_size
                or page_table.shape[1] < 1
            ):
                raise ValueError("page_table must be a 2-D int32 CUDA tensor of shape [batch_size, max_pages >= 1]")
            if device is not None and _normalize_cuda_device(device) != _normalize_cuda_device(page_table.device):
                raise ValueError("device does not match page_table.device")
            dev = page_table.device
            pt_key = tuple(page_table.shape)
        else:
            if page_table is not None:
                raise ValueError(f"topk_mode={topk_mode!r} does not accept page_table")
            dev = _normalize_cuda_device(torch.device("cuda") if device is None else device)
            if topk_mode == "global_blocks":
                if isinstance(num_kv_pages, bool) or not isinstance(num_kv_pages, int) or num_kv_pages <= 0:
                    raise ValueError("topk_mode='global_blocks' requires a positive integer num_kv_pages")
                pt_key = ("global_blocks", int(num_kv_pages))
            else:
                if num_kv_pages is not None:
                    raise ValueError("num_kv_pages applies only to topk_mode='global_blocks'")
                pt_key = ("row_packed", ROW_PACKED_PAGES)

        signature = (
            "ragged",
            topk_mode,
            batch_size,
            max_rows,
            max_q_len,
            kv_dtype,
            scale,
            pt_key,
            dev,
            max_kv_len,
        )
        if signature == self._signature:
            if topk_mode == "paged_logical" and page_table.data_ptr() != self._state["page_table"].data_ptr():
                self._state["page_table"].copy_(page_table)
            return

        step_q = min(max_rows, max_q_len)
        q_rep = (step_q,) * (max_rows // step_q) + ((max_rows % step_q,) if max_rows % step_q else ())
        if topk_mode == "global_blocks" and not self.supports_topk_mode(
            q_rep, "global_blocks", kv_dtype=kv_dtype, device=dev
        ):
            raise ValueError(
                "topk_mode='global_blocks' is not supported for this ragged capacity on this device; "
                "query supports_topk_mode() first"
            )

        self._signature = None
        self._route = None
        self._topk_mode = None
        self._inner = None
        self._state = {}
        self._rows = RowMetadata.allocate_ragged(batch_size, max_rows, dev)
        sms = device_sm_count(dev)
        capability = torch.cuda.get_device_capability(dev)
        if topk_mode == "row_packed":
            use_decode = (
                select_family((1,) * max_rows, kv_dtype, sms, capability, capacity=TOPK_CAPACITY * SPARSE_BLOCK_SIZE)
                == "q8kv8_decode"
            )
            owned_pt = _shared_row_packed_page_table(dev, max_rows)
        elif topk_mode == "global_blocks":
            use_decode = True
            owned_pt = _shared_identity_page_table(dev, batch_size, int(num_kv_pages))
        else:
            use_decode = select_family(q_rep, kv_dtype, sms, capability) == "q8kv8_decode"
            owned_pt = page_table.contiguous().clone()

        if use_decode:
            limits = device_limits(dev)
            variant = _select_tp1_decode_variant(max_rows, limits)
            self._state = dict(
                ragged=True,
                variant=variant,
                single_query=_tp1_single_query_decode(variant, capability),
                limits=limits,
                compiled={},
                page_table=owned_pt,
                scale=scale,
                ragged_cu_q=torch.zeros((batch_size + 1,), dtype=torch.int32, device=dev),
                ragged_seq_lens=torch.zeros((batch_size,), dtype=torch.int32, device=dev),
                out=torch.empty(
                    (max_rows, TP1_DECODE_Q_HEADS, HEAD_DIM_V), dtype=torch.bfloat16, device=dev
                ),
            )
            self._route = "decode_rows"
        else:
            self._state = dict(
                ragged=True,
                compiled=_compile_prefill(
                    dev, return_lse=False, single_sequence_direct_map=False, paged_kv=True
                ),
                page_table=owned_pt,
                scale=scale,
                ragged_cu_q=torch.zeros((batch_size + 1,), dtype=torch.int32, device=dev),
                ragged_seq_lens=torch.zeros((batch_size,), dtype=torch.int32, device=dev),
                out=torch.empty(
                    (max_rows, TP1_DECODE_Q_HEADS, HEAD_DIM_V), dtype=torch.bfloat16, device=dev
                ),
            )
            self._route = "paged_rows"
        if topk_mode == "global_blocks":
            self._state["num_kv_pages"] = int(num_kv_pages)
        elif topk_mode == "row_packed":
            self._init_row_packed_state(dev, max_rows)
        self._topk_mode = topk_mode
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
        optional ``num_reqs``. Returns ``(cu_seqlens_q, seq_lens)``.
        """

        if self._route not in ("decode_rows", "paged_rows") or not self._state.get("ragged", False):
            raise RuntimeError("plan_ragged() must be called before refresh_ragged()")
        device = self._rows.row_request.device
        state = self._state
        if q_lens is not None:
            if cu_seqlens_q is not None:
                raise ValueError("pass either cu_seqlens_q or q_lens, not both")
            launch_prepare_ragged_metadata(
                q_lens,
                seq_lens=seq_lens,
                prefix_lens=prefix_lens,
                num_reqs=num_reqs,
                out_cu_seqlens_q=state["ragged_cu_q"],
                out_seq_lens=state["ragged_seq_lens"],
            )
            cu_seqlens_q = state["ragged_cu_q"]
            seq_lens = state["ragged_seq_lens"]
        else:
            if prefix_lens is not None or num_reqs is not None:
                raise ValueError("prefix_lens and num_reqs require q_lens")
            if cu_seqlens_q is None or seq_lens is None:
                raise ValueError("pass (cu_seqlens_q, seq_lens) or q_lens=...")
        if page_table is not None:
            if self._topk_mode != "paged_logical":
                raise ValueError(f"page_table is not accepted when topk_mode={self._topk_mode!r}")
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
        self._rows.refresh_ragged(cu_seqlens_q, seq_lens)
        return cu_seqlens_q, seq_lens

    def _init_row_packed_state(self, device: torch.device, rows: int) -> None:
        self._state.update(
            packed_row_request=_shared_arange_i32(device, rows),
            packed_visible_blocks=_shared_full128_i32(device, rows),
            packed_topk=torch.full(
                (1, rows, TOPK_CAPACITY), -1, dtype=torch.int32, device=device
            ),
            packed_length=torch.zeros((1, rows), dtype=torch.int32, device=device),
            packed_local_valid=torch.ones((rows,), dtype=torch.int32, device=device),
        )

    def _plan_row_packed(self, cu_seqlens_q, seq_lens, q_lens, scale) -> None:
        device = seq_lens.device
        rows = sum(q_lens)
        pages = _shared_row_packed_page_table(device, rows)
        sms = device_sm_count(device)
        capability = torch.cuda.get_device_capability(device)
        family = select_family(
            (1,) * rows,
            torch.float8_e4m3fn,
            sms,
            capability,
            capacity=TOPK_CAPACITY * SPARSE_BLOCK_SIZE,
        )
        if family == "q8kv8_decode":
            self._plan_decode_rows(seq_lens, pages, q_lens, scale, clone_page_table=False)
        else:
            self._plan_paged_rows(cu_seqlens_q, seq_lens, pages, q_lens, scale, clone_page_table=False)
        self._init_row_packed_state(device, rows)

    def _plan_decode_rows(self, seq_lens, page_table, q_lens, scale, *, clone_page_table: bool = True) -> None:
        device = seq_lens.device
        self._rows = RowMetadata.allocate(q_lens, device)
        self._rows.refresh(seq_lens)
        limits = device_limits(device)
        variant = _select_tp1_decode_variant(self._rows.num_rows, limits)
        self._state = dict(
            variant=variant,
            single_query=_tp1_single_query_decode(
                variant, torch.cuda.get_device_capability(device)
            ),
            limits=limits,
            compiled={},
            page_table=page_table.clone() if clone_page_table else page_table,
            scale=scale,
            out=torch.empty(
                (self._rows.num_rows, TP1_DECODE_Q_HEADS, HEAD_DIM_V), dtype=torch.bfloat16, device=device
            ),
        )
        self._route = "decode_rows"

    def _plan_paged_rows(
        self, cu_seqlens_q, seq_lens, page_table, q_lens, scale, *, clone_page_table: bool = True
    ) -> None:
        device = seq_lens.device
        self._rows = RowMetadata.allocate(q_lens, device)
        self._rows.refresh(seq_lens)
        self._state = dict(
            compiled=_compile_prefill(
                device, return_lse=False, single_sequence_direct_map=False, paged_kv=True
            ),
            cu_q=(
                cu_seqlens_q.pin_memory().to(device, non_blocking=True)
                if cu_seqlens_q.device.type == "cpu"
                else cu_seqlens_q
            ),
            page_table=page_table.clone() if clone_page_table else page_table,
            scale=scale,
            out=torch.empty(
                (self._rows.num_rows, TP1_DECODE_Q_HEADS, HEAD_DIM_V), dtype=torch.bfloat16, device=device
            ),
        )
        self._route = "paged_rows"

    def _plan_flat(self, cu_seqlens_q, seq_lens, cu_seqlens_k, kv_dtype, scale) -> None:
        device = seq_lens.device
        _require(
            isinstance(cu_seqlens_k, torch.Tensor)
            and cu_seqlens_k.device.type == "cpu"
            and cu_seqlens_k.dtype == torch.int32
            and tuple(cu_seqlens_k.shape) == tuple(cu_seqlens_q.shape),
            "cu_seqlens_k must be a CPU int32 tensor shaped like cu_seqlens_q",
        )
        if kv_dtype == torch.uint8:
            self._inner = BatchPrefillWithRaggedKVCacheWrapper()
            self._inner.plan(cu_seqlens_q, cu_seqlens_k, sm_scale=scale, device=device)
            self._route = "flat_q8kv4"
        else:
            self._state = dict(
                cu_q=_upload(cu_seqlens_q, torch.int32, device),
                cu_k=_upload(cu_seqlens_k, torch.int32, device),
                scale=scale,
            )
            # Eager runs on another stream wait for the uploads.
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(device))
            self._state["ready"] = ready
            self._route = "flat_q8kv8"

    def validate_metadata(self, topk_indices, topk_length=None, *, kv_cache=None, kv_scale=None) -> None:
        """Check one layer's TopK and the plan's lengths (outside capture, one host synchronization).

        ``kv_cache`` / ``kv_scale`` additionally bound the selected pages.
        """

        route = self._route
        if route is None:
            raise RuntimeError("plan() must be called before validate_metadata()")
        if self._topk_mode in ("global_blocks", "row_packed"):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("validate_metadata() must be called outside CUDA Graph capture")
            total = self._rows.num_rows
            if not total:
                return
            device = self._rows.row_request.device
            if self._topk_mode == "row_packed" and topk_length is None:
                slots = topk_indices[0] if topk_indices.ndim == 3 and topk_indices.shape[0] == 1 else topk_indices
                if tuple(slots.shape) != (total, TOPK_CAPACITY) or slots.dtype != torch.int32:
                    raise ValueError(f"slot_block_ids must be int32 [{total}, {TOPK_CAPACITY}]")
                if not bool((slots >= -1).all().cpu().item()):
                    raise ValueError("slot_block_ids entries must be >= -1")
                return
            if topk_length is None:
                raise ValueError("topk_length is required for validate_metadata()")
            idx = topk_indices.unsqueeze(0) if topk_indices.ndim == 2 else topk_indices
            ln = topk_length.unsqueeze(0) if topk_length.ndim == 1 else topk_length
            if tuple(idx.shape) != (1, total, TOPK_CAPACITY) or tuple(ln.shape) != (1, total):
                raise ValueError(f"topk_indices/topk_length must be [1, {total}, {TOPK_CAPACITY}] / [1, {total}]")
            counts = ln[0].to(torch.int64)
            blocks = idx[0].to(torch.int64)
            live = torch.arange(TOPK_CAPACITY, device=device)[None, :] < counts[:, None]
            if self._topk_mode == "global_blocks":
                max_pages = self._state["num_kv_pages"]
                if kv_cache is not None:
                    kv_p = (
                        kv_cache.view(-1, TP1_DECODE_PAGE_SIZE, HEAD_DIM).shape[0]
                        if kv_cache.ndim == 3 and tuple(kv_cache.shape[1:]) in ((1, HEAD_DIM), (SPARSE_BLOCK_SIZE, HEAD_DIM))
                        else kv_cache.shape[0]
                    )
                    max_pages = min(max_pages, int(kv_p))
                max_blocks = max_pages * TP1_DECODE_BLOCKS_PER_PAGE
            else:
                max_blocks = TOPK_CAPACITY
            ordered = torch.where(live, blocks, torch.full_like(blocks, -1)).sort(dim=1).values
            duplicate = (ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)
            checks = [
                (((counts >= 0) & (counts <= TOPK_CAPACITY)).all(), f"topk_length must be between 0 and {TOPK_CAPACITY}"),
                ((~live | ((blocks >= 0) & (blocks < max_blocks))).all(), "live TopK blocks exceed cache bounds"),
                ((~duplicate).all(), "live TopK blocks must be unique per row"),
            ]
            passed = torch.stack([predicate for predicate, _ in checks]).cpu().tolist()
            for ok, (_, message) in zip(passed, checks):
                if not ok:
                    raise ValueError(message)
            return
        if topk_length is None:
            raise ValueError("topk_length is required when topk_mode='paged_logical'")
        if route == "flat_q8kv4":
            self._inner.validate_metadata(topk_indices, topk_length)
            return
        if route == "flat_q8kv8":
            cu_k = self._state["cu_k"]
            rows = RowMetadata.allocate(self._signature[0], cu_k.device)
            rows.refresh(cu_k[1:] - cu_k[:-1])
            _validate_topk_rows(topk_indices, topk_length, rows)
            return
        if route in ("decode_rows", "paged_rows"):
            rows, page_table = self._rows, self._state["page_table"]
        else:
            # The Q8KV4 backends own the step's snapshots.
            plan = self._inner._state
            if plan.ready is not None:
                torch.cuda.current_stream(plan.seq_lens.device).wait_event(plan.ready)
            rows = RowMetadata.allocate(self._signature[0], plan.seq_lens.device)
            rows.refresh(plan.seq_lens)
            page_table = plan.page_table
        pages = [t.shape[0] for t in (kv_cache, kv_scale) if t is not None]
        _validate_topk_rows(topk_indices, topk_length, rows, page_table, min(pages) if pages else None)

    def _prepare_q_fp8(self, q: torch.Tensor) -> torch.Tensor:
        if not isinstance(q, torch.Tensor) or not q.is_cuda:
            return q
        if q.dtype == torch.bfloat16:
            _require(
                q.ndim == 3 and tuple(q.shape[1:]) == (TP1_DECODE_Q_HEADS, HEAD_DIM),
                f"bfloat16 q must have shape [rows, {TP1_DECODE_Q_HEADS}, {HEAD_DIM}], got {tuple(q.shape)}",
            )
            q_contig = q if q.is_contiguous() else q.contiguous()
            rows = int(q_contig.shape[0])
            q_buf = self._state.get("q_fp8")
            if q_buf is None or q_buf.shape[0] < rows or q_buf.device != q_contig.device:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("run() with bfloat16 q must be warmed up before CUDA Graph capture")
                q_buf = alloc_aligned_e4m3_q(
                    rows, TP1_DECODE_Q_HEADS, q_contig.device, TP1_DECODE_QKV_ALIGNMENT
                )
                self._state["q_fp8"] = q_buf
            return cast_bf16_q_to_e4m3(q_contig, q_buf)
        return q

    def run(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_length: Optional[torch.Tensor] = None,
        *,
        kv_scale: Optional[torch.Tensor] = None,
        row_seq_lens: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
        emit_mxfp8: bool = False,
        mxfp8_scale_layout: str = "col_major",
        out_scale: Optional[torch.Tensor] = None,
    ):
        """Launch one layer with its TopK using the current plan.

        On the SM103 ``paged_rows`` route, ``emit_mxfp8`` with a caller-owned
        ``out_scale`` returns ``(o, out_scale)``: E4M3 ``o [rows, 128, 192]`` and
        UE8M0 scales per 32 columns according to ``mxfp8_scale_layout``:
        ``"col_major"`` (default) expects MN-major int32 ``[M >= rows, 192]``
        with stride ``(1, aligned_mn)`` (``aligned_mn >= M``, ``aligned_mn % 4 == 0``);
        ``"swizzled_128x4"`` expects flat uint8 of at least
        ``ceil(rows / 128) * 128 * 768`` bytes. ``out``, if given, must be
        contiguous E4M3 ``[rows, 128, 192]``; both may be views into larger
        caller buffers, and bytes of rows past ``rows`` are left untouched.
        Without ``out_scale`` a prefill keeps its BF16 output.
        """

        route = self._route
        if route is None:
            raise RuntimeError("plan() must be called before run()")
        if out_scale is not None and route != "paged_rows":
            raise ValueError(f"out_scale is only accepted on the paged_rows route, not {route!r}")
        q = self._prepare_q_fp8(q)
        if self._topk_mode != "row_packed" and row_seq_lens is not None:
            raise ValueError("row_seq_lens is only accepted when topk_mode='row_packed'")
        if self._topk_mode != "row_packed" and topk_length is None:
            raise TypeError("topk_length is required unless topk_mode='row_packed'")
        if debug_validate_enabled():
            self.validate_metadata(topk_indices, topk_length, kv_cache=kv_cache, kv_scale=kv_scale)
        if route == "flat_q8kv4":
            return self._inner.run(q, kv_cache, topk_indices, topk_length, kv_scale=kv_scale, out=out)
        if route in ("q8kv4_decode", "q8kv4_prefill"):
            return self._inner.run(q, kv_cache, kv_scale, topk_indices, topk_length, out=out)
        state = self._state
        if route == "flat_q8kv8":
            if not torch.cuda.is_current_stream_capturing():
                torch.cuda.current_stream(state["cu_q"].device).wait_event(state["ready"])
            return sparse_attn_fp8_prefill_func(
                q,
                kv_cache,
                topk_indices,
                topk_length=topk_length,
                cu_seqlens_q=state["cu_q"],
                cu_seqlens_k=state["cu_k"],
                softmax_scale=state["scale"],
                out=out,
            )

        row_local_valid = self._rows.row_local_valid
        row_request = self._rows.row_request
        row_visible_blocks = self._rows.row_visible_blocks

        if self._topk_mode == "global_blocks":
            if kv_cache.dtype == torch.uint8:
                kv_cache = kv_cache.view(torch.float8_e4m3fn)
            if (
                kv_cache.ndim == 3
                and tuple(kv_cache.shape[1:]) in ((1, HEAD_DIM), (SPARSE_BLOCK_SIZE, HEAD_DIM))
                and kv_cache.is_contiguous()
            ):
                kv_cache = kv_cache.view(-1, TP1_DECODE_PAGE_SIZE, HEAD_DIM)
            if topk_indices.ndim == 2:
                topk_indices = topk_indices.unsqueeze(0)
            if topk_length.ndim == 1:
                topk_length = topk_length.unsqueeze(0)
        elif self._topk_mode == "row_packed":
            num_rows = self._rows.num_rows
            if kv_cache.dtype == torch.uint8:
                kv_cache = kv_cache.view(torch.float8_e4m3fn)
            if num_rows > 0:
                if kv_cache.ndim == 4 and tuple(kv_cache.shape[1:]) == (TOPK_CAPACITY, SPARSE_BLOCK_SIZE, HEAD_DIM):
                    _require(kv_cache.shape[0] >= num_rows, "row_packed kv_cache has fewer rows than planned")
                    kv_cache = kv_cache[:num_rows].view(
                        num_rows * ROW_PACKED_PAGES, TP1_DECODE_PAGE_SIZE, HEAD_DIM
                    )
                elif kv_cache.ndim == 3 and tuple(kv_cache.shape[1:]) == (SPARSE_BLOCK_SIZE, HEAD_DIM):
                    _require(
                        kv_cache.shape[0] >= num_rows * TOPK_CAPACITY,
                        "row_packed kv_cache has fewer blocks than rows * 128",
                    )
                    kv_cache = kv_cache[: num_rows * TOPK_CAPACITY].view(
                        num_rows * ROW_PACKED_PAGES, TP1_DECODE_PAGE_SIZE, HEAD_DIM
                    )
                elif kv_cache.ndim == 3 and tuple(kv_cache.shape[1:]) == (TP1_DECODE_PAGE_SIZE, HEAD_DIM):
                    _require(
                        kv_cache.shape[0] >= num_rows * ROW_PACKED_PAGES,
                        "row_packed kv_cache has fewer pages than rows * 16",
                    )
                    kv_cache = kv_cache[: num_rows * ROW_PACKED_PAGES]
            row_request = state["packed_row_request"]
            row_visible_blocks = state["packed_visible_blocks"]
            if topk_length is None:
                slot_ids = (
                    topk_indices[0]
                    if topk_indices.ndim == 3 and topk_indices.shape[0] == 1
                    else topk_indices
                )
                _require(
                    isinstance(slot_ids, torch.Tensor)
                    and slot_ids.is_cuda
                    and slot_ids.device == q.device
                    and slot_ids.dtype == torch.int32
                    and tuple(slot_ids.shape) == (num_rows, TOPK_CAPACITY),
                    f"row_packed slot_block_ids must be int32 [{num_rows}, {TOPK_CAPACITY}] on {q.device}",
                )
                if row_seq_lens is not None:
                    _check_cuda_contiguous(row_seq_lens, name="row_seq_lens", reference=q, alignment=4)
                    _require(
                        row_seq_lens.dtype == torch.int32 and tuple(row_seq_lens.shape) == (num_rows,),
                        f"row_seq_lens must be int32 [{num_rows}]",
                    )
                effective_seq_lens = (
                    row_seq_lens if row_seq_lens is not None else self._rows.row_kv_len
                )
                if num_rows > 0:
                    pack_row_slot_topk(
                        slot_ids,
                        effective_seq_lens,
                        state["packed_topk"][0],
                        state["packed_length"][0],
                        state["packed_local_valid"],
                    )
                topk_indices = state["packed_topk"]
                topk_length = state["packed_length"]
                if row_seq_lens is not None:
                    row_local_valid = state["packed_local_valid"]
            else:
                if topk_indices.ndim == 2:
                    topk_indices = topk_indices.unsqueeze(0)
                if topk_length.ndim == 1:
                    topk_length = topk_length.unsqueeze(0)
                if row_seq_lens is not None and num_rows > 0:
                    _check_cuda_contiguous(row_seq_lens, name="row_seq_lens", reference=q, alignment=4)
                    _require(
                        row_seq_lens.dtype == torch.int32 and tuple(row_seq_lens.shape) == (num_rows,),
                        f"row_seq_lens must be int32 [{num_rows}]",
                    )
                    local_valid = state["packed_local_valid"]
                    torch.clamp(row_seq_lens, min=1, out=local_valid)
                    local_valid.sub_(1).remainder_(SPARSE_BLOCK_SIZE).add_(1)
                    row_local_valid = local_valid

        if route == "decode_rows":
            contiguous = _tp1_decode_contiguous_pages(kv_cache)
            use_mxfp8 = bool(
                emit_mxfp8
                and out is None
                and tp1_decode_variant_shape(int(state["variant"])) == (1, 1)
                and not state["single_query"]
            )
            if use_mxfp8 and mxfp8_scale_layout not in ("col_major", "swizzled_128x4"):
                raise ValueError(
                    "mxfp8_scale_layout must be 'col_major' or 'swizzled_128x4', "
                    f"got {mxfp8_scale_layout!r}"
                )
            if use_mxfp8:
                cache_key = (
                    (contiguous, True)
                    if mxfp8_scale_layout == "col_major"
                    else (contiguous, True, mxfp8_scale_layout)
                )
            else:
                cache_key = contiguous
            compiled = state["compiled"].get(cache_key)
            if compiled is None:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("run() must be warmed up on this cache layout before CUDA Graph capture")
                compiled = _compile_tp1_decode(
                    q.device,
                    state["variant"],
                    contiguous,
                    single_query=state["single_query"],
                    emit_mxfp8=use_mxfp8,
                    mxfp8_scale_layout=mxfp8_scale_layout,
                )
                state["compiled"][cache_key] = compiled
            if use_mxfp8:
                mxfp8_out_key = (
                    "mxfp8_out"
                    if mxfp8_scale_layout == "col_major"
                    else f"mxfp8_out_{mxfp8_scale_layout}"
                )
                mxfp8_out = state.get(mxfp8_out_key)
                if mxfp8_out is None:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError("run(emit_mxfp8=True) must be warmed up before CUDA Graph capture")
                    num_rows = self._rows.num_rows
                    out_fp8 = torch.empty(
                        (num_rows, TP1_DECODE_Q_HEADS, HEAD_DIM_V),
                        dtype=torch.float8_e4m3fn,
                        device=q.device,
                    )
                    if mxfp8_scale_layout == "swizzled_128x4":
                        aligned_mn = ((num_rows + 127) // 128) * 128
                        scale_storage = (
                            torch.empty if num_rows == aligned_mn else torch.zeros
                        )(
                            ((TP1_DECODE_Q_HEADS * HEAD_DIM_V) // 128, aligned_mn),
                            dtype=torch.int32,
                            device=q.device,
                        )
                        out_scale_view = scale_storage.view(torch.uint8).view(-1)
                    else:
                        aligned_mn = ((num_rows + 3) // 4) * 4
                        scale_storage = (
                            torch.empty if num_rows == aligned_mn else torch.zeros
                        )(
                            ((TP1_DECODE_Q_HEADS * HEAD_DIM_V) // 128, aligned_mn),
                            dtype=torch.int32,
                            device=q.device,
                        )
                        out_scale_view = scale_storage.transpose(-1, -2)[:num_rows, :]
                    mxfp8_out = (out_fp8, scale_storage, out_scale_view)
                    state[mxfp8_out_key] = mxfp8_out
                out_fp8, scale_storage, out_scale = mxfp8_out
                _launch_tp1_decode(
                    compiled,
                    q,
                    kv_cache,
                    topk_indices,
                    topk_length,
                    row_local_valid,
                    row_request,
                    state["page_table"],
                    out_fp8,
                    state["scale"],
                    out_scale=scale_storage,
                )
                return out_fp8, out_scale
            output = state["out"] if out is None else out
            return _launch_tp1_decode(
                compiled,
                q,
                kv_cache,
                topk_indices,
                topk_length,
                row_local_valid,
                row_request,
                state["page_table"],
                output,
                state["scale"],
            )
        num_rows = self._rows.num_rows
        if out_scale is not None:
            if not emit_mxfp8 or torch.cuda.get_device_capability(q.device) != (10, 3):
                raise ValueError("out_scale is only accepted with emit_mxfp8 on SM103 paged_rows")
            return self._run_paged_prefill_mxfp8(
                state,
                q,
                kv_cache,
                topk_indices,
                topk_length,
                row_request,
                row_local_valid,
                row_visible_blocks,
                num_rows=num_rows,
                out=out,
                out_scale=out_scale,
                mxfp8_scale_layout=mxfp8_scale_layout,
            )
        output = state["out"] if out is None else out
        if num_rows:
            _launch_paged_prefill(
                state["compiled"],
                q,
                kv_cache,
                topk_indices,
                topk_length,
                output,
                state["scale"],
                row_request,
                row_local_valid,
                row_visible_blocks,
                state["page_table"],
            )
        return output


    @staticmethod
    def _run_paged_prefill_mxfp8(
        state,
        q,
        kv_cache,
        topk_indices,
        topk_length,
        row_request,
        row_local_valid,
        row_visible_blocks,
        *,
        num_rows: int,
        out: Optional[torch.Tensor],
        out_scale: torch.Tensor,
        mxfp8_scale_layout: str,
    ):
        if mxfp8_scale_layout not in ("col_major", "swizzled_128x4"):
            raise ValueError(
                f"mxfp8_scale_layout must be 'col_major' or 'swizzled_128x4', got {mxfp8_scale_layout!r}"
            )
        num_quads = (TP1_DECODE_Q_HEADS * HEAD_DIM_V) // 128
        if mxfp8_scale_layout == "swizzled_128x4":
            need = (num_rows + 127) // 128 * 128 * num_quads * 4
            _check_cuda_contiguous(out_scale, name="out_scale", reference=q, alignment=16)
            _require(
                out_scale.dtype == torch.uint8 and out_scale.ndim == 1 and out_scale.numel() >= need,
                f"MXFP8 swizzled_128x4 out_scale must be contiguous flat uint8 of >= {need} bytes",
            )
        else:
            _require(
                out_scale.dtype == torch.int32 and out_scale.ndim == 2
                and out_scale.shape[1] == num_quads and out_scale.shape[0] >= num_rows,
                f"MXFP8 col_major out_scale must be int32 [M >= {num_rows}, {num_quads}]",
            )
            _require(out_scale.is_cuda and out_scale.device == q.device, f"out_scale must be on {q.device}")
            if out_scale.numel():
                pitch = out_scale.stride(1)
                _require(
                    out_scale.stride(0) == 1 and pitch >= out_scale.shape[0] and pitch % 4 == 0
                    and out_scale.data_ptr() % 16 == 0,
                    "MXFP8 col_major out_scale must be 16-byte aligned with stride (1, aligned_mn), "
                    "where aligned_mn >= M and aligned_mn % 4 == 0",
                )

        if out is None:
            out = torch.empty(
                (num_rows, TP1_DECODE_Q_HEADS, HEAD_DIM_V), dtype=torch.float8_e4m3fn, device=q.device
            )
        else:
            _check_cuda_contiguous(out, name="out", reference=q, alignment=16)
            _require(
                out.dtype == torch.float8_e4m3fn
                and tuple(out.shape) == (num_rows, TP1_DECODE_Q_HEADS, HEAD_DIM_V),
                f"MXFP8 out must be contiguous E4M3 [{num_rows}, {TP1_DECODE_Q_HEADS}, {HEAD_DIM_V}], "
                f"got {out.dtype} {tuple(out.shape)}",
            )

        if not num_rows:
            return out, out_scale

        compiled_key = f"compiled_mxfp8_{mxfp8_scale_layout}"
        compiled = state.get(compiled_key)
        if compiled is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("run(emit_mxfp8=True) must be warmed up before CUDA Graph capture")
            compiled = _compile_prefill(
                q.device,
                return_lse=False,
                single_sequence_direct_map=False,
                paged_kv=True,
                emit_mxfp8=True,
                mxfp8_scale_layout=mxfp8_scale_layout,
            )
            state[compiled_key] = compiled
        _launch_paged_prefill(
            compiled,
            q,
            kv_cache,
            topk_indices,
            topk_length,
            out,
            state["scale"],
            row_request,
            row_local_valid,
            row_visible_blocks,
            state["page_table"],
            out_scale=out_scale,
        )
        return out, out_scale


__all__ = [
    "BatchAttentionWithPagedKVCacheWrapper",
    "BatchPrefillWithRaggedKVCacheWrapper",
    "TOPK_MODES",
    "prepare_ragged_metadata",
    "sparse_attn_fp8_prefill_func",
]
