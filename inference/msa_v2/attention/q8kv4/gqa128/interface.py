"""Reusable Q8KV4 attention plans for flat varlen and paged KV caches."""

import dataclasses
from dataclasses import dataclass
from itertools import accumulate
import math
from typing import Callable, Optional

import torch

from inference.msa_v2.common.device_limits import (
    DeviceLimits,
    device_limits,
    device_sm_count,
)
from inference.msa_v2.attention._dispatch import (
    _select_smallq_prefill_splits,
    select_flat_prefill_splits,
)
from inference.msa_v2.attention._dispatch import select_flat_q8kv4_path as _select_path
from inference.msa_v2.attention._runtime import _check_cuda_contiguous
from inference.msa_v2.attention.preprocess.interface import RowMetadata
from inference.msa_v2.attention.q8kv8.gqa128.interface import (
    _compile_prefill,
    _compile_smallq_prefill,
    _flat_prefill_dynamic_rows,
    _launch_paged_prefill,
    _launch_prefill,
)

from .compiled_kernels import (
    check_device,
    compile_decode,
    compile_flat_dequant,
    compile_paged_dequant,
    select_decode_variant,
)
from .kv_dequant import CTA_TOKENS as DEQUANT_CTA_TOKENS

PAGE_TOKENS = 128
# Packed NVFP4 bytes and E4M3 scales of one token of a paged cache.
PACKED_ROW_BYTES = 128
SCALE_ROW_BYTES = 16
# Paged cache views: page strides and bases in multiples of this many bytes.
PAGE_STRIDE_ALIGNMENT = 16


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _tensor(tensor, name, dtype, shape, device, alignment=4):
    _check_cuda_contiguous(
        tensor,
        name=name,
        alignment=alignment,
        canonical_stride=True,
    )
    _require(tensor.device == device, f"{name} must be on {device}")
    _require(tensor.dtype == dtype, f"{name} must have dtype {dtype}")
    _require(
        tuple(tensor.shape) == tuple(shape), f"{name} must have shape {tuple(shape)}"
    )


def _metadata_tensor(tensor, name, shape, device):
    """Validate caller metadata before making canonical plan-owned copies."""
    _check_cuda_contiguous(tensor, name=name)
    if tensor.dtype != torch.int32:
        raise TypeError(f"{name} must be torch.int32")
    _require(tensor.device == device, f"{name} must be on {device}")
    _require(
        tuple(tensor.shape) == tuple(shape), f"{name} must have shape {tuple(shape)}"
    )


def _upload(values, dtype, device):
    """Copy host values to ``device`` without blocking the host on the stream.

    The values are first copied into a private pinned staging buffer, so the
    caller may overwrite its own (possibly pinned) tensor as soon as this
    returns. PyTorch's caching host allocator keeps the staging buffer alive
    until the asynchronous copy completes.
    """
    host = values if isinstance(values, torch.Tensor) else torch.tensor(values, dtype=dtype)
    if torch.device(device).type != "cuda":
        return host.to(device=device, dtype=dtype)
    staging = torch.empty(host.shape, dtype=dtype, pin_memory=True)
    staging.copy_(host)
    return staging.to(device, non_blocking=True)


def _host_offsets(tensor, name):
    """Cumulative lengths of a host ``[B + 1]`` int32 tensor as a Python list."""
    _require(
        isinstance(tensor, torch.Tensor)
        and tensor.device.type == "cpu"
        and tensor.dtype == torch.int32
        and tensor.ndim == 1
        and tensor.numel() >= 2,
        f"{name} must be a CPU torch.int32 tensor of B+1 offsets",
    )
    offsets = tensor.tolist()
    _require(
        offsets[0] == 0 and all(b >= a for a, b in zip(offsets, offsets[1:])),
        f"{name} must start at zero and be non-decreasing",
    )
    return offsets


def _snapshot(tensor):
    # Explicit allocation canonicalizes singleton strides as well as alignment.
    owned = torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
    owned.copy_(tensor)
    return owned


def _paged_rows(q_lengths, device):
    """Static row maps of a paged plan: request and distance to its last row."""
    request = torch.repeat_interleave(
        torch.arange(len(q_lengths), dtype=torch.int32),
        torch.tensor(q_lengths, dtype=torch.int64),
    )
    from_end = torch.cat(
        [torch.arange(q - 1, -1, -1, dtype=torch.int32) for q in q_lengths]
        + [torch.empty(0, dtype=torch.int32)]
    )
    return _upload(request, torch.int32, device), _upload(from_end, torch.int32, device)


def _refresh_local_valid(seq_lens, row_request, row_from_end, out):
    """Live tokens of each row's local block from device seq_lens, in place.

    Row ``r`` of request ``b`` sits at ``pos = seq_lens[b] - 1 - from_end[r]``
    (bottom-right causal) and its local 16-token block holds ``pos % 16 + 1``
    live tokens. Only device kernels run; nothing is read on the host.
    """
    torch.index_select(seq_lens, 0, row_request, out=out)
    out.sub_(row_from_end).sub_(1).remainder_(16).add_(1)


def _byte_span(tensor):
    """[first, last) byte addresses a strided tensor may touch."""
    lo = tensor.data_ptr()
    if tensor.numel() == 0:
        return lo, lo
    extent = sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )
    return lo, lo + (extent + 1) * tensor.element_size()


def _prefill_row_geometry(q_lengths, kv_lengths, device):
    """Return each query row's local index, request Q length and KV length."""
    total_q = sum(q_lengths)
    q_sizes = _upload(q_lengths, torch.int64, device)
    kv_sizes = _upload(kv_lengths, torch.int64, device)
    q_starts = _upload(list(accumulate(q_lengths, initial=0))[:-1], torch.int64, device)
    rows = torch.arange(total_q, dtype=torch.int64, device=device)
    q_local = rows - torch.repeat_interleave(q_starts, q_sizes, output_size=total_q)
    row_q = torch.repeat_interleave(q_sizes, q_sizes, output_size=total_q)
    row_kv = torch.repeat_interleave(kv_sizes, q_sizes, output_size=total_q)
    return q_local, row_q, row_kv


def _validate_flat_topk(indices, lengths, q_lengths, kv_lengths):
    """Check one layer's flat TopK contents with one host synchronization."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            "validate_metadata() must be called outside CUDA Graph capture"
        )
    device = indices.device
    q_local, row_q, row_kv = _prefill_row_geometry(q_lengths, kv_lengths, device)
    local = torch.div(q_local + row_kv - row_q, 16, rounding_mode="floor")
    _check_all(_topk_checks(indices, lengths, local))


def _check_all(checks):
    passed = torch.stack([predicate for predicate, _ in checks]).cpu().tolist()
    for ok, (_, message) in zip(passed, checks):
        _require(ok, message)


def _topk_checks(indices, lengths, local):
    """Device predicates of the TopK contract given each row's local block."""
    device = indices.device
    counts = lengths[0].to(torch.int64)
    rows = indices[0].to(torch.int64)
    slots = torch.arange(128, dtype=torch.int64, device=device)
    live = slots[None, :] < counts[:, None]
    last = rows.gather(1, (counts - 1).clamp(min=0, max=127)[:, None]).squeeze(1)
    ordered = torch.where(live, rows, torch.full_like(rows, -1)).sort(dim=1).values
    duplicate = (ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)
    checks = [
        (
            ((counts >= 0) & (counts <= 128)).all(),
            "topk_length must be between 0 and 128",
        ),
        (
            (~live | ((rows >= 0) & (rows <= local[:, None]))).all(),
            "live TopK blocks must be in range and causal",
        ),
        (
            ((counts == 0) | (last == local)).all(),
            "the last live TopK block must be the local block",
        ),
        ((~duplicate).all(), "live TopK blocks must be unique"),
    ]
    return checks


def _paged_cache_view(tensor, name, dtype, row_bytes, pages=None, device=None):
    """Return a ``[pages, 128, row_bytes]`` view of a paged cache component.

    Accepts ``[pages, 128, row_bytes]`` or ``[pages, 1, 128, row_bytes]`` with
    contiguous tokens and any page stride that is a multiple of 16 bytes and
    does not overlap the next page.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    _require(tensor.is_cuda, f"{name} must be a CUDA tensor")
    if device is not None:
        _require(tensor.device == device, f"{name} must be on {device}")
    _require(tensor.dtype == dtype, f"{name} must have dtype {dtype}")
    if tensor.ndim == 4:
        _require(tensor.shape[1] == 1, f"{name} must be [pages, 1, 128, {row_bytes}]")
        tensor = tensor[:, 0]
    _require(
        tensor.ndim == 3 and tuple(tensor.shape[1:]) == (PAGE_TOKENS, row_bytes),
        f"{name} must be [pages, {PAGE_TOKENS}, {row_bytes}]",
    )
    _require(tensor.shape[0] > 0, f"{name} must hold at least one page")
    if pages is not None:
        _require(tensor.shape[0] == pages, f"{name} must hold {pages} pages")
    page_stride, token_stride, element_stride = tensor.stride()
    _require(
        token_stride == row_bytes and element_stride == 1,
        f"{name} must store each page's {PAGE_TOKENS} tokens contiguously",
    )
    _require(
        page_stride % PAGE_STRIDE_ALIGNMENT == 0
        and page_stride >= PAGE_TOKENS * row_bytes,
        f"{name} page stride must be a multiple of {PAGE_STRIDE_ALIGNMENT} bytes "
        "of at least one page",
    )
    _require(
        tensor.data_ptr() % PAGE_STRIDE_ALIGNMENT == 0,
        f"{name} must be {PAGE_STRIDE_ALIGNMENT}-byte aligned",
    )
    return tensor


def _host_query_lengths(cu_seqlens_q):
    """Per-request query lengths of host ``cu_seqlens_q`` ``[B + 1]``."""
    offsets = _host_offsets(cu_seqlens_q, "cu_seqlens_q")
    return [b - a for a, b in zip(offsets, offsets[1:])]


@dataclass(frozen=True)
class _PagedPrefill:
    """Plan state of a paged prefill. Every run converts the live pages of
    the requests with query rows (``request_rows`` > 0) into the E4M3
    workspace and writes ``workspace_table``, which maps each request's
    logical pages to its workspace pages for the attention. With ``packed``
    (a plan given ``total_k``) the pages follow each other in request order;
    otherwise region ``r`` of ``capacity / 128`` pages belongs to request
    ``region_request[r]``. The row metadata follows the step's ``seq_lens``."""

    signature: tuple
    capacity: int
    packed: int
    rows: RowMetadata
    request_rows: torch.Tensor
    region_request: torch.Tensor
    workspace_table: torch.Tensor

    def tensors(self):
        rows = self.rows
        return (
            rows.row_request,
            rows.row_offset_from_end,
            rows.row_kv_len,
            rows.row_local_valid,
            rows.row_visible_blocks,
            self.request_rows,
            self.region_request,
            self.workspace_table,
        )


@dataclass(frozen=True)
class _Plan:
    compiled: Callable
    path: str
    eligible_paths: tuple[str, ...]
    layout: str
    total_q: int
    total_k: int
    required_pages: int
    q_len: int
    # Decode variant (a DECODE_VARIANTS key); 1 on the prefill paths.
    decode_variant: int
    sm_scale: float
    out: torch.Tensor
    ready: torch.cuda.Event
    q_lengths: tuple[int, ...] = ()
    kv_lengths: tuple[int, ...] = ()
    page_table: Optional[torch.Tensor] = None
    seq_lens: Optional[torch.Tensor] = None
    # Decode only: per-row request, distance to the request's last row and
    # live tokens of the row's local block (CONTRACT row metadata).
    row_request: Optional[torch.Tensor] = None
    row_from_end: Optional[torch.Tensor] = None
    row_local_valid: Optional[torch.Tensor] = None
    # Decode only: the device limits ``decode_variant`` was chosen from.
    limits: Optional[DeviceLimits] = None
    # Decode only: SM count of the persistent split-1 grid.
    sm_count: int = 0
    # Paged decode only: the variant for canonical contiguous pages; strided
    # cache views (any 16-byte-multiple page stride) use ``compiled``.
    compiled_contiguous: Optional[Callable] = None
    cu_q: Optional[torch.Tensor] = None
    cu_k: Optional[torch.Tensor] = None
    # Prefill only: the E4M3 KV workspace every run converts the layer's KV
    # into (flat: whole CTA spans of tokens; paged: the request pages), the
    # conversion and, on SM103, the small-Q artifact of the flat prefill.
    workspace: Optional[torch.Tensor] = None
    dequant: Optional[Callable] = None
    compiled_smallq: Optional[Callable] = None
    # Paged prefill only.
    paged: Optional[_PagedPrefill] = None


class _Q8Kv4AttentionBackend:
    """Plan request metadata once per step, then run layers on their own TopK.

    Flat plans accept host (CPU int32) cumulative query/KV lengths. Paged decode plans
    accept a dense logical-to-physical page table, final KV lengths, and
    either one query length for every request or host ``cu_seqlens_q`` (any
    query length per request, zero included); paged prefill plans accept the
    host query layout, final KV lengths and a page table. Flat requests with
    equal q_len in 1 through 16 and KV segment lengths divisible by 128 can
    use either implementation through zero-copy cache views.

    Planning compiles, allocates and uploads request metadata from the
    caller's host lengths; no plan reads device data back to the host. It
    must happen outside CUDA Graph capture. Every ``run`` takes the layer's
    TopK and performs no device-to-host reads or GPU storage allocations. The
    decode kernels convert the packed KV they read in their own pipeline; a
    prefill run first converts the layer's KV (flat: every token; paged:
    every live page of the requests with query rows) into the plan's E4M3
    workspace and then runs the Q8KV8 prefill kernel on it. TopK contents
    follow the caller contract; ``validate_metadata`` checks them on request.
    Complete an eager warmup before capture, including synchronization when
    the warmup and capture use different streams. An instance is single-flight:
    simultaneous streams or Graphs require separate instances. Complete earlier
    work before replanning, and recapture Graphs after replanning.

    A decode plan chooses its split variant from the device's co-resident
    cluster counts (``device_limits``), which the first such plan on a
    device queries.
    """

    def __init__(self, device=None):
        device = torch.device("cuda" if device is None else device)
        _require(device.type == "cuda", "device must be CUDA")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        self._state = None
        self._warmed = False

    @property
    def selected_path(self):
        return None if self._state is None else self._state.path

    @property
    def eligible_paths(self):
        return () if self._state is None else self._state.eligible_paths

    @property
    def decode_variant(self):
        return None if self._state is None else self._state.decode_variant

    def plan(
        self,
        *,
        cu_seqlens_q,
        cu_seqlens_k,
        sm_scale: Optional[float] = None,
    ):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("plan() must run outside CUDA Graph capture")
        # Do not leave a stale request executable after failed replanning.
        self._state = None
        self._warmed = False
        scale = 1.0 / math.sqrt(256) if sm_scale is None else float(sm_scale)
        _require(
            math.isfinite(scale) and scale > 0, "sm_scale must be positive and finite"
        )
        with torch.cuda.device(self.device):
            check_device(self.device)
            state = self._make_plan(cu_seqlens_q, cu_seqlens_k, scale)
        self._state = state
        self._warmed = False
        return self

    def plan_paged(
        self,
        page_table: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        q_len_per_req: Optional[int] = None,
        cu_seqlens_q: Optional[torch.Tensor] = None,
        sm_scale: Optional[float] = None,
    ):
        """Plan one decode step on a paged cache without reading device data.

        Pass ``q_len_per_req`` (every request) or host ``cu_seqlens_q``
        ``[B + 1]``. Replanning the same query lengths, page-table width and
        scale refreshes the snapshots and row metadata in place, so Graphs
        captured from the previous plan stay valid. TopK is supplied to every
        ``run`` instead of being planned.
        """

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("plan() must run outside CUDA Graph capture")
        previous, warmed = self._state, self._warmed
        self._state = None
        self._warmed = False
        scale = 1.0 / math.sqrt(256) if sm_scale is None else float(sm_scale)
        _require(
            math.isfinite(scale) and scale > 0, "sm_scale must be positive and finite"
        )
        _require(
            page_table.ndim == 2 and min(page_table.shape) > 0,
            "page_table must be nonempty [B, max_pages]",
        )
        batch = int(page_table.shape[0])
        _require(
            (q_len_per_req is None) != (cu_seqlens_q is None),
            "pass exactly one of q_len_per_req and cu_seqlens_q",
        )
        if cu_seqlens_q is None:
            _require(
                isinstance(q_len_per_req, int) and not isinstance(q_len_per_req, bool),
                "q_len_per_req must be an integer",
            )
            _require(q_len_per_req >= 1, "q_len_per_req must be positive")
            q_lengths = (q_len_per_req,) * batch
        else:
            _require(
                isinstance(cu_seqlens_q, torch.Tensor)
                and cu_seqlens_q.device.type == "cpu"
                and cu_seqlens_q.dtype == torch.int32
                and tuple(cu_seqlens_q.shape) == (batch + 1,),
                f"cu_seqlens_q must be a CPU int32 tensor of {batch + 1} offsets",
            )
            offsets = cu_seqlens_q.tolist()
            q_lengths = tuple(b - a for a, b in zip(offsets, offsets[1:]))
            _require(
                offsets[0] == 0 and min(q_lengths) >= 0,
                "cu_seqlens_q must start at zero and be non-decreasing",
            )
        with torch.cuda.device(self.device):
            check_device(self.device)
            _metadata_tensor(page_table, "page_table", page_table.shape, self.device)
            _metadata_tensor(seq_lens, "seq_lens", (batch,), self.device)
            total_q = sum(q_lengths)
            _require(total_q < 2**31, "request sizes exceed the backend int32 range")
            reusable = (
                previous is not None
                and previous.layout == "paged"
                and previous.q_lengths == q_lengths
                and tuple(previous.page_table.shape) == tuple(page_table.shape)
                # Captured Graphs bake in the scale.
                and previous.sm_scale == scale
            )
            if reusable:
                previous.page_table.copy_(page_table)
                previous.seq_lens.copy_(seq_lens)
                _refresh_local_valid(
                    previous.seq_lens,
                    previous.row_request,
                    previous.row_from_end,
                    previous.row_local_valid,
                )
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(self.device))
                self._state = dataclasses.replace(previous, ready=ready)
                self._warmed = warmed
                return self
            limits = device_limits(self.device)
            variant = select_decode_variant(total_q, limits)
            compiled = compile_decode(self.device, variant, strided_pages=True)
            compiled_contiguous = compile_decode(
                self.device, variant, strided_pages=False
            )
            pages, lengths = _snapshot(page_table), _snapshot(seq_lens)
            row_request, row_from_end = _paged_rows(q_lengths, self.device)
            row_local_valid = torch.empty_like(row_request)
            _refresh_local_valid(lengths, row_request, row_from_end, row_local_valid)
            out = torch.empty(
                (total_q, 128, 192), dtype=torch.bfloat16, device=self.device
            )
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(self.device))
        self._state = _Plan(
            compiled=compiled,
            path="decode",
            eligible_paths=("decode",),
            layout="paged",
            total_q=total_q,
            total_k=0,
            required_pages=0,
            q_len=q_len_per_req or 0,
            decode_variant=variant,
            sm_count=limits.sm_count,
            sm_scale=scale,
            out=out,
            ready=ready,
            q_lengths=q_lengths,
            page_table=pages,
            seq_lens=lengths,
            row_request=row_request,
            row_from_end=row_from_end,
            row_local_valid=row_local_valid,
            limits=limits,
            compiled_contiguous=compiled_contiguous,
        )
        return self

    def plan_paged_prefill(
        self,
        cu_seqlens_q: torch.Tensor,
        seq_lens: torch.Tensor,
        page_table: torch.Tensor,
        *,
        max_kv_len: Optional[int] = None,
        sm_scale: Optional[float] = None,
        total_k: Optional[int] = None,
    ):
        """Plan one step of any rows over a paged cache, without reading device data.

        ``cu_seqlens_q`` is the host ``[B + 1]`` query layout (any query length
        per request, including zero); ``seq_lens`` ``[B]`` (KV length including
        the query rows) and ``page_table`` ``[B, max_pages]`` stay on the device.
        ``max_kv_len`` (default ``max_pages * 128``) bounds every request's KV
        length. ``total_k`` (host integer) bounds the step's KV lengths summed
        over the requests, each rounded up to whole pages; the caller
        guarantees it, and results are undefined past it. The E4M3 workspace
        holds ``min(total_k, active * max_kv_len)`` tokens (``max_kv_len``
        rounded up to whole pages, ``active`` the requests with query rows),
        or ``active * max_kv_len`` without ``total_k``, rounded up to whole
        pages. Replanning the same query layout, page-table width, capacity,
        ``total_k`` and scale refreshes the plan on the device in place, so
        Graphs captured from the previous plan stay valid.
        """

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("plan() must run outside CUDA Graph capture")
        previous, warmed = self._state, self._warmed
        self._state = None
        self._warmed = False
        scale = 1.0 / math.sqrt(256) if sm_scale is None else float(sm_scale)
        _require(
            math.isfinite(scale) and scale > 0, "sm_scale must be positive and finite"
        )
        q_lengths = _host_query_lengths(cu_seqlens_q)
        batch = len(q_lengths)
        _require(
            isinstance(page_table, torch.Tensor)
            and page_table.ndim == 2
            and page_table.shape[0] == batch
            and page_table.shape[1] > 0,
            "page_table must be [B, max_pages] with max_pages > 0",
        )
        width = int(page_table.shape[1])
        capacity = width * PAGE_TOKENS if max_kv_len is None else max_kv_len
        _require(
            isinstance(capacity, int) and not isinstance(capacity, bool),
            "max_kv_len must be an integer",
        )
        _require(
            1 <= capacity <= width * PAGE_TOKENS,
            "max_kv_len must be between 1 and the page table capacity",
        )
        capacity = -(-capacity // PAGE_TOKENS) * PAGE_TOKENS
        active = sum(1 for q in q_lengths if q > 0)
        workspace_tokens = active * capacity
        if total_k is not None:
            _require(
                isinstance(total_k, int)
                and not isinstance(total_k, bool)
                and total_k > 0,
                "total_k must be a positive integer",
            )
            _require(
                total_k >= sum(q_lengths),
                "total_k must hold every query row of the step",
            )
            workspace_tokens = min(total_k, workspace_tokens)
        signature = (tuple(q_lengths), width, capacity, scale, total_k)
        with torch.cuda.device(self.device):
            check_device(self.device)
            if page_table.dtype != torch.int32:
                raise TypeError("page_table must be torch.int32")
            _require(page_table.is_cuda, "page_table must be a CUDA tensor")
            _require(page_table.device == self.device, f"page_table must be on {self.device}")
            _metadata_tensor(seq_lens, "seq_lens", (batch,), self.device)
            reusable = (
                previous is not None
                and previous.layout == "paged_prefill"
                and previous.paged.signature == signature
            )
            if reusable:
                previous.page_table.copy_(page_table)
                previous.seq_lens.copy_(seq_lens)
                previous.paged.rows.refresh(previous.seq_lens)
                ready = torch.cuda.Event()
                ready.record(torch.cuda.current_stream(self.device))
                self._state = dataclasses.replace(previous, ready=ready)
                self._warmed = warmed
                return self
            state = self._make_paged_prefill_plan(
                q_lengths,
                seq_lens,
                page_table,
                capacity,
                workspace_tokens,
                total_k is not None,
                scale,
                signature,
            )
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(self.device))
        self._state = dataclasses.replace(state, ready=ready)
        return self

    def _make_paged_prefill_plan(
        self,
        q_lengths,
        seq_lens,
        page_table,
        capacity,
        workspace_tokens,
        packed,
        scale,
        signature,
    ):
        device = self.device
        batch = len(q_lengths)
        total_q = sum(q_lengths)
        workspace_pages = -(-workspace_tokens // PAGE_TOKENS)
        # The attention addresses workspace tokens in 32 bits.
        _require(
            total_q < 2**31 and workspace_pages * PAGE_TOKENS < 2**31,
            "request sizes exceed the backend int32 range",
        )
        snapshot = _snapshot(seq_lens)
        rows = RowMetadata.allocate(q_lengths, device)
        rows.refresh(snapshot)
        if total_q:
            compiled = _compile_prefill(
                device,
                return_lse=False,
                single_sequence_direct_map=False,
                paged_kv=True,
            )
            dequant = compile_paged_dequant(device)
        else:
            compiled = dequant = None
        return _Plan(
            compiled=compiled,
            path="prefill",
            eligible_paths=("prefill",),
            layout="paged_prefill",
            total_q=total_q,
            total_k=workspace_pages * PAGE_TOKENS,
            required_pages=0,
            q_len=0,
            decode_variant=1,
            sm_scale=scale,
            out=torch.empty((total_q, 128, 192), dtype=torch.bfloat16, device=device),
            ready=None,
            q_lengths=tuple(q_lengths),
            page_table=_snapshot(page_table),
            seq_lens=snapshot,
            # Zero-filled once: the attention gathers whole 16-token blocks,
            # whose tokens past a request's KV length every run fills with
            # zeros; pages past it are never selected.
            workspace=torch.zeros(
                (max(workspace_pages, 1), PAGE_TOKENS, 256),
                dtype=torch.float8_e4m3fn,
                device=device,
            ),
            dequant=dequant,
            paged=_PagedPrefill(
                signature=signature,
                capacity=capacity,
                packed=int(packed),
                rows=rows,
                request_rows=_upload(q_lengths, torch.int32, device),
                region_request=_upload(
                    [b for b, q in enumerate(q_lengths) if q > 0] or [-1],
                    torch.int32,
                    device,
                ),
                # Every run writes the entries of its live pages; the zeros
                # keep any other entry inside the workspace.
                workspace_table=torch.zeros(
                    (batch, capacity // PAGE_TOKENS), dtype=torch.int32, device=device
                ),
            ),
        )

    def validate_metadata(self, topk_indices, topk_length, *, paged_kv_cache=None):
        """Check one layer's TopK against a flat or paged prefill plan, and a
        paged plan's lengths and page coverage; one host synchronization."""

        state = self._state
        if state is None:
            raise RuntimeError("plan() must be called before validate_metadata()")
        _require(
            state.layout != "paged",
            "validate_metadata() checks flat and paged prefill plans only",
        )
        _metadata_tensor(topk_indices, "topk_indices", (1, state.total_q, 128), self.device)
        _metadata_tensor(topk_length, "topk_length", (1, state.total_q), self.device)
        if state.layout == "flat":
            _validate_flat_topk(
                topk_indices, topk_length, state.q_lengths, state.kv_lengths
            )
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "validate_metadata() must be called outside CUDA Graph capture"
            )
        torch.cuda.current_stream(self.device).wait_event(state.ready)
        q_sizes = torch.tensor(state.q_lengths, dtype=torch.int64, device=self.device)
        kv_sizes = state.seq_lens.to(torch.int64)
        live = q_sizes > 0
        checks = [
            (
                (~live | ((kv_sizes >= q_sizes) & (kv_sizes <= state.paged.capacity))).all(),
                "seq_lens must hold every query row and fit max_kv_len",
            )
        ]
        if state.total_q:
            local = state.paged.rows.row_visible_blocks.to(torch.int64) - 1
            checks.extend(_topk_checks(topk_indices, topk_length, local))
        if paged_kv_cache is not None:
            pages = _paged_cache_view(
                paged_kv_cache, "paged_kv_cache", torch.uint8, PACKED_ROW_BYTES
            ).shape[0]
            used = torch.arange(state.page_table.shape[1], device=self.device)
            used = live[:, None] & (
                used[None, :] * PAGE_TOKENS < kv_sizes[:, None]
            )
            table = state.page_table.to(torch.int64)
            checks.append(
                (
                    (~used | ((table >= 0) & (table < pages))).all(),
                    "page_table does not contain every physical page of the KV",
                )
            )
        _check_all(checks)

    def _make_plan(self, cu_q, cu_k, scale):
        _require(
            cu_q is not None and cu_k is not None,
            "cu_seqlens_q and cu_seqlens_k must be supplied together",
        )
        # The caller's host lengths; nothing is read from the device.
        q_offsets = _host_offsets(cu_q, "cu_seqlens_q")
        k_offsets = _host_offsets(cu_k, "cu_seqlens_k")
        _require(
            len(q_offsets) == len(k_offsets),
            "cu_seqlens_q and cu_seqlens_k must have the same shape",
        )
        q_lengths = [b - a for a, b in zip(q_offsets, q_offsets[1:])]
        kv_lengths = [b - a for a, b in zip(k_offsets, k_offsets[1:])]
        _require(
            all(q >= 0 and k >= q for q, k in zip(q_lengths, kv_lengths)),
            "each request requires 0 <= query length <= KV length",
        )
        total_q, total_k = q_offsets[-1], k_offsets[-1]
        eligible = ["prefill"]
        overlap = (
            len(set(q_lengths)) == 1
            and 1 <= q_lengths[0] <= 16
            and all(k > 0 and k % 128 == 0 for k in kv_lengths)
        )
        if overlap:
            eligible.append("decode")
        required_pages = total_k // 128 if overlap else 0
        _require(total_q > 0, "the plan must contain at least one query")
        _require(
            total_q < 2**31 and total_k * 16 < 2**31,
            "request sizes exceed the backend int32 range",
        )
        chosen = _select_path(eligible, q_lengths, kv_lengths)
        out = torch.empty((total_q, 128, 192), dtype=torch.bfloat16, device=self.device)
        fields = {}
        variant = 1
        q_len = 0
        if chosen == "decode":
            q_len = q_lengths[0]
            width = max(kv_lengths) // 128
            rows = [
                list(range(k_offsets[b] // 128, k_offsets[b + 1] // 128))
                + [-1] * (width - kv_lengths[b] // 128)
                for b in range(len(q_lengths))
            ]
            fields["page_table"] = _upload(rows, torch.int32, self.device)
            fields["seq_lens"] = _upload(kv_lengths, torch.int32, self.device)
            row_request, row_from_end = _paged_rows(q_lengths, self.device)
            fields.update(
                row_request=row_request,
                row_from_end=row_from_end,
                row_local_valid=_upload(
                    [
                        (kv - q + i) % 16 + 1
                        for q, kv in zip(q_lengths, kv_lengths)
                        for i in range(q)
                    ],
                    torch.int32,
                    self.device,
                ),
            )
            limits = device_limits(self.device)
            fields.update(limits=limits, sm_count=device_sm_count(self.device))
            variant = select_decode_variant(total_q, limits)
            # Zero-copy views of the flat caches are contiguous pages.
            compiled = compile_decode(self.device, variant, strided_pages=False)
            fields["compiled_contiguous"] = compiled
        else:
            batch = len(q_lengths)
            # The small-Q artifact runs on SM103 when the run's Q and output
            # allow it (``select_flat_prefill_splits``); the general artifact
            # serves every other run.
            splits = 0
            if torch.cuda.get_device_capability(self.device) == (10, 3):
                splits = _select_smallq_prefill_splits(total_q, total_k, batch)
            if splits:
                fields["compiled_smallq"] = _compile_smallq_prefill(
                    self.device,
                    splits=splits,
                    single_sequence_direct_map=batch == 1,
                )
            fields.update(
                cu_q=_upload(cu_q, torch.int32, self.device),
                cu_k=_upload(cu_k, torch.int32, self.device),
                # Whole CTA spans: the conversion writes every token of the
                # spans it covers.
                workspace=torch.empty(
                    (-(-total_k // DEQUANT_CTA_TOKENS) * DEQUANT_CTA_TOKENS, 1, 256),
                    dtype=torch.float8_e4m3fn,
                    device=self.device,
                ),
                dequant=compile_flat_dequant(self.device),
            )
            compiled = _compile_prefill(
                self.device,
                return_lse=False,
                single_sequence_direct_map=batch == 1,
                # The plan's default output has the run's row count.
                dynamic_rows=_flat_prefill_dynamic_rows(out),
            )
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(self.device))
        return _Plan(
            compiled=compiled,
            path=chosen,
            eligible_paths=tuple(eligible),
            layout="flat",
            total_q=total_q,
            total_k=total_k,
            required_pages=required_pages,
            q_len=q_len,
            decode_variant=variant,
            sm_scale=scale,
            out=out,
            ready=ready,
            q_lengths=tuple(q_lengths),
            kv_lengths=tuple(kv_lengths),
            **fields,
        )

    def run(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_scale: torch.Tensor,
        topk_indices: Optional[torch.Tensor] = None,
        topk_length: Optional[torch.Tensor] = None,
        *,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        state = self._state
        if state is None:
            raise RuntimeError("plan() must be called before run()")
        _require(
            topk_indices is not None and topk_length is not None,
            "run() takes this layer's topk_indices and topk_length",
        )
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and not self._warmed:
            raise RuntimeError("run() must be warmed up before CUDA Graph capture")
        _require(
            torch.cuda.current_device() == self.device.index,
            "the current CUDA device must match the plan device",
        )
        if state.total_q == 0:
            # A paged plan of idle requests has no rows to read or write.
            _require(
                out is None
                or (out.dtype == torch.bfloat16 and tuple(out.shape) == (0, 128, 192)),
                "out must be an empty BF16 [0, 128, 192] tensor",
            )
            self._warmed = True
            return state.out if out is None else out
        alignment = 128 if state.path == "decode" else 16
        _tensor(
            q,
            "q",
            torch.float8_e4m3fn,
            (state.total_q, 128, 256),
            self.device,
            alignment,
        )
        if state.layout == "paged_prefill":
            return self._run_paged_prefill(
                state, q, kv, kv_scale, topk_indices, topk_length, out, capturing
            )
        _tensor(
            topk_indices,
            "topk_indices",
            torch.int32,
            (1, state.total_q, 128),
            self.device,
            16,
        )
        _tensor(
            topk_length, "topk_length", torch.int32, (1, state.total_q), self.device
        )
        if state.layout == "flat":
            kv_shape, scale_shape = (state.total_k, 1, 128), (state.total_k, 1, 16)
            _tensor(kv, "kv", torch.uint8, kv_shape, self.device, 16)
            _tensor(
                kv_scale, "kv_scale", torch.float8_e4m3fn, scale_shape, self.device, 16
            )
        else:
            _require(
                isinstance(kv, torch.Tensor)
                and kv.ndim in (3, 4)
                and 0 < kv.shape[0]
                and kv.shape[0] * 8 < 2**31,
                "paged KV must be [physical_pages, (1,) 128, 128] in the int32 range",
            )
            pages = int(kv.shape[0])
            kv = _paged_cache_view(
                kv, "kv", torch.uint8, PACKED_ROW_BYTES, pages, self.device
            )
            kv_scale = _paged_cache_view(
                kv_scale, "kv_scale", torch.float8_e4m3fn, SCALE_ROW_BYTES, pages, self.device
            )
            # The decode kernel forms block offsets in 32 bits of 16-byte units.
            for view, name in ((kv, "kv"), (kv_scale, "kv_scale")):
                _require(
                    (pages - 1) * view.stride(0) + 128 * view.shape[2] <= 2**36,
                    f"{name} must span at most 64 GiB",
                )
        output = state.out if out is None else out
        _tensor(
            output,
            "out",
            torch.bfloat16,
            (state.total_q, 128, 192),
            self.device,
            alignment,
        )
        inputs = [q, kv, kv_scale, topk_indices, topk_length]
        if state.path == "decode":
            inputs.extend((state.page_table, state.row_request, state.row_local_valid))
        else:
            inputs.extend((state.cu_q, state.cu_k, state.workspace))
        lo, hi = _byte_span(output)
        for source in inputs:
            src_lo, src_hi = _byte_span(source)
            _require(
                hi <= src_lo or src_hi <= lo,
                "output storage must not overlap inputs or plan buffers",
            )
        if not capturing:
            # Eager calls order plan-owned metadata across streams. Capture
            # starts only after a completed warmup, so an external plan event
            # is both unnecessary and invalid as a new capture dependency.
            torch.cuda.current_stream(self.device).wait_event(state.ready)
        if state.path == "decode":
            if state.layout == "flat":
                kv = kv.view(state.total_k // 128, 128, 128)
                kv_scale = kv_scale.view(state.total_k // 128, 128, 16)
            args = [
                q,
                kv,
                kv_scale,
                topk_indices,
                topk_length,
                state.page_table,
                state.row_request,
                state.row_local_valid,
                output,
                state.sm_scale,
                state.sm_count if state.decode_variant == 1 else None,
            ]
            contiguous = kv.stride(0) == 128 * 128 and kv_scale.stride(0) == 128 * 16
            compiled = state.compiled_contiguous if contiguous else state.compiled
            compiled(*args)
        else:
            state.dequant(kv, kv_scale, state.workspace)
            workspace = state.workspace[: state.total_k]
            splits = select_flat_prefill_splits(
                q, workspace, output, len(state.q_lengths), False
            )
            _launch_prefill(
                state.compiled_smallq if splits else state.compiled,
                splits,
                q,
                workspace,
                topk_indices,
                topk_length,
                state.cu_q,
                state.cu_k,
                output,
                state.sm_scale,
            )
        self._warmed = True
        return output

    def _run_paged_prefill(
        self, state, q, kv, kv_scale, topk_indices, topk_length, out, capturing
    ):
        paged = state.paged
        kv = _paged_cache_view(kv, "kv", torch.uint8, PACKED_ROW_BYTES)
        kv_scale = _paged_cache_view(
            kv_scale, "kv_scale", torch.float8_e4m3fn, SCALE_ROW_BYTES, kv.shape[0]
        )
        if not state.total_q:
            # A plan of empty requests launches nothing.
            for tensor, name, shape in (
                (topk_indices, "topk_indices", (1, 0, 128)),
                (topk_length, "topk_length", (1, 0)),
            ):
                _require(
                    isinstance(tensor, torch.Tensor)
                    and tensor.dtype == torch.int32
                    and tuple(tensor.shape) == shape,
                    f"{name} must be torch.int32 {shape}",
                )
            output = state.out if out is None else out
            _require(
                output.dtype == torch.bfloat16 and tuple(output.shape) == (0, 128, 192),
                "out must be torch.bfloat16 (0, 128, 192)",
            )
            return output
        _tensor(
            topk_indices,
            "topk_indices",
            torch.int32,
            (1, state.total_q, 128),
            self.device,
            16,
        )
        _tensor(
            topk_length, "topk_length", torch.int32, (1, state.total_q), self.device
        )
        output = state.out if out is None else out
        _tensor(
            output,
            "out",
            torch.bfloat16,
            (state.total_q, 128, 192),
            self.device,
            16,
        )
        buffers = [q, topk_indices, topk_length, state.workspace]
        buffers.extend((state.page_table, state.seq_lens))
        buffers.extend(paged.tensors())
        lo = output.data_ptr()
        hi = lo + output.numel() * output.element_size()
        for source in buffers:
            src_lo = source.data_ptr()
            src_hi = src_lo + source.numel() * source.element_size()
            _require(
                hi <= src_lo or src_hi <= lo,
                "output storage must not overlap inputs or plan buffers",
            )
        for source in (kv, kv_scale):
            src_lo = source.data_ptr()
            src_hi = src_lo + (source.shape[0] - 1) * source.stride(0) + PAGE_TOKENS * source.stride(1)
            _require(
                hi <= src_lo or src_hi <= lo,
                "output storage must not overlap inputs or plan buffers",
            )
        if not capturing:
            torch.cuda.current_stream(self.device).wait_event(state.ready)
        state.dequant(
            kv,
            kv_scale,
            state.workspace,
            paged.request_rows,
            state.seq_lens,
            state.page_table,
            paged.workspace_table,
            paged.region_request,
            paged.packed,
        )
        rows = paged.rows
        _launch_paged_prefill(
            state.compiled,
            q,
            state.workspace,
            topk_indices,
            topk_length,
            output,
            state.sm_scale,
            rows.row_request,
            rows.row_local_valid,
            rows.row_visible_blocks,
            paged.workspace_table,
        )
        self._warmed = True
        return output


__all__ = []
