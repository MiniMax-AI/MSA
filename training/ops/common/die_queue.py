"""Per-domain work queues for die-local memory-bound kernels.

A B300 exposes each of its two dies as a locality domain: a set of SMs plus the device memory attached to them. In a
die-striped allocation (``ops.common.locality.DieStripedPool``) consecutive stripes of ``stripe_bytes`` alternate
between the two domains. The kernels of ``ops.rmsnorm`` and ``ops.elementwise`` cut their work into tickets that lie
inside one stripe and keep one ticket queue per domain:

* chunk queues (:func:`plan_chunk_queues`): chunks of ``CHUNK_BYTES`` of a flat output tensor, each inside one stripe;
* row queues (:func:`plan_row_queues`): ``ROWS_PER_TICKET`` consecutive rows of a matrix, a row belonging to the domain
  of its first byte.

Every CTA maps its SM id to a domain through the int32[256] table of ``ops.common.locality.sm_domain_table``, drains
its own domain's queue first and then helps with the other domain's queue, so neither domain idles. A tensor outside a
striped segment gets one queue and runs the same kernel. An all-zero SM table carries no domain information: every CTA
then starts with queue 0.

The claim counters live in a caller-owned :class:`DieQueueWorkspace`. The last CTA of every launch resets them, so one
workspace serves any number of launches on one stream, CUDA Graph replays included, without re-initialization.
Launches that may run concurrently (different streams) need different workspaces.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from importlib.metadata import version as _package_version
from typing import Callable, NamedTuple, Optional

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64

from packaging.version import Version as _Version

from ops.common import locality

if _Version(_package_version("nvidia-cutlass-dsl")) < _Version("4.8.1"):
    raise RuntimeError("the die-queue kernels require nvidia-cutlass-dsl[cu13]>=4.8.1")

logger = logging.getLogger(__name__)

CHUNK_BYTES = 1 << 16
ROWS_PER_TICKET = 2
SM_TABLE_SIZE = 256
SUPPORTED_CAPABILITIES = ((10, 0), (10, 3))

# Counter words: claims of domain 0, claims of domain 1, CTAs that finished, padding to 16 bytes.
_FINISHED_SLOT = 2
COUNTER_WORDS = 4

_COMPILE_LOCK = threading.Lock()
_COMPILED: dict[tuple, object] = {}


# ---------------------------------------------------------------------------------------------------------------------
# Host planners
# ---------------------------------------------------------------------------------------------------------------------


class ChunkQueues(NamedTuple):
    """Per-domain ticket queues over the chunks of a flat tensor.

    Chunk ``g`` covers the elements ``[g * C - offset_elems, (g + 1) * C - offset_elems)`` of the tensor (clipped to
    the tensor), ``C = CHUNK_BYTES // element_size``. Ticket ``t`` (``t < tickets_d``) of domain ``d`` is queue
    position ``p = t + skip_d``, chunk ``(first_stripe_d + 2 * (p // chunks_per_stripe)) * chunks_per_stripe
    + p % chunks_per_stripe``. ``skip_d`` and the ticket counts leave out the chunks of the domain's first and last
    stripe that lie outside the tensor.
    """

    offset_elems: int
    tickets_0: int
    tickets_1: int
    first_stripe_0: int
    first_stripe_1: int
    chunks_per_stripe: int
    skip_0: int
    skip_1: int
    striped: bool


class RowQueues(NamedTuple):
    """Per-domain ticket queues over the rows of a matrix.

    Row ``r`` lies in stripe ``(offset_bytes + r * row_bytes) // stripe_bytes``. Ticket ``t`` of domain ``d`` covers up
    to ``ROWS_PER_TICKET`` rows of stripe ``first_stripe_d + 2 * (t // tickets_per_stripe)``, starting at row
    ``(t % tickets_per_stripe) * ROWS_PER_TICKET`` of that stripe. The ticket counts end at the last row of each
    domain's last stripe.
    """

    offset_bytes: int
    stripe_bytes: int
    row_bytes: int
    tickets_0: int
    tickets_1: int
    first_stripe_0: int
    first_stripe_1: int
    tickets_per_stripe: int
    striped: bool


def _domain_stripes(first_stripe: int, last_stripe: int, start_domain: int):
    """``(first, last)`` stripe of each domain among ``first_stripe .. last_stripe`` (``first > last``: none)."""
    spans = []
    for domain in (0, 1):
        first = first_stripe if ((first_stripe + start_domain) & 1) == domain else first_stripe + 1
        last = last_stripe if ((last_stripe + start_domain) & 1) == domain else last_stripe - 1
        spans.append((first, last))
    return spans


def plan_chunk_queues(out: torch.Tensor) -> ChunkQueues:
    """Chunk queues of the contiguous tensor ``out`` (the output a chunk-queue kernel writes).

    The tensor needs one queue per domain when it lies in a striped segment whose stripe is a multiple of
    ``CHUNK_BYTES``; otherwise all chunks form queue 0. In a striped segment the tensor must start a multiple of 16
    bytes after the segment base, so that every chunk boundary falls between two 16-byte vectors.
    """
    element_size = out.element_size()
    numel = out.numel()
    info = locality.stripe_info(out)
    if info is not None and info.stripe_bytes % CHUNK_BYTES == 0:
        offset = out.data_ptr() - info.base
        if offset % 16:
            raise ValueError("a striped output must be 16-byte aligned relative to its segment base")
        per_stripe = info.stripe_bytes // CHUNK_BYTES
        first_chunk = offset // CHUNK_BYTES
        last_chunk = (offset + numel * element_size - 1) // CHUNK_BYTES
        first_stripe, last_stripe = first_chunk // per_stripe, last_chunk // per_stripe
        firsts, tickets, skips = [], [], []
        for first, last in _domain_stripes(first_stripe, last_stripe, info.start_domain):
            skip = first_chunk - first * per_stripe if first == first_stripe else 0
            trail = (last + 1) * per_stripe - 1 - last_chunk if last == last_stripe else 0
            firsts.append(first)
            skips.append(skip if first <= last else 0)
            tickets.append(((last - first) // 2 + 1) * per_stripe - skip - trail if first <= last else 0)
        return ChunkQueues(
            offset // element_size,
            tickets[0],
            tickets[1],
            firsts[0],
            firsts[1],
            per_stripe,
            skips[0],
            skips[1],
            True,
        )
    chunks = -(-numel // (CHUNK_BYTES // element_size))
    # One virtual stripe that holds every chunk.
    return ChunkQueues(0, chunks, 0, 0, 0, max(chunks, 1), 0, 0, False)


def plan_row_queues(*tensors: torch.Tensor, striped: bool = True) -> RowQueues:
    """Row queues of the rows (dim 0) of 2-D tensors with equal row counts, each row taken by the domain of its
    first byte.

    The placement of the first tensor that lies in a striped segment decides the domains when ``striped`` is ``True``;
    when ``striped`` is ``False`` or no tensor lies in a striped segment, all rows form queue 0.
    """
    anchor, info = tensors[0], None
    if striped:
        for tensor in tensors:
            info = locality.stripe_info(tensor)
            if info is not None:
                anchor = tensor
                break
    rows = anchor.shape[0]
    row_bytes = anchor.stride(0) * anchor.element_size()
    if info is None:
        tickets = -(-rows // ROWS_PER_TICKET)
        # One virtual stripe that holds every row.
        return RowQueues(0, max(rows * row_bytes, 1), row_bytes, tickets, 0, 0, 0, max(tickets, 1), False)
    offset = anchor.data_ptr() - info.base
    stripe_bytes = info.stripe_bytes
    tickets_per_stripe = -(-(stripe_bytes // row_bytes + 2) // ROWS_PER_TICKET)

    def first_row_at(byte_offset: int) -> int:
        return 0 if byte_offset <= 0 else min(-(-byte_offset // row_bytes), rows)

    firsts, tickets = [], []
    spans = _domain_stripes(offset // stripe_bytes, (offset + rows * row_bytes - 1) // stripe_bytes, info.start_domain)
    for first, last in spans:
        firsts.append(first)
        if first > last:
            tickets.append(0)
            continue
        last_rows = first_row_at((last + 1) * stripe_bytes - offset) - first_row_at(last * stripe_bytes - offset)
        tickets.append((last - first) // 2 * tickets_per_stripe + -(-last_rows // ROWS_PER_TICKET))
    return RowQueues(
        offset,
        stripe_bytes,
        row_bytes,
        tickets[0],
        tickets[1],
        firsts[0],
        firsts[1],
        tickets_per_stripe,
        True,
    )


def grid_size(queues, max_ctas: int) -> int:
    """CTAs to launch for ``queues``: ``max_ctas``, but no more than there are tickets (CTAs beyond the ticket count
    would only find empty queues and contend on the claim counters)."""
    return max(1, min(max_ctas, queues.tickets_0 + queues.tickets_1))


# ---------------------------------------------------------------------------------------------------------------------
# Workspace
# ---------------------------------------------------------------------------------------------------------------------


def cuda_device(device=None) -> torch.device:
    """``device`` (default: the current CUDA device) as an indexed CUDA device."""
    device = torch.device("cuda") if device is None else torch.device(device)
    if device.type != "cuda":
        raise ValueError(f"a CUDA device is required, got {device}")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def device_context(device: torch.device):
    """Context that makes ``device`` current, so that a launch uses its current stream; a no-op when it already is."""
    if device.index == torch.cuda.current_device():
        return contextlib.nullcontext()
    return torch.cuda.device(device)


def check_capability(device: torch.device) -> tuple[int, int]:
    """The compute capability of ``device``; RuntimeError unless it is SM100 or SM103."""
    capability = torch.cuda.get_device_capability(device)
    if capability not in SUPPORTED_CAPABILITIES:
        raise RuntimeError(f"die-queue kernels require SM100 or SM103, got SM{capability[0]}{capability[1]}")
    return capability


class DieQueueWorkspace:
    """Caller-owned state of the die queues on one device: the claim counters and the SM-to-domain table.

    Args:
        device: CUDA device of the kernels (default: the current device).
        sm_table: int32[256] CUDA tensor on ``device`` mapping SM ids to domains 0 / 1. Default: a new table from
            ``ops.common.locality.sm_domain_table``. An all-zero table runs the kernels without domain preference.

    Kernels reset the counters before they return, so the workspace is reusable on one stream without
    re-initialization and stays valid inside captured CUDA Graphs. Launches that may overlap (different streams) need
    different workspaces. Construct the workspace outside CUDA Graph capture.
    """

    def __init__(self, device=None, *, sm_table: Optional[torch.Tensor] = None):
        self.device = cuda_device(device)
        self.capability = check_capability(self.device)
        self.sm_count = torch.cuda.get_device_properties(self.device).multi_processor_count
        if sm_table is None:
            sm_table = locality.sm_domain_table(self.device)
        if sm_table.dtype != torch.int32 or tuple(sm_table.shape) != (SM_TABLE_SIZE,):
            raise ValueError(f"sm_table must be an int32 tensor of shape [{SM_TABLE_SIZE}]")
        if sm_table.device != self.device or not sm_table.is_contiguous():
            raise ValueError(f"sm_table must be a contiguous tensor on {self.device}")
        self.sm_table = sm_table
        self.counters = torch.zeros(COUNTER_WORDS, dtype=torch.int32, device=self.device)

    def check_device(self, tensor: torch.Tensor, name: str) -> None:
        """ValueError unless ``tensor`` lives on the workspace's device."""
        if tensor.device != self.device:
            raise ValueError(f"{name} is on {tensor.device}, the workspace on {self.device}")


# ---------------------------------------------------------------------------------------------------------------------
# Compilation
# ---------------------------------------------------------------------------------------------------------------------


def compile_cached(key: tuple, build: Callable[[], tuple]) -> object:
    """The compiled kernel of ``key``; on first use ``build()`` returns ``(kernel_object, *fake_arguments)``.

    ``key`` holds only static properties (kernel name, compute capability, dtypes, sizes fixed at compile time,
    flags). The kernels take the CUDA stream of the calling thread (TVM FFI environment stream).
    """
    compiled = _COMPILED.get(key)
    if compiled is not None:
        return compiled
    with _COMPILE_LOCK:
        compiled = _COMPILED.get(key)
        if compiled is None:
            kernel, *arguments = build()
            start = time.perf_counter()
            compiled = cute.compile(kernel, *arguments, options="--enable-tvm-ffi")
            logger.debug("compiled %s in %.1f s", key, time.perf_counter() - start)
            _COMPILED[key] = compiled
    return compiled


def fake_vectors(dtype: type[cutlass.Numeric], vector_elems: int, assumed_align: int = 16):
    """Compile-time stand-in for a contiguous tensor viewed as ``[rows, vector_elems]`` with a runtime row count."""
    return cute.runtime.make_fake_compact_tensor(
        dtype, (cute.sym_int64(), vector_elems), stride_order=(1, 0), assumed_align=assumed_align
    )


def fake_flat(dtype: type[cutlass.Numeric], extent: Optional[int] = None, assumed_align: int = 16):
    """Compile-time stand-in for a contiguous 1-D tensor (runtime length unless ``extent`` is given)."""
    length = cute.sym_int64() if extent is None else extent
    return cute.runtime.make_fake_compact_tensor(dtype, (length,), stride_order=(0,), assumed_align=assumed_align)


def fake_stream():
    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)


# ---------------------------------------------------------------------------------------------------------------------
# Device helpers (inlined into the kernels)
# ---------------------------------------------------------------------------------------------------------------------


@cute.jit
def own_domain(m_sm_table: cute.Tensor) -> Int32:
    """Domain (0 / 1) of the SM the calling CTA runs on."""
    domain = m_sm_table[Int32(cute.arch.smid()) & Int32(SM_TABLE_SIZE - 1)]
    return Int32(1) if domain >= Int32(1) else Int32(0)


@cute.jit
def claim_ticket(m_counters: cute.Tensor, queue: Int32, s_tickets: cute.Tensor, claim_index: Int32) -> Int32:
    """Next ticket of ``queue`` for the whole CTA (every thread must call it).

    Thread 0 takes the ticket with an atomic increment and publishes it through the two-slot shared array
    ``s_tickets``; consecutive claims (``claim_index``) alternate slots, so one barrier per claim suffices.
    """
    tidx, _, _ = cute.arch.thread_idx()
    slot = claim_index & Int32(1)
    if tidx == Int32(0):
        ticket = cute.arch.atomic_add(m_counters.iterator + queue, Int32(1), sem="relaxed", scope="gpu")
        (s_tickets.iterator + slot).store(ticket)
    cute.arch.sync_threads()
    return s_tickets[slot]


@cute.jit
def release_queues(m_counters: cute.Tensor):
    """Count the calling CTA as finished; the last CTA of the grid resets every counter to zero.

    Every CTA calls this after its final (failed) claims. The acquire-release increment orders all earlier claims of
    all CTAs before the reset, so the next launch on the stream starts from empty counters.
    """
    tidx, _, _ = cute.arch.thread_idx()
    num_ctas, _, _ = cute.arch.grid_dim()
    if tidx == Int32(0):
        finished = cute.arch.atomic_add(
            m_counters.iterator + Int32(_FINISHED_SLOT), Int32(1), sem="acq_rel", scope="gpu"
        )
        if finished == num_ctas - Int32(1):
            for slot in cutlass.range_constexpr(_FINISHED_SLOT + 1):
                cute.arch.atomic_exch(m_counters.iterator + Int32(slot), Int32(0), sem="relaxed", scope="gpu")


@cute.jit
def chunk_range(
    ticket: Int32,
    first_stripe: Int32,
    chunks_per_stripe: Int32,
    chunk_elems: cutlass.Constexpr[int],
    offset_elems: Int64,
    numel: Int64,
):
    """Element range ``[lo, hi)`` of the chunk of ``ticket`` (``hi <= lo`` for a chunk outside the tensor)."""
    stripe = Int64(first_stripe) + Int64(2) * Int64(ticket // chunks_per_stripe)
    chunk = stripe * Int64(chunks_per_stripe) + Int64(ticket % chunks_per_stripe)
    lo = chunk * Int64(chunk_elems) - offset_elems
    hi = lo + Int64(chunk_elems)
    lo = Int64(0) if lo < Int64(0) else lo
    hi = numel if hi > numel else hi
    return lo, hi


@cute.jit
def _first_row_at(byte_offset: Int64, row_bytes: Int64, rows: Int64) -> Int64:
    """First row whose first byte lies at or after ``byte_offset`` bytes from the stripe origin, clipped to rows."""
    first = Int64(0)
    if byte_offset > Int64(0):
        first = (byte_offset + row_bytes - Int64(1)) // row_bytes
    return rows if first > rows else first


@cute.jit
def row_range(
    ticket: Int32,
    first_stripe: Int32,
    tickets_per_stripe: Int32,
    rows_per_ticket: cutlass.Constexpr[int],
    offset_bytes: Int64,
    stripe_bytes: Int64,
    row_bytes: Int64,
    rows: Int64,
):
    """Row range ``[r0, r1)`` of ``ticket`` (empty when the ticket's stripe has fewer rows)."""
    stripe = Int64(first_stripe) + Int64(2) * Int64(ticket // tickets_per_stripe)
    begin = _first_row_at(stripe * stripe_bytes - offset_bytes, row_bytes, rows)
    end = _first_row_at((stripe + Int64(1)) * stripe_bytes - offset_bytes, row_bytes, rows)
    r0 = begin + Int64(ticket % tickets_per_stripe) * Int64(rows_per_ticket)
    r0 = end if r0 > end else r0
    r1 = r0 + Int64(rows_per_ticket)
    r1 = end if r1 > end else r1
    return r0, r1
