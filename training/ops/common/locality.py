"""Locality domains (dies) of two-die Blackwell GPUs.

The CUDA driver exposes each die of a two-die GPU as a locality domain: a set of SMs and the device memory attached to
them. An SM reaches the memory of its own domain at lower cost than the memory of the other domain. This module gives
the training operators what they need to exploit that:

- the number of locality domains and the SM-to-domain table of a device (``domain_count``, ``sm_domain_table``,
  ``sm_domain_list``);
- a caller-owned memory pool whose segments alternate between the two domains in fixed-size stripes
  (``DieStripedPool``), and the placement of a tensor allocated in it (``stripe_info``, ``row_domains``);
- the driver's answer for any device address (``pointer_domain``).

A tensor outside a die-striped segment carries no placement; operators then run without locality. An all-zero SM table
means "no domain information". Everything is answered by one C++/CUDA extension built on first use (``ops.common.jit``);
it needs CUDA Toolkit 13.4 or newer and a driver that implements the locality-domain API.
"""

from __future__ import annotations

import logging
import threading
import weakref
from pathlib import Path
from types import ModuleType
from typing import NamedTuple, Optional

import torch

from . import jit

logger = logging.getLogger(__name__)

SM_TABLE_SIZE = 256
DEFAULT_STRIPE_BYTES = 8 << 20
MAX_STRIPE_BYTES = 1 << 40
_DOMAIN_COUNT = 2
_NO_DOMAIN_TABLE = (0,) * SM_TABLE_SIZE
_CSRC = Path(__file__).resolve().parent / "csrc"
_SOURCES = (
    "api/locality_binding.cpp",
    "src/locality_domains.cpp",
    "src/die_striped_allocator.cpp",
    "src/sm_domain_probe.cu",
)
_INCLUDE_DIRS = ("api", "include")
_ALLOCATOR_SYMBOLS = ("ops_die_striped_malloc", "ops_die_striped_free")

_lock = threading.RLock()
_extensions: dict[str, ModuleType] = {}  # architecture -> loaded extension
_unavailable: dict[str, str] = {}  # architecture -> why the extension cannot be built or loaded
_allocators: dict[str, object] = {}  # extension file -> CUDAPluggableAllocator; segments may outlive their pools
_tables: dict[int, Optional[tuple[int, ...]]] = {}  # device index -> host SM table, None without domain information


class StripeInfo(NamedTuple):
    """Placement of a die-striped segment: the byte at address ``a`` of the segment lies on domain
    ``(((a - base) // stripe_bytes) + start_domain) & 1``."""

    base: int
    stripe_bytes: int
    start_domain: int


def _device_index(device) -> int:
    """Index of ``device`` (None: the current device); ``TypeError``/``ValueError`` for anything but a present CUDA
    device."""
    if device is None:
        return torch.cuda.current_device()
    if isinstance(device, bool) or not isinstance(device, (int, str, torch.device)):
        raise TypeError(f"device must be a CUDA device, an index or None; got {device!r}")
    if isinstance(device, int):
        index = device
    else:
        try:
            resolved = torch.device(device)
        except RuntimeError as error:
            raise ValueError(f"invalid device {device!r}: {error}") from None
        if resolved.type != "cuda":
            raise ValueError(f"a CUDA device is required; got {resolved}")
        index = torch.cuda.current_device() if resolved.index is None else resolved.index
    count = torch.cuda.device_count()
    if not 0 <= index < count:
        raise ValueError(f"CUDA device index {index} is outside 0 .. {count - 1}")
    return index


def _extension(index: int) -> Optional[ModuleType]:
    """The locality extension for device ``index``, or None when it cannot be built or loaded (reason logged once)."""
    try:
        arch = jit.target_arch(index)
    except RuntimeError as error:
        logger.debug("no locality domains on cuda:%d: %s", index, error)
        return None
    extension = _extensions.get(arch)
    if extension is not None:
        return extension
    with _lock:
        extension = _extensions.get(arch)
        if extension is None and arch not in _unavailable:
            try:
                extension = jit.load_extension(
                    name="locality", csrc=_CSRC, sources=_SOURCES, include_dirs=_INCLUDE_DIRS, device=index
                )
            except Exception as error:  # noqa: BLE001 - a failed build or load means the locality API is unusable
                _unavailable[arch] = str(error)
                logger.warning("locality domains unavailable for SM%s: %s", arch, error)
                return None
            _extensions[arch] = extension
    return extension


def domain_count(device=None) -> int:
    """Number of locality domains ``device`` (default: the current device) reports.

    0 when the driver, the CUDA toolkit or the extension build does not provide the locality-domain API. ``device`` is
    a ``torch.device``, a device string or an index of a present CUDA device (``TypeError``/``ValueError`` otherwise).
    """
    index = _device_index(device)
    extension = _extension(index)
    return 0 if extension is None else int(extension.domain_count(index))


def _host_table(index: int) -> Optional[tuple[int, ...]]:
    """The measured table of device ``index``, or None when the device has no domain information.

    Only outcomes that cannot change within the process are cached: a measured table, and "no domain information"
    because the extension is unavailable, the device does not report two domains or the driver has no SM split by
    locality domain. A failed measurement (for example out of memory) raises and is measured again on the next call.
    """
    if index in _tables:
        return _tables[index]
    with _lock:
        if index in _tables:
            return _tables[index]
        extension = _extension(index)
        if (
            extension is None
            or extension.domain_count(index) != _DOMAIN_COUNT
            or not extension.has_sm_resource_split()
        ):
            _tables[index] = None
            return None
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("the SM-to-domain table cannot be measured during CUDA graph capture")
        measured = extension.probe_sm_domains(index).tolist()
        table = tuple(1 if domain == 1 else 0 for domain in measured)
        _tables[index] = table
        return table


def locality_domains_supported(device=None) -> bool:
    """Whether ``device`` reports two locality domains and its SM-to-domain table can be measured.

    Measures the table on first use (see ``sm_domain_list``); raises ``RuntimeError`` when that measurement fails.
    """
    return _host_table(_device_index(device)) is not None


def sm_domain_list(device=None) -> tuple[int, ...]:
    """The SM-to-domain table of ``device`` as a host tuple of ``SM_TABLE_SIZE`` (256) entries, indexed by SM id.

    Entry ``i`` is the locality domain (0 or 1) of the SM with id ``i``; ids without an SM read 0. SMs that the driver's
    split by locality domain leaves out are assigned to the domain from whose memory they load faster. The table is
    measured once per device and process (first call: a few hundred milliseconds; the device is synchronized before
    every probe kernel); all zeros when the device does not support locality domains. A failed measurement, for
    example out of device memory, raises ``RuntimeError`` and is retried by the next call. Not allowed during CUDA graph
    capture before the table is measured.
    """
    table = _host_table(_device_index(device))
    return _NO_DOMAIN_TABLE if table is None else table


def sm_domain_table(device=None) -> torch.Tensor:
    """A new int32 CUDA tensor of shape (256,) on ``device`` holding ``sm_domain_list(device)``; owned by the caller.

    Every call allocates and copies; keep the tensor in the object that uses it. Not allowed during CUDA graph capture.
    """
    index = _device_index(device)
    table = sm_domain_list(index)
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("sm_domain_table creates a CUDA tensor and cannot run during CUDA graph capture")
    return torch.tensor(table, dtype=torch.int32, device=torch.device("cuda", index))


def _require_tensor(t) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"t must be a torch.Tensor; got {type(t).__name__}")


def stripe_info(t: torch.Tensor) -> Optional[StripeInfo]:
    """Placement of the die-striped segment that holds the first byte of ``t``; None when ``t`` does not lie in a live
    die-striped segment (ordinary memory, other pools, CPU tensors, empty tensors)."""
    _require_tensor(t)
    if not t.is_cuda:
        return None
    address = t.data_ptr()
    for extension in tuple(_extensions.values()):
        found = extension.striped_segment(address)
        if found is not None:
            return StripeInfo(*found)
    return None


def row_domains(t: torch.Tensor) -> list[tuple[int, int, Optional[int]]]:
    """The maximal runs ``(lo, hi, domain)`` of consecutive rows (dim 0) of ``t`` whose first bytes lie on the same
    domain, covering rows ``[0, t.shape[0])`` in order with alternating domains.

    ``[(0, rows, None)]`` when ``t`` has no placement (not in a die-striped segment, no rows, or a zero row stride).
    Row ``r`` starts at ``t.data_ptr() + r * t.stride(0) * t.element_size()``. Computed on every call from
    ``stripe_info(t)``; callers that need it repeatedly keep the result in their own plan.
    """
    _require_tensor(t)
    if t.dim() == 0:
        raise ValueError("row_domains needs a tensor with at least one dimension")
    rows = t.shape[0]
    row_bytes = t.stride(0) * t.element_size()
    info = stripe_info(t)
    if info is None or rows == 0 or row_bytes == 0:
        return [(0, rows, None)]
    base, stripe, start = info
    address = t.data_ptr()
    runs: list[tuple[int, int, Optional[int]]] = []
    row = 0
    while row < rows:
        index = (address + row * row_bytes - base) // stripe  # stripe of the row's first byte
        domain = int((index + start) & 1)
        next_stripe = base + (index + 1) * stripe
        # First row whose first byte lies in a later stripe.
        end = min(rows, max(row + 1, -(-(next_stripe - address) // row_bytes)))
        if runs and runs[-1][2] == domain:
            runs[-1] = (runs[-1][0], end, domain)
        else:
            runs.append((row, end, domain))
        row = end
    return runs


def _byte_span(t: torch.Tensor) -> int:
    if t.numel() == 0:
        return 0
    last = sum((size - 1) * stride for size, stride in zip(t.shape, t.stride()))
    return (last + 1) * t.element_size()


def pointer_domain(t: torch.Tensor, byte_offset: int = 0) -> int:
    """Locality domain the driver reports for the byte at ``t.data_ptr() + byte_offset``.

    -1 when the memory is not localized to one domain or the locality-domain API is unavailable. ``byte_offset`` must
    lie inside the bytes ``t`` spans.
    """
    _require_tensor(t)
    if not t.is_cuda:
        raise ValueError("pointer_domain needs a CUDA tensor")
    if isinstance(byte_offset, bool) or not isinstance(byte_offset, int):
        raise TypeError(f"byte_offset must be an int; got {type(byte_offset).__name__}")
    span = _byte_span(t)
    if not 0 <= byte_offset < span:
        raise ValueError(f"byte_offset {byte_offset} is outside the {span} bytes the tensor spans")
    extension = _extension(t.device.index)
    if extension is None:
        return -1
    return int(extension.address_domain(t.data_ptr() + byte_offset))


def _allocator(extension: ModuleType):
    path = extension.__file__
    allocator = _allocators.get(path)
    if allocator is None:
        with _lock:
            allocator = _allocators.get(path)
            if allocator is None:
                allocator = torch.cuda.memory.CUDAPluggableAllocator(path, *_ALLOCATOR_SYMBOLS)
                _allocators[path] = allocator
    return allocator


class _PoolState:
    """What a DieStripedPool owns; released once, by close() or when the pool is garbage collected."""

    def __init__(self, extension: ModuleType, owner: int, mempool) -> None:
        self.extension = extension
        self.owner = owner
        self.mempool = mempool
        self.active = False

    def begin(self) -> None:
        self.extension.begin_striped_routing(self.owner, *self.mempool.id)
        self.active = True

    def end(self) -> None:
        self.extension.end_striped_routing(self.owner, *self.mempool.id)
        self.active = False

    def release(self) -> None:
        if self.active:
            self.end()
        pool_id = self.mempool.id
        self.mempool = None
        self.extension.empty_pool_cache(*pool_id)
        self.extension.close_striped_owner(self.owner)


class DieStripedPool:
    """A caller-owned memory pool of die-striped device memory.

    Every segment of the pool is one virtual address range whose consecutive chunks of ``stripe_bytes`` alternate
    between locality domain 0 and 1; the domain of the first chunk alternates from one segment of the pool to the next.
    ``stripe_bytes`` (1 .. 2**40, default 8 MiB) is rounded up to the allocation granularity of locality-domain memory
    (2 MiB on B300); the property ``stripe_bytes`` reports the value in effect.

    ``with pool:`` routes every allocation of the pool's device to the pool: from the calling thread, from the autograd
    engine's device threads that run the backward pass, and from any other thread, on every stream that is not
    capturing a CUDA graph (a capture keeps allocating from its graph's pool). ``torch.cuda.use_mem_pool`` routes only
    the calling thread, which misses the autograd threads. Tensors allocated inside keep their placement after the
    block; freed blocks stay cached in the pool for later allocations inside it. Only one pool can be active on a
    device at a time: entering a pool while any pool is active on its device raises ``RuntimeError``.

    ``close()`` (or garbage collection) releases the pool: its cached segments are returned to the driver after the
    device finished its queued work. Segments still holding live tensors stay valid and are returned once those
    tensors are freed and the caching allocator empties its cache (``torch.cuda.empty_cache()``).

    Requires a device of two locality domains, and the caching allocator must keep its lock while it obtains memory
    from the pool: creating or entering a pool raises ``RuntimeError`` for either missing requirement, including the
    PyTorch allocator setting ``release_lock_on_cudamalloc:True``.
    """

    def __init__(self, device=None, stripe_bytes: int = DEFAULT_STRIPE_BYTES) -> None:
        if isinstance(stripe_bytes, bool) or not isinstance(stripe_bytes, int):
            raise TypeError(f"stripe_bytes must be an int; got {type(stripe_bytes).__name__}")
        if not 1 <= stripe_bytes <= MAX_STRIPE_BYTES:
            raise ValueError(f"stripe_bytes {stripe_bytes} is outside 1 .. {MAX_STRIPE_BYTES}")
        index = _device_index(device)
        extension = _extension(index)
        if extension is None or extension.domain_count(index) != _DOMAIN_COUNT:
            raise RuntimeError(f"cuda:{index} does not report two locality domains")
        owner, stripe = extension.create_striped_owner(index, stripe_bytes)
        try:
            with torch.cuda.device(index):
                mempool = torch.cuda.MemPool(_allocator(extension).allocator())
        except BaseException:
            extension.close_striped_owner(owner)
            raise
        self._device = torch.device("cuda", index)
        self._stripe_bytes = int(stripe)
        self._state = _PoolState(extension, int(owner), mempool)
        self._release = weakref.finalize(self, self._state.release)

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def stripe_bytes(self) -> int:
        return self._stripe_bytes

    @property
    def closed(self) -> bool:
        return not self._release.alive

    def __enter__(self) -> "DieStripedPool":
        if self.closed:
            raise RuntimeError("the DieStripedPool is closed")
        if self._state.active:
            raise RuntimeError("the DieStripedPool is already active")
        self._state.begin()
        return self

    def __exit__(self, *exc_info) -> None:
        self._state.end()

    def close(self) -> None:
        """Release the pool (see the class docstring). Idempotent; not allowed inside the pool's ``with`` block."""
        if self._state.active:
            raise RuntimeError("close() inside the DieStripedPool's with block")
        self._release()

    def stats(self) -> tuple[int, int]:
        """(live segments, their total bytes) of this pool, including segments of tensors that outlive ``close()``."""
        segments, nbytes = self._state.extension.striped_owner_stats(self._state.owner)
        return int(segments), int(nbytes)


__all__ = [
    "DEFAULT_STRIPE_BYTES",
    "MAX_STRIPE_BYTES",
    "SM_TABLE_SIZE",
    "DieStripedPool",
    "StripeInfo",
    "domain_count",
    "locality_domains_supported",
    "pointer_domain",
    "row_domains",
    "sm_domain_list",
    "sm_domain_table",
    "stripe_info",
]
