"""Device-queried occupancy limits of the MSA v2 inference plans.

A plan sizes its launches from what the device keeps resident at once: the SM
count and the clusters of 1 / 2 / 4 / 8 SM-filling CTAs it holds together.
``device_limits`` returns them for a whole device and ``stream_limits`` for a
stream. ``device_sm_count`` reads the SM count alone without an occupancy
query, and ``traced_sm_count`` gives it to the compile keys of kernels that
read it while they are traced.

A cluster count is not ``SM count // cluster size``: the GPC topology leaves
SMs without a full cluster. The counts come from the driver's occupancy query,
reconciled with ``_MEASURED_CLUSTERS`` (``_resolve_clusters``).

The occupancy query compiles a probe kernel under the compile lock of
``aot_cache``: call ``device_limits``, and ``stream_limits`` with cluster
sizes, outside CUDA Graph capture and never while a kernel is compiled or
traced. A stream's SM capacity alone is read from the driver's SM resource of
the stream's context, which compiles nothing. Every value baked into compiled
code also joins its compile key.
"""

import dataclasses
import logging
import time
from typing import Optional, Union

import cutlass.utils as utils
import cuda.bindings.driver as cuda
import torch

from inference.msa_v2.common import aot_cache

logger = logging.getLogger(__name__)

# Cluster sizes (CTAs per cluster) whose co-residency the plans read.
CLUSTER_SIZES = (1, 2, 4, 8)

# Where a cluster count comes from: the driver's occupancy query, the measured
# table, or neither (the conservative default).
QUERY = "query"
TABLE = "table"
DEFAULT = "default"

# What a warning about readings describes: a device's kept record or a stream.
DEVICE_SCOPE = "device"
STREAM_SCOPE = "stream"

# Co-resident clusters of 1 / 2 / 4 / 8 SM-filling CTAs measured with the
# driver's occupancy query, keyed by (compute capability, SM count).
_MEASURED_CLUSTERS = {
    ((10, 3), 148): (148, 74, 33, 15),  # B300
    ((10, 3), 152): (152, 76, 36, 15),  # GB300
}

# A probe that fails is repeated by later calls, at most this many times per
# device and process; after that its fallback values stay.
_MAX_PROBE_RETRIES = 2


@dataclasses.dataclass(frozen=True)
class DeviceLimits:
    """Occupancy limits of one device, or of one stream's SM partition.

    ``sm_count`` is the SMs a launch may use: the device's multiprocessor
    count, or a partition's one-CTA-per-SM capacity.
    ``cluster_counts[i]`` is the number of ``CLUSTER_SIZES[i]``-CTA clusters of
    SM-filling CTAs resident at once and ``cluster_sources[i]`` where that
    value comes from (``QUERY``, ``TABLE`` or ``DEFAULT``); ``clusters`` and
    ``provenance`` index both by cluster size.
    """

    sm_count: int
    cluster_counts: tuple[int, ...]
    cluster_sources: tuple[str, ...]

    def __post_init__(self) -> None:
        sizes = len(CLUSTER_SIZES)
        if len(self.cluster_counts) != sizes or len(self.cluster_sources) != sizes:
            raise ValueError(f"cluster counts and sources need one entry per size of {CLUSTER_SIZES}")

    @property
    def clusters(self) -> dict[int, int]:
        """Co-resident clusters of SM-filling CTAs by cluster size; ``clusters[1]`` is one wave of such CTAs."""

        return dict(zip(CLUSTER_SIZES, self.cluster_counts))

    @property
    def provenance(self) -> dict[int, str]:
        """Source of each cluster count by cluster size."""

        return dict(zip(CLUSTER_SIZES, self.cluster_sources))

    def one_wave_rows(self, cluster_size: int, clusters_per_row: int = 1) -> int:
        """Rows resident at once when each takes ``clusters_per_row`` clusters of ``cluster_size`` SM-filling CTAs."""

        return self.clusters[cluster_size] // clusters_per_row


# Whole-device limits by device index: immutable host metadata.
_records: dict[int, DeviceLimits] = {}
# SM counts read for ``device_sm_count`` by device index.
_sm_counts: dict[int, int] = {}
# The reading of ``traced_sm_count``, once read.
_traced_sm_count: Optional[int] = None
# Devices whose probe left cluster sizes unanswered: (probes left, readings so far).
_incomplete: dict[int, tuple[int, dict]] = {}
_warned: set[tuple[int, str, str]] = set()


def _device_index(device: Union[torch.device, int]) -> int:
    if isinstance(device, int):
        return device
    if device.type != "cuda":
        raise ValueError(f"device limits need a CUDA device, got {device}")
    # The occupancy query and the per-device records need an ordinal: a device
    # without one is the current device.
    return torch.cuda.current_device() if device.index is None else device.index


def device_sm_count(device: Union[torch.device, int]) -> int:
    """SM count of ``device``, read without the occupancy query.

    For plans that size nothing from cluster counts. A kept record of
    ``device_limits`` answers first; otherwise this is one driver attribute,
    kept per device index. It compiles no probe kernel, takes no lock and
    makes no device current, so it may also be called while a kernel is
    compiled.
    """

    index = _device_index(device)
    record = _records.get(index)
    if record is not None:
        return record.sm_count
    if index not in _sm_counts:
        # The driver attribute needs an initialized driver, not a context.
        torch.cuda.init()
        sm_count = 0
        status, handle = cuda.cuDeviceGet(index)
        if status == cuda.CUresult.CUDA_SUCCESS:
            status, sm_count = cuda.cuDeviceGetAttribute(
                cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, handle
            )
        if status != cuda.CUresult.CUDA_SUCCESS or int(sm_count) < 1:
            raise RuntimeError(f"cannot query the SM count of CUDA device {index}")
        _sm_counts[index] = int(sm_count)
    return _sm_counts[index]


def traced_sm_count() -> int:
    """SM count a launch bakes into its artifact when it reads the count while it is traced.

    Such a launch calls ``cutlass.utils.HardwareInfo()``, which reads CUDA
    device 0 whatever device the plan runs on. This is that call, read once
    per process, for the compile key of the artifact: the key then names the
    count the artifact holds. No kept record stands in for it, because none
    stands in for the traced read. A kernel that takes the SM count from its
    caller is keyed by ``device_sm_count`` of the plan's device instead.
    """

    global _traced_sm_count
    if _traced_sm_count is None:
        torch.cuda.init()
        _traced_sm_count = int(utils.HardwareInfo().get_device_multiprocessor_count())
    return _traced_sm_count


def _query_attributes(index: int) -> tuple[tuple[int, int], int]:
    """Compute capability and SM count of CUDA device ``index`` (driver attributes)."""

    status, device = cuda.cuDeviceGet(index)
    if status != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cannot open CUDA device {index}")
    attribute = cuda.CUdevice_attribute

    def query(name, least: int = 1) -> int:
        status, value = cuda.cuDeviceGetAttribute(name, device)
        if status != cuda.CUresult.CUDA_SUCCESS or int(value) < least:
            raise RuntimeError(f"cannot query {name.name} of CUDA device {index}")
        return int(value)

    capability = (
        query(attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR),
        query(attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, 0),
    )
    return capability, query(attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)


def _context_is_current() -> bool:
    """Whether a live CUDA context is current on this thread (a driver call that needs none).

    A context destroyed while it is current stays current to its threads,
    and the calls that use it fail. The current context's id is read, not
    its device: the driver documents ``CUDA_ERROR_CONTEXT_IS_DESTROYED`` for
    ``cuCtxGetId`` and not for ``cuCtxGetDevice``.
    """

    status, _ = cuda.cuCtxGetId(None)
    return status == cuda.CUresult.CUDA_SUCCESS


def _make_context_current(index: int) -> None:
    """Make a CUDA context current on this thread for the queries of device ``index`` (device current).

    The occupancy query, and the driver's read of the legacy default
    stream's context, fail on a thread that has no context, and a thread
    that has run nothing on the device may have none: making the device
    current creates none where it already is the selected device. Such a
    thread gets the device's own context from ``torch.cuda.mem_get_info``, a
    CUDA runtime call that needs a context: the runtime makes the primary
    context of the selected device current for it, creating it where the
    process has none. Apart from that context, the call allocates nothing,
    waits for no kernel and uses no stream. A thread that has a live context
    keeps it, and no such call is made; a thread whose current context was
    destroyed makes the call as well.

    Raises ``RuntimeError`` before any probe where that call fails or no live
    context is current after it: a query without one takes no reading, keeps
    no record and spends no repetition of a failed probe, so a later call
    starts afresh. The thread that compiles a kernel issues no such call: it
    raises instead (``_check_not_compiling``).
    """

    if _context_is_current():
        return
    _check_not_compiling(index)
    torch.cuda.mem_get_info(index)
    if not _context_is_current():
        raise RuntimeError(f"cannot make a CUDA context current on CUDA device {index}")


def _probe_clusters(index: int, sizes: tuple[int, ...], stream=None) -> dict:
    """Occupancy readings ``{cluster size: clusters}`` of device ``index``, ``None`` where the query fails.

    The probe kernel's CTA claims an SM's whole shared memory, so its
    occupancy is one CTA per SM, like the SM-filling CTAs the plans launch.
    With ``stream`` the reading is that of the stream's SM partition. Every
    reading compiles the probe kernel; call with the compile lock held, the
    device current and a context current on this thread.
    """

    readings = dict.fromkeys(sizes)
    # Any failure (no compiler on the node, a driver error, an unsupported
    # cluster size) leaves the reading unanswered for the caller's fallback.
    try:
        info = utils.HardwareInfo(index)
    except Exception as error:
        logger.debug("occupancy probe of cuda:%d is unavailable: %s", index, error)
        return readings
    for size in sizes:
        try:
            if stream is None:
                clusters = int(info.get_max_active_clusters(size))
            else:
                clusters = int(info.get_max_active_clusters(size, stream=stream))
        except Exception as error:
            logger.debug("occupancy query of %d-CTA clusters on cuda:%d failed: %s", size, index, error)
            continue
        # One wave holds at least one CTA; larger clusters may not fit at all.
        if clusters >= (1 if size == 1 else 0):
            readings[size] = clusters
    return readings


def _stream_sm_capacity(stream) -> Optional[int]:
    """SMs of the partition that ``stream`` launches on, read from the driver; ``None`` where it cannot tell.

    A stream of a green context reads that context's SM resource; any other
    stream reads its context's, which is a green context's partition where the
    context was made from one (``cuCtxFromGreenCtx``) and the whole device
    otherwise. The legacy default stream belongs to the context current on
    this thread. A plan's CTAs fill an SM each, so this is the stream's
    one-wave capacity: what the occupancy query reads for one-CTA clusters,
    without a probe kernel, the compile lock or a device synchronization.
    Every call reads the driver anew: a stream handle that a destroyed stream
    leaves behind may name a stream of another partition later.
    """

    status, context, green = cuda.cuStreamGetCtx_v2(stream)
    if status != cuda.CUresult.CUDA_SUCCESS:
        return None
    sm = cuda.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
    if int(green) != 0:
        status, resource = cuda.cuGreenCtxGetDevResource(green, sm)
    else:
        status, resource = cuda.cuCtxGetDevResource(context, sm)
    if status != cuda.CUresult.CUDA_SUCCESS:
        return None
    sm_count = int(resource.sm.smCount)
    return sm_count if sm_count >= 1 else None


def _probe_stream(index: int, sizes: tuple[int, ...], stream) -> dict:
    """Occupancy readings of ``sizes`` on ``stream``, under the compile lock (device and context current)."""

    _check_not_compiling(index)
    with aot_cache._COMPILE_LOCK:
        started = time.perf_counter()
        readings = _probe_clusters(index, sizes, stream)
    logger.debug("stream occupancy probes of cuda:%d took %.1fs", index, time.perf_counter() - started)
    return readings


def _resolve_clusters(
    sm_count: int, readings: dict, measured: Optional[tuple[int, ...]]
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """Cluster counts and their sources from occupancy ``readings``.

    Per cluster size, with ``measured`` the table entry of the device (``None``
    for a device or partition without one):

    - reading and table entry: the smaller of the two;
    - reading only: the smaller of the reading and ``sm_count // size``;
    - table entry only: the table entry;
    - neither: no clusters, and ``sm_count`` unclustered CTAs.

    A device without a reading or a table entry therefore plans no clusters
    instead of assuming grids that were validated on other parts.
    """

    counts, sources = [], []
    for position, size in enumerate(CLUSTER_SIZES):
        reading = readings.get(size)
        if measured is not None:
            if reading is not None and reading <= measured[position]:
                count, source = reading, QUERY
            else:
                count, source = measured[position], TABLE
        elif reading is not None and reading <= sm_count // size:
            count, source = reading, QUERY
        elif reading is not None:
            count, source = sm_count // size, DEFAULT
        else:
            count, source = (sm_count if size == 1 else 0), DEFAULT
        counts.append(count)
        sources.append(source)
    return tuple(counts), tuple(sources)


def _warn_once(index: int, scope: str, kind: str, message: str, *args) -> None:
    key = (index, scope, kind)
    if key not in _warned:
        _warned.add(key)
        logger.warning(message, *args)


def _report(
    index: int,
    scope: str,
    sm_count: int,
    readings: dict,
    measured: Optional[tuple[int, ...]],
    sizes: tuple[int, ...] = CLUSTER_SIZES,
) -> None:
    """Warn once per device and scope about readings of ``sizes`` that were not taken as they are."""

    expected = measured if measured is not None else tuple(sm_count // size for size in CLUSTER_SIZES)
    disagree = {
        size: (readings[size], bound)
        for size, bound in zip(CLUSTER_SIZES, expected)
        if readings.get(size) is not None
        and (readings[size] != bound if measured is not None else readings[size] > bound)
    }
    if disagree:
        _warn_once(
            index,
            scope,
            "disagree",
            "cuda:%d (%s): the cluster occupancy query disagrees with %s for cluster sizes %s "
            "(query, expected); planning with the smaller of each",
            index,
            scope,
            "the measured table" if measured is not None else "SM count // cluster size",
            disagree,
        )
    unanswered = [size for size in sizes if readings.get(size) is None]
    if unanswered:
        _warn_once(
            index,
            scope,
            "unanswered",
            "cuda:%d (%s): no cluster occupancy reading for cluster sizes %s; planning with %s",
            index,
            scope,
            unanswered,
            "the measured table" if measured is not None else "one CTA per SM and no clusters of those sizes",
        )


def _query_device(index: int, known: dict) -> tuple[DeviceLimits, dict]:
    """Limits of device ``index`` and its readings; probes the sizes ``known`` lacks (compile lock held).

    The probe reads the context that is current on the device. Every round of
    probes reads one wave first, and the cluster sizes only where that reading
    shows the whole device. A round that reads fewer one-wave CTAs than the
    device has SMs, or whose one-wave query fails and so cannot tell, takes no
    reading: its sizes stay unanswered for the fallback values and for a later
    round.
    """

    with torch.cuda.device(index):
        capability, sm_count = _query_attributes(index)
        _make_context_current(index)
        sizes = tuple(size for size in CLUSTER_SIZES[1:] if known.get(size) is None)
        started = time.perf_counter()
        probed = _probe_clusters(index, CLUSTER_SIZES[:1])
        if probed[1] is not None and probed[1] >= sm_count:
            probed.update(_probe_clusters(index, sizes))
    logger.debug(
        "cluster occupancy probes of cuda:%d (sizes %s) took %.1fs",
        index,
        tuple(probed),
        time.perf_counter() - started,
    )
    measured = _MEASURED_CLUSTERS.get((capability, sm_count))
    readings = dict(known)
    if probed[1] is not None and probed[1] < sm_count:
        _warn_once(
            index,
            DEVICE_SCOPE,
            "partition",
            "cuda:%d: the occupancy probe ran in a context that holds %d of the device's %d SMs, "
            "so its readings are not the whole device's; planning with %s",
            index,
            probed[1],
            sm_count,
            "the measured table" if measured is not None else "one CTA per SM and no clusters",
        )
    else:
        readings.update((size, clusters) for size, clusters in probed.items() if clusters is not None)
        _report(index, DEVICE_SCOPE, sm_count, readings, measured)
    counts, sources = _resolve_clusters(sm_count, readings, measured)
    return DeviceLimits(sm_count, counts, sources), readings


def _store(index: int) -> None:
    probes, known = _incomplete.get(index, (_MAX_PROBE_RETRIES + 1, {}))
    limits, readings = _query_device(index, known)
    if probes > 1 and any(readings.get(size) is None for size in CLUSTER_SIZES):
        _incomplete[index] = (probes - 1, readings)
    else:
        _incomplete.pop(index, None)
    _records[index] = limits


def _check_not_compiling(index: int) -> None:
    """Refuse a query on the thread that holds the compile lock for a kernel compile."""

    if aot_cache.compiling_in_this_thread():
        raise RuntimeError(
            f"the occupancy limits of cuda:{index} cannot be queried while this thread compiles a kernel "
            "(the query needs the compile lock): query them while planning and pass the values on"
        )


def device_limits(device: Union[torch.device, int]) -> DeviceLimits:
    """Whole-device limits of ``device``, queried on first use and kept per device for the process.

    A cluster size whose query failed is probed again by later calls (at most
    ``_MAX_PROBE_RETRIES`` times). While this thread compiles a kernel only a
    kept record is returned; a device that has none raises ``RuntimeError``,
    as does a query that cannot make a CUDA context current.
    """

    index = _device_index(device)
    if index not in _records:
        _check_not_compiling(index)
        with aot_cache._COMPILE_LOCK:
            if index not in _records:
                _store(index)
    elif index in _incomplete and aot_cache._COMPILE_LOCK.acquire(blocking=False):
        try:
            if index in _incomplete:
                _store(index)
        finally:
            aot_cache._COMPILE_LOCK.release()
    return _records[index]


def stream_limits(
    device: Union[torch.device, int],
    stream: Optional[torch.cuda.Stream] = None,
    *,
    cluster_sizes: tuple[int, ...] = (),
) -> DeviceLimits:
    """Limits of ``stream`` (default: the current stream) of ``device``, read on the stream.

    ``sm_count`` is the stream's one-CTA-per-SM capacity, read on every call
    from the driver's SM resource of the stream's context
    (``_stream_sm_capacity``); where the driver cannot tell, the occupancy
    query reads it. The counts of ``cluster_sizes`` come from the occupancy
    query (a size that is not read is reported like one whose query fails).
    The result is not kept: a plan queries once and passes it on.

    Without ``cluster_sizes`` the call compiles no probe kernel and takes no
    lock where the driver answers, so it may also be called while a kernel is
    compiled. Raises ``RuntimeError`` where an occupancy query is needed while
    this thread compiles a kernel, and when no context can be made current or
    the stream's SM capacity cannot be queried.
    """

    index = _device_index(device)
    with torch.cuda.device(index):
        capability, sm_count = _query_attributes(index)
        _make_context_current(index)
        queried = torch.cuda.current_stream(index) if stream is None else stream
        handle = cuda.CUstream(queried.cuda_stream)
        readings = {1: _stream_sm_capacity(handle)}
        if readings[1] is None:
            readings = _probe_stream(index, CLUSTER_SIZES[:1], handle)
        if readings[1] is not None and cluster_sizes:
            readings.update(_probe_stream(index, cluster_sizes, handle))
    capacity = readings[1]
    if capacity is None:
        raise RuntimeError(f"cannot query the SM capacity of a stream of CUDA device {index}")
    measured = None
    if capacity >= sm_count:
        # The stream holds every SM: the device's SM count and measured entry.
        capacity, measured = sm_count, _MEASURED_CLUSTERS.get((capability, sm_count))
    counts, sources = _resolve_clusters(capacity, readings, measured)
    _report(index, STREAM_SCOPE, capacity, readings, measured, (1, *cluster_sizes))
    return DeviceLimits(capacity, counts, sources)
