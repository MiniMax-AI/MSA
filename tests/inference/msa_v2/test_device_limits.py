"""Device-queried occupancy limits of the plans (host only, no GPU).

``device_limits`` and ``stream_limits`` reconcile the driver's occupancy query
with the measured table and keep one record per device; ``device_sm_count``
reads the SM count alone and ``traced_sm_count`` the count a traced launch
reads. With a faked driver and occupancy probe this checks the value rules,
the per-device records and the retry of failed probes, the compile-lock
discipline (a query on the compiling thread raises), the limits of a stream
(its SM capacity read from the driver on every call without the occupancy
query, and a failed stream query raises), the indexer's helpers (the pair
count of the context that is current, on a whole device and in a partition)
and its one stream query per plan, the queries of a thread that has no live
CUDA context (they make the device's own current, and keep nothing where
none can be made current), and scans the sources so that no other module of
``inference.msa_v2`` reads the SM count or the occupancy query itself.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import logging
import types
from pathlib import Path

import cuda.bindings.driver as driver
import pytest
import torch

from inference.msa_v2.common import aot_cache
from inference.msa_v2.common import device_limits as limits_module
from inference.msa_v2.common.device_limits import (
    CLUSTER_SIZES,
    DEFAULT,
    QUERY,
    TABLE,
    DeviceLimits,
    device_limits,
    device_sm_count,
    stream_limits,
    traced_sm_count,
)
from inference.msa_v2.indexer.common import score_occupancy as indexer_device
from tests.inference.msa_v2.device_limits_fixtures import (
    B300_LIMITS,
    FEWER_QUADS_LIMITS,
    GB300_LIMITS,
    MEASURED_LIMITS,
    PART_64_LIMITS,
    UNQUERIED_B300_LIMITS,
    UNQUERIED_PART_LIMITS,
    make_limits,
)

SOURCE_ROOT = Path(__file__).resolve().parents[3] / "inference/msa_v2"

# Stream handles of the faked devices: a device's default stream, which
# belongs to the context that is current, and the current stream.
DEFAULT_STREAM = 0
CURRENT_STREAM = 1
# A stream of a green context, created with ``cuGreenCtxStreamCreate``.
GREEN_STREAM = 2
# What the occupancy query reads where 64 of a device's SMs are available.
PARTITION = {1: 64, 2: 30, 4: 15, 8: 7}


def _cluster_pairs(device: torch.device) -> int:
    """The co-resident 2-CTA clusters the indexer keeps for ``device``."""

    return indexer_device._device_capacity(device.index)[1]


def _driver_attributes(part: DeviceLimits, compute_capability: tuple) -> dict:
    """The driver attributes of the part ``part`` describes."""

    attribute = driver.CUdevice_attribute
    return {
        attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: compute_capability[0],
        attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: compute_capability[1],
        attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: part.sm_count,
    }


class _FakeDevices:
    """CUDA devices as the driver and the occupancy probe answer for them.

    ``install`` puts a part at a device index. ``readings`` / ``stream_readings``
    hold what its occupancy query returns per cluster size in the current
    context (without a stream, or on the default stream) and on the current
    stream (a missing size fails); ``probes`` records every occupancy query
    as ``(device index, cluster size, stream handle or None)``.

    The driver's SM resource of a stream's context answers with the
    one-wave reading of that stream (``readings`` or ``stream_readings``),
    and fails where that reading is missing or ``resources`` is off, as a
    driver without the resource API would; ``sm_reads`` records every read
    as ``(device index, stream handle)``. ``green`` maps a green context to
    its SM count, and ``green_streams`` the handle of ``GREEN_STREAM`` on a
    device to the green context it belongs to.

    ``contexts`` holds the devices on which the thread has a context, which
    is current while the device is selected. ``install`` adds its device
    unless ``context=False``: the thread has run nothing there yet. Without
    a context the occupancy query fails as the driver's does, and
    ``cuCtxGetId`` and ``cuCtxGetDevice`` report none. A CUDA runtime call
    that needs a context (``runtime_calls``, by device index) makes the
    device's own current, unless ``context_available`` is off. A context in
    ``destroyed`` was destroyed while it was current and stays current: the
    occupancy query and a runtime call fail on it and ``cuCtxGetId`` reports
    it, while ``cuCtxGetDevice``, for which the driver documents no such
    error, still names its device.
    """

    def __init__(self) -> None:
        self.attributes: dict = {}
        self.readings: dict = {}
        self.stream_readings: dict = {}
        self.probes: list = []
        self.current = 0
        self.compiler = True
        self.contexts: set = set()
        self.destroyed: set = set()
        self.context_available = True
        self.runtime_calls: list = []
        self.resources = True
        self.sm_reads: list = []
        self.green: dict = {}
        self.green_streams: dict = {}

    def install(
        self,
        index: int,
        part: DeviceLimits,
        readings=None,
        stream_readings=None,
        compute_capability=(10, 3),
        context: bool = True,
    ) -> None:
        self.attributes[index] = _driver_attributes(part, compute_capability)
        self.readings[index] = part.clusters if readings is None else readings
        self.stream_readings[index] = part.clusters if stream_readings is None else stream_readings
        if context:
            self.contexts.add(index)

    def sizes(self, index: int, stream=None) -> list:
        """Cluster sizes probed on ``index`` without a stream or on ``stream``, in order."""

        return [size for device, size, handle in self.probes if (device, handle) == (index, stream)]

    @contextlib.contextmanager
    def device(self, index: int):
        """``torch.cuda.device``: selects ``index`` and creates no context."""

        previous, self.current = self.current, index
        try:
            yield
        finally:
            self.current = previous

    def context_device(self) -> tuple:
        """``cuCtxGetDevice``: the device of the thread's current context, an error without one."""

        if self.current in self.contexts:
            return driver.CUresult.CUDA_SUCCESS, self.current
        return driver.CUresult.CUDA_ERROR_INVALID_CONTEXT, None

    def context_id(self, context) -> tuple:
        """``cuCtxGetId`` of the thread's current context: an error without a live one."""

        assert context is None, "the id of the current context"
        if self.current in self.destroyed:
            return driver.CUresult.CUDA_ERROR_CONTEXT_IS_DESTROYED, None
        if self.current in self.contexts:
            return driver.CUresult.CUDA_SUCCESS, self.current + 1
        return driver.CUresult.CUDA_ERROR_INVALID_CONTEXT, None

    def mem_get_info(self, index: int) -> tuple:
        """``torch.cuda.mem_get_info``: a runtime call that makes the device's own context current."""

        self.runtime_calls.append(index)
        if index in self.destroyed:
            raise RuntimeError("CUDA error: context is destroyed")
        if self.context_available:
            self.contexts.add(index)
        return 0, 0

    def stream_context(self, handle) -> tuple:
        """``cuStreamGetCtx_v2``: ``(context, green context)`` of the stream on the selected device.

        The legacy default stream and the current stream belong to the
        thread's current context, a green context's stream to that green
        context, which needs no current context.
        """

        index = self.current
        if handle == GREEN_STREAM:
            return driver.CUresult.CUDA_SUCCESS, None, self.green_streams[index]
        if index in self.destroyed:
            return driver.CUresult.CUDA_ERROR_CONTEXT_IS_DESTROYED, None, 0
        if index not in self.contexts:
            return driver.CUresult.CUDA_ERROR_INVALID_CONTEXT, None, 0
        return driver.CUresult.CUDA_SUCCESS, (index, handle), 0

    def _resource(self, index: int, handle, sm_count) -> tuple:
        self.sm_reads.append((index, handle))
        if not self.resources or sm_count is None:
            return driver.CUresult.CUDA_ERROR_NOT_SUPPORTED, None
        return driver.CUresult.CUDA_SUCCESS, types.SimpleNamespace(sm=types.SimpleNamespace(smCount=sm_count))

    def context_resource(self, context, resource_type) -> tuple:
        """``cuCtxGetDevResource`` of the SMs: the one-wave reading of the stream the context was read from."""

        assert resource_type == driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
        index, handle = context
        readings = self.stream_readings if handle == CURRENT_STREAM else self.readings
        return self._resource(index, handle, readings[index].get(1))

    def green_resource(self, green, resource_type) -> tuple:
        """``cuGreenCtxGetDevResource`` of the SMs: the green context's SM count."""

        assert resource_type == driver.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
        return self._resource(self.current, GREEN_STREAM, self.green[green])

    def hardware_info(self, device_id):
        assert isinstance(device_id, int), "the occupancy probe needs a device ordinal"
        if not self.compiler:
            raise RuntimeError("the probe kernel cannot be compiled")
        return _FakeOccupancy(self, device_id)


class _FakeOccupancy:
    def __init__(self, devices: _FakeDevices, index: int) -> None:
        self.devices = devices
        self.index = index

    def get_max_active_clusters(self, cluster_size, **stream):
        # Every query compiles a probe kernel: the compile lock must be held.
        assert aot_cache._COMPILE_LOCK.locked()
        handle = stream.get("stream")
        self.devices.probes.append((self.index, cluster_size, handle))
        if self.index not in self.devices.contexts:
            raise RuntimeError("CUDA error code=201(b'CUDA_ERROR_INVALID_CONTEXT')")
        if self.index in self.devices.destroyed:
            raise RuntimeError("CUDA error code=709(b'CUDA_ERROR_CONTEXT_IS_DESTROYED')")
        readings = self.devices.stream_readings if handle == CURRENT_STREAM else self.devices.readings
        clusters = readings[self.index].get(cluster_size)
        if clusters is None:
            raise RuntimeError("the occupancy query failed")
        return clusters


@pytest.fixture
def devices(monkeypatch):
    """Answer the device queries of ``device_limits`` without a GPU."""

    fake = _FakeDevices()
    for name, empty in (
        ("_records", {}),
        ("_sm_counts", {}),
        ("_incomplete", {}),
        ("_warned", set()),
    ):
        monkeypatch.setattr(limits_module, name, empty)
    monkeypatch.setattr(torch.cuda, "init", lambda: None)
    monkeypatch.setattr(torch.cuda, "device", fake.device)
    monkeypatch.setattr(torch.cuda, "mem_get_info", fake.mem_get_info)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: fake.current)
    for name, handle in (("default_stream", DEFAULT_STREAM), ("current_stream", CURRENT_STREAM)):
        monkeypatch.setattr(
            torch.cuda, name, lambda _index=None, handle=handle: types.SimpleNamespace(cuda_stream=handle)
        )
    monkeypatch.setattr(driver, "CUstream", lambda handle: handle)
    monkeypatch.setattr(driver, "cuDeviceGet", lambda index: (driver.CUresult.CUDA_SUCCESS, index))
    monkeypatch.setattr(driver, "cuCtxGetDevice", fake.context_device)
    monkeypatch.setattr(driver, "cuCtxGetId", fake.context_id)
    monkeypatch.setattr(driver, "cuStreamGetCtx_v2", fake.stream_context)
    monkeypatch.setattr(driver, "cuCtxGetDevResource", fake.context_resource)
    monkeypatch.setattr(driver, "cuGreenCtxGetDevResource", fake.green_resource)
    monkeypatch.setattr(
        driver,
        "cuDeviceGetAttribute",
        lambda name, index: (driver.CUresult.CUDA_SUCCESS, fake.attributes[index][name]),
    )
    monkeypatch.setattr(limits_module.utils, "HardwareInfo", fake.hardware_info)
    indexer_device._device_capacity.cache_clear()
    yield fake
    indexer_device._device_capacity.cache_clear()


@pytest.fixture
def warnings(caplog):
    """The number of warnings the module has logged during the test."""

    caplog.set_level(logging.WARNING, logger=limits_module.__name__)
    return lambda: len(caplog.records)


@pytest.mark.parametrize("part", MEASURED_LIMITS.values(), ids=MEASURED_LIMITS)
def test_measured_part_takes_readings_that_agree_with_the_table(devices, warnings, part):
    devices.install(0, part)
    limits = device_limits(torch.device("cuda:0"))
    assert limits == part
    assert set(limits.provenance.values()) == {QUERY}
    assert not warnings()


def test_reading_and_table_that_disagree_plan_the_smaller_and_warn_once(devices, warnings):
    # Fewer 4-CTA clusters than the table of the 148-SM part: the reading.
    devices.install(0, B300_LIMITS, {**B300_LIMITS.clusters, 4: 30})
    assert device_limits(0) == FEWER_QUADS_LIMITS
    # More 8-CTA clusters than the table: the table entry.
    devices.install(1, B300_LIMITS, {**B300_LIMITS.clusters, 8: 16})
    limits = device_limits(1)
    assert limits.clusters == B300_LIMITS.clusters
    assert limits.provenance == {1: QUERY, 2: QUERY, 4: QUERY, 8: TABLE}
    device_limits(0), device_limits(1)
    assert warnings() == 2  # one per device


def test_part_outside_the_table_takes_readings_within_its_sm_count(devices, warnings):
    devices.install(0, PART_64_LIMITS)
    assert device_limits(0) == PART_64_LIMITS
    assert not warnings()
    # A reading of more clusters than SM count // cluster size is not taken.
    devices.install(1, PART_64_LIMITS, {**PART_64_LIMITS.clusters, 8: 9})
    limits = device_limits(1)
    assert (limits.clusters[8], limits.provenance[8]) == (8, DEFAULT)
    assert warnings() == 1


def test_measured_part_without_a_query_plans_the_table(devices, warnings):
    devices.install(0, B300_LIMITS, {})
    assert device_limits(0) == UNQUERIED_B300_LIMITS
    # The probe kernel cannot be compiled at all.
    devices.install(1, GB300_LIMITS)
    devices.compiler = False
    limits = device_limits(1)
    assert limits.clusters == GB300_LIMITS.clusters
    assert set(limits.provenance.values()) == {TABLE}
    assert warnings() == 2  # one per device


def test_part_outside_the_table_without_a_query_plans_no_clusters(devices, warnings):
    devices.install(0, UNQUERIED_PART_LIMITS, {})
    limits = device_limits(0)
    assert limits == UNQUERIED_PART_LIMITS
    assert limits.clusters == {1: 140, 2: 0, 4: 0, 8: 0}
    assert [limits.one_wave_rows(size) for size in CLUSTER_SIZES] == [140, 0, 0, 0]
    assert warnings() == 1
    # The table is keyed by the compute capability too: a part with the SM
    # count of a measured one is not that part.
    devices.install(1, B300_LIMITS, {}, compute_capability=(10, 0))
    assert device_limits(1).clusters == {1: 148, 2: 0, 4: 0, 8: 0}


def test_each_cluster_size_follows_its_own_rule(devices):
    # Readings for one wave and for CTA pairs only.
    devices.install(0, B300_LIMITS, {1: 148, 2: 74})
    assert device_limits(0).provenance == {1: QUERY, 2: QUERY, 4: TABLE, 8: TABLE}
    devices.install(1, PART_64_LIMITS, {1: 64, 2: 32})
    limits = device_limits(1)
    assert limits.clusters == {1: 64, 2: 32, 4: 0, 8: 0}
    assert limits.provenance == {1: QUERY, 2: QUERY, 4: DEFAULT, 8: DEFAULT}


def test_one_wave_rows():
    # Rows of one CTA pair, of two 4-CTA clusters and of four 8-CTA clusters.
    assert [B300_LIMITS.one_wave_rows(*row) for row in ((2,), (4, 2), (8, 4))] == [74, 16, 3]
    assert [GB300_LIMITS.one_wave_rows(*row) for row in ((2,), (4, 2), (8, 4))] == [76, 18, 3]


def test_record_is_immutable_and_hashable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        B300_LIMITS.sm_count = 152
    assert {B300_LIMITS: "b300"}[make_limits(148, (148, 74, 33, 15))] == "b300"
    assert B300_LIMITS != GB300_LIMITS
    with pytest.raises(ValueError):
        make_limits(148, (148, 74))


def test_one_record_per_device_index(devices):
    devices.install(0, B300_LIMITS)
    devices.install(1, GB300_LIMITS)
    first = device_limits(torch.device("cuda:0"))
    assert device_limits(0) is first
    assert device_limits(torch.device("cuda:1")) == GB300_LIMITS
    # One occupancy query per cluster size and device, once.
    assert devices.sizes(0) == list(CLUSTER_SIZES) and devices.sizes(1) == list(CLUSTER_SIZES)


def test_device_without_an_index_is_the_current_device(devices):
    devices.install(1, GB300_LIMITS)
    devices.current = 1
    assert device_limits(torch.device("cuda")) is device_limits(1) == GB300_LIMITS
    assert stream_limits(torch.device("cuda")).sm_count == 152
    assert {index for index, _, _ in devices.probes} == {1}
    with pytest.raises(ValueError):
        device_limits(torch.device("cpu"))


def test_failed_probes_are_repeated_at_most_twice(devices, warnings):
    devices.install(0, B300_LIMITS, {1: 148, 2: 74})
    assert device_limits(0).provenance == {1: QUERY, 2: QUERY, 4: TABLE, 8: TABLE}
    # The next call probes the unanswered sizes again, behind one wave, and
    # one of them answers.
    devices.readings[0] = {1: 148, 4: 33}
    assert device_limits(0).provenance == {1: QUERY, 2: QUERY, 4: QUERY, 8: TABLE}
    # A second repetition, then the fallback values stay.
    for _ in range(3):
        assert device_limits(0).provenance[8] == TABLE
    assert devices.sizes(0) == [1, 2, 4, 8, 1, 4, 8, 1, 8]
    assert warnings() == 1


def test_repeated_probe_completes_the_record(devices):
    devices.install(0, PART_64_LIMITS, {})
    assert device_limits(0).clusters == {1: 64, 2: 0, 4: 0, 8: 0}
    devices.readings[0] = PART_64_LIMITS.clusters
    assert device_limits(0) == PART_64_LIMITS
    assert device_limits(0) == PART_64_LIMITS
    # No cluster size was probed behind the failed one-wave query.
    assert devices.sizes(0) == [1, *CLUSTER_SIZES]


def test_readings_of_a_partition_are_not_kept_for_the_device(devices, warnings):
    # The probe runs in a context that holds 64 of the SMs (a green context
    # is current): fewer one-wave CTAs than the device has SMs.
    partition = {1: 64, 2: 32, 4: 15, 8: 7}
    devices.install(0, GB300_LIMITS, partition)
    limits = device_limits(0)
    assert limits.clusters == GB300_LIMITS.clusters
    assert set(limits.provenance.values()) == {TABLE}
    # A part outside the table plans no clusters rather than the partition's.
    devices.install(1, UNQUERIED_PART_LIMITS, partition)
    assert device_limits(1) == UNQUERIED_PART_LIMITS
    assert warnings() == 2  # one per device
    # Sizes that an earlier round left unanswered are not read on a partition either.
    devices.install(2, B300_LIMITS, {1: 148, 2: 74})
    device_limits(2)
    devices.readings[2] = partition
    limits = device_limits(2)
    assert limits.clusters == B300_LIMITS.clusters
    assert limits.provenance == {1: QUERY, 2: QUERY, 4: TABLE, 8: TABLE}
    # With the whole device's context current, a later call reads the device.
    # The round in the partition had read one wave only.
    devices.readings[0] = GB300_LIMITS.clusters
    assert device_limits(0) == GB300_LIMITS
    assert devices.sizes(0) == [1, *CLUSTER_SIZES]


def test_readings_behind_a_failed_one_wave_query_are_not_kept(devices, warnings):
    """A round whose one-wave query fails cannot tell a partition from the
    device: it reads no cluster size, on a measured part or any other."""

    # The context holds 64 of the SMs: its one-wave query fails, and the
    # larger sizes would answer with the partition's counts.
    partition = {size: clusters for size, clusters in PARTITION.items() if size != 1}
    devices.install(0, GB300_LIMITS, partition)
    limits = device_limits(0)
    assert limits.clusters == GB300_LIMITS.clusters
    assert set(limits.provenance.values()) == {TABLE}
    devices.install(1, UNQUERIED_PART_LIMITS, partition)
    assert device_limits(1) == UNQUERIED_PART_LIMITS
    assert devices.sizes(0) == devices.sizes(1) == [1]
    assert warnings() == 2  # one per device
    # A later round that reads the whole device completes the record.
    devices.readings[0] = GB300_LIMITS.clusters
    assert device_limits(0) == GB300_LIMITS
    assert devices.sizes(0) == [1, *CLUSTER_SIZES]


def test_kept_record_needs_no_compile_lock(devices):
    devices.install(0, B300_LIMITS)
    devices.install(1, B300_LIMITS, {})
    complete, fallback = device_limits(0), device_limits(1)
    probes = len(devices.probes)
    with aot_cache._COMPILE_LOCK:
        # While a kernel compiles: the kept records, and no repeated probe.
        assert device_limits(0) is complete
        assert device_limits(1) is fallback
        assert len(devices.probes) == probes
    # The failed probe is repeated once the lock is free.
    assert device_limits(1) == fallback
    assert len(devices.probes) == probes + 1


@pytest.mark.parametrize("preserve_kernel_symbols", [False, True])
def test_query_on_the_compiling_thread_raises(devices, monkeypatch, preserve_kernel_symbols):
    monkeypatch.setattr(aot_cache, "try_load_aot", lambda key: None)
    monkeypatch.setattr(aot_cache, "save_aot", lambda key, compiled: None)
    devices.install(0, B300_LIMITS)
    devices.install(1, B300_LIMITS)
    kept = device_limits(0)
    probes = len(devices.probes)

    def compile_kernel():
        # The compile holds the lock a query needs: the kept record is read,
        # and a query fails instead of waiting for its own thread.
        assert device_limits(0) is kept
        with pytest.raises(RuntimeError, match="compiles a kernel"):
            device_limits(1)
        with pytest.raises(RuntimeError, match="compiles a kernel"):
            stream_limits(0, cluster_sizes=(2,))
        # The SM capacity alone is read from the driver, without the lock.
        assert stream_limits(0).sm_count == 148
        return "compiled"

    key = ("kernel_that_reads_device_limits",)
    assert (
        aot_cache.compile_or_load(key, compile_kernel, preserve_kernel_symbols=preserve_kernel_symbols)
        == "compiled"
    )
    assert len(devices.probes) == probes
    assert device_limits(1) == B300_LIMITS


def test_stream_that_spans_the_device_follows_the_device_rules(devices, warnings):
    """A stream that holds every SM is read on the stream, by the rules of a
    whole device, and neither reads nor writes the device's record."""

    devices.install(0, B300_LIMITS)
    assert stream_limits(torch.device("cuda:0"), cluster_sizes=CLUSTER_SIZES[1:]) == B300_LIMITS
    # Without cluster sizes: one one-wave query per call, and the sizes that
    # were not read are those of a failed query (the measured entry here).
    capacity = stream_limits(0)
    assert (capacity.sm_count, capacity.clusters) == (148, B300_LIMITS.clusters)
    assert capacity.provenance == {1: QUERY, 2: TABLE, 4: TABLE, 8: TABLE}
    # The one-wave capacity is the driver's SM resource of the stream, not a probe.
    assert devices.sizes(0, CURRENT_STREAM) == list(CLUSTER_SIZES[1:])
    assert devices.sm_reads == [(0, CURRENT_STREAM)] * 2
    assert not warnings()
    # A reading above the measured entry is not taken, as for the device.
    devices.install(1, B300_LIMITS, stream_readings={**B300_LIMITS.clusters, 2: 75})
    pairs = stream_limits(1, cluster_sizes=(2,))
    assert (pairs.clusters[2], pairs.provenance[2]) == (74, TABLE)
    # A part outside the table: the reading, within its SM count.
    devices.install(2, PART_64_LIMITS)
    assert stream_limits(2, cluster_sizes=CLUSTER_SIZES[1:]) == PART_64_LIMITS
    assert stream_limits(2).clusters == {1: 64, 2: 0, 4: 0, 8: 0}
    assert warnings() == 1
    assert devices.sizes(0) == devices.sizes(1) == devices.sizes(2) == []
    assert not limits_module._records and not limits_module._incomplete


def test_stream_of_a_partition_reads_its_own_clusters(devices):
    # A 64-SM partition of the 152-SM part.
    devices.install(0, GB300_LIMITS, stream_readings={1: 64, 2: 32, 4: 15, 8: 9})
    limits = stream_limits(0, cluster_sizes=CLUSTER_SIZES[1:])
    assert limits.sm_count == 64
    assert limits.clusters == {1: 64, 2: 32, 4: 15, 8: 8}
    assert limits.provenance == {1: QUERY, 2: QUERY, 4: QUERY, 8: DEFAULT}
    assert devices.sizes(0, CURRENT_STREAM) == list(CLUSTER_SIZES[1:])
    # A caller that needs only the SM capacity reads the driver and probes nothing.
    capacity = stream_limits(0)
    assert (capacity.sm_count, capacity.clusters) == (64, {1: 64, 2: 0, 4: 0, 8: 0})
    assert devices.sizes(0, CURRENT_STREAM) == list(CLUSTER_SIZES[1:])
    assert devices.sm_reads == [(0, CURRENT_STREAM)] * 2
    # A 148-SM partition of the 152-SM part is not the 148-SM part: the
    # measured table describes whole devices only.
    devices.install(1, GB300_LIMITS, stream_readings={1: 148, 2: 74, 4: 35})
    limits = stream_limits(1, cluster_sizes=CLUSTER_SIZES[1:])
    assert limits.clusters == {1: 148, 2: 74, 4: 35, 8: 0}
    assert limits.provenance == {1: QUERY, 2: QUERY, 4: QUERY, 8: DEFAULT}
    assert device_limits(1) == GB300_LIMITS


def test_stream_without_a_query_raises(devices):
    """The device's limits are not assumed for a stream that may hold fewer
    SMs, on a measured part either; every call queries again."""

    devices.install(0, B300_LIMITS, stream_readings={})
    for _ in range(4):
        with pytest.raises(RuntimeError, match="stream"):
            stream_limits(0, cluster_sizes=CLUSTER_SIZES[1:])
    with pytest.raises(RuntimeError, match="stream"):
        stream_limits(0)
    # The driver cannot tell either: every call falls back to the one-wave
    # probe, and no cluster size is read behind its failure.
    assert devices.sizes(0, CURRENT_STREAM) == [1] * 5
    assert devices.sm_reads == [(0, CURRENT_STREAM)] * 5
    devices.stream_readings[0] = {1: 64}
    assert stream_limits(0).sm_count == 64


def test_stream_capacity_is_read_from_the_driver_on_every_call(devices):
    """The SM capacity of a stream is the driver's SM resource of the
    stream's context: no probe kernel and no compile lock, also while a
    kernel compiles, and nothing kept, so a stream handle that names a stream
    of another partition later reads that partition."""

    devices.install(0, GB300_LIMITS, stream_readings=PARTITION)
    with aot_cache._kernel_compile():
        assert stream_limits(0).sm_count == 64
        assert indexer_device.stream_sm_count(torch.device("cuda:0")) == 64
    # A stream of a green context reads the green context's SMs.
    devices.green.update({101: 32, 102: 120})
    green_stream = types.SimpleNamespace(cuda_stream=GREEN_STREAM)
    devices.green_streams[0] = 101
    assert stream_limits(0, green_stream).sm_count == 32
    # The stream and its green context are destroyed, and the same handle
    # names a stream of another partition.
    devices.green_streams[0] = 102
    assert stream_limits(0, green_stream).sm_count == 120
    # A green context that holds every SM plans as the whole device.
    devices.green[103] = 152
    devices.green_streams[0] = 103
    limits = stream_limits(0, green_stream)
    assert (limits.sm_count, limits.clusters) == (152, GB300_LIMITS.clusters)
    assert devices.probes == []
    assert devices.sm_reads == [(0, CURRENT_STREAM)] * 2 + [(0, GREEN_STREAM)] * 3


def test_stream_capacity_falls_back_to_the_probe_without_the_driver_resource(devices):
    """A driver that cannot read the SM resource of a stream's context leaves
    the capacity to the one-wave occupancy query: under the compile lock, and
    so not on the thread that compiles a kernel."""

    devices.install(0, B300_LIMITS, stream_readings=PARTITION)
    devices.resources = False
    assert stream_limits(0).sm_count == 64
    assert stream_limits(0, cluster_sizes=(2,)).clusters[2] == 30
    assert devices.sizes(0, CURRENT_STREAM) == [1, 1, 2]
    with aot_cache._kernel_compile():
        with pytest.raises(RuntimeError, match="compiles a kernel"):
            stream_limits(0)
    assert devices.sizes(0, CURRENT_STREAM) == [1, 1, 2]


def test_seeded_record_stands_in_for_the_device(devices):
    # A test on the 152-SM part plans as the 148-SM part by putting that
    # part's record in place of the query.
    devices.install(0, GB300_LIMITS)
    limits_module._records[0] = B300_LIMITS
    assert device_limits(0) is B300_LIMITS
    assert devices.probes == []
    # A stream is read on the stream itself: the record does not stand in.
    assert stream_limits(0).sm_count == 152


def test_sm_count_is_read_without_the_occupancy_query(devices, monkeypatch):
    devices.install(0, GB300_LIMITS)
    devices.install(1, B300_LIMITS)
    devices.current = 1
    monkeypatch.setattr(torch.cuda, "device", lambda _index: pytest.fail("made a device current"))
    # Also while a kernel compiles: no probe, no compile lock.
    with aot_cache._kernel_compile():
        assert device_sm_count(torch.device("cuda:0")) == 152
        assert device_sm_count(torch.device("cuda")) == device_sm_count(1) == 148
    assert not devices.probes and not limits_module._records
    # A kept record answers first, so a seeded record stands in here too.
    limits_module._records[0] = B300_LIMITS
    assert device_sm_count(0) == 148
    devices.install(2, B300_LIMITS)
    devices.attributes[2][driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT] = 0
    with pytest.raises(RuntimeError, match="SM count"):
        device_sm_count(2)


def test_traced_sm_count_is_the_read_of_a_traced_launch(devices, monkeypatch):
    """The key of an artifact whose launch reads the SM count while traced
    names that read: CUDA device 0, once per process, and no kept record."""

    devices.install(0, GB300_LIMITS)
    devices.install(1, B300_LIMITS)
    devices.current = 1
    reads = []

    class TracedRead:
        def __init__(self, *device_id):
            reads.append(device_id)

        def get_device_multiprocessor_count(self):
            return devices.attributes[0][driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT]

    monkeypatch.setattr(limits_module, "_traced_sm_count", None)
    monkeypatch.setattr(limits_module.utils, "HardwareInfo", TracedRead)
    limits_module._records[0] = B300_LIMITS
    assert traced_sm_count() == traced_sm_count() == 152
    assert reads == [()]
    assert device_sm_count(0) == 148


def test_failed_attribute_query_raises_and_keeps_nothing(devices):
    devices.install(0, B300_LIMITS)
    devices.attributes[0][driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT] = 0
    with pytest.raises(RuntimeError, match="MULTIPROCESSOR_COUNT"):
        device_limits(0)
    devices.install(0, B300_LIMITS)
    assert device_limits(0) == B300_LIMITS


def test_indexer_helpers_read_the_current_context(devices, monkeypatch):
    devices.install(1, B300_LIMITS)
    current = {"device": 1}
    monkeypatch.setattr(
        driver,
        "cuCtxGetDevice",
        lambda: (driver.CUresult.CUDA_SUCCESS, current["device"]),
    )
    assert indexer_device.device_capacity() == (148, 74)
    assert _cluster_pairs(torch.device("cuda:1")) == 74
    # The pairs of the current context (its one wave read from the driver),
    # once per device, and nothing of the device's record.
    assert devices.sizes(1, DEFAULT_STREAM) == [2]
    assert devices.sizes(1) == [] and not limits_module._records
    assert indexer_device.stream_sm_count(torch.device("cuda:1")) == 148
    # The SM capacity of a partition's stream is one driver read, like a whole device's.
    devices.install(2, GB300_LIMITS, stream_readings={1: 64, 2: 32})
    assert indexer_device.stream_sm_count(torch.device("cuda:2")) == 64
    assert devices.sizes(1, CURRENT_STREAM) == devices.sizes(2, CURRENT_STREAM) == []
    assert devices.sm_reads[-2:] == [(1, CURRENT_STREAM), (2, CURRENT_STREAM)]
    # A part whose query reads no co-resident pair still launches one pair at a time.
    devices.install(3, PART_64_LIMITS, {**PART_64_LIMITS.clusters, 2: 0})
    current["device"] = 3
    assert indexer_device.device_capacity() == (64, 1)
    # A kernel constructed while it compiles reads the kept values, the ones
    # of its compile key, without a query; a device first read there raises.
    devices.install(4, B300_LIMITS)
    probes = len(devices.probes)
    with aot_cache._kernel_compile():
        assert indexer_device.device_capacity() == (64, 1)
        assert _cluster_pairs(torch.device("cuda:1")) == 74
        with pytest.raises(RuntimeError, match="compiles a kernel"):
            _cluster_pairs(torch.device("cuda:4"))
    assert len(devices.probes) == probes


def test_indexer_helpers_raise_without_a_capacity(devices, monkeypatch):
    """The capacities size compiled grids and join compile keys: a part with
    neither a reading nor a table entry raises and keeps nothing, so a later
    call queries again; a context or a stream that cannot be queried raises."""

    # The pair query fails on a part outside the measured table.
    devices.install(0, UNQUERIED_PART_LIMITS, {1: 140})
    monkeypatch.setattr(driver, "cuCtxGetDevice", lambda: (driver.CUresult.CUDA_SUCCESS, 0))
    with pytest.raises(RuntimeError, match="CTA pairs"):
        indexer_device.device_capacity()
    with pytest.raises(RuntimeError, match="CTA pairs"):
        _cluster_pairs(torch.device("cuda:0"))
    devices.readings[0] = {size: 140 // size for size in CLUSTER_SIZES}
    assert indexer_device.device_capacity() == (140, 70)
    # A measured part whose pair query fails takes its table entry: its
    # context is known to span the device.
    devices.install(1, B300_LIMITS, {1: 148})
    assert _cluster_pairs(torch.device("cuda:1")) == 74
    # Its stream still answers: the stream's own reading is what counts.
    assert indexer_device.stream_sm_count(torch.device("cuda:1")) == 148
    devices.stream_readings[1] = {}
    with pytest.raises(RuntimeError, match="stream"):
        indexer_device.stream_sm_count(torch.device("cuda:1"))


@pytest.mark.parametrize(
    "part, record",
    [
        (GB300_LIMITS, dataclasses.replace(GB300_LIMITS, cluster_sources=(TABLE,) * 4)),
        (UNQUERIED_PART_LIMITS, UNQUERIED_PART_LIMITS),
    ],
    ids=["measured", "outside_the_table"],
)
def test_indexer_capacity_in_a_partition_is_the_partition_reading(devices, monkeypatch, part, record):
    """While a green context is current, that context and its streams hold
    part of the SMs. The indexer bakes the device's SM count and the pair
    count read in that context, on a measured part and on any other; the
    device's record stays the whole device's for the attention plans."""

    devices.install(0, part, PARTITION, PARTITION)
    monkeypatch.setattr(driver, "cuCtxGetDevice", lambda: (driver.CUresult.CUDA_SUCCESS, 0))
    assert indexer_device.device_capacity() == (part.sm_count, 30)
    assert _cluster_pairs(torch.device("cuda:0")) == 30
    assert devices.sizes(0, DEFAULT_STREAM) == [2] and devices.sizes(0) == []
    assert device_limits(0) == record
    assert indexer_device.stream_sm_count(torch.device("cuda:0")) == 64
    # The kernel of that compile key reads the same values while it compiles.
    probes = len(devices.probes)
    with aot_cache._kernel_compile():
        assert indexer_device.device_capacity() == (part.sm_count, 30)
    assert len(devices.probes) == probes


def test_indexer_capacity_is_kept_from_the_first_context(devices):
    """The pair count is read once per device and process, in the context
    that is current then: a process that moves between the whole device and
    a partition keeps its first reading."""

    whole, partitioned, green_stream = (torch.device(f"cuda:{index}") for index in range(3))
    # First on the whole device, then in a partition.
    devices.install(0, GB300_LIMITS)
    assert _cluster_pairs(whole) == 76
    devices.readings[0] = devices.stream_readings[0] = PARTITION
    assert _cluster_pairs(whole) == 76
    assert indexer_device.stream_sm_count(whole) == 64
    # First in a partition, then on the whole device.
    devices.install(1, GB300_LIMITS, PARTITION, PARTITION)
    assert _cluster_pairs(partitioned) == 30
    devices.readings[1] = devices.stream_readings[1] = GB300_LIMITS.clusters
    assert _cluster_pairs(partitioned) == 30
    assert indexer_device.stream_sm_count(partitioned) == 152
    # The indexer left no record of the device in either context: the first
    # attention plan reads the whole device.
    assert not limits_module._records
    assert device_limits(1) == GB300_LIMITS
    # A stream of a green context while the device's own context is current:
    # the pair count is the current context's, the stream capacity the stream's.
    devices.install(2, GB300_LIMITS, stream_readings=PARTITION)
    assert _cluster_pairs(green_stream) == 76
    assert indexer_device.stream_sm_count(green_stream) == 64
    # A record that an attention plan read on the whole device does not stand
    # in for the first indexer, constructed later in a partition.
    devices.install(3, GB300_LIMITS)
    assert device_limits(3) == GB300_LIMITS
    devices.readings[3] = devices.stream_readings[3] = PARTITION
    assert _cluster_pairs(torch.device("cuda:3")) == 30
    assert device_limits(3) == GB300_LIMITS


def test_indexer_capacity_raises_where_a_partition_cannot_be_read(devices):
    """A partition has no measured entry: without its own pair reading the
    indexer raises, on a measured part too, and keeps nothing."""

    # The context holds 64 of the SMs and its pair query fails.
    devices.install(0, GB300_LIMITS, {1: 64}, {1: 64})
    with pytest.raises(RuntimeError, match="CTA pairs"):
        _cluster_pairs(torch.device("cuda:0"))
    devices.readings[0] = PARTITION
    assert _cluster_pairs(torch.device("cuda:0")) == 30
    # The context cannot be queried at all, so it may be a partition: the
    # whole device's measured count is not assumed for the indexer. The
    # attention plans, which assume the whole device, take it.
    devices.install(1, GB300_LIMITS, {}, {})
    with pytest.raises(RuntimeError, match="SM capacity"):
        _cluster_pairs(torch.device("cuda:1"))
    assert device_limits(1).clusters == GB300_LIMITS.clusters
    devices.readings[1] = PARTITION
    assert _cluster_pairs(torch.device("cuda:1")) == 30


# More reads than the device's record repeats a failed probe.
_SPENT_PROBES = limits_module._MAX_PROBE_RETRIES + 2
# What the occupancy query reads on the whole 140-SM part outside the table.
_WHOLE_140 = {size: 140 // size for size in CLUSTER_SIZES}


def test_indexer_capacity_needs_no_probe_of_the_device_record(devices):
    """A part outside the measured table has no source for its pair count but
    the query. The device's record spent its repetitions inside a partition
    (attention plans there) and stays without clusters; the first indexer,
    constructed later on the whole device, still reads its pairs."""

    devices.install(0, UNQUERIED_PART_LIMITS, PARTITION, PARTITION)
    for _ in range(_SPENT_PROBES):
        assert device_limits(0) == UNQUERIED_PART_LIMITS
    devices.readings[0] = devices.stream_readings[0] = _WHOLE_140
    assert device_limits(0) == UNQUERIED_PART_LIMITS
    assert _cluster_pairs(torch.device("cuda:0")) == 70


def test_indexer_capacity_queries_until_the_pair_query_answers(devices):
    """The pair query of a whole device outside the measured table fails for
    more constructions than the device's record repeats a probe, then
    answers: every construction queried, and the first answer is kept."""

    devices.install(0, UNQUERIED_PART_LIMITS, {1: 140})
    for _ in range(_SPENT_PROBES):
        with pytest.raises(RuntimeError, match="CTA pairs"):
            _cluster_pairs(torch.device("cuda:0"))
    devices.readings[0] = _WHOLE_140
    assert _cluster_pairs(torch.device("cuda:0")) == 70
    assert _cluster_pairs(torch.device("cuda:0")) == 70
    assert devices.sizes(0, DEFAULT_STREAM) == [2] * (_SPENT_PROBES + 1)


# A measured part and a part outside the measured table.
_ANY_PART = pytest.mark.parametrize("part", [B300_LIMITS, PART_64_LIMITS], ids=["measured", "outside_the_table"])


@_ANY_PART
def test_first_query_of_a_thread_without_a_context_reads_the_device(devices, warnings, part):
    """A thread that has run nothing on a device has no context there, and
    the occupancy query fails without one. A query makes the device's own
    context current first: it reads the device, on a measured part and on
    any other."""

    devices.install(0, part, context=False)
    devices.install(1, part, context=False)
    limits = device_limits(torch.device("cuda:0"))
    assert limits == part and set(limits.provenance.values()) == {QUERY}
    assert device_limits(0) is limits
    # One runtime call for the context, then the one round of probes.
    assert devices.runtime_calls == [0] and devices.sizes(0) == list(CLUSTER_SIZES)
    assert not limits_module._incomplete
    # A stream query likewise.
    assert stream_limits(1, cluster_sizes=CLUSTER_SIZES[1:]) == part
    assert devices.runtime_calls == [0, 1] and devices.sizes(1, CURRENT_STREAM) == list(CLUSTER_SIZES[1:])
    assert not warnings()


@_ANY_PART
def test_query_without_a_context_keeps_nothing(devices, warnings, part):
    """A query probes only with a live context current. Where none can be
    made current it raises before its first probe: it stores no record and
    spends no repetition of a failed probe, so the first call that has a
    context reads the device, however many calls came before it. A context
    destroyed while it is current (a green context dropped while current)
    stays current, and the call that would make one current fails on it."""

    devices.install(0, part, context=False)
    devices.install(1, part)
    devices.destroyed.add(1)
    devices.context_available = False
    for _ in range(_SPENT_PROBES):
        for index in (0, 1):
            with pytest.raises(RuntimeError, match="context"):
                device_limits(index)
            with pytest.raises(RuntimeError, match="context"):
                stream_limits(index)
    assert not devices.probes and not devices.sm_reads
    assert not limits_module._records and not limits_module._incomplete
    devices.context_available = True
    devices.destroyed.clear()
    for index in (0, 1):
        limits = device_limits(index)
        assert limits == part and set(limits.provenance.values()) == {QUERY}
        assert stream_limits(index, cluster_sizes=CLUSTER_SIZES[1:]) == part
    assert not warnings()


def test_repeated_probe_without_a_context_spends_no_repetition(devices):
    """The probes that a kept record has left are repeated on a thread that
    has no context as on any other. Where none can be made current the call
    raises, and the record and its repetitions stay as they are."""

    devices.install(0, B300_LIMITS, {1: 148, 2: 74})
    kept = device_limits(0)
    assert kept.provenance == {1: QUERY, 2: QUERY, 4: TABLE, 8: TABLE}
    # The next calls come from a thread that has no context on the device.
    devices.contexts.discard(0)
    devices.context_available = False
    for _ in range(_SPENT_PROBES):
        with pytest.raises(RuntimeError, match="context"):
            device_limits(0)
    assert limits_module._records[0] is kept and devices.sizes(0) == list(CLUSTER_SIZES)
    # With a context, both repetitions are still there to complete the record.
    devices.context_available = True
    devices.readings[0] = {1: 148, 4: 33}
    assert device_limits(0).provenance == {1: QUERY, 2: QUERY, 4: QUERY, 8: TABLE}
    devices.readings[0] = B300_LIMITS.clusters
    assert device_limits(0) == B300_LIMITS
    assert devices.sizes(0) == [*CLUSTER_SIZES, 1, 4, 8, 1, 8]


def test_thread_with_a_context_keeps_it(devices):
    """A thread that has a context issues no runtime call for one: the
    queries read the context it has, the device's own or a green context."""

    devices.install(0, B300_LIMITS)
    devices.install(1, GB300_LIMITS, PARTITION, PARTITION)
    assert device_limits(0) == stream_limits(0, cluster_sizes=CLUSTER_SIZES[1:]) == B300_LIMITS
    assert _cluster_pairs(torch.device("cuda:0")) == 74
    # A green context is current on the other device.
    assert set(device_limits(1).provenance.values()) == {TABLE}
    assert indexer_device.stream_sm_count(torch.device("cuda:1")) == 64
    assert not devices.runtime_calls


def test_compiling_thread_makes_no_context_current(devices):
    """The thread that compiles a kernel issues no query, so it makes no
    context current either: it reads kept records, and a device that has
    none raises. Nor does a call that finds the compile lock taken, or a
    read of the SM count."""

    devices.install(0, B300_LIMITS, {1: 148, 2: 74})
    devices.install(1, B300_LIMITS, context=False)
    kept = device_limits(0)
    # The next calls come from a thread that has no context on either device.
    devices.contexts.discard(0)
    probes = len(devices.probes)
    with aot_cache._kernel_compile():
        assert device_limits(0) is kept
        for query in (device_limits, stream_limits):
            with pytest.raises(RuntimeError, match="compiles a kernel"):
                query(1)
        with pytest.raises(RuntimeError, match="compiles a kernel"):
            _cluster_pairs(torch.device("cuda:1"))
        assert device_sm_count(1) == 148
    with aot_cache._COMPILE_LOCK:
        assert device_limits(0) is kept
    assert not devices.runtime_calls and not devices.contexts
    assert len(devices.probes) == probes


def test_indexer_reads_of_a_thread_without_a_context(devices):
    """The indexer's reads are stream queries: on a thread that has no
    context yet they read the device's own, on a measured part and on any
    other. Where none can be made current they raise and keep nothing."""

    devices.install(0, B300_LIMITS, context=False)
    devices.install(1, PART_64_LIMITS, context=False)
    devices.install(2, GB300_LIMITS, context=False)
    assert _cluster_pairs(torch.device("cuda:0")) == 74
    assert _cluster_pairs(torch.device("cuda:1")) == 32
    assert devices.sizes(0, DEFAULT_STREAM) == devices.sizes(1, DEFAULT_STREAM) == [2]
    assert indexer_device.stream_sm_count(torch.device("cuda:2")) == 152
    assert devices.runtime_calls == [0, 1, 2]
    devices.install(3, PART_64_LIMITS, context=False)
    devices.context_available = False
    for _ in range(_SPENT_PROBES):
        with pytest.raises(RuntimeError, match="context"):
            _cluster_pairs(torch.device("cuda:3"))
        with pytest.raises(RuntimeError, match="context"):
            indexer_device.stream_sm_count(torch.device("cuda:3"))
    assert devices.sizes(3, DEFAULT_STREAM) == devices.sizes(3, CURRENT_STREAM) == []
    devices.context_available = True
    assert _cluster_pairs(torch.device("cuda:3")) == 32
    assert indexer_device.stream_sm_count(torch.device("cuda:3")) == 64


def test_indexer_capacity_without_a_context_is_the_selected_device(devices):
    """``device_capacity`` names no device: it reads the current context's.
    A thread that has no context yet reads the device it has selected, whose
    own context the read makes current. While it compiles a kernel it takes
    the kept values of that device and makes no context current."""

    devices.install(1, B300_LIMITS, context=False)
    devices.install(2, PART_64_LIMITS, context=False)
    devices.current = 1
    assert indexer_device.device_capacity() == (148, 74)
    assert devices.runtime_calls == [1] and devices.sizes(1, DEFAULT_STREAM) == [2]
    # The next calls come from a thread that has no context on either device.
    devices.contexts.discard(1)
    with aot_cache._kernel_compile():
        assert indexer_device.device_capacity() == (148, 74)
        devices.current = 2
        with pytest.raises(RuntimeError, match="compiles a kernel"):
            indexer_device.device_capacity()
    assert devices.runtime_calls == [1] and not devices.contexts
    assert indexer_device.device_capacity() == (64, 32)
    assert devices.runtime_calls == [1, 2]


class _PassesForCuda(torch.Tensor):
    """A host tensor that passes the indexer wrapper's CUDA argument check."""

    is_cuda = True


def test_indexer_plan_queries_its_stream_once(monkeypatch):
    """Every row window of a Q4KV4 plan takes the plan's one stream-capacity
    query; an in-place replan and a Q8KV4 plan issue none."""

    from inference.msa_v2.indexer import interface as indexer_interface
    from inference.msa_v2.indexer._runtime import kv_block_stride

    queries, planned = [], []

    class Window:
        def __init__(self, device, **options):
            pass

        def plan(self, cu_seqlens_q, seq_lens, page_table, **options):
            planned.append((options["row_window"], options["stream_sms"]))

        def refresh(self):
            pass

    monkeypatch.setattr(indexer_interface, "PagedIndexer", Window)
    monkeypatch.setattr(indexer_interface, "stream_sm_count", lambda device: queries.append(device) or 148)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    max_kv_len = 70000
    cu_seqlens_q = torch.tensor([0, 1, 4, 134, 150], dtype=torch.int32)
    seq_lens = torch.tensor([3000, 9000, 70000, 20000], dtype=torch.int32).as_subclass(_PassesForCuda)
    page_table = torch.zeros((4, -(-max_kv_len // 128)), dtype=torch.int32).as_subclass(_PassesForCuda)
    # A score budget of 64 rows: several row windows.
    step = dict(max_kv_len=max_kv_len, max_score_bytes=64 * kv_block_stride(max_kv_len) * 4)
    wrapper = indexer_interface.BatchIndexerWithPagedKVCacheWrapper(kv_format="q4kv4")
    wrapper.plan(cu_seqlens_q, seq_lens, page_table, **step)
    assert len(planned) > 1 and {stream_sms for _, stream_sms in planned} == {148}
    assert len(queries) == 1
    wrapper.plan(cu_seqlens_q, seq_lens, page_table, **step)
    assert len(queries) == 1
    planned.clear()
    indexer_interface.BatchIndexerWithPagedKVCacheWrapper().plan(cu_seqlens_q, seq_lens, page_table, **step)
    assert len(planned) > 1 and {stream_sms for _, stream_sms in planned} == {None}
    assert len(queries) == 1


# Modules that read the SM count or the occupancy query themselves, and why
# they may until they take the value from their caller.
DIRECT_READS = {
    "common/tile_scheduler.py": "reads the SM count while its launch is traced",
    "attention/q8kv8/gqa128/prefill.py": "reads the SM count while its launch is traced",
    "indexer/common/topk.py": "the selector reads its device's capacities when it is constructed",
}
_DIRECT_READ_NAMES = {"HardwareInfo", "multi_processor_count", "CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT"}


def _names(source: str) -> set:
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.name.rpartition(".")[2] for alias in node.names)
    return names


def test_only_listed_modules_read_the_device_themselves():
    reading = {
        path.relative_to(SOURCE_ROOT).as_posix()
        for path in SOURCE_ROOT.rglob("*.py")
        if _DIRECT_READ_NAMES & _names(path.read_text())
    }
    reading.discard("common/device_limits.py")
    unlisted = sorted(reading - set(DIRECT_READS))
    assert not unlisted, (
        f"{unlisted} read the SM count or the occupancy query themselves: "
        "take them from inference.msa_v2.common.device_limits"
    )
    converted = sorted(set(DIRECT_READS) - reading)
    assert not converted, f"{converted} no longer read the device themselves: drop them from DIRECT_READS"
