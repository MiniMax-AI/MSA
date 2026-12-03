"""SM-to-domain table: agreement with an independent measurement, caching and ownership of the returned tensor."""

from __future__ import annotations

import pytest
import torch

from ops.common import jit, locality
from tests.training.ops.common.reference import IndependentSmProbe

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("bounded_test")]


def _driver_sms_per_domain(device: torch.device) -> int:
    """SMs per locality domain as the driver reports them, queried independently through cuda-python."""
    try:
        from cuda.bindings import driver

        attribute = driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_MULTIPROCESSOR_COUNT
    except (ImportError, AttributeError):
        pytest.skip("cuda-python does not declare the locality-domain device attributes")
    (status,) = driver.cuInit(0)
    assert status == driver.CUresult.CUDA_SUCCESS
    status, handle = driver.cuDeviceGet(device.index)
    assert status == driver.CUresult.CUDA_SUCCESS
    status, count = driver.cuDeviceGetAttribute(attribute, handle)
    assert status == driver.CUresult.CUDA_SUCCESS
    return count


def test_table_covers_every_sm(domain_device, timed_run) -> None:
    assert locality.domain_count(domain_device) == 2
    table = timed_run("sm_domain_list", lambda: locality.sm_domain_list(domain_device))
    assert locality.locality_domains_supported(domain_device)
    assert isinstance(table, tuple) and len(table) == locality.SM_TABLE_SIZE
    assert set(table) <= {0, 1}
    sm_count = torch.cuda.get_device_properties(domain_device).multi_processor_count
    second = sum(table[:sm_count])
    first = sm_count - second
    assert first > 0 and second > 0, (first, second)
    # SM ids are contiguous on SM100/SM103 parts; ids without an SM read 0.
    assert not any(table[sm_count:])


def test_table_matches_an_independent_measurement(domain_device, timed_run) -> None:
    """Split SMs against green contexts of the driver's split, every SM against per-SM memory latency."""
    table = timed_run("sm_domain_list", lambda: locality.sm_domain_list(domain_device))
    probe = IndependentSmProbe(domain_device)
    device_sms = timed_run("reference SM ids", probe.device_sms)
    sm_count = torch.cuda.get_device_properties(domain_device).multi_processor_count
    assert len(device_sms) == sm_count
    splits = timed_run("reference green-context splits", probe.split_sms)
    split_union = set()
    for domain, (observed, split_count) in enumerate(splits):
        assert len(observed) == split_count, (domain, len(observed), split_count)
        assert observed <= device_sms and not observed & split_union
        split_union |= observed
        wrong = sorted(sm for sm in observed if table[sm] != domain)
        assert not wrong, f"SMs of the domain {domain} split with another table entry: {wrong}"
    latency = timed_run("reference latency walk", lambda: probe.latency_domains(device_sms))
    # The reference latency agrees with the driver's split, so it can judge the SMs outside the split.
    disagreeing = sorted(sm for sm in split_union if latency[sm] != table[sm])
    assert not disagreeing, f"reference latency disagrees with the split for SMs {disagreeing}"
    unattributed = device_sms - split_union
    wrong = sorted(sm for sm in unattributed if table[sm] != latency[sm])
    assert not wrong, f"SMs outside the split assigned against the reference latency: {wrong}"


def test_each_domain_holds_at_least_its_driver_split(domain_device, timed_run) -> None:
    per_domain = _driver_sms_per_domain(domain_device)
    table = timed_run("sm_domain_list", lambda: locality.sm_domain_list(domain_device))
    sm_count = torch.cuda.get_device_properties(domain_device).multi_processor_count
    second = sum(table[:sm_count])
    assert per_domain > 0
    assert sm_count - second >= per_domain and second >= per_domain, (sm_count - second, second, per_domain)


def test_table_is_cached_and_returned_tensors_are_owned_by_the_caller(domain_device, timed_run) -> None:
    table = timed_run("sm_domain_list", lambda: locality.sm_domain_list(domain_device))
    assert locality.sm_domain_list(domain_device) is table
    assert locality.sm_domain_list(domain_device.index) is table
    first, second = timed_run(
        "sm_domain_table", lambda: (locality.sm_domain_table(domain_device), locality.sm_domain_table(domain_device))
    )
    for tensor in (first, second):
        assert tensor.dtype == torch.int32 and tensor.shape == (locality.SM_TABLE_SIZE,)
        assert tensor.device == domain_device
        assert tensor.cpu().tolist() == list(table)
    assert first.data_ptr() != second.data_ptr()
    first.fill_(7)
    assert locality.sm_domain_table(domain_device).cpu().tolist() == list(table)


def test_failed_measurement_is_not_cached(domain_device, monkeypatch, timed_run) -> None:
    arch = jit.target_arch(domain_device)
    extension = locality._extensions[arch]

    class FailingProbe:
        def __getattr__(self, name):
            return getattr(extension, name)

        def probe_sm_domains(self, index):
            raise RuntimeError("injected probe failure")

    monkeypatch.setattr(locality, "_tables", {})
    monkeypatch.setitem(locality._extensions, arch, FailingProbe())
    with pytest.raises(RuntimeError, match="injected probe failure"):
        locality.sm_domain_list(domain_device)
    with pytest.raises(RuntimeError, match="injected probe failure"):
        locality.locality_domains_supported(domain_device)
    monkeypatch.setitem(locality._extensions, arch, extension)
    table = timed_run("sm_domain_list after a failed measurement", lambda: locality.sm_domain_list(domain_device))
    assert set(table) == {0, 1}
    assert locality.locality_domains_supported(domain_device)


@pytest.mark.filterwarnings("ignore:The CUDA Graph is empty")
def test_table_cannot_be_created_during_capture(domain_device, timed_run) -> None:
    timed_run("sm_domain_list", lambda: locality.sm_domain_list(domain_device))
    graph = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="capture"):
        with torch.cuda.graph(graph):
            locality.sm_domain_table(domain_device)


def test_devices_without_two_domains_report_no_domain_information(cuda_device, timed_run) -> None:
    if locality.domain_count(cuda_device) == 2:
        pytest.skip("the device reports two locality domains")
    assert not locality.locality_domains_supported(cuda_device)
    assert locality.sm_domain_list(cuda_device) == (0,) * locality.SM_TABLE_SIZE
    assert not timed_run("sm_domain_table", lambda: locality.sm_domain_table(cuda_device)).any()
    with pytest.raises(RuntimeError, match="two locality domains"):
        locality.DieStripedPool(cuda_device)
    tensor = torch.empty(1 << 20, device=cuda_device)
    assert locality.stripe_info(tensor) is None
    assert locality.row_domains(tensor) == [(0, tensor.shape[0], None)]
