"""Die-striped pool: placement against the driver, routing, nesting, ownership and memory release."""

from __future__ import annotations

import gc
import threading

import pytest
import torch

from ops.common import locality
from tests.training.ops.common.reference import driver_row_domains, stripe_domain

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("bounded_test")]

MiB = 1 << 20
# Slack for driver-side bookkeeping when comparing free device memory before and after a pool's lifetime.
FREE_MEMORY_SLACK = 64 * MiB


def test_pool_placement_matches_the_driver(domain_device, timed_run) -> None:
    rows, columns = 6000, 7168  # 86 MB of BF16: about ten 8 MiB stripes
    pool = locality.DieStripedPool(domain_device)
    assert pool.device == domain_device
    assert pool.stripe_bytes == locality.DEFAULT_STRIPE_BYTES

    def allocate():
        with pool:
            return (
                torch.empty(rows, columns, dtype=torch.bfloat16, device=domain_device),
                torch.empty(16, dtype=torch.float32, device=domain_device),
            )

    tensor, small = timed_run("die-striped allocation", allocate)
    info = locality.stripe_info(tensor)
    assert info is not None and info.stripe_bytes == pool.stripe_bytes and info.start_domain in (0, 1)
    assert locality.stripe_info(small) is not None

    runs = locality.row_domains(tensor)
    assert runs[0][0] == 0 and runs[-1][1] == rows and len(runs) >= 8
    assert all(a[1] == b[0] and a[2] != b[2] for a, b in zip(runs, runs[1:]))
    row_bytes = columns * tensor.element_size()
    for lo, hi, domain in runs:
        for row in {lo, (lo + hi) // 2, hi - 1}:
            address = tensor.data_ptr() + row * row_bytes
            assert locality.pointer_domain(tensor, row * row_bytes) == domain
            assert stripe_domain(info, address) == domain
    for lo, hi, _ in runs[1:-1]:
        assert abs((hi - lo) - info.stripe_bytes / row_bytes) <= 1

    # Every stripe the tensor touches: its first and last byte inside the tensor are on the stripe's domain.
    begin, end = tensor.data_ptr(), tensor.data_ptr() + tensor.nbytes
    stripe = (begin - info.base) // info.stripe_bytes
    while info.base + stripe * info.stripe_bytes < end:
        first = max(begin, info.base + stripe * info.stripe_bytes)
        last = min(end, info.base + (stripe + 1) * info.stripe_bytes) - 1
        expected = (stripe + info.start_domain) & 1
        assert locality.pointer_domain(tensor, first - begin) == expected
        assert locality.pointer_domain(tensor, last - begin) == expected
        stripe += 1

    values = torch.arange(rows * columns, device=domain_device).view(rows, columns) % 251
    tensor.copy_(values)
    assert torch.equal(tensor.float(), values.float())
    segments, nbytes = pool.stats()
    assert segments >= 2 and nbytes >= tensor.nbytes + small.nbytes
    del tensor, small
    pool.close()


def test_stripe_is_rounded_to_the_allocation_granularity(domain_device) -> None:
    granular = locality.DieStripedPool(domain_device, stripe_bytes=1)
    granularity = granular.stripe_bytes
    assert granularity > 1 and locality.DEFAULT_STRIPE_BYTES % granularity == 0
    rounded = locality.DieStripedPool(domain_device, stripe_bytes=granularity + 1)
    assert rounded.stripe_bytes == 2 * granularity
    with rounded:
        tensor = torch.empty(9 * granularity, dtype=torch.uint8, device=domain_device)
    info = locality.stripe_info(tensor)
    assert info is not None and info.stripe_bytes == rounded.stripe_bytes
    for offset in range(0, tensor.nbytes, granularity):
        assert locality.pointer_domain(tensor, offset) == stripe_domain(info, tensor.data_ptr() + offset)
    del tensor
    granular.close()
    rounded.close()


def test_start_domain_alternates_between_segments(domain_device) -> None:
    pool = locality.DieStripedPool(domain_device)
    with pool:
        tensors = [torch.empty(64 * MiB, dtype=torch.uint8, device=domain_device) for _ in range(4)]
    infos = [locality.stripe_info(tensor) for tensor in tensors]
    assert len({info.base for info in infos}) == 4
    assert [info.start_domain for info in infos] == [0, 1, 0, 1]
    for tensor, info in zip(tensors, infos):
        assert locality.pointer_domain(tensor, 0) == stripe_domain(info, tensor.data_ptr())
    del tensors
    pool.close()


def test_other_threads_and_autograd_allocate_from_the_active_pool(domain_device) -> None:
    pool = locality.DieStripedPool(domain_device)
    allocated = {}

    def allocate() -> None:
        allocated["tensor"] = torch.empty(4 * MiB, dtype=torch.uint8, device=domain_device)

    with pool:
        worker = threading.Thread(target=allocate)
        worker.start()
        worker.join()
        x = torch.randn(4096, 1024, device=domain_device, requires_grad=True)
        weight = torch.randn(1024, 1024, device=domain_device)
        (x @ weight).square().sum().backward()
    assert locality.stripe_info(allocated["tensor"]) is not None
    assert locality.stripe_info(x) is not None
    assert x.grad is not None and locality.stripe_info(x.grad) is not None
    expected = 2 * ((x.detach() @ weight) @ weight.t())
    torch.testing.assert_close(x.grad, expected, rtol=1e-3, atol=1e-2)
    del allocated, x, weight, expected
    pool.close()


def test_graph_capture_inside_the_pool_allocates_from_the_graph_pool(domain_device) -> None:
    pool = locality.DieStripedPool(domain_device)
    with pool:
        static = torch.zeros(1 << 20, device=domain_device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = static * 2 + 1
        assert locality.stripe_info(static) is not None
        assert locality.stripe_info(output) is None
        source = torch.arange(1 << 20, device=domain_device, dtype=torch.float32)
        static.copy_(source)
        graph.replay()
        torch.testing.assert_close(output, source * 2 + 1, rtol=0, atol=0)
    static.copy_(-source)
    graph.replay()
    torch.testing.assert_close(output, -source * 2 + 1, rtol=0, atol=0)
    del graph, output, static, source
    pool.close()


def test_ordinary_and_other_pool_memory_carry_no_placement(domain_device) -> None:
    rows, columns = 512, 4096
    ordinary = torch.empty(rows, columns, dtype=torch.bfloat16, device=domain_device)
    plain_pool = torch.cuda.MemPool()
    with torch.cuda.use_mem_pool(plain_pool):
        pooled = torch.empty(rows, columns, dtype=torch.bfloat16, device=domain_device)
    pool = locality.DieStripedPool(domain_device)
    with pool:
        striped = torch.empty(rows, columns, dtype=torch.bfloat16, device=domain_device)
    after = torch.empty(rows, columns, dtype=torch.bfloat16, device=domain_device)
    host = torch.empty(rows, columns, dtype=torch.bfloat16)
    for tensor in (ordinary, pooled, after, host):
        assert locality.stripe_info(tensor) is None
        assert locality.row_domains(tensor) == [(0, rows, None)]
    assert locality.stripe_info(striped) is not None
    empty = torch.empty(0, columns, device=domain_device)
    assert locality.row_domains(empty) == [(0, 0, None)]
    del striped, pooled
    pool.close()


def test_nesting_is_rejected_and_ownership_is_per_pool(domain_device) -> None:
    first = locality.DieStripedPool(domain_device)
    second = locality.DieStripedPool(domain_device, stripe_bytes=2 * MiB)
    with first:
        with pytest.raises(RuntimeError, match="already active"):
            first.__enter__()
        with pytest.raises(RuntimeError, match="already active"):
            second.__enter__()
        with pytest.raises(RuntimeError, match="with block"):
            first.close()
        # The outer pool still serves the block after the rejected entries.
        kept = torch.empty(16 * MiB, dtype=torch.uint8, device=domain_device)
    assert locality.stripe_info(kept).stripe_bytes == first.stripe_bytes
    assert first.stats()[0] >= 1 and second.stats() == (0, 0)
    with second:
        other = torch.empty(16 * MiB, dtype=torch.uint8, device=domain_device)
    assert locality.stripe_info(other).stripe_bytes == second.stripe_bytes == 2 * MiB
    assert second.stats()[0] >= 1
    # Sequential blocks of one pool are allowed.
    with first:
        again = torch.empty(16 * MiB, dtype=torch.uint8, device=domain_device)
    assert locality.stripe_info(again) is not None
    del kept, other, again
    first.close()
    first.close()
    assert first.closed and not second.closed
    with pytest.raises(RuntimeError, match="closed"):
        first.__enter__()
    second.close()


def test_memory_is_released_with_the_owner(domain_device) -> None:
    locality.DieStripedPool(domain_device).close()  # extension, context and allocator set up before the baseline
    torch.cuda.synchronize(domain_device)
    baseline = torch.cuda.mem_get_info(domain_device)[0]

    pool = locality.DieStripedPool(domain_device)
    with pool:
        tensors = [torch.empty(size, dtype=torch.uint8, device=domain_device) for size in (256 * MiB, 3 * MiB, 7)]
    assert pool.stats()[1] >= 259 * MiB
    assert torch.cuda.mem_get_info(domain_device)[0] <= baseline - 256 * MiB
    del tensors
    pool.close()
    assert pool.stats() == (0, 0)
    assert torch.cuda.mem_get_info(domain_device)[0] >= baseline - FREE_MEMORY_SLACK

    # Garbage collection of the owner releases its segments as well.
    collected = locality.DieStripedPool(domain_device)
    with collected:
        tensor = torch.empty(256 * MiB, dtype=torch.uint8, device=domain_device)
    del tensor, collected
    gc.collect()
    assert torch.cuda.mem_get_info(domain_device)[0] >= baseline - FREE_MEMORY_SLACK


def test_tensors_outliving_the_pool_stay_valid(domain_device) -> None:
    pool = locality.DieStripedPool(domain_device)
    with pool:
        tensor = torch.arange(32 * MiB // 4, dtype=torch.int32, device=domain_device)
    pool.close()
    info = locality.stripe_info(tensor)
    assert info is not None
    assert locality.pointer_domain(tensor, 0) == stripe_domain(info, tensor.data_ptr())
    assert pool.stats()[0] == 1 and pool.stats()[1] >= tensor.nbytes
    tensor.add_(1)
    assert torch.equal(tensor.cpu(), torch.arange(1, 32 * MiB // 4 + 1, dtype=torch.int32))
    del tensor
    torch.cuda.empty_cache()
    assert pool.stats() == (0, 0)


def test_pool_memory_is_reused_across_repeated_shapes(domain_device) -> None:
    sizes = (3 * MiB, 17 * MiB, 1024, 64 * MiB, 5 * MiB + 3, 129 * MiB, 12)
    pool = locality.DieStripedPool(domain_device)
    footprints = []
    for _ in range(3):
        with pool:
            tensors = [torch.ones(size, dtype=torch.uint8, device=domain_device) for size in sizes]
        assert all(locality.stripe_info(tensor) is not None for tensor in tensors)
        del tensors
        footprints.append(pool.stats())
    assert footprints[0] == footprints[1] == footprints[2]
    pool.close()


def test_invalid_arguments_are_rejected(cuda_device) -> None:
    for stripe in (0, -1, locality.MAX_STRIPE_BYTES + 1):
        with pytest.raises(ValueError, match="stripe_bytes"):
            locality.DieStripedPool(cuda_device, stripe_bytes=stripe)
    for stripe in (1.5, True, "8"):
        with pytest.raises(TypeError, match="stripe_bytes"):
            locality.DieStripedPool(cuda_device, stripe_bytes=stripe)
    with pytest.raises(ValueError, match="CUDA device"):
        locality.DieStripedPool("cpu")
    with pytest.raises(TypeError, match="device"):
        locality.domain_count(1.0)
    count = torch.cuda.device_count()
    for device in (count, -1, 99, f"cuda:{count}", torch.device("cuda", count)):
        with pytest.raises(ValueError, match="outside"):
            locality.domain_count(device)
    with pytest.raises(ValueError, match="device"):
        locality.domain_count("cuda:-1")
    for function in (locality.sm_domain_list, locality.sm_domain_table, locality.locality_domains_supported):
        with pytest.raises(ValueError, match="outside"):
            function(count)
    with pytest.raises(ValueError, match="outside"):
        locality.DieStripedPool(count)
    tensor = torch.empty(4, 8, dtype=torch.float16, device=cuda_device)
    with pytest.raises(ValueError, match="CUDA tensor"):
        locality.pointer_domain(tensor.cpu())
    for offset in (-1, tensor.nbytes):
        with pytest.raises(ValueError, match="byte_offset"):
            locality.pointer_domain(tensor, offset)
    with pytest.raises(TypeError, match="byte_offset"):
        locality.pointer_domain(tensor, 1.0)
    with pytest.raises(ValueError, match="byte_offset"):
        locality.pointer_domain(torch.empty(0, device=cuda_device))
    with pytest.raises(ValueError, match="dimension"):
        locality.row_domains(torch.zeros((), device=cuda_device))
    with pytest.raises(TypeError, match="torch.Tensor"):
        locality.stripe_info(tensor.data_ptr())
    with pytest.raises(TypeError, match="torch.Tensor"):
        locality.row_domains([1, 2])


def test_row_runs_follow_the_driver_on_striped_rows(domain_device) -> None:
    """A compact end-to-end check of row_domains against the driver; test_row_domains.py covers the layouts."""
    pool = locality.DieStripedPool(domain_device)
    with pool:
        tensor = torch.empty(3000, 7168, dtype=torch.bfloat16, device=domain_device)
    assert locality.row_domains(tensor) == driver_row_domains(tensor)
    del tensor
    pool.close()


def test_pools_and_tables_are_per_device(domain_device, timed_run) -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two CUDA devices")
    devices = [domain_device, torch.device("cuda", (domain_device.index + 1) % torch.cuda.device_count())]
    if locality.domain_count(devices[1]) != 2:
        pytest.skip(f"{devices[1]} does not report two locality domains")
    tables = [timed_run(f"sm_domain_list {device}", lambda: locality.sm_domain_list(device)) for device in devices]
    assert all(set(table) <= {0, 1} and any(table) for table in tables)
    pools = [locality.DieStripedPool(device) for device in devices]
    with pools[0], pools[1]:
        tensors = [torch.empty(64 * MiB, dtype=torch.uint8, device=device) for device in devices]
    with pools[0]:
        unrouted = torch.empty(64 * MiB, dtype=torch.uint8, device=devices[1])
    assert locality.stripe_info(unrouted) is None
    for index, pool in enumerate(pools):
        info = locality.stripe_info(tensors[index])
        assert info is not None and info.stripe_bytes == pool.stripe_bytes
        for offset in range(0, tensors[index].nbytes, pool.stripe_bytes):
            expected = stripe_domain(info, tensors[index].data_ptr() + offset)
            assert locality.pointer_domain(tensors[index], offset) == expected
        assert pool.stats()[0] == 1
    del tensors, unrouted
    for pool in pools:
        pool.close()
        assert pool.stats() == (0, 0)


def _set_allocator_settings(settings: str) -> None:
    setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None)
    (setter or torch.cuda.memory._set_allocator_settings)(settings)


def test_pools_refuse_an_allocator_that_releases_its_lock(domain_device) -> None:
    pool = locality.DieStripedPool(domain_device)
    _set_allocator_settings("release_lock_on_cudamalloc:True")
    try:
        with pytest.raises(RuntimeError, match="release_lock_on_cudamalloc"):
            locality.DieStripedPool(domain_device)
        with pytest.raises(RuntimeError, match="release_lock_on_cudamalloc"):
            pool.__enter__()
    finally:
        _set_allocator_settings("release_lock_on_cudamalloc:False")
    with pool:
        tensor = torch.empty(4 * MiB, dtype=torch.uint8, device=domain_device)
    assert locality.stripe_info(tensor) is not None
    del tensor
    pool.close()
