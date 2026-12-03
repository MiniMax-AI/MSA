"""Die-queue planners: every chunk / row lies in exactly one ticket of the domain that holds it; grid sizing;
self-resetting claim counters on the GPU."""

from __future__ import annotations

import random

import pytest
import torch

from ops.common import die_queue, locality

KiB, MiB = 1 << 10, 1 << 20


class _FakeTensor:
    """The attributes the planners read from a tensor."""

    def __init__(self, data_ptr: int, shape: tuple[int, ...], element_size: int):
        self._ptr, self.shape, self._element_size = data_ptr, shape, element_size

    def data_ptr(self) -> int:
        return self._ptr

    def element_size(self) -> int:
        return self._element_size

    def numel(self) -> int:
        count = 1
        for extent in self.shape:
            count *= extent
        return count

    def stride(self, dim: int) -> int:
        stride = 1
        for extent in self.shape[dim + 1:]:
            stride *= extent
        return stride


def _with_placement(monkeypatch, placements: dict[int, locality.StripeInfo]) -> None:
    monkeypatch.setattr(locality, "stripe_info", lambda t: placements.get(t.data_ptr()))


def _domain(info: locality.StripeInfo, address: int) -> int:
    return (((address - info.base) // info.stripe_bytes) + info.start_domain) & 1


def _chunk_elements(queues: die_queue.ChunkQueues, domain: int, ticket: int, element_size: int, numel: int):
    """Element range of a ticket, from the documented chunk mapping of ChunkQueues."""
    first = queues.first_stripe_0 if domain == 0 else queues.first_stripe_1
    position = ticket + (queues.skip_0 if domain == 0 else queues.skip_1)
    per_stripe = queues.chunks_per_stripe
    chunk = (first + 2 * (position // per_stripe)) * per_stripe + position % per_stripe
    chunk_elems = die_queue.CHUNK_BYTES // element_size
    lo = max(chunk * chunk_elems - queues.offset_elems, 0)
    hi = min((chunk + 1) * chunk_elems - queues.offset_elems, numel)
    return lo, max(lo, hi)


def _ticket_rows(queues: die_queue.RowQueues, domain: int, ticket: int, rows: int):
    """Row range of a ticket, from the documented row mapping of RowQueues."""
    first = queues.first_stripe_0 if domain == 0 else queues.first_stripe_1
    stripe = first + 2 * (ticket // queues.tickets_per_stripe)

    def first_row_at(offset: int) -> int:
        return 0 if offset <= 0 else min(-(-offset // queues.row_bytes), rows)

    begin = first_row_at(stripe * queues.stripe_bytes - queues.offset_bytes)
    end = first_row_at((stripe + 1) * queues.stripe_bytes - queues.offset_bytes)
    r0 = min(begin + (ticket % queues.tickets_per_stripe) * die_queue.ROWS_PER_TICKET, end)
    return r0, min(r0 + die_queue.ROWS_PER_TICKET, end)


def _random_layouts(seed: int, count: int):
    rng = random.Random(seed)
    for _ in range(count):
        stripe = rng.choice((64 * KiB, 2 * MiB, 8 * MiB, 6 * MiB))
        base = rng.randrange(1, 1 << 20) * (2 * MiB)
        offset = rng.randrange(0, 4 * stripe // 16) * 16
        yield locality.StripeInfo(base, stripe, rng.randrange(2)), base + offset


def test_chunk_queues_cover_each_element_once_on_its_domain(monkeypatch) -> None:
    rng = random.Random(1)
    for info, address in _random_layouts(2, 150):
        element_size = rng.choice((2, 4))
        numel = rng.choice((16, 4096, 32768, rng.randrange(1, 1 << 21) * 16))
        tensor = _FakeTensor(address, (numel,), element_size)
        _with_placement(monkeypatch, {address: info})
        queues = die_queue.plan_chunk_queues(tensor)
        assert queues.striped
        covered = []
        for domain, tickets in ((0, queues.tickets_0), (1, queues.tickets_1)):
            for ticket in range(tickets):
                lo, hi = _chunk_elements(queues, domain, ticket, element_size, numel)
                # The first and last ticket of each queue hold tensor elements: no empty tickets at the ends.
                if ticket in (0, tickets - 1):
                    assert lo < hi, (domain, ticket, tickets)
                if lo == hi:
                    continue
                assert (lo * element_size) % 16 == 0 and ((hi * element_size) % 16 == 0 or hi == numel)
                assert _domain(info, address + lo * element_size) == domain
                assert _domain(info, address + hi * element_size - 1) == domain
                covered.append((lo, hi))
        covered.sort()
        assert covered[0][0] == 0 and covered[-1][1] == numel
        assert all(a[1] == b[0] for a, b in zip(covered, covered[1:]))


def test_chunk_queues_without_placement_form_one_queue(monkeypatch) -> None:
    _with_placement(monkeypatch, {})
    for numel, element_size in ((16, 2), (32768, 2), (32769 * 16, 4), (12288 * 7168, 2)):
        tensor = _FakeTensor(1 << 30, (numel,), element_size)
        queues = die_queue.plan_chunk_queues(tensor)
        chunks = -(-numel * element_size // die_queue.CHUNK_BYTES)
        assert not queues.striped and queues.tickets_0 == chunks and queues.tickets_1 == 0
        ranges = [_chunk_elements(queues, 0, t, element_size, numel) for t in range(queues.tickets_0)]
        assert ranges[0][0] == 0 and ranges[-1][1] == numel
        assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))


def test_chunk_queues_need_whole_chunks_per_stripe_and_vector_aligned_starts(monkeypatch) -> None:
    info = locality.StripeInfo(1 << 30, 3 * die_queue.CHUNK_BYTES + 512, 0)
    tensor = _FakeTensor((1 << 30) + 4096, (4096,), 2)
    _with_placement(monkeypatch, {tensor.data_ptr(): info})
    assert not die_queue.plan_chunk_queues(tensor).striped
    info = locality.StripeInfo(1 << 30, 2 * MiB, 0)
    for offset, element_size in ((16, 2), (48, 4)):
        tensor = _FakeTensor((1 << 30) + offset, (4096,), element_size)
        _with_placement(monkeypatch, {tensor.data_ptr(): info})
        assert die_queue.plan_chunk_queues(tensor).offset_elems * element_size == offset
    tensor = _FakeTensor((1 << 30) + 8, (4096,), 2)
    _with_placement(monkeypatch, {tensor.data_ptr(): info})
    with pytest.raises(ValueError, match="16-byte aligned"):
        die_queue.plan_chunk_queues(tensor)


def test_row_queues_cover_each_row_once_on_the_domain_of_its_first_byte(monkeypatch) -> None:
    rng = random.Random(3)
    for info, address in _random_layouts(4, 150):
        hidden = rng.choice((8, 1024, 5000, 7168, 8192))
        rows = rng.choice((1, 2, 3, 777, rng.randrange(1, 20000)))
        anchor = _FakeTensor(address, (rows, hidden), 2)
        _with_placement(monkeypatch, {address: info})
        queues = die_queue.plan_row_queues(anchor)
        assert queues.striped and queues.row_bytes == hidden * 2
        seen, empty = [], 0
        for domain, tickets in ((0, queues.tickets_0), (1, queues.tickets_1)):
            for ticket in range(tickets):
                r0, r1 = _ticket_rows(queues, domain, ticket, rows)
                assert r1 - r0 <= die_queue.ROWS_PER_TICKET
                empty += r0 == r1
                for row in range(r0, r1):
                    assert _domain(info, address + row * queues.row_bytes) == domain
                    seen.append(row)
        assert sorted(seen) == list(range(rows))
        # Empty tickets: the per-stripe slack plus the unused part of a partially covered first stripe.
        stripes = (address - info.base + rows * queues.row_bytes - 1) // info.stripe_bytes - (
            (address - info.base) // info.stripe_bytes) + 1
        assert empty <= 2 * stripes + queues.tickets_per_stripe, (empty, stripes)


def test_row_queues_anchor_on_the_first_striped_tensor(monkeypatch) -> None:
    info = locality.StripeInfo(1 << 30, 8 * MiB, 1)
    plain = _FakeTensor(1 << 20, (777, 7168), 2)
    striped = _FakeTensor((1 << 30) + 3 * MiB, (777, 7168), 2)
    _with_placement(monkeypatch, {striped.data_ptr(): info})
    queues = die_queue.plan_row_queues(plain, striped)
    assert queues.striped and queues.offset_bytes == 3 * MiB
    _with_placement(monkeypatch, {})
    queues = die_queue.plan_row_queues(plain, striped)
    assert not queues.striped and queues.tickets_0 == 389 and queues.tickets_1 == 0
    rows = [row for t in range(queues.tickets_0) for row in range(*_ticket_rows(queues, 0, t, 777))]
    assert rows == list(range(777))


def test_grid_size_never_exceeds_the_ticket_count() -> None:
    queues = die_queue.ChunkQueues(0, 3, 2, 0, 1, 4, 1, 0, True)
    assert die_queue.grid_size(queues, 592) == 5
    assert die_queue.grid_size(queues, 4) == 4
    assert die_queue.grid_size(die_queue.ChunkQueues(0, 0, 0, 0, 0, 1, 0, 0, False), 592) == 1


@pytest.mark.gpu
@pytest.mark.usefixtures("bounded_test")
def test_workspace_counters_reset_after_every_launch(cuda_device, timed_run) -> None:
    from ops import elementwise, rmsnorm

    workspace = die_queue.DieQueueWorkspace(cuda_device)
    assert workspace.sm_table.dtype == torch.int32 and workspace.sm_table.shape == (die_queue.SM_TABLE_SIZE,)
    norm_workspace = rmsnorm.RMSNormWorkspace(1024, cuda_device)
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(0)
    a = torch.randn(3000, 1024, device=cuda_device, generator=generator).to(torch.bfloat16)
    b = torch.randn(3000, 1024, device=cuda_device, generator=generator).to(torch.bfloat16)
    weight = torch.randn(1024, device=cuda_device, generator=generator).to(torch.bfloat16)
    for _ in range(3):
        out = timed_run("residual add", lambda: elementwise.residual_add(a, b, workspace=workspace))
        assert torch.equal(out, a + b)
        assert not workspace.counters.any()
        z, rstd = timed_run("rmsnorm forward", lambda: rmsnorm.rmsnorm_fwd(a, weight, 1e-6, workspace=norm_workspace))
        timed_run("rmsnorm backward", lambda: rmsnorm.rmsnorm_bwd(b, a, rstd, weight, workspace=norm_workspace))
        assert not norm_workspace.queues.counters.any()


@pytest.mark.gpu
@pytest.mark.usefixtures("bounded_test")
def test_workspace_rejects_malformed_tables(cuda_device) -> None:
    with pytest.raises(ValueError, match="int32 tensor of shape"):
        die_queue.DieQueueWorkspace(cuda_device, sm_table=torch.zeros(128, dtype=torch.int32, device=cuda_device))
    with pytest.raises(ValueError, match="int32 tensor of shape"):
        die_queue.DieQueueWorkspace(cuda_device, sm_table=torch.zeros(256, dtype=torch.int64, device=cuda_device))
    with pytest.raises(ValueError, match="contiguous tensor on"):
        die_queue.DieQueueWorkspace(cuda_device, sm_table=torch.zeros(256, dtype=torch.int32))
    with pytest.raises(ValueError, match="CUDA device"):
        die_queue.DieQueueWorkspace("cpu")
