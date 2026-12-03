"""Q8KV4 decode variant policy: the split tiers follow the device's co-resident
clusters up to the 32-row split-4 cap, and the plans take their split from
their rows and the device record only (host only, no GPU)."""

from __future__ import annotations

import contextlib
import itertools

import pytest
import torch

from inference.msa_v2.attention.q8kv4.gqa128 import interface
from inference.msa_v2.attention.q8kv4.gqa128.compiled_kernels import (
    DECODE_SPLIT4_ROWS,
    DECODE_VARIANTS,
    select_decode_variant,
)
from tests.inference.msa_v2.device_limits_fixtures import (
    FEWER_OCTS_LIMITS,
    FEWER_QUADS_LIMITS,
    MEASURED_LIMITS,
    PART_64_LIMITS,
    SYNTHETIC_LIMITS,
    UNQUERIED_B300_LIMITS,
    UNQUERIED_PART_LIMITS,
)

ALL_LIMITS = {**MEASURED_LIMITS, **SYNTHETIC_LIMITS}
PAGE_TOKENS = 128
# A page table of 1M tokens, as wide as a serving table preallocated for the
# capacity its server plans for.
WIDE_PAGES = (1 << 20) // PAGE_TOKENS

# (variant, first row, last row) of plans of 1..160 query rows.
B300_TIERS = [(804, 1, 2), (802, 3, 4), (8, 5, 8), (402, 9, 16), (4, 17, 32), (2, 33, 74), (1, 75, 160)]
GB300_TIERS = [(804, 1, 2), (802, 3, 4), (8, 5, 8), (402, 9, 16), (4, 17, 32), (2, 33, 76), (1, 77, 160)]


def _tiers(limits, rows=range(1, 161)):
    """[(variant, first row, last row)] of the policy over ``rows``."""

    spans = []
    for total_q in rows:
        variant = select_decode_variant(total_q, limits)
        if spans and spans[-1][0] == variant:
            spans[-1][2] = total_q
        else:
            spans.append([variant, total_q, total_q])
    return [tuple(span) for span in spans]


@pytest.mark.parametrize("part,expected", [("b300", B300_TIERS), ("gb300", GB300_TIERS)])
def test_tiers_of_the_measured_parts(part, expected):
    """One-band split 4 serves at most 32 rows, though the part's 4-CTA
    clusters hold 33 and 36, and split 2 the rows its CTA pairs hold (74 and
    76)."""

    assert _tiers(MEASURED_LIMITS[part]) == expected


@pytest.mark.parametrize(
    "limits,expected",
    [
        # A measured part plans the same with table entries as with readings.
        (UNQUERIED_B300_LIMITS, B300_TIERS),
        # Fewer clusters of one size end its tiers earlier; no plan waits for a second wave.
        (FEWER_QUADS_LIMITS, [(804, 1, 2), (802, 3, 4), (8, 5, 8), (402, 9, 15), (4, 16, 30), (2, 31, 74), (1, 75, 160)]),
        (FEWER_OCTS_LIMITS, [(804, 1, 1), (802, 2, 3), (8, 4, 6), (402, 7, 16), (4, 17, 32), (2, 33, 74), (1, 75, 160)]),
        (PART_64_LIMITS, [(804, 1, 2), (802, 3, 4), (8, 5, 8), (4, 9, 16), (2, 17, 32), (1, 33, 160)]),
        # A part without any cluster count runs the persistent grid only.
        (UNQUERIED_PART_LIMITS, [(1, 1, 160)]),
    ],
    ids=["unqueried_b300", "fewer_quads", "fewer_octs", "part_64", "unqueried_part"],
)
def test_tiers_follow_the_cluster_counts(limits, expected):
    assert _tiers(limits) == expected


@pytest.mark.parametrize("part", ALL_LIMITS)
def test_a_tier_ends_at_the_rows_its_clusters_hold(part):
    limits = ALL_LIMITS[part]
    for variant, (max_splits, head_groups) in DECODE_VARIANTS.items():
        if max_splits == 1:
            continue
        held = limits.clusters[max_splits] // head_groups
        served = [rows for rows in range(1, 401) if select_decode_variant(rows, limits) == variant]
        assert all(rows <= held for rows in served), (variant, served[-1], held)
        # Split 2 has no row cap: it ends exactly there. One-band split 4 ends
        # there or at its cap of DECODE_SPLIT4_ROWS rows, whichever is first.
        if variant == 4:
            held = min(held, DECODE_SPLIT4_ROWS)
        if variant in (4, 2) and held:
            assert select_decode_variant(held, limits) == variant
            assert select_decode_variant(held + 1, limits) != variant


@pytest.mark.parametrize(
    "part,expected",
    [
        # One wave holds 33 (B300) and 36 (GB300) four-CTA clusters: split 4
        # still ends at 32 rows, and the rows past it run split 2.
        ("b300", {32: 4, 33: 2, 34: 2, 36: 2}),
        ("gb300", {32: 4, 33: 2, 34: 2, 36: 2}),
        # One wave of a 64-SM partition holds 16 four-CTA clusters and 32 CTA
        # pairs: split 4 ends at 16 rows, below the cap.
        ("part_64", {16: 4, 17: 2, 32: 2, 33: 1, 34: 1, 36: 1}),
    ],
)
def test_split_4_serves_at_most_32_rows(part, expected):
    limits = ALL_LIMITS[part]
    assert {rows: select_decode_variant(rows, limits) for rows in expected} == expected


class _PassesForCuda(torch.Tensor):
    """A host tensor that passes the plan's CUDA argument checks."""

    is_cuda = True


class _Event:
    """Stand-in for the event a plan records when its metadata is ready."""

    def record(self, stream=None):
        pass


def _host_backend(monkeypatch, part):
    """A Q8KV4 backend that plans on the host as on a measured part ->
    (backend, the arguments of every policy call, the variant of every compile).

    The device record is the part's; the device check, the compiler and the
    CUDA stream and event calls are stand-ins, and host tensors stand in for
    the device's.
    """

    limits = MEASURED_LIMITS[part]
    calls, compiles = [], []

    def policy(*args):
        calls.append(args)
        return select_decode_variant(*args)

    def compile_decode(device, variant, strided_pages):
        compiles.append(variant)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: None)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(interface, "check_device", lambda device: (10, 3))
    monkeypatch.setattr(interface, "device_limits", lambda device: limits)
    monkeypatch.setattr(interface, "device_sm_count", lambda device: limits.sm_count)
    monkeypatch.setattr(interface, "select_decode_variant", policy)
    monkeypatch.setattr(interface, "compile_decode", compile_decode)
    backend = interface._Q8Kv4AttentionBackend(torch.device("cuda", 0))
    backend.device = torch.device("cpu")
    return backend, calls, compiles


def _paged_step(batch, pages, kv_len):
    """Page table ``[batch, pages]`` and final KV lengths of ``batch`` requests
    of ``kv_len`` tokens; the page IDs differ with ``kv_len``."""

    generator = torch.Generator().manual_seed(kv_len)
    page_table = torch.randperm(batch * pages, generator=generator).to(torch.int32)
    seq_lens = torch.full((batch,), kv_len, dtype=torch.int32)
    return (
        page_table.view(batch, pages).as_subclass(_PassesForCuda),
        seq_lens.as_subclass(_PassesForCuda),
    )


@pytest.mark.parametrize("part", MEASURED_LIMITS)
def test_paged_plan_takes_its_split_from_its_rows_and_keeps_it_on_refresh(monkeypatch, part):
    """A paged decode plan passes the policy its rows and the device record
    only: 33 one-query requests of 600 tokens over a 1M-token page table run
    split 2. The next step's replan (same query lengths and page-table width,
    every request grown) refreshes the plan in place and keeps its split; a
    table of the requests' own pages is a new plan, on the same split."""

    backend, calls, compiles = _host_backend(monkeypatch, part)
    limits = MEASURED_LIMITS[part]
    batch = DECODE_SPLIT4_ROWS + 1
    backend.plan_paged(*_paged_step(batch, WIDE_PAGES, 600), q_len_per_req=1)
    first = backend._state
    assert (first.decode_variant, calls, compiles) == (2, [(batch, limits)], [2, 2])
    page_table, seq_lens = _paged_step(batch, WIDE_PAGES, 601)
    backend.plan_paged(page_table, seq_lens, q_len_per_req=1)
    refreshed = backend._state
    assert (refreshed.decode_variant, calls, compiles) == (2, [(batch, limits)], [2, 2])
    for name in ("page_table", "seq_lens", "row_local_valid", "out"):
        assert getattr(refreshed, name) is getattr(first, name)
    assert torch.equal(refreshed.page_table, page_table)
    assert torch.equal(refreshed.seq_lens, seq_lens)
    # Five pages hold each request's 600 tokens: a new plan, on split 2.
    backend.plan_paged(*_paged_step(batch, 5, 600), q_len_per_req=1)
    assert backend._state.decode_variant == 2 and backend._state.out is not first.out
    assert (calls, compiles) == ([(batch, limits)] * 2, [2, 2, 2, 2])


@pytest.mark.parametrize("part", MEASURED_LIMITS)
def test_flat_decode_plan_takes_its_split_from_its_rows(monkeypatch, part):
    """A flat plan on the decode kernels passes the policy its rows and the
    device record only: 33 one-query requests run split 2 whatever their
    longest KV segment."""

    backend, calls, _ = _host_backend(monkeypatch, part)
    limits = MEASURED_LIMITS[part]
    batch = DECODE_SPLIT4_ROWS + 1
    cu_q = torch.arange(batch + 1, dtype=torch.int32)
    for longest in (5 * PAGE_TOKENS, 1000 * PAGE_TOKENS):
        kv_lengths = [5 * PAGE_TOKENS] * (batch - 1) + [longest]
        cu_k = torch.tensor([0, *itertools.accumulate(kv_lengths)], dtype=torch.int32)
        backend.plan(cu_seqlens_q=cu_q, cu_seqlens_k=cu_k)
        assert (backend.selected_path, backend.decode_variant) == ("decode", 2)
    assert calls == [(batch, limits)] * 2
