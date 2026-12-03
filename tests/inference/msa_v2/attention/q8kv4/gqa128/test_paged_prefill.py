"""Q8KV4 attention over a paged cache for any query rows: prefill, extend, mixed."""

from dataclasses import dataclass
import itertools
import math

import cutlass
from packaging.version import Version
import pytest
import torch

from inference.msa_v2.attention.preprocess.interface import RowMetadata
from inference.msa_v2.common.device_limits import device_sm_count
from inference.msa_v2.attention.q8kv4.gqa128 import compiled_kernels
from inference.msa_v2.attention import BatchAttentionWithPagedKVCacheWrapper
from inference.msa_v2.attention.q8kv4.gqa128.interface import _Q8Kv4AttentionBackend
from inference.msa_v2.attention.q8kv8.gqa128 import interface as q8kv8_interface
from tests.inference.msa_v2.attention.q8kv4.gqa128.utils import (
    assert_close,
    dequantize_e4m3,
    timed_run,
)

pytestmark = pytest.mark.gpu

PAGE = 128
PACKED_BYTES = PAGE * 128
SCALE_BYTES = PAGE * 16
# Mixed TopK lengths of consecutive rows, clipped to the visible blocks.
MIXED_COUNTS = (0, 1, 2, 127, 128, 8, 17)
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E4M3_NAN = 0x7F


@pytest.fixture(autouse=True)
def require_blackwell():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("SM100 or SM103 is required")
    assert Version(cutlass.__version__) >= Version("4.8.1")
    assert cutlass.CUDA_VERSION.major >= 13
    torch.cuda.set_device(0)


@dataclass
class PagedInputs:
    q: torch.Tensor
    kv: torch.Tensor
    scales: torch.Tensor
    pool: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    cu_q: torch.Tensor
    indices: torch.Tensor
    lengths: torch.Tensor
    qs: tuple
    ks: tuple


def _topk(qs, ks, mode, generator, device):
    """Logical TopK rows: unique history blocks in random order, local last."""
    rows = sum(qs)
    indices = torch.full((1, rows, 128), -1000000, dtype=torch.int32, device=device)
    lengths = torch.zeros((1, rows), dtype=torch.int32, device=device)
    row = 0
    for q_len, kv_len in zip(qs, ks):
        for first in range(0, q_len, 256):
            count_rows = min(256, q_len - first)
            pos = kv_len - q_len + first + torch.arange(count_rows, device=device)
            local = pos // 16
            if mode == "full":
                counts = torch.clamp(local + 1, max=128)
            else:
                pattern = torch.tensor(MIXED_COUNTS, device=device)
                counts = torch.minimum(
                    pattern[(row + torch.arange(count_rows, device=device)) % 7], local + 1
                )
            columns = max(int(local.max()), 1)
            keys = torch.rand((count_rows, columns), generator=generator, device=device)
            keys.masked_fill_(torch.arange(columns, device=device)[None, :] >= local[:, None], 2.0)
            history = keys.topk(min(127, columns), dim=1, largest=False).indices.to(torch.int32)
            slots = torch.arange(history.shape[1], device=device)[None, :]
            block = indices[0, row : row + count_rows]
            block[:, : history.shape[1]] = torch.where(
                slots < (counts - 1)[:, None], history, block[:, : history.shape[1]]
            )
            live = counts > 0
            block[live, (counts[live] - 1).long()] = local[live].to(torch.int32)
            lengths[0, row : row + count_rows] = counts.to(torch.int32)
            row += count_rows
    return indices, lengths


def poison_unreferenced(inputs):
    """Write NaN scales into every token no request may read: pages outside
    the page table's live entries and the tails of last pages past the KV.
    Any read of them makes the output non-finite."""
    table = inputs.page_table.cpu().long()
    valid = torch.zeros(inputs.kv.shape[0], dtype=torch.int64)
    for b, kv_len in enumerate(inputs.ks):
        pages = -(-kv_len // PAGE)
        live = (kv_len - torch.arange(pages) * PAGE).clamp(max=PAGE)
        valid.scatter_reduce_(0, table[b, :pages], live, "amax")
    tokens = torch.arange(PAGE)
    dead = (tokens[None, :] >= valid[:, None]).to(inputs.kv.device)
    inputs.scales.view(torch.uint8)[dead] = E4M3_NAN


def make_paged(qs, ks, *, seed=1701, pad=48, extra_pages=3, mode="mixed", width=None):
    """A strided paged pool: per page the packed tokens, then the scales.

    ``pad`` extra bytes per page (a multiple of 16) make the page stride a
    component-view stride. Pages are shuffled, the first page of request 1 is
    request 0's, unused page-table entries hold garbage, and every token no
    request may read has NaN scales.
    """
    device = torch.device("cuda:0")
    qs, ks = tuple(qs), tuple(ks)
    generator = torch.Generator(device=device).manual_seed(seed)
    used = [-(-k // PAGE) for k in ks]
    width = width or max(max(used), 1)
    pages = sum(used) + extra_pages
    page_bytes = PACKED_BYTES + SCALE_BYTES + pad
    pool = torch.randint(
        0, 256, (pages, page_bytes), generator=generator, dtype=torch.uint8, device=device
    )
    kv = pool.as_strided((pages, PAGE, 128), (page_bytes, 128, 1))
    scales = pool.as_strided((pages, PAGE, 16), (page_bytes, 16, 1), PACKED_BYTES)
    values = (torch.rand((pages, PAGE, 16), generator=generator, device=device) * 0.2 + 0.025)
    scales.copy_(values.to(torch.float8_e4m3fn).view(torch.uint8))
    scales = scales.view(torch.float8_e4m3fn)
    order = torch.randperm(pages, generator=generator, device=device).to(torch.int32)
    page_table = torch.full((len(qs), width), -12345, dtype=torch.int32, device=device)
    start = 0
    for b, count in enumerate(used):
        page_table[b, :count] = order[start : start + count]
        start += count
    if len(qs) > 1 and used[0] and used[1]:
        page_table[1, 0] = page_table[0, 0]
    q = (torch.randn((sum(qs), 128, 256), generator=generator, device=device) * 0.25).to(
        torch.float8_e4m3fn
    )
    indices, lengths = _topk(qs, ks, mode, generator, device)
    cu_q = torch.tensor([0] + list(itertools.accumulate(qs)), dtype=torch.int32)
    seq_lens = torch.tensor(ks, dtype=torch.int32, device=device)
    inputs = PagedInputs(q, kv, scales, pool, page_table, seq_lens, cu_q, indices, lengths, qs, ks)
    poison_unreferenced(inputs)
    return inputs


def _decode_pages(inputs, phys):
    packed = inputs.kv[phys].reshape(-1, 128)
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1).long()
    table = torch.tensor(E2M1 + tuple(-v for v in E2M1), device=packed.device)
    scales = inputs.scales[phys].reshape(-1, 16).float().repeat_interleave(16, dim=1)
    return (table[codes] * scales).clamp(-448, 448).to(torch.float8_e4m3fn).to(torch.bfloat16)


def reference(inputs, sm_scale=1 / 16, rows_per_chunk=64):
    """FP32 attention over the decoded logical KV of every request."""
    device = inputs.q.device
    out = torch.zeros((sum(inputs.qs), 128, 192), dtype=torch.float32, device=device)
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        row0 = 0
        for b, (q_len, kv_len) in enumerate(zip(inputs.qs, inputs.ks)):
            if not q_len:
                continue
            phys = inputs.page_table[b, : -(-kv_len // PAGE)].long()
            decoded = _decode_pages(inputs, phys)
            for first in range(0, q_len, rows_per_chunk):
                rows = torch.arange(row0 + first, row0 + min(q_len, first + rows_per_chunk), device=device)
                pos = kv_len - q_len + (rows - row0)
                blocks = inputs.indices[0, rows].long()
                counts = inputs.lengths[0, rows].long()
                tokens = (blocks[:, :, None] * 16 + torch.arange(16, device=device)).flatten(1)
                slot = torch.arange(128, device=device).repeat_interleave(16)
                live = (slot[None, :] < counts[:, None]) & (tokens <= pos[:, None])
                keys = decoded[tokens.clamp(0, kv_len - 1)].float()
                keys.masked_fill_(~live[:, :, None], 0.0)
                logits = torch.einsum("rhd,rkd->rhk", inputs.q[rows].float(), keys) * sm_scale
                logits.masked_fill_(~live[:, None, :], -math.inf)
                probability = torch.softmax(logits, dim=-1).nan_to_num(0.0)
                out[rows] = torch.einsum("rhk,rkd->rhd", probability, keys[:, :, 64:])
            row0 += q_len
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
    return out.to(torch.bfloat16)


def plan(inputs, backend=None, **kwargs):
    backend = backend or _Q8Kv4AttentionBackend()
    backend.plan_paged_prefill(inputs.cu_q, inputs.seq_lens, inputs.page_table, **kwargs)
    return backend


def step_tokens(qs, ks):
    """KV tokens of the requests with query rows, each rounded up to pages."""
    return sum(-(-k // PAGE) * PAGE for q, k in zip(qs, ks) if q)


def workspace_tokens(backend):
    return backend._state.workspace.shape[0] * PAGE


def run(backend, inputs, out=None):
    return backend.run(
        inputs.q, inputs.kv, inputs.scales, inputs.indices, inputs.lengths, out=out
    )


CASES = [
    # Production prefill shapes run as one extend over pages each.
    ((16384,), (47744,), "full"),
    ((338,), (74578,), "full"),
    ((1626,), (93146,), "mixed"),
    ((170, 1317), (32170, 49957), "full"),
    ((23, 5, 61), (789, 101, 1727), "mixed"),
    ((0, 7, 0, 3), (0, 17, 129, 33), "mixed"),
    ((3,) * 130, (40,) * 130, "mixed"),
    ((64,), (4096,), "full"),
    ((8,), (60000,), "full"),
    ((1,), (65535,), "full"),
    ((40, 40, 40), (30000, 4000, 20000), "mixed"),
    ((7,), (17,), "mixed"),
    ((2100,), (2100,), "mixed"),
    # Chunked prefill: chunks of 512 to 16K rows behind prefixes up to 1M.
    ((512,), (512,), "full"),
    ((512,), (1048576,), "full"),
    ((2048,), (300000,), "full"),
    ((4096,), (65536,), "mixed"),
    ((16384,), (1048576,), "full"),
    # Mixed batches: decode rows, a verify window, chunks, empty requests and
    # short KV.
    ((1, 4, 0, 300, 1, 16), (70000, 5000, 9, 300, 17, 40000), "full"),
    ((1,) * 40 + (1000,), tuple(3000 + 997 * b for b in range(40)) + (20000,), "full"),
    ((5, 1, 513, 0), (5, 2049, 700000, 0), "mixed"),
]


def _case_id(case):
    qs, ks, mode = case
    if len(qs) > 6:
        return f"B{len(qs)}_q{sum(qs)}_k{sum(ks)}_{mode}"
    return "q" + "-".join(map(str, qs)) + "_k" + "-".join(map(str, ks)) + "_" + mode


@pytest.mark.parametrize("qs,ks,mode", CASES, ids=[_case_id(c) for c in CASES])
def test_paged_prefill_matches_reference_and_is_deterministic(qs, ks, mode):
    inputs = make_paged(qs, ks, mode=mode)
    backend = plan(inputs)
    state = backend._state
    expected = reference(inputs)
    addresses = [t.data_ptr() for t in state.paged.tensors()]
    with timed_run():
        first = run(backend, inputs)
    assert_close(first, expected)
    out = torch.empty_like(first)
    for _ in range(2):
        out.fill_(float("nan"))
        with timed_run():
            assert run(backend, inputs, out=out) is out
        assert torch.equal(out, first), "runs must be bitwise identical"
    assert [t.data_ptr() for t in state.paged.tensors()] == addresses
    if not sum(qs):
        return
    # A plan bounded by the step's total KV packs the same pages into a
    # workspace of that size and gives the same bits.
    capacity = inputs.page_table.shape[1] * PAGE
    active = sum(1 for q in qs if q)
    assert workspace_tokens(backend) == active * capacity
    bound = step_tokens(qs, ks)
    bounded = plan(inputs, total_k=bound)
    assert workspace_tokens(bounded) == bound
    with timed_run():
        assert torch.equal(run(bounded, inputs), first)


@pytest.mark.parametrize(
    "qs,ks,mode",
    [
        ((338,), (74578,), "full"),
        ((23, 5, 61), (789, 101, 1727), "mixed"),
        ((0, 7, 0, 3), (0, 17, 129, 33), "mixed"),
        ((1, 4, 0, 300, 1, 16), (70000, 5000, 9, 300, 17, 40000), "full"),
    ],
)
def test_paged_prefill_is_the_q8kv8_paged_prefill_on_dequantized_pages(qs, ks, mode):
    """The prefill output follows the Q8KV8 paged prefill numerics bit for
    bit on the E4M3 pages the data contract dequantizes, read through the
    caller's page table. Token slots past a request's KV (NaN scales here)
    hold zeros in the plan's workspace."""
    inputs = make_paged(qs, ks, mode=mode)
    backend = plan(inputs)
    pages = dequantize_e4m3(inputs.kv, inputs.scales).float()
    pages = pages.nan_to_num(0.0).to(torch.float8_e4m3fn)
    rows = RowMetadata.allocate(qs, inputs.q.device)
    rows.refresh(inputs.seq_lens)
    expected = torch.empty((sum(qs), 128, 192), dtype=torch.bfloat16, device="cuda")
    compiled = q8kv8_interface._compile_prefill(
        inputs.q.device, return_lse=False, single_sequence_direct_map=False, paged_kv=True
    )
    with timed_run():
        actual = run(backend, inputs)
        q8kv8_interface._launch_paged_prefill(
            compiled,
            inputs.q,
            pages,
            inputs.indices,
            inputs.lengths,
            expected,
            1 / 16,
            rows.row_request,
            rows.row_local_valid,
            rows.row_visible_blocks,
            inputs.page_table,
        )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("requests", [1, 3], ids=["one_request", "three_requests"])
@pytest.mark.parametrize("waves", [1, 4], ids=["one_wave", "four_waves"])
def test_paged_prefill_of_whole_waves_of_rows(waves, requests):
    """Total query rows that are a multiple of the SM count the launch sizes
    its waves by leave no final partial wave to split along KV. One request
    plans the single-sequence artifact, three the batched one; short KV keeps
    the reference cheap."""
    rows = waves * device_sm_count(torch.device("cuda", 0))
    qs = (rows,) if requests == 1 else (rows - 40, 23, 17)
    ks = tuple(q + extra for q, extra in zip(qs, (37, 1001, 129)))
    inputs = make_paged(qs, ks)
    backend = plan(inputs)
    expected = reference(inputs)
    with timed_run():
        first = run(backend, inputs)
    assert_close(first, expected)
    with timed_run():
        assert torch.equal(run(backend, inputs), first), "runs must be bitwise identical"


def _fail(*args, **kwargs):
    raise AssertionError("must not read device data or allocate")


def _device_reads_fail(patch):
    """Fail on any device-to-host read or synchronization."""
    for name in ("cpu", "item", "tolist"):
        original = getattr(torch.Tensor, name)

        def guarded(self, *args, _original=original, **kwargs):
            if self.is_cuda:
                _fail()
            return _original(self, *args, **kwargs)

        patch.setattr(torch.Tensor, name, guarded)
    patch.setattr(torch.cuda, "synchronize", _fail)


@pytest.mark.parametrize("total_k", [None, 10496], ids=["capacity", "total_k"])
def test_paged_prefill_graph_replay_survives_in_place_refresh(monkeypatch, total_k):
    qs, ks = (1, 600, 4), (5000, 3000, 2047)
    inputs = make_paged(qs, ks, width=48, mode="full")
    backend = plan(inputs, total_k=total_k)
    state = backend._state
    # Every layer of the step has its own Q and TopK over the same cache.
    layers = [inputs]
    for seed in range(1801, 1804):
        layer = make_paged(qs, ks, width=48, seed=seed, mode="full")
        layer.kv, layer.scales, layer.pool = inputs.kv, inputs.scales, inputs.pool
        layer.page_table, layer.seq_lens = inputs.page_table, inputs.seq_lens
        layers.append(layer)
    outs = [torch.empty((sum(qs), 128, 192), dtype=torch.bfloat16, device="cuda") for _ in layers]

    def step():
        for layer, out in zip(layers, outs):
            run(backend, layer, out=out)

    with timed_run():
        step()
    for layer, out in zip(layers, outs):
        assert_close(out, reference(layer))
    eager = [out.clone() for out in outs]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    for out in outs:
        out.fill_(float("nan"))
    with timed_run():
        graph.replay()
    assert all(torch.equal(out, bits) for out, bits in zip(outs, eager))
    torch.cuda.synchronize()
    allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
    with monkeypatch.context() as patch:
        for name in ("empty", "zeros", "ones", "full", "empty_like", "zeros_like", "tensor"):
            patch.setattr(torch, name, _fail)
        for name in ("cpu", "item", "tolist", "clone", "contiguous"):
            patch.setattr(torch.Tensor, name, _fail)
        patch.setattr(torch.cuda, "synchronize", _fail)
        step()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations

    # The next step grows every request by one or two tokens (crossing block
    # and page boundaries) on a remapped page table. Replanning the same
    # layout refreshes the plan on the device without reading device data,
    # and the captured graph replays with the new metadata.
    grown = (5001, 3001, 2049)
    generator = torch.Generator("cuda").manual_seed(2100)
    order = torch.randperm(inputs.kv.shape[0], generator=generator, device="cuda")
    caller_table = torch.full_like(inputs.page_table, -7)
    start = 0
    for b, kv_len in enumerate(grown):
        count = -(-kv_len // PAGE)
        caller_table[b, :count] = order[start : start + count].to(torch.int32)
        start += count
    caller_lens = torch.tensor(grown, dtype=torch.int32, device="cuda")
    refill = make_paged((1,), (PAGE * inputs.kv.shape[0],), seed=2200, pad=48, extra_pages=0)
    inputs.pool.copy_(refill.pool)
    poison_unreferenced(
        PagedInputs(None, inputs.kv, inputs.scales, None, caller_table, None, None, None, None, qs, grown)
    )
    with monkeypatch.context() as patch:
        _device_reads_fail(patch)
        plan(
            PagedInputs(None, None, None, None, caller_table, caller_lens, inputs.cu_q,
                        None, None, qs, grown),
            backend,
            total_k=total_k,
        )
    assert backend._state.page_table.data_ptr() == state.page_table.data_ptr()
    assert backend._state.workspace.data_ptr() == state.workspace.data_ptr()
    table = caller_table.clone()
    caller_table.fill_(-1)
    for i, layer in enumerate(layers):
        indices, lengths = _topk(qs, grown, "full", torch.Generator("cuda").manual_seed(7 + i), "cuda")
        # The graph reads the captured TopK buffers: refresh them in place.
        layer.indices.copy_(indices)
        layer.lengths.copy_(lengths)
        layer.ks, layer.page_table, layer.seq_lens = grown, table, caller_lens
    for out in outs:
        out.fill_(float("nan"))
    with timed_run():
        graph.replay()
    fresh = plan(layers[0])
    for layer, out in zip(layers, outs):
        assert_close(out, reference(layer))
        with timed_run():
            assert torch.equal(run(fresh, layer), out)


@pytest.mark.parametrize(
    "first,second",
    [
        (((8, 300), (60000, 900), 0), ((5, 17, 1, 400), (40000, 120, 3000, 400), 32)),
        (((2048,), (300000,), 16), ((1000,), (500000,), 0)),
    ],
)
def test_paged_prefill_reuses_compiled_artifacts(first, second):
    (qs1, ks1, pad1), (qs2, ks2, pad2) = first, second
    one = make_paged(qs1, ks1, pad=pad1)
    backend = plan(one)
    artifacts = (backend._state.compiled, backend._state.dequant)
    caches = (compiled_kernels._COMPILE_CACHE, q8kv8_interface._PREFILL_COMPILE_CACHE)
    keys = [set(cache) for cache in caches]
    two = make_paged(qs2, ks2, pad=pad2, seed=2025)
    plan(two, backend)
    assert (backend._state.compiled, backend._state.dequant) == artifacts
    assert [set(cache) for cache in caches] == keys
    # The workspace bound sizes storage only: no new artifact.
    for total_k in (step_tokens(qs2, ks2), 3 * step_tokens(qs2, ks2)):
        plan(two, backend, total_k=total_k)
        assert (backend._state.compiled, backend._state.dequant) == artifacts
        assert [set(cache) for cache in caches] == keys
        with timed_run():
            assert_close(run(backend, two), reference(two))
    with timed_run():
        assert_close(run(backend, two), reference(two))


def test_paged_prefill_capacity_validation_and_empty_plans():
    inputs = make_paged((300, 2), (2000, 7000), width=64)
    backend = plan(inputs, max_kv_len=7001)
    assert backend._state.paged.capacity == 7040
    # total_k: a positive integer of at least the query rows; a bound past
    # every request's capacity is clipped to it.
    for value, error in ((0, ValueError), (True, ValueError), (2048.0, ValueError), (301, ValueError)):
        with pytest.raises(error, match="total_k"):
            plan(inputs, total_k=value)
    assert workspace_tokens(plan(inputs, max_kv_len=7001, total_k=302)) == 384
    assert workspace_tokens(plan(inputs, max_kv_len=7001, total_k=10**9)) == 2 * 7040
    with timed_run():
        assert_close(run(backend, inputs), reference(inputs))
    backend.validate_metadata(inputs.indices, inputs.lengths, paged_kv_cache=inputs.kv)
    misaligned = inputs.pool.view(-1)[16:].as_strided(
        inputs.kv.shape, (inputs.kv.stride(0) + 8, 128, 1)
    )
    with pytest.raises(ValueError, match="page stride"):
        backend.run(inputs.q, misaligned, inputs.scales, inputs.indices, inputs.lengths)
    # A failed replan leaves no executable plan behind.
    with pytest.raises(ValueError, match="max_kv_len"):
        plan(inputs, backend, max_kv_len=64 * PAGE + 1)
    with pytest.raises(RuntimeError, match="plan"):
        run(backend, inputs)
    with pytest.raises(ValueError, match="cu_seqlens_q"):
        backend.plan_paged_prefill(inputs.cu_q.cuda(), inputs.seq_lens, inputs.page_table)
    for name, value, message in (
        ("seq_lens", (2000, 7100), "fit max_kv_len"),
        ("seq_lens", (299, 7000), "hold every query row"),
        ("page_table", (0, 1, inputs.kv.shape[0]), "physical page"),
        ("lengths", (0, 0, 129), "topk_length"),
    ):
        check = make_paged((300, 2), (2000, 7000), width=64)
        if name == "seq_lens":
            check.seq_lens.copy_(torch.tensor(value, dtype=torch.int32))
        elif name == "page_table":
            check.page_table[value[:2]] = value[2]
        else:
            check.lengths[value[:2]] = value[2]
        checker = plan(check, max_kv_len=7001)
        with pytest.raises(ValueError, match=message):
            checker.validate_metadata(check.indices, check.lengths, paged_kv_cache=check.kv)
    # Plans of only empty requests launch nothing.
    empty = make_paged((0, 0), (5, 1))
    backend = plan(empty)
    out = run(backend, empty)
    assert out.shape == (0, 128, 192)
    assert run(plan(empty, total_k=1), empty).shape == (0, 128, 192)


def test_public_paged_plan_sizes_the_q8kv4_prefill_workspace_by_total_k():
    """A mixed step of decode rows and one long chunk over a long table runs
    the paged prefill; total_k shrinks its workspace from one capacity per
    request to the step's KV, with the same bits. Other routes ignore it."""
    qs = (1,) * 32 + (512,)
    ks = tuple(3000 + 97 * b for b in range(32)) + (262144,)
    inputs = make_paged(qs, ks, mode="full")
    outputs, sizes = [], []
    for total_k in (None, step_tokens(qs, ks)):
        wrapper = BatchAttentionWithPagedKVCacheWrapper()
        wrapper.plan(
            inputs.cu_q, inputs.seq_lens, inputs.page_table, kv_dtype=torch.uint8, total_k=total_k
        )
        if wrapper.route != "q8kv4_prefill":
            pytest.skip("this device runs the step on the decode kernel")
        sizes.append(wrapper._inner._state.workspace.numel())
        with timed_run():
            outputs.append(
                wrapper.run(inputs.q, inputs.kv, inputs.indices, inputs.lengths, kv_scale=inputs.scales).clone()
            )
    assert torch.equal(outputs[0], outputs[1])
    assert sizes[0] == 33 * 262144 * 256 and sizes[1] == step_tokens(qs, ks) * 256
    assert sizes[1] * 10 < sizes[0]
    # A decode plan accepts and ignores the bound.
    decode = BatchAttentionWithPagedKVCacheWrapper()
    decode_q = torch.arange(len(qs) + 1, dtype=torch.int32)
    decode.plan(decode_q, inputs.seq_lens, inputs.page_table, kv_dtype=torch.uint8, total_k=1)
    assert decode.route == "q8kv4_decode"
