"""BatchIndexerWithPagedKVCacheWrapper: any batch, any per-request q, one entry point.

Inputs come from the shared unified-op helpers (sglang page layout, permuted
pages inside a pool twice the live size, stale NaN outside the live centers).
Every selection must have the TopK structure the attention wrapper consumes,
hold the forced blocks (the wrapper's defaults: init 1, local 9) and may differ
from the FP32 oracle's exact selection only within the score tolerance; a
second run is bitwise identical. Every case runs on both index formats: E4M3
index Q (``q8kv4``) and BF16 index Q quantized inside the op (``q4kv4``). Row
windows of the Q4KV4 format never mix requests of at most sixteen queries with
longer ones, so each window runs the family of its own requests; the windowed
selection still equals the single-window plan's bit for bit.
"""

from __future__ import annotations

import pytest
import torch

from inference.msa_v2.indexer import BatchIndexerWithPagedKVCacheWrapper
from inference.msa_v2.indexer._backend import PagedIndexer
from inference.msa_v2.indexer.interface import DEFAULT_INIT_BLOCKS, DEFAULT_LOCAL_BLOCKS
from tests.inference.msa_v2.unified.indexer_oracle import (
    check_selection_against_reference,
    check_selection_structure,
)
from tests.inference.msa_v2.unified.inputs import make_indexer_inputs, next_indexer_layer
from tests.inference.msa_v2.unified.metadata import make_step

pytestmark = pytest.mark.gpu


@pytest.fixture(params=["q8kv4", "q4kv4"])
def kv_format(request):
    return request.param


def _q_dtype(kv_format: str) -> torch.dtype:
    return torch.bfloat16 if kv_format == "q4kv4" else torch.float8_e4m3fn


def _require_blackwell():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100 or SM103 is required")


def _check(inputs, indices, lengths, max_kv_len, forced=(DEFAULT_INIT_BLOCKS, DEFAULT_LOCAL_BLOCKS)):
    reference = inputs.reference(max_kv_len=max_kv_len, init_blocks=forced[0], local_blocks=forced[1])
    check_selection_structure(indices, lengths, reference.visible_blocks)
    check_selection_against_reference(indices, reference)


def _q4_class_windows(q_lens, window_rows):
    """The row windows the Q4KV4 wrapper plans: budget windows inside each run of requests of one class
    (at most sixteen queries, or more), unless that costs more extra windows than the wrapper's slack,
    in which case it falls back to plain budget windows."""

    from inference.msa_v2.indexer.interface import Q4_CLASS_MAX_DECODE_Q, Q4_CLASS_WINDOW_SLACK

    rows = sum(q_lens)
    segments, start = [], 0
    for q in q_lens:
        if q:
            cls = 0 if q <= Q4_CLASS_MAX_DECODE_Q else 1
            if segments and segments[-1][2] == cls:
                segments[-1] = (segments[-1][0], start + q, cls)
            else:
                segments.append((start, start + q, cls))
        start += q
    windows = [
        (r0, min(row_b, r0 + window_rows))
        for row_a, row_b, _ in segments
        for r0 in range(row_a, row_b, window_rows)
    ]
    budget_windows = [(r0, min(rows, r0 + window_rows)) for r0 in range(0, rows, window_rows)]
    if len(windows) > len(budget_windows) + Q4_CLASS_WINDOW_SLACK:
        return budget_windows
    return windows


def _expected_windows(kv_format, q_lens, window_rows):
    rows = sum(q_lens)
    if kv_format == "q4kv4":
        return _q4_class_windows(q_lens, window_rows)
    return [(r0, min(rows, r0 + window_rows)) for r0 in range(0, rows, window_rows)]


def _request_classes(q_lens, window, max_short_q):
    """Classes (0: at most ``max_short_q`` queries, 1: longer) of the requests with rows in ``window``."""
    r0, r1 = window
    classes, start = set(), 0
    for q in q_lens:
        if q and start < r1 and start + q > r0:
            classes.add(0 if q <= max_short_q else 1)
        start += q
    return classes


@pytest.mark.parametrize(
    "qs,ks,scale_order",
    [
        ((1,), (9,), "split"),
        ((1,) * 6, (17, 200, 2047, 2049, 40000, 130000), "split"),
        ((4,) * 3, (300, 4100, 70000), "natural"),
        ((1, 4, 0, 7), (100, 5000, 64, 33333), "split"),
        ((3, 130, 1, 16), (3000, 9000, 18, 70000), "split"),
        ((333,), (70000,), "natural"),
        ((2, 600, 0, 1), (3000, 9000, 64, 70000), "split"),
    ],
)
def test_any_query_lengths_select_the_reference_topk(qs, ks, scale_order, kv_format):
    _require_blackwell()
    step = make_step(qs, ks, seed=11)
    inputs = make_indexer_inputs(
        step, scale_order=scale_order, layout="sglang", stale="nan_tail", seed=11, q_dtype=_q_dtype(kv_format)
    )
    max_kv_len = max(ks)
    wrapper = BatchIndexerWithPagedKVCacheWrapper(kv_format=kv_format, scale_order=scale_order)
    wrapper.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=max_kv_len)
    wrapper.validate_metadata(k_cache=inputs.cache.k_cache)
    indices, lengths = wrapper.run(inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
    indices, lengths = indices.clone(), lengths.clone()
    _check(inputs, indices, lengths, max_kv_len)
    again, again_lengths = wrapper.run(inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
    assert torch.equal(again, indices) and torch.equal(again_lengths, lengths)


@pytest.mark.parametrize("forced", [(0, 1), (3, 1), (2, 40)])
def test_forced_blocks_lead_the_selection(forced, kv_format):
    """Any forced blocks (init only, a local window wider than one score tile, the frontier only)."""

    _require_blackwell()
    qs, ks = (1, 4, 0, 1, 130, 16), (100, 5000, 64, 40000, 9000, 70000)
    step = make_step(qs, ks, seed=19)
    inputs = make_indexer_inputs(step, layout="sglang", stale="nan_tail", seed=19, q_dtype=_q_dtype(kv_format))
    wrapper = BatchIndexerWithPagedKVCacheWrapper(
        kv_format=kv_format, init_blocks=forced[0], local_blocks=forced[1]
    )
    wrapper.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=70000)
    indices, lengths = wrapper.run(inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
    _check(inputs, indices, lengths, 70000, forced)


def test_forced_block_arguments_are_checked():
    with pytest.raises(ValueError, match="forced blocks"):
        BatchIndexerWithPagedKVCacheWrapper(local_blocks=0)
    with pytest.raises(ValueError, match="forced blocks"):
        BatchIndexerWithPagedKVCacheWrapper(init_blocks=100, local_blocks=29)


def test_idle_step_selects_nothing(kv_format):
    _require_blackwell()
    step = make_step((0, 0), (64, 300), seed=3)
    inputs = make_indexer_inputs(step, layout="sglang", seed=3, q_dtype=_q_dtype(kv_format))
    wrapper = BatchIndexerWithPagedKVCacheWrapper(kv_format=kv_format)
    wrapper.plan(step.cu_seqlens_q, step.seq_lens, step.page_table)
    indices, lengths = wrapper.run(inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
    assert tuple(indices.shape) == (1, 0, 128) and tuple(lengths.shape) == (1, 0)


def test_refresh_in_place_keeps_graph_valid(kv_format):
    """Same plan signature: lengths and pages change on the device, the captured graph replays the new step."""

    _require_blackwell()
    qs, ks, grown = (1, 1, 4), (5000, 7000, 9000), (5001, 7016, 9050)
    step = make_step(qs, ks, seed=5, max_kv_len=16384)
    inputs = make_indexer_inputs(step, layout="sglang", seed=5, q_dtype=_q_dtype(kv_format))
    wrapper = BatchIndexerWithPagedKVCacheWrapper(kv_format=kv_format)
    wrapper.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=16384)
    wrapper.run(inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        indices, lengths = wrapper.run(inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
    new_pages = step.grow(grown)
    inputs.cache.fill_pages(new_pages, seed=6)
    wrapper.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=16384)
    graph.replay()
    torch.cuda.synchronize()
    _check(inputs, indices, lengths, 16384)


def test_one_plan_serves_every_layer_in_a_graph(kv_format):
    _require_blackwell()
    step = make_step((1,) * 8 + (16,), (20000,) * 8 + (40000,), seed=7)
    layers = [make_indexer_inputs(step, layout="sglang", seed=7, q_dtype=_q_dtype(kv_format))]
    layers += [next_indexer_layer(layers[0], i) for i in (1, 2, 3)]
    wrapper = BatchIndexerWithPagedKVCacheWrapper(kv_format=kv_format)
    wrapper.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=40000)
    eager = []
    for layer in layers:
        indices, lengths = wrapper.run(layer.q, layer.cache.k_cache, layer.cache.k_scale)
        eager.append((indices.clone(), lengths.clone()))
    torch.cuda.synchronize()
    copies = [torch.empty_like(eager[0][0]) for _ in layers]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for layer, copy in zip(layers, copies):
            indices, _ = wrapper.run(layer.q, layer.cache.k_cache, layer.cache.k_scale)
            copy.copy_(indices)
    graph.replay()
    torch.cuda.synchronize()
    for (expected, _), got in zip(eager, copies):
        assert torch.equal(got, expected)


def test_wrappers_sharing_a_workspace_stay_valid_after_it_grows(kv_format):
    """One wrapper per CUDA Graph sharing one workspace: a later, larger plan grows the shared storage
    without invalidating the graph captured from the smaller one."""

    _require_blackwell()
    workspace = {}
    small_step = make_step((1, 1, 4), (5000, 7000, 9000), seed=11, max_kv_len=16384)
    small = make_indexer_inputs(small_step, layout="sglang", seed=11, q_dtype=_q_dtype(kv_format))
    small_wrapper = BatchIndexerWithPagedKVCacheWrapper(kv_format=kv_format, workspace=workspace)
    small_wrapper.plan(small_step.cu_seqlens_q, small_step.seq_lens, small_step.page_table, max_kv_len=16384)
    small_wrapper.run(small.q, small.cache.k_cache, small.cache.k_scale)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        small_indices, small_lengths = small_wrapper.run(small.q, small.cache.k_cache, small.cache.k_scale)
    grown_before = {name: tensor.numel() for name, tensor in workspace.items()}

    large_step = make_step((1,) * 8 + (64,), (60000,) * 8 + (120000,), seed=12)
    large = make_indexer_inputs(large_step, layout="sglang", seed=12, q_dtype=_q_dtype(kv_format))
    large_wrapper = BatchIndexerWithPagedKVCacheWrapper(kv_format=kv_format, workspace=workspace)
    large_wrapper.plan(large_step.cu_seqlens_q, large_step.seq_lens, large_step.page_table, max_kv_len=120000)
    large_indices, large_lengths = large_wrapper.run(large.q, large.cache.k_cache, large.cache.k_scale)
    assert any(workspace[name].numel() > size for name, size in grown_before.items()), "the larger plan must grow it"
    torch.cuda.synchronize()
    _check(large, large_indices, large_lengths, 120000)

    small_indices.fill_(-7)
    graph.replay()
    torch.cuda.synchronize()
    _check(small, small_indices, small_lengths, 16384)



@pytest.mark.parametrize("window_rows", [4, 8, 64])
def test_row_windows_select_as_one_window(window_rows, kv_format):
    """A score budget below the step's surface splits the rows into windows (inside requests too; for
    Q4KV4 also at the boundaries between short and long requests); the selection equals the
    single-window plan's bit for bit, eagerly and under graph replay after a refresh."""

    _require_blackwell()
    qs, ks = (1, 3, 0, 130, 1, 16), (3000, 9000, 18, 70000, 40000, 20000)
    step = make_step(qs, ks, seed=17, max_kv_len=70000)
    # Live stale rows: the refresh below grows requests into their last pages' tails.
    inputs = make_indexer_inputs(step, layout="sglang", seed=17, q_dtype=_q_dtype(kv_format))
    whole = BatchIndexerWithPagedKVCacheWrapper(kv_format=kv_format)
    whole.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=70000)
    expected = [t.clone() for t in whole.run(inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)]
    blocks = -(-70000 // 16)
    stride = -(-blocks // 32) * 32
    windowed = BatchIndexerWithPagedKVCacheWrapper(kv_format=kv_format)
    windowed.plan(
        step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=70000, max_score_bytes=window_rows * stride * 4
    )
    # window_rows is a multiple of 4: the budget windows are exactly window_rows rows.
    assert [inner._window for inner in windowed._inners] == _expected_windows(kv_format, qs, window_rows)
    indices, lengths = windowed.run(inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
    assert torch.equal(indices, expected[0]) and torch.equal(lengths, expected[1])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        indices, lengths = windowed.run(inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
    new_pages = step.grow(tuple(min(k + 300, 70000) for k in ks))
    inputs.cache.fill_pages(new_pages, seed=18)
    windowed.plan(
        step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=70000, max_score_bytes=window_rows * stride * 4
    )
    graph.replay()
    torch.cuda.synchronize()
    _check(inputs, indices, lengths, 70000)


def _single_window_plan(step, max_kv_len):
    """One plan over all rows (one family for the whole step) with the wrapper's forced blocks."""
    device = torch.device("cuda")
    single = PagedIndexer(
        device, kv_format="q4kv4", init_blocks=DEFAULT_INIT_BLOCKS, local_blocks=DEFAULT_LOCAL_BLOCKS
    )
    single.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=max_kv_len)
    assert single._q4_panel == 32
    return single


def test_unified_class_windows():
    """Q4KV4 row windows stop at the boundary between short (at most sixteen queries) and long requests,
    so each window runs the family of its own requests, also from a window start that is not a
    multiple of four rows; the results agree bit for bit with one plan of the long family over all
    rows, eagerly and from a graph after a refresh. A step whose class windows exceed the slack falls
    back to budget windows."""

    from inference.msa_v2.indexer.interface import Q4_CLASS_MAX_DECODE_Q

    _require_blackwell()
    # The first class boundary sits at row 3.
    qs, ks = (1, 1, 1, 300, 2, 8, 40, 0, 1), (3000, 9001, 17, 40000, 2049, 9000, 20000, 500, 60000)
    step = make_step(qs, ks, seed=23, max_kv_len=65536)
    inputs = make_indexer_inputs(step, layout="sglang", stale="nan_tail", seed=23, q_dtype=torch.bfloat16)
    args = (inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
    single = _single_window_plan(step, 65536)
    blocks = -(-65536 // 16)
    stride = -(-blocks // 32) * 32
    window_rows = 64
    windows = BatchIndexerWithPagedKVCacheWrapper(kv_format="q4kv4")
    windows.plan(
        step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=65536, max_score_bytes=window_rows * stride * 4
    )
    assert [inner._window for inner in windows._inners] == _q4_class_windows(qs, window_rows)
    assert any(inner._window[0] % 4 for inner in windows._inners)
    for inner in windows._inners:
        (cls,) = _request_classes(qs, inner._window, Q4_CLASS_MAX_DECODE_Q)
        if cls:
            assert inner._q4_panel == 32
        else:
            assert inner._q4_panel <= 16
    want = [t.clone() for t in single.run(*args)]
    got = windows.run(*args)
    assert all(torch.equal(a, b) for a, b in zip(got, want))
    _check(inputs, *got, 65536)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for inner in windows._inners:
            inner.refresh()
        windows.run(*args)
    inputs.q.neg_()
    want = [t.clone() for t in single.run(*args)]
    graph.replay()
    torch.cuda.synchronize()
    assert all(torch.equal(a, b) for a, b in zip(got, want))
    # Alternating classes: more class windows than the slack allows, so budget windows (long family).
    qs, ks = (1, 300) * 12, (2049, 30000) * 12
    step = make_step(qs, ks, seed=29, max_kv_len=65536)
    inputs = make_indexer_inputs(step, layout="sglang", stale="nan_tail", seed=29, q_dtype=torch.bfloat16)
    args = (inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
    single = _single_window_plan(step, 65536)
    window_rows = 512
    windows.plan(
        step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=65536, max_score_bytes=window_rows * stride * 4
    )
    expected = _q4_class_windows(qs, window_rows)
    assert expected == [(r0, min(sum(qs), r0 + window_rows)) for r0 in range(0, sum(qs), window_rows)]
    assert [inner._window for inner in windows._inners] == expected
    assert all(inner._q4_panel == 32 for inner in windows._inners)
    want = [t.clone() for t in single.run(*args)]
    got = windows.run(*args)
    assert all(torch.equal(a, b) for a, b in zip(got, want))


def test_plan_rejects_a_score_surface_past_the_selector_limit(kv_format):
    """One plan's score surface must hold fewer than 2**31 elements (the wrapper windows larger steps)."""

    _require_blackwell()
    device = torch.device("cuda")
    pages = (1 << 20) // 128
    seq_lens = torch.full((1,), 1 << 20, dtype=torch.int32, device=device)
    page_table = torch.arange(pages, dtype=torch.int32, device=device).view(1, pages)
    indexer = PagedIndexer(device, kv_format=kv_format)
    with pytest.raises(ValueError, match="row_window"):
        indexer.plan([0, 1 << 15], seq_lens, page_table, max_kv_len=1 << 20)


def test_validate_metadata_rejects_unmapped_pages(kv_format):
    _require_blackwell()
    step = make_step((1, 2), (3000, 9000), seed=13)
    inputs = make_indexer_inputs(step, layout="sglang", seed=13, q_dtype=_q_dtype(kv_format))
    wrapper = BatchIndexerWithPagedKVCacheWrapper(kv_format=kv_format)
    wrapper.plan(step.cu_seqlens_q, step.seq_lens, step.page_table)
    wrapper.validate_metadata(k_cache=inputs.cache.k_cache)
    with pytest.raises(ValueError, match="map every visible page"):
        wrapper.validate_metadata(k_cache=inputs.cache.k_cache[:1])


def test_shared_workspace_reuses_score_surface_across_wrappers(kv_format):
    _require_blackwell()
    workspace = {}
    large = BatchIndexerWithPagedKVCacheWrapper(kv_format=kv_format, workspace=workspace)
    small = BatchIndexerWithPagedKVCacheWrapper(kv_format=kv_format, workspace=workspace)
    step_b = make_step((8, 8, 8, 8), (8192, 12000, 14000, 16384), seed=37, max_kv_len=16384)
    step_a = make_step((4, 4), (4096, 8192), seed=31, max_kv_len=16384)
    large.plan(step_b.cu_seqlens_q, step_b.seq_lens, step_b.page_table, max_kv_len=16384)
    small.plan(step_a.cu_seqlens_q, step_a.seq_lens, step_a.page_table, max_kv_len=16384)
    assert "score" in workspace
    base_ptr = workspace["score"].untyped_storage().data_ptr()
    assert large._inners[0].score.untyped_storage().data_ptr() == base_ptr
    assert small._inners[0].score.untyped_storage().data_ptr() == base_ptr


@pytest.mark.parametrize("window_rows", [None, 8])
def test_plan_ragged_and_refresh_ragged_replay_in_cuda_graph(kv_format, window_rows):
    """Dynamic ragged plans decouple max_rows from batch_size * max_q_len, replay inside a CUDA Graph
    without host reads across mixed lengths, zero-query slots, and all-idle steps, and match static plans."""

    _require_blackwell()
    device = torch.device("cuda")
    batch_size, max_rows, max_q_len, max_kv_len = 4, 40, 8, 16384
    base_step = make_step((max_q_len,) * batch_size, (600, 5000, 12000, 3100), seed=41, max_kv_len=max_kv_len)
    base_inputs = make_indexer_inputs(
        base_step, layout="sglang", stale="nan_tail", seed=41, q_dtype=_q_dtype(kv_format)
    )
    q4_options = None
    blocks = -(-max_kv_len // 16)
    stride = -(-blocks // 32) * 32
    budget = None if window_rows is None else window_rows * stride * 4

    ragged = BatchIndexerWithPagedKVCacheWrapper(kv_format=kv_format, q4_options=q4_options)
    ragged.plan_ragged(
        batch_size,
        max_rows,
        max_q_len,
        base_step.page_table,
        max_kv_len=max_kv_len,
        max_score_bytes=budget,
    )
    assert ragged.page_table is not None and ragged.topk_length is not None

    q_buf = torch.zeros((max_rows, 16, 128), dtype=_q_dtype(kv_format), device=device)
    cu_q_dev = torch.zeros((batch_size + 1,), dtype=torch.int32, device=device)
    seq_dev = torch.zeros((batch_size,), dtype=torch.int32, device=device)

    def stage_step(q_lens):
        cu = [0]
        for q in q_lens:
            cu.append(cu[-1] + q)
        cu_q_dev.copy_(torch.tensor(cu, dtype=torch.int32, device=device))
        prefix = [int(k) - max_q_len for k in base_step.seq_lens.cpu().tolist()]
        seq = [prefix[b] + q_lens[b] if q_lens[b] > 0 else 999999 for b in range(batch_size)]
        seq_dev.copy_(torch.tensor(seq, dtype=torch.int32, device=device))
        q_buf.zero_()
        total = cu[-1]
        if total:
            q_buf[:total].copy_(base_inputs.q[:total])
        return total, prefix

    stage_step((5, 0, 8, 3))
    ragged.refresh_ragged(cu_q_dev, seq_dev, base_step.page_table)
    ragged.validate_metadata(k_cache=base_inputs.cache.k_cache)
    for _ in range(2):
        ragged.refresh_ragged(cu_q_dev, seq_dev)
        ragged.run(q_buf, base_inputs.cache.k_cache, base_inputs.cache.k_scale)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ragged.refresh_ragged(cu_q_dev, seq_dev)
        out_idx, out_len = ragged.run(q_buf, base_inputs.cache.k_cache, base_inputs.cache.k_scale)

    for q_lens in ((5, 0, 8, 3), (0, 0, 7, 1), (8, 8, 8, 8), (0, 0, 0, 0)):
        total_live, prefix = stage_step(q_lens)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out_len[:, total_live:], torch.zeros((1, max_rows - total_live), dtype=torch.int32, device=device))
        assert torch.equal(
            out_idx[:, total_live:],
            torch.full((1, max_rows - total_live, 128), -1, dtype=torch.int32, device=device),
        )
        if total_live == 0:
            continue
        active = [b for b, q in enumerate(q_lens) if q > 0]
        active_cu = torch.tensor(
            [0] + list(torch.tensor([q_lens[b] for b in active]).cumsum(0).tolist()), dtype=torch.int32
        )
        active_seq = torch.tensor(
            [prefix[b] + q_lens[b] for b in active], dtype=torch.int32, device=device
        )
        active_pages = base_step.page_table[active].contiguous()
        static = BatchIndexerWithPagedKVCacheWrapper(kv_format=kv_format, q4_options=q4_options)
        static.plan(active_cu, active_seq, active_pages, max_kv_len=max_kv_len)
        ref_idx, ref_len = static.run(q_buf[:total_live], base_inputs.cache.k_cache, base_inputs.cache.k_scale)
        assert torch.equal(out_idx[:, :total_live], ref_idx)
        assert torch.equal(out_len[:, :total_live], ref_len)


def test_unbound_q_pointer_and_immediate_topk_length_and_q_lens_refresh(kv_format):
    """topk_length is populated right after plan/refresh/refresh_ragged before run(), and run()
    accepts changing q pointers including CUDA Graph private-pool allocations during capture."""

    _require_blackwell()
    device = torch.device("cuda")
    qs, ks = (2, 4, 1), (96, 3000, 5000)
    step = make_step(qs, ks, seed=73, max_kv_len=8192)
    inputs = make_indexer_inputs(step, layout="sglang", seed=73, q_dtype=_q_dtype(kv_format))

    wrapper = BatchIndexerWithPagedKVCacheWrapper(kv_format=kv_format)
    wrapper.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=8192)
    expected_visible = torch.tensor(
        [((k - q + i) // 16 + 1) for q, k in zip(qs, ks) for i in range(q)],
        dtype=torch.int32,
        device=device,
    ).clamp(max=128)
    assert wrapper.topk_length is not None
    assert torch.equal(wrapper.topk_length[0], expected_visible)

    # Static refresh() updates topk_length before run().
    shorter = torch.tensor([32, 64, 16], dtype=torch.int32, device=device)
    wrapper.refresh(shorter)
    expected_short = torch.tensor(
        [((k - q + i) // 16 + 1) for q, k in zip(qs, shorter.tolist()) for i in range(q)],
        dtype=torch.int32,
        device=device,
    ).clamp(max=128)
    assert torch.equal(wrapper.topk_length[0], expected_short)
    wrapper.refresh(step.seq_lens)

    # Warm up on one q buffer, then run eagerly on a distinct q allocation and capture a CUDA Graph
    # whose q is allocated inside the graph's private pool!
    warm_q = inputs.q.clone()
    ref_idx, ref_len = (t.clone() for t in wrapper.run(warm_q, inputs.cache.k_cache, inputs.cache.k_scale))
    fresh_q = inputs.q.clone()
    assert fresh_q.data_ptr() != warm_q.data_ptr()
    eager_idx, eager_len = wrapper.run(fresh_q, inputs.cache.k_cache, inputs.cache.k_scale)
    assert torch.equal(eager_idx, ref_idx) and torch.equal(eager_len, ref_len)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_q = inputs.q.clone()
        g_idx, g_len = wrapper.run(graph_q, inputs.cache.k_cache, inputs.cache.k_scale)
    assert graph_q.data_ptr() != warm_q.data_ptr()
    g_idx.fill_(-9)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_idx, ref_idx) and torch.equal(g_len, ref_len)

    # Capture-time cache misses must preserve dynamic Q binding without retaining
    # graph-private KV buffers in the eager binding cache.
    bindings_before = [
        tuple((key, id(value)) for key, value in inner._bindings.items())
        for inner in wrapper._inners
    ]
    cache_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cache_graph):
        private_q = inputs.q.clone()
        private_k = inputs.cache.k_cache.clone()
        private_scale = inputs.cache.k_scale.clone()
        cache_idx, cache_len = wrapper.run(private_q, private_k, private_scale)
    assert bindings_before == [
        tuple((key, id(value)) for key, value in inner._bindings.items())
        for inner in wrapper._inners
    ]
    cache_idx.fill_(-9)
    cache_graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(cache_idx, ref_idx) and torch.equal(cache_len, ref_len)
    eager_idx, eager_len = wrapper.run(warm_q, inputs.cache.k_cache, inputs.cache.k_scale)
    assert torch.equal(eager_idx, ref_idx) and torch.equal(eager_len, ref_len)

    # Ragged refresh with q_lens + prefix_lens + num_reqs populates topk_length and matches static plan.
    rag = BatchIndexerWithPagedKVCacheWrapper(kv_format=kv_format)
    rag.plan_ragged(3, 12, 4, step.page_table, max_kv_len=8192)
    q_lens_dev = torch.tensor([2, 4, 1], dtype=torch.int32, device=device)
    prefix_dev = torch.tensor([ks[0] - 2, ks[1] - 4, ks[2] - 1], dtype=torch.int64, device=device)
    num_reqs_dev = torch.tensor([2], dtype=torch.int32, device=device)
    cu_q_r, seq_r = rag.refresh_ragged(q_lens=q_lens_dev, prefix_lens=prefix_dev, num_reqs=num_reqs_dev)
    assert cu_q_r.tolist() == [0, 2, 6, 6]
    assert seq_r.tolist() == [ks[0], ks[1], 0]
    assert torch.equal(rag.topk_length[0, :6], expected_visible[:6])
    assert torch.count_nonzero(rag.topk_length[0, 6:]).item() == 0
