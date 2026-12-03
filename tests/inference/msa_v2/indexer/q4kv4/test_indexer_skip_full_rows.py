"""Q4KV4 plans with ``skip_full_rows``: rows the selection takes whole are not scored.

A plan with the option leaves every task (consecutive query rows of one request
in a row window) whose last row has at most 128 visible blocks unscored: its rows
hold the sentinel over ``[0, E_b)`` and nothing beyond. The selection of every
row is bitwise that of the same plan without the option, and the score rows of
every other task are bitwise unchanged. The batch wrapper turns the option on
for Q4KV4; these cases compare it with plans of the option off, across the
V = 127 / 128 / 129 boundary, forced-block configurations, all-short and mixed
decode batches, verify and prefill tasks that straddle 128 visible blocks, row
windows, and CUDA Graph replays whose lengths cross 2048 tokens.
"""

import pytest
import torch

from inference.msa_v2.indexer._backend import PagedIndexer
from inference.msa_v2.indexer.interface import BatchIndexerWithPagedKVCacheWrapper
from tests.inference.msa_v2.indexer.q4kv4.test_indexer_paged import _execution_watchdog
from tests.inference.msa_v2.unified.indexer_oracle import (
    check_selection_against_reference,
    check_selection_structure,
)
from tests.inference.msa_v2.unified.inputs import make_indexer_inputs
from tests.inference.msa_v2.unified.metadata import make_step

pytestmark = pytest.mark.gpu

SKIP_MAX_VISIBLE = 2048  # 128 visible blocks of 16 tokens
BLOCK = 16


def _require_sm100():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100-class device required")


def _stride(max_kv_len):
    return -(-(-(-max_kv_len // BLOCK)) // 32) * 32


def _skipped_rows(q_lens, kv_lens, window, panel):
    """Rows of ``window`` whose task (``panel`` consecutive rows of a request
    inside the window) ends on a row with at most 2048 visible tokens."""
    r0, r1 = window
    skipped = torch.zeros(max(r1 - r0, 1), dtype=torch.bool)
    start = 0
    for q, k in zip(q_lens, kv_lens):
        lo = max(r0 - start, 0)
        hi = min(r1 - start, q)
        for q_begin in range(lo, hi, panel):
            last = min(q_begin + panel, hi)
            if k - q + last <= SKIP_MAX_VISIBLE:
                skipped[start + q_begin - r0 : start + last - r0] = True
        start += q
    return skipped


def _row_ends(q_lens, kv_lens, window, stride):
    """E_b of every row of ``window``: the request's 32-block-aligned row length, at most the stride."""
    r0, r1 = window
    ends = []
    for q, k in zip(q_lens, kv_lens):
        ends += [min(stride, -(-(-(-k // BLOCK)) // 32) * 32)] * q
    return ends[r0:r1]


def _indexer(forced, use_fp16_score):
    return PagedIndexer(
        torch.device("cuda"),
        kv_format="q4kv4",
        use_fp16_score=use_fp16_score,
        init_blocks=forced[0],
        local_blocks=forced[1],
    )


def _run(indexer, inputs):
    indexer.score.fill_(float("nan"))
    with _execution_watchdog():
        idx, length = indexer.run(
            inputs.q, inputs.cache.k_cache, inputs.cache.k_scale, sm_scale=inputs.sm_scale
        )
    return idx[0].clone(), length[0].clone(), indexer.score.clone()


def _check_on_off(q_lens, kv_lens, max_kv_len, *, forced=(1, 9), use_fp16_score=False,
                  window=None, seed=0, reference=False):
    """One plan with ``skip_full_rows`` against the same plan without it."""
    _require_sm100()
    step = make_step(q_lens, kv_lens, device=torch.device("cuda"), max_kv_len=max_kv_len, seed=seed)
    inputs = make_indexer_inputs(step, q_dtype=torch.bfloat16, stale="nan_tail", seed=seed)
    rows = sum(q_lens)
    window = (0, rows) if window is None else window
    results = []
    panel = None
    for skip in (False, True):
        indexer = _indexer(forced, use_fp16_score)
        indexer.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=max_kv_len,
                     row_window=window, skip_full_rows=skip)
        panel = indexer._q4_panel
        results.append(_run(indexer, inputs))
        if skip:
            # A second run of the same plan is bitwise the same (the sentinel rows included).
            again = _run(indexer, inputs)
            bits = torch.int16 if use_fp16_score else torch.int32
            assert torch.equal(again[0], results[-1][0]) and torch.equal(again[1], results[-1][1])
            assert torch.equal(again[2].view(bits), results[-1][2].view(bits))
    (idx_off, len_off, score_off), (idx_on, len_on, score_on) = results
    assert torch.equal(idx_on, idx_off)
    assert torch.equal(len_on, len_off)
    bits = torch.int16 if use_fp16_score else torch.int32
    stride = score_on.shape[1]
    assert stride == _stride(max_kv_len)
    skipped = _skipped_rows(q_lens, kv_lens, window, panel)
    ends = _row_ends(q_lens, kv_lens, window, stride)
    sentinel = torch.tensor(-1e30, dtype=torch.float32).to(score_on.dtype)
    kept = (~skipped[: window[1] - window[0]]).nonzero().flatten().tolist()
    gone = skipped[: window[1] - window[0]].nonzero().flatten().tolist()
    if kept:
        k = torch.tensor(kept, device=score_on.device)
        assert torch.equal(score_on[k].view(bits), score_off[k].view(bits))
    for r in gone:
        end = ends[r]
        row = score_on[r]
        assert torch.equal(row[:end].view(bits), sentinel.expand(end).to(row.device).view(bits)), r
        assert torch.isnan(row[end:]).all(), r
    if reference:
        ref = inputs.reference(max_kv_len=max_kv_len, init_blocks=forced[0], local_blocks=forced[1])
        check_selection_structure(idx_on, len_on, ref.visible_blocks[window[0]:window[1]])
        if window == (0, rows):
            check_selection_against_reference(idx_on, ref)
    return len(gone), len(kept)


_BOUNDARY_KV = (2032, 2033, 2047, 2048, 2049, 2050, 2064, 2065, 4000, 17, 1, 129)


@pytest.mark.parametrize("forced", [(1, 9), (64, 64), (64, 63), (0, 1)])
@pytest.mark.parametrize("max_kv_len", [65536, 1048576])
def test_decode_boundary(forced, max_kv_len):
    """V = 127 / 128 (skipped), 129 / 130 (scored), very short and longer rows in one decode batch."""
    gone, kept = _check_on_off((1,) * len(_BOUNDARY_KV), _BOUNDARY_KV, max_kv_len, forced=forced, seed=3)
    assert gone == 7 and kept == 5


def test_decode_boundary_fp16():
    gone, kept = _check_on_off((1,) * len(_BOUNDARY_KV), _BOUNDARY_KV, 1048576, use_fp16_score=True, seed=4)
    assert gone == 7 and kept == 5


@pytest.mark.parametrize("batch", [64, 128, 256])
@pytest.mark.parametrize("max_kv_len", [65536, 1048576])
def test_all_short_decode(batch, max_kv_len):
    """Every row short: no task computes a tile; the score kernel only writes sentinels."""
    gen = torch.Generator().manual_seed(batch)
    kv = tuple(int(v) for v in torch.randint(1, SKIP_MAX_VISIBLE + 1, (batch,), generator=gen))
    gone, kept = _check_on_off((1,) * batch, kv, max_kv_len, seed=batch, reference=True)
    assert kept == 0 and gone == batch


@pytest.mark.parametrize("batch", [8, 128, 300])
def test_mixed_decode(batch):
    gen = torch.Generator().manual_seed(7 + batch)
    short = torch.randint(1, SKIP_MAX_VISIBLE + 1, (batch,), generator=gen)
    long = torch.randint(SKIP_MAX_VISIBLE + 1, 60000, (batch,), generator=gen)
    pick = torch.rand((batch,), generator=gen) < 0.5
    kv = tuple(int(v) for v in torch.where(pick, short, long))
    gone, kept = _check_on_off((1,) * batch, kv, 262144, seed=11, reference=True)
    assert gone > 0 and kept > 0


@pytest.mark.parametrize(
    "q_lens,kv_lens,max_kv_len",
    [
        # Verify windows straddling 2048 visible tokens (four-, eight- and sixteen-query tasks).
        ((4, 4, 4, 4), (2049, 2050, 2051, 2052), 65536),
        ((8, 8, 3, 0, 8), (2052, 2045, 2050, 9, 4000), 65536),
        ((16, 16, 5), (2063, 2047, 2049), 65536),
        # Prefill: thirty-two-query tasks, the earliest of a long request skipped.
        ((100,), (2100,), 65536),
        ((1024,), (1024,), 65536),
        ((4096,), (4096,), 65536),
        ((33, 1, 64, 0, 200), (2080, 5000, 2047, 3, 2240), 1048576),
    ],
)
def test_tasks_straddling_128_blocks(q_lens, kv_lens, max_kv_len):
    gone, kept = _check_on_off(q_lens, kv_lens, max_kv_len, seed=sum(kv_lens) % 997, reference=True)
    assert gone + kept == sum(q_lens)


@pytest.mark.parametrize(
    "q_lens,kv_lens,window",
    [
        ((4096,), (4096,), (1000, 3000)),
        ((40, 1, 1, 70), (2060, 100, 2049, 2110), (17, 111)),
        ((1,) * 64, tuple(1500 + 20 * i for i in range(64)), (5, 61)),
    ],
)
def test_row_window(q_lens, kv_lens, window):
    """Tasks of a row window end at its boundary: the last stored row decides."""
    _check_on_off(q_lens, kv_lens, 65536, window=window, seed=29)


def _wrapper_topk(wrapper, inputs):
    with _execution_watchdog():
        idx, length = wrapper.run(inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
    return idx[0].clone(), length[0].clone()


def _off_topk(step, seq_lens, inputs, max_kv_len, forced=(1, 9)):
    indexer = _indexer(forced, False)
    indexer.plan(step.cu_seqlens_q, seq_lens, step.page_table, max_kv_len=max_kv_len)
    idx, length, _ = _run(indexer, inputs)
    return idx, length


@pytest.mark.parametrize("budget", [None, 4 * 4096 * 4])
def test_wrapper_windows_match_complete_surface(budget):
    """The wrapper (option on) over class and budget windows selects as one plan without the option."""
    _require_sm100()
    q_lens = (1, 1, 8, 1, 40, 0, 1, 16, 1)
    kv_lens = (2048, 2049, 2052, 60000, 2070, 5, 17, 2056, 1999)
    step = make_step(q_lens, kv_lens, device=torch.device("cuda"), max_kv_len=65536, seed=31)
    inputs = make_indexer_inputs(step, q_dtype=torch.bfloat16, stale="nan_tail", seed=31)
    wrapper = BatchIndexerWithPagedKVCacheWrapper(kv_format="q4kv4")
    wrapper.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=65536, max_score_bytes=budget)
    assert all(inner._skip_full_rows for inner in wrapper._inners)
    if budget is not None:
        assert len(wrapper._inners) > 2
    got = _wrapper_topk(wrapper, inputs)
    want = _off_topk(step, step.seq_lens, inputs, 65536)
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
    reference = inputs.reference(max_kv_len=65536, init_blocks=1, local_blocks=9)
    check_selection_structure(got[0], got[1], reference.visible_blocks)
    check_selection_against_reference(got[0], reference)


@pytest.mark.parametrize("refresh_in_graph", [False, True])
def test_graph_replay_lengths_cross_2048(refresh_in_graph):
    """A captured run stays exact while ``seq_lens`` moves rows across 2048 tokens (refreshed eagerly by
    ``plan`` or inside the graph): the decision follows the device lengths of every refresh."""
    _require_sm100()
    q_lens = (1, 1, 1, 4, 8, 1, 32, 1)
    long = (2100, 2049, 9000, 2056, 2060, 4000, 2200, 2300)
    short = (2048, 1000, 2047, 2051, 2044, 4000, 2040, 1)
    step = make_step(q_lens, long, device=torch.device("cuda"), max_kv_len=65536, seed=41)
    inputs = make_indexer_inputs(step, q_dtype=torch.bfloat16, stale="nan_tail", seed=41)
    lengths = {
        "long": torch.tensor(long, dtype=torch.int32, device="cuda"),
        "short": torch.tensor(short, dtype=torch.int32, device="cuda"),
    }
    seq = lengths["long"].clone()
    wrapper = BatchIndexerWithPagedKVCacheWrapper(kv_format="q4kv4")
    wrapper.plan(step.cu_seqlens_q, seq, step.page_table, max_kv_len=65536)
    args = (inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
    wrapper.run(*args)
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        if refresh_in_graph:
            for inner in wrapper._inners:
                inner.refresh()
        out_idx, out_len = wrapper.run(*args)
    torch.cuda.current_stream().wait_stream(stream)
    for name in ("short", "long", "short", "short", "long"):
        seq.copy_(lengths[name])
        if refresh_in_graph:
            wrapper._state["seq_lens"].copy_(seq)
        else:
            wrapper.plan(step.cu_seqlens_q, seq, step.page_table, max_kv_len=65536)
        with _execution_watchdog():
            graph.replay()
        want = _off_topk(step, lengths[name], inputs, 65536)
        assert torch.equal(out_idx[0], want[0]), name
        assert torch.equal(out_len[0], want[1]), name


def test_option_checks():
    _require_sm100()
    step = make_step((1, 1), (2000, 3000), device=torch.device("cuda"), max_kv_len=4096, seed=5)
    inputs = make_indexer_inputs(step, q_dtype=torch.bfloat16, stale="nan_tail", seed=5)
    indexer = _indexer((1, 9), False)
    indexer.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=4096, skip_full_rows=True)
    with pytest.raises(ValueError, match="select=False"):
        indexer.run(inputs.q, inputs.cache.k_cache, inputs.cache.k_scale, select=False)
    with pytest.raises(TypeError):
        indexer.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=4096, skip_full_rows=1)
    q8 = PagedIndexer(torch.device("cuda"))
    with pytest.raises(ValueError, match="q4kv4"):
        q8.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=4096, skip_full_rows=True)
    # Replanning without the option serves select=False again.
    indexer.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=4096)
    with _execution_watchdog():
        indexer.run(inputs.q, inputs.cache.k_cache, inputs.cache.k_scale, select=False)
