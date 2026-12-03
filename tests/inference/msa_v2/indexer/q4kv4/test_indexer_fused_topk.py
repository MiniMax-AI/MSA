"""Fused score + exact TopK extend windows of the Q4KV4 batch indexer (SM103, FP16 scores).

On SM103 a row window with FP16 scores whose two-kernel plan uses the 32-query family and that has at least
``min_fused_tasks(grid)`` tasks runs one fused kernel that scores the rows and selects their exact top-128 blocks. The
claim tests check those rules on host plan facts. The GPU cases plan the same step twice, once with the fused kernel
and once on the two-kernel route, and require bitwise equal selections, the selection against the oracle within the
score tolerance, a zeroed counter buffer after every call and replay, and the same results after a refresh over
grown lengths, in CUDA Graph replays and with new Q buffers.
"""

import dataclasses
from types import SimpleNamespace

import pytest
import torch

from inference.msa_v2.indexer import BatchIndexerWithPagedKVCacheWrapper, _fused_topk
from inference.msa_v2.indexer._backend import PagedIndexer
from inference.msa_v2.indexer.common.score_occupancy import stream_sm_count
from inference.msa_v2.indexer.interface import DEFAULT_INIT_BLOCKS, DEFAULT_LOCAL_BLOCKS
from inference.msa_v2.indexer.q4kv4 import fused_extend_plan
from tests.inference.msa_v2.indexer.q4kv4.test_indexer_paged import _execution_watchdog
from tests.inference.msa_v2.indexer.q8kv4.test_indexer_paged import assert_warm_run_is_allocation_free
from tests.inference.msa_v2.unified.indexer_oracle import (
    check_selection_against_reference,
    check_selection_structure,
)
from tests.inference.msa_v2.unified.inputs import make_indexer_inputs
from tests.inference.msa_v2.unified.metadata import make_step

# The package conftest keeps the other modules on the two-kernel route.
FUSED_TOPK = True

FORCED = [(0, 1), (1, 9)]
# Forced blocks that leave no ranked winner (need == 0) or few of them.
EXTREME_FORCED = [(64, 64), (0, 128), (1, 32)]
# Windows with at least one 32-query task per CTA of a 148-SM stream (single requests, mixed batches, and decode-sized
# requests next to longer ones).
EXTEND_CASES = [
    # (q_lens, kv_lens, max_kv_len)
    ((4096,), (40000,), 65536),
    ((2048, 2048), (30000, 60000), 65536),
    ((4800,), (40000,), 65536),
    ((3000, 2000), (3000, 60000), 65536),
    ((2048, 3000, 64, 17), (10000, 30000, 5000, 40000), 65536),
    ((1, 300, 4, 0, 16, 4800), (30000, 40000, 9000, 500, 60000, 20000), 65536),
]
# The 32768- and 65536-block TopK tiers.
LONG_KV_CASES = [
    ((4800,), (524288,), 524288),
    ((4800, 64), (1048576, 300000), 1048576),
]


def _context(**overrides):
    ctx = _fused_topk.LaunchContext(
        launch=SimpleNamespace(grid_x=148),
        arch=(10, 3),
        score_dtype=torch.float16,
        scale_split=True,
        forced=(1, 9),
        q4_panel=32,
        rows=148 * 32,
        num_tasks=148,
    )
    return dataclasses.replace(ctx, **overrides)


def test_claim_rules():
    assert fused_extend_plan.plan_launch(_context()) is not None
    assert fused_extend_plan.plan_launch(_context(num_tasks=128)) is not None
    assert fused_extend_plan.plan_launch(_context(num_tasks=74)) is not None
    assert fused_extend_plan.plan_launch(_context(num_tasks=73)) is None
    assert fused_extend_plan.plan_launch(_context(num_tasks=4096)) is not None
    assert fused_extend_plan.plan_launch(_context(score_dtype=torch.float32)) is None
    assert fused_extend_plan.plan_launch(_context(arch=(10, 0))) is None
    for panel in (1, 4, 8, 16):
        assert fused_extend_plan.plan_launch(_context(q4_panel=panel)) is None
    for forced in EXTREME_FORCED:
        assert fused_extend_plan.plan_launch(_context(forced=forced)) is not None
    # The task-count bound follows ceil(grid / 2) (and >= ceil(grid / SEGMENT_COST)).
    assert fused_extend_plan.plan_launch(_context(launch=SimpleNamespace(grid_x=74), num_tasks=37)) is not None
    assert fused_extend_plan.plan_launch(_context(launch=SimpleNamespace(grid_x=74), num_tasks=36)) is None
    assert fused_extend_plan.plan_launch(_context(launch=SimpleNamespace(grid_x=257), num_tasks=4096)) is None


# ---------------------------------------------------------------------------------------------------------- GPU cases


def _require_sm103():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("SM103 device required")


def _stream_sms() -> int:
    return stream_sm_count(torch.device("cuda"))


def _require_claim(q_lens):
    if sum(-(-q // 32) for q in q_lens) < fused_extend_plan.min_fused_tasks(_stream_sms()):
        pytest.skip("the case has fewer 32-query tasks than min_fused_tasks(SMs)")


def _indexer(*, forced, fp16=True, scale_order="split"):
    return PagedIndexer(
        torch.device("cuda"),
        kv_format="q4kv4",
        use_fp16_score=fp16,
        scale_order=scale_order,
        init_blocks=forced[0],
        local_blocks=forced[1],
    )


def _plan_pair(monkeypatch, step, *, max_kv_len, forced, scale_order="split", skip_full_rows=False):
    """``(fused, two_kernel)`` indexers planned on the same step."""
    fused = _indexer(forced=forced, scale_order=scale_order)
    fused.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=max_kv_len,
               skip_full_rows=skip_full_rows)
    assert fused._fusion is not None
    two = _indexer(forced=forced, scale_order=scale_order)
    with monkeypatch.context() as patch:
        patch.setattr(_fused_topk, "claim_window", lambda ctx: None)
        two.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=max_kv_len,
                 skip_full_rows=skip_full_rows)
    assert two._fusion is None
    return fused, two


def _warm(indexer, inputs, q=None, *, select=True):
    """Bind (and on first use compile) one layer outside the bounded execution phase."""
    q = inputs.q if q is None else q
    args = (q, inputs.cache.k_cache, inputs.cache.k_scale, inputs.sm_scale)
    if select and indexer._fusion is not None:
        indexer._fusion.bind(*args)
    else:
        indexer._bind(*args, select)


def _assert_counters_zero(indexer):
    fusion = indexer._fusion
    torch.cuda.synchronize()
    assert int(torch.count_nonzero(fusion._zero[: fusion._zero_words])) == 0


def _run(indexer, inputs, q=None, *, select=True):
    with _execution_watchdog():
        ids, lengths = indexer.run(
            inputs.q if q is None else q, inputs.cache.k_cache, inputs.cache.k_scale, sm_scale=inputs.sm_scale,
            select=select,
        )
    if select and indexer._fusion is not None:
        _assert_counters_zero(indexer)
    return ids.clone(), lengths.clone()


def _check_against_oracle(ids, lengths, inputs, *, max_kv_len, forced):
    reference = inputs.reference(max_kv_len=max_kv_len, init_blocks=forced[0], local_blocks=forced[1])
    check_selection_structure(ids, lengths, reference.visible_blocks)
    check_selection_against_reference(ids, reference, rtol=1e-4 + 2**-11)


def _compare_pair(monkeypatch, q_lens, kv_lens, max_kv_len, forced, *, scale_order="split", skip_full_rows=False,
                  seed=5):
    step = make_step(
        q_lens, kv_lens, device=torch.device("cuda"), page_mode="permuted", max_kv_len=max_kv_len, seed=seed
    )
    inputs = make_indexer_inputs(step, scale_order=scale_order, q_dtype=torch.bfloat16, stale="nan_tail", seed=7)
    fused, two = _plan_pair(monkeypatch, step, max_kv_len=max_kv_len, forced=forced, scale_order=scale_order,
                            skip_full_rows=skip_full_rows)
    _warm(fused, inputs)
    _warm(two, inputs)
    got = _run(fused, inputs)
    want = _run(two, inputs)
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
    _check_against_oracle(*got, inputs, max_kv_len=max_kv_len, forced=forced)
    return step, inputs, fused, two, got


@pytest.mark.gpu
@pytest.mark.parametrize("forced", FORCED)
@pytest.mark.parametrize("q_lens,kv_lens,max_kv_len", EXTEND_CASES)
def test_fused_selection_matches_two_kernel(monkeypatch, q_lens, kv_lens, max_kv_len, forced):
    _require_sm103()
    _require_claim(q_lens)
    _, inputs, fused, two, got = _compare_pair(monkeypatch, q_lens, kv_lens, max_kv_len, forced)
    # A second call leaves the kernel's counters zero: the same selection again.
    again = _run(fused, inputs)
    assert torch.equal(again[0], got[0]) and torch.equal(again[1], got[1])
    # A new Q buffer of the same layout rebinds the fused launch.
    q2 = inputs.q.neg()
    _warm(fused, inputs, q2)
    _warm(two, inputs, q2)
    assert torch.equal(_run(fused, inputs, q2)[0], _run(two, inputs, q2)[0])


@pytest.mark.gpu
@pytest.mark.parametrize("skip_full_rows", [False, True])
def test_production_plan_options_match_two_kernel(monkeypatch, skip_full_rows):
    """The batch wrapper's Q4KV4 plans use ``skip_full_rows``; the two-kernel baseline uses the same option."""
    _require_sm103()
    q_lens = (4800, 64, 3)
    _require_claim(q_lens)
    _compare_pair(monkeypatch, q_lens, (40000, 100, 9000), 65536, (1, 9), skip_full_rows=skip_full_rows)


@pytest.mark.gpu
@pytest.mark.parametrize("forced", FORCED)
def test_natural_scale_order(monkeypatch, forced):
    _require_sm103()
    q_lens = (3000, 2000)
    _require_claim(q_lens)
    _compare_pair(monkeypatch, q_lens, (3000, 60000), 65536, forced, scale_order="natural")


@pytest.mark.gpu
@pytest.mark.parametrize("forced", EXTREME_FORCED)
def test_extreme_forced_blocks(monkeypatch, forced):
    _require_sm103()
    q_lens = (4800, 33)
    _require_claim(q_lens)
    _compare_pair(monkeypatch, q_lens, (40000, 600), 65536, forced)


@pytest.mark.gpu
@pytest.mark.parametrize("q_lens,kv_lens,max_kv_len", LONG_KV_CASES)
def test_long_kv_tiers(monkeypatch, q_lens, kv_lens, max_kv_len):
    _require_sm103()
    _require_claim(q_lens)
    _compare_pair(monkeypatch, q_lens, kv_lens, max_kv_len, (1, 9))


@pytest.mark.gpu
@pytest.mark.parametrize("forced", FORCED)
def test_two_level_piece_merge(monkeypatch, forced):
    """One long 32-query task next to ``SMs - 1`` short ones: the cost-balanced ranges split the long task over far
    more than 16 CTAs, so its rows merge through the two-level tree."""
    _require_sm103()
    short = 32 * (_stream_sms() - 1)
    _compare_pair(monkeypatch, (32, short), (1048576, short), 1048576, forced)


@pytest.mark.gpu
def test_select_false_on_a_claimed_window(monkeypatch):
    _require_sm103()
    q_lens, kv_lens = (4800,), (40000,)
    _require_claim(q_lens)
    step = make_step(q_lens, kv_lens, device=torch.device("cuda"), max_kv_len=65536, seed=29)
    inputs = make_indexer_inputs(step, q_dtype=torch.bfloat16, stale="nan_tail", seed=31)
    # A plan with skip_full_rows rejects select=False, claimed or not.
    skipped, _ = _plan_pair(monkeypatch, step, max_kv_len=65536, forced=(1, 9), skip_full_rows=True)
    with pytest.raises(ValueError, match="skip_full_rows"):
        skipped.run(inputs.q, inputs.cache.k_cache, inputs.cache.k_scale, sm_scale=inputs.sm_scale, select=False)
    # Without it, select=False runs the two-kernel score launch: the complete score surface.
    fused, two = _plan_pair(monkeypatch, step, max_kv_len=65536, forced=(1, 9))
    _warm(fused, inputs, select=False)
    _warm(two, inputs, select=False)
    # Slots past each row's written range are not written: give both surfaces the same contents first.
    fused.score.fill_(0)
    two.score.fill_(0)
    _run(fused, inputs, select=False)
    _run(two, inputs, select=False)
    torch.cuda.synchronize()
    assert torch.equal(fused.score, two.score)


@pytest.mark.gpu
@pytest.mark.parametrize("forced", FORCED)
def test_fused_graph_replay_after_refresh(monkeypatch, forced):
    _require_sm103()
    q_lens = (40, 1, 33, 4800)
    _require_claim(q_lens)
    max_kv_len = 65536
    step = make_step(q_lens, (3000, 9000, 120, 20000), device=torch.device("cuda"), max_kv_len=max_kv_len, seed=13)
    layers = [make_indexer_inputs(step, q_dtype=torch.bfloat16, stale="nan_tail", seed=i) for i in range(2)]
    fused, two = _plan_pair(monkeypatch, step, max_kv_len=max_kv_len, forced=forced)
    for inputs in layers:
        _warm(fused, inputs)
        _warm(two, inputs)
    eager = [_run(fused, inputs) for inputs in layers]
    bindings = dict(fused._bindings)
    outputs = [(torch.empty_like(ids), torch.empty_like(lengths)) for ids, lengths in eager]
    # A Q buffer that was never bound before the capture: the run binds it during capture (host only) without
    # adding it to the eager bindings.
    fresh_q = layers[1].q.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        fused.refresh()
        for i, inputs in enumerate(layers):
            q = fresh_q if i == 1 else inputs.q
            ids, lengths = fused.run(q, inputs.cache.k_cache, inputs.cache.k_scale, sm_scale=inputs.sm_scale)
            outputs[i][0].copy_(ids)
            outputs[i][1].copy_(lengths)
    torch.cuda.current_stream().wait_stream(stream)
    assert set(fused._bindings) == set(bindings)
    assert all(fused._bindings[k][0] == bindings[k][0] for k in bindings)
    with _execution_watchdog():
        graph.replay()
    _assert_counters_zero(fused)
    for got, want in zip(outputs, eager):
        assert all(torch.equal(a, b) for a, b in zip(got, want))
    for grown in ((3001, 9128, 130, 20300), (4100, 9300, 1000, 21800)):
        table = step.host_page_table()
        last = torch.tensor([int(table[b, (kv - 1) // 128]) for b, kv in enumerate(step.kv_lens)])
        new = step.grow(grown)
        for i, inputs in enumerate(layers):
            inputs.cache.fill_pages(torch.cat((last, new)), seed=sum(grown) + i)
            inputs.cache.poison_tails(step)
            inputs.q.neg_()
        fresh_q.copy_(layers[1].q)
        with _execution_watchdog():
            graph.replay()
        _assert_counters_zero(fused)
        two.refresh()
        for i, inputs in enumerate(layers):
            want = _run(two, inputs)
            assert torch.equal(outputs[i][0], want[0]) and torch.equal(outputs[i][1], want[1])
            _check_against_oracle(*want, inputs, max_kv_len=max_kv_len, forced=forced)


@pytest.mark.gpu
def test_wrapper_row_windows(monkeypatch):
    """The batch wrapper split into row windows by a small score budget: three fused windows (two of them starting
    inside the request) share one scratch buffer and write into the wrapper's output views; the last window has fewer
    tasks than SMs and keeps the two-kernel route. The selection equals the two-kernel wrapper's, bit for bit, and a
    warm run neither allocates nor synchronizes."""
    _require_sm103()
    max_kv_len = 32768
    window_rows = 32 * (_stream_sms() + 12)
    q_len = 3 * window_rows + 1000
    step = make_step((q_len,), (q_len + 2000,), device=torch.device("cuda"), max_kv_len=max_kv_len, seed=37)
    inputs = make_indexer_inputs(step, q_dtype=torch.bfloat16, layout="sglang", stale="nan_tail", seed=41)
    # FP16 score rows of ceil(max_kv_len / 16) blocks: the budget holds exactly window_rows rows.
    budget = window_rows * 2 * (max_kv_len // 16)

    def planned(claims: bool):
        wrapper = BatchIndexerWithPagedKVCacheWrapper(kv_format="q4kv4", use_fp16_score=True)
        with monkeypatch.context() as patch:
            if not claims:
                patch.setattr(_fused_topk, "claim_window", lambda ctx: None)
            wrapper.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=max_kv_len,
                         max_score_bytes=budget)
        for inner in wrapper._inners:
            _warm(inner, inputs)
        return wrapper

    fused = planned(True)
    two = planned(False)
    assert [inner._fusion is not None for inner in fused._inners] == [True, True, True, False]
    assert len({inner._fusion.runner._view.scratch.untyped_storage().data_ptr() for inner in fused._inners[:3]}) == 1
    args = (inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
    with _execution_watchdog():
        got = tuple(t.clone() for t in fused.run(*args))
        want = tuple(t.clone() for t in two.run(*args))
    for inner in fused._inners[:3]:
        _assert_counters_zero(inner)
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
    _check_against_oracle(*got, inputs, max_kv_len=max_kv_len, forced=(DEFAULT_INIT_BLOCKS, DEFAULT_LOCAL_BLOCKS))
    assert_warm_run_is_allocation_free(fused, args, got)
