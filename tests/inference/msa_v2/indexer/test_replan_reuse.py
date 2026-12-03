"""Replans of BatchIndexerWithPagedKVCacheWrapper: pooled row windows and schedule uploads."""

from __future__ import annotations

import gc
import weakref

import pytest
import torch

from inference.msa_v2.indexer import BatchIndexerWithPagedKVCacheWrapper
from tests.inference.msa_v2.unified.inputs import make_indexer_inputs
from tests.inference.msa_v2.unified.metadata import make_step

MAX_KV_LEN = 8192
# 512 rows per window at MAX_KV_LEN with FP32 scores.
SMALL_SCORE_BUDGET = 1 << 20


def _require_blackwell():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100 or SM103 is required")


def _inputs(kv_format, q_lens, kv_lens, seed):
    step = make_step(q_lens, kv_lens, seed=seed, max_kv_len=MAX_KV_LEN)
    q_dtype = torch.bfloat16 if kv_format == "q4kv4" else torch.float8_e4m3fn
    return step, make_indexer_inputs(step, layout="sglang", seed=seed, q_dtype=q_dtype)


def _plan(wrapper, step, budget=None):
    wrapper.plan(
        step.cu_seqlens_q,
        step.seq_lens,
        step.page_table,
        max_kv_len=MAX_KV_LEN,
        max_score_bytes=budget,
    )


def _run(wrapper, inputs, q=None):
    return wrapper.run(inputs.q if q is None else q, inputs.cache.k_cache, inputs.cache.k_scale)


def _fresh(kv_format, step, inputs, budget=None, *, use_fp16_score=False):
    wrapper = BatchIndexerWithPagedKVCacheWrapper(
        kv_format=kv_format, use_fp16_score=use_fp16_score
    )
    _plan(wrapper, step, budget)
    return tuple(t.clone() for t in _run(wrapper, inputs))


def test_acquire_inners_reuses_pool_and_releases_idle(monkeypatch: pytest.MonkeyPatch) -> None:
    created = []

    class _Inner:
        def __init__(self, device, **kwargs):
            self.device = device
            self.released = 0
            created.append(self)

        def release(self):
            self.released += 1

    monkeypatch.setattr("inference.msa_v2.indexer.interface.PagedIndexer", _Inner)
    wrapper = BatchIndexerWithPagedKVCacheWrapper(kv_format="q4kv4")
    dev0 = torch.device("cuda", 0)

    two = wrapper._acquire_inners(dev0, 2)
    assert len(created) == 2 and [i.released for i in created] == [0, 0]
    # Fewer windows reuse the prefix and release the idle tail.
    assert wrapper._acquire_inners(dev0, 1) == [two[0]]
    assert len(created) == 2 and [i.released for i in created] == [0, 1]
    # More windows append only the missing ones.
    assert wrapper._acquire_inners(dev0, 3)[:2] == two and len(created) == 3
    # A new device starts a new pool.
    switched = wrapper._acquire_inners(torch.device("cuda", 1), 1)
    assert switched[0] not in two and len(created) == 4


@pytest.mark.gpu
@pytest.mark.parametrize("kv_format", ["q8kv4", "q4kv4"])
def test_replans_behind_busy_stream_match_fresh_wrappers(kv_format: str) -> None:
    """Replans with new query layouts upload while earlier work is still queued."""
    _require_blackwell()
    layouts = [
        (3, 19), (7, 5, 11), (1, 1, 1, 1), (33, 2), (64,), (5, 90), (17, 17), (2, 3, 4, 5),
        (120, 1), (9,), (40, 41), (12, 1, 70),
    ]
    cases = [
        _inputs(kv_format, q_lens, tuple(max(q, 256) + 512 * (i % 5 + 1) for q in q_lens), 100 + i)
        for i, q_lens in enumerate(layouts)
    ]
    expected = [_fresh(kv_format, step, inputs) for step, inputs in cases]
    wrapper = BatchIndexerWithPagedKVCacheWrapper(kv_format=kv_format)
    torch.cuda.synchronize()
    sleep_done = torch.cuda.Event()
    torch.cuda._sleep(int(5e9))
    sleep_done.record()
    actual = []
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for step, inputs in cases:
            _plan(wrapper, step)
            actual.append(tuple(t.clone() for t in _run(wrapper, inputs)))
        assert not sleep_done.query(), "sleep completed before replans finished on host"
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    torch.cuda.synchronize()
    for got, want in zip(actual, expected):
        assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


@pytest.mark.gpu
@pytest.mark.parametrize("kv_format", ["q8kv4", "q4kv4"])
def test_multi_window_replans_behind_busy_stream(kv_format: str) -> None:
    """Shrinking and growing row-window counts while earlier runs are still queued."""
    _require_blackwell()
    cases = [
        _inputs(kv_format, (600, 600), (4096, 4096), 201),
        _inputs(kv_format, (5, 7), (1024, 2048), 202),
        _inputs(kv_format, (400, 400, 400), (4096, 4096, 4096), 203),
        _inputs(kv_format, (16,), (2048,), 204),
    ]
    expected = [_fresh(kv_format, step, inputs, SMALL_SCORE_BUDGET) for step, inputs in cases]
    wrapper = BatchIndexerWithPagedKVCacheWrapper(kv_format=kv_format)
    torch.cuda.synchronize()
    sleep_done = torch.cuda.Event()
    torch.cuda._sleep(int(5e9))
    sleep_done.record()
    actual = []
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        for step, inputs in cases:
            _plan(wrapper, step, SMALL_SCORE_BUDGET)
            actual.append(tuple(t.clone() for t in _run(wrapper, inputs)))
        assert not sleep_done.query(), "sleep completed before multi-window replans finished"
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    torch.cuda.synchronize()
    for got, want in zip(actual, expected):
        assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


@pytest.mark.gpu
@pytest.mark.parametrize("kv_format", ["q8kv4", "q4kv4"])
def test_fewer_windows_release_previous_step_q(kv_format: str) -> None:
    _require_blackwell()
    step_a, in_a = _inputs(kv_format, (600, 600), (4096, 4096), 11)
    step_b, in_b = _inputs(kv_format, (5, 7), (1024, 2048), 13)
    expected_b = _fresh(kv_format, step_b, in_b, SMALL_SCORE_BUDGET)

    wrapper = BatchIndexerWithPagedKVCacheWrapper(kv_format=kv_format)
    _plan(wrapper, step_a, SMALL_SCORE_BUDGET)
    assert len(wrapper._inners) == 3
    first = wrapper._inners[0]
    prev_page_table_ref = weakref.ref(wrapper._state["page_table"])
    prev_topk_idx_ref = weakref.ref(wrapper._state["topk_indices"])
    # One fresh Q per layer, as a model's activations would be.
    layer_q = []
    for _ in range(4):
        q = in_a.q.clone()
        _run(wrapper, in_a, q)
        layer_q.append(weakref.ref(q))
        del q
    _plan(wrapper, step_b, SMALL_SCORE_BUDGET)
    actual_b = _run(wrapper, in_b)
    torch.cuda.synchronize()
    gc.collect()

    assert wrapper._inners == [first]
    assert all(ref() is None for ref in layer_q)
    assert prev_page_table_ref() is None
    assert prev_topk_idx_ref() is None
    assert torch.equal(actual_b[0], expected_b[0]) and torch.equal(actual_b[1], expected_b[1])

    # The pooled windows are planned again when the step grows back.
    _plan(wrapper, step_a, SMALL_SCORE_BUDGET)
    assert wrapper._inners[0] is first and len(wrapper._inners) == 3
    expected_a = _fresh(kv_format, step_a, in_a, SMALL_SCORE_BUDGET)
    actual_a = _run(wrapper, in_a)
    assert torch.equal(actual_a[0], expected_a[0]) and torch.equal(actual_a[1], expected_a[1])


@pytest.mark.gpu
def test_fewer_windows_release_fused_window() -> None:
    """Releasing idle fused FP16-score windows drops bound Q activations."""
    _require_blackwell()
    # At MAX_KV_LEN with FP16 scores (2 B/el), 512 KiB holds 512 rows -> 3 windows for 1200 rows.
    step_a, in_a = _inputs("q4kv4", (600, 600), (4096, 4096), 31)
    step_b, in_b = _inputs("q4kv4", (5, 7), (1024, 2048), 33)
    budget = SMALL_SCORE_BUDGET // 2

    wrapper = BatchIndexerWithPagedKVCacheWrapper(kv_format="q4kv4", use_fp16_score=True)
    _plan(wrapper, step_a, budget)
    if not any(inner._fusion is not None for inner in wrapper._inners):
        pytest.skip("fused extend indexer not active on this GPU")
    assert len(wrapper._inners) == 3

    expected_b = _fresh("q4kv4", step_b, in_b, budget, use_fp16_score=True)
    layer_q = []
    for _ in range(4):
        q = in_a.q.clone()
        _run(wrapper, in_a, q)
        layer_q.append(weakref.ref(q))
        del q

    _plan(wrapper, step_b, budget)
    actual_b = _run(wrapper, in_b)
    torch.cuda.synchronize()
    gc.collect()

    assert len(wrapper._inners) == 1
    assert all(ref() is None for ref in layer_q)
    assert torch.equal(actual_b[0], expected_b[0]) and torch.equal(actual_b[1], expected_b[1])


@pytest.mark.gpu
@pytest.mark.parametrize("kv_format", ["q8kv4", "q4kv4"])
def test_wrapper_outlives_its_external_stream(kv_format: str) -> None:
    """Releasing a wrapper after its stream is destroyed touches no stream."""
    _require_blackwell()
    import cuda.bindings.driver as cuda

    step, inputs = _inputs(kv_format, (3, 19, 7), (512, 4096, 2048), 41)
    expected = _fresh(kv_format, step, inputs)
    err, raw = cuda.cuStreamCreate(cuda.CUstream_flags.CU_STREAM_NON_BLOCKING)
    assert err == cuda.CUresult.CUDA_SUCCESS, err
    stream = torch.cuda.ExternalStream(int(raw))
    stream.wait_stream(torch.cuda.current_stream())
    wrapper = BatchIndexerWithPagedKVCacheWrapper(kv_format=kv_format)
    with torch.cuda.stream(stream):
        _plan(wrapper, step)
        actual = tuple(t.clone() for t in _run(wrapper, inputs))
    stream.synchronize()
    (err,) = cuda.cuStreamDestroy(raw)
    assert err == cuda.CUresult.CUDA_SUCCESS, err
    del stream, wrapper
    gc.collect()
    # Let the caching host allocator process its pending blocks.
    torch.empty(1 << 16, dtype=torch.int32, pin_memory=True)
    torch.cuda.synchronize()
    assert torch.equal(actual[0], expected[0]) and torch.equal(actual[1], expected[1])


@pytest.mark.gpu
def test_device_switch_reallocates_workspace_buffers() -> None:
    """Replanning a wrapper on a second GPU moves workspace buffers to that GPU."""
    _require_blackwell()
    if torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 CUDA devices")

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    wrapper = BatchIndexerWithPagedKVCacheWrapper(kv_format="q4kv4", use_fp16_score=True)

    with torch.cuda.device(dev0):
        step0, in0 = _inputs("q4kv4", (600, 600), (4096, 4096), 51)
        _plan(wrapper, step0)
        _run(wrapper, in0)
        torch.cuda.synchronize(dev0)

    with torch.cuda.device(dev1):
        step1, in1 = _inputs("q4kv4", (600, 600), (4096, 4096), 53)
        expected1 = _fresh("q4kv4", step1, in1, use_fp16_score=True)
        _plan(wrapper, step1)
        actual1 = _run(wrapper, in1)
        torch.cuda.synchronize(dev1)

    assert all(
        t.device == dev1 for t in wrapper._workspace.values() if isinstance(t, torch.Tensor)
    )
    assert torch.equal(actual1[0], expected1[0]) and torch.equal(actual1[1], expected1[1])
