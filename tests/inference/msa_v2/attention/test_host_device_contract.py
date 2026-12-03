"""Host/device contract of the public attention wrappers.

``plan()`` and ``run()`` never read device tensors back to the host: once the
compile and occupancy caches are warm, a fresh plan and its runs pass under
``torch.cuda.set_sync_debug_mode("error")``. Content checks run only behind
``MSA_V2_DEBUG_VALIDATE`` and are skipped during CUDA Graph capture.
"""

from __future__ import annotations

import contextlib

import pytest
import torch

from inference.msa_v2.attention import (
    BatchAttentionWithPagedKVCacheWrapper,
    BatchPrefillWithRaggedKVCacheWrapper,
)
from inference.msa_v2 import _debug_validate as debug_validate

from inference.msa_v2.attention.q8kv4.gqa128.interface import _Q8Kv4AttentionBackend

from .q8kv4.gqa128.test_paged_prefill import make_paged
from .q8kv4.gqa128.test_paged_prefill import plan as plan_paged_prefill
from .q8kv4.gqa128.test_paged_prefill import run as run_paged_prefill
from .q8kv4.gqa128.utils import make_inputs, plan, run
from .test_interface import _paged_inputs, _require_blackwell, _topk


@contextlib.contextmanager
def _no_host_sync():
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(previous)


def _warm_then_check(make_wrapper, plan_fn, run_fn):
    """Plan and run once eagerly (compiles, occupancy), then repeat on a fresh
    wrapper without any host synchronization; both outputs agree bit for bit."""
    warm = make_wrapper()
    plan_fn(warm)
    expected = run_fn(warm).clone()
    torch.cuda.synchronize()
    fresh = make_wrapper()
    with _no_host_sync():
        plan_fn(fresh)
        actual = run_fn(fresh)
        actual = run_fn(fresh)
    torch.cuda.synchronize()
    assert torch.equal(actual, expected)
    return fresh


@pytest.mark.parametrize(
    "qs,ks,paged",
    [
        ((7, 19), (513, 771), False),  # flat Q8KV4 prefill
        ((16,) * 33, (3968,) * 33, False),  # flat Q8KV4 on the decode kernels
        ((4, 4), (600, 900), True),  # paged Q8KV4 through the public wrapper
    ],
)
def test_q8kv4_plan_and_run_never_sync(qs, ks, paged):
    _require_blackwell()
    inputs = make_inputs(qs, ks, paged=paged)
    wrapper_type = BatchAttentionWithPagedKVCacheWrapper if paged else BatchPrefillWithRaggedKVCacheWrapper
    _warm_then_check(wrapper_type, lambda w: plan(inputs, w), lambda w: run(w, inputs))


@pytest.mark.parametrize("total_k", [None, 896 + 128 + 1792], ids=["unbounded", "total_k"])
def test_q8kv4_paged_prefill_plan_and_run_never_sync(total_k):
    _require_blackwell()
    inputs = make_paged((23, 5, 61), (789, 101, 1727), mode="mixed")
    _warm_then_check(
        _Q8Kv4AttentionBackend,
        lambda b: plan_paged_prefill(inputs, b, total_k=total_k),
        lambda b: run_paged_prefill(b, inputs),
    )


def test_q8kv8_paged_plan_and_run_never_sync():
    inputs = _paged_inputs((1, 2, 1), (600, 700, 800))
    _warm_then_check(
        BatchAttentionWithPagedKVCacheWrapper,
        lambda w: w.plan(inputs["cu_q"], inputs["seq_lens"], inputs["pages"]),
        lambda w: w.run(inputs["q"], inputs["paged_kv"], inputs["indices"], inputs["lengths"]),
    )


def test_q8kv8_flat_plan_and_run_never_sync():
    device = _require_blackwell()
    generator = torch.Generator(device=device).manual_seed(3)
    qs, ks = (5, 64), (4096, 8192)
    kv = (torch.randn((sum(ks), 1, 256), generator=generator, device=device) * 0.5).to(torch.float8_e4m3fn)
    q = (torch.randn((sum(qs), 128, 256), generator=generator, device=device) * 0.25).to(torch.float8_e4m3fn)
    indices, lengths = _topk(qs, ks, device, generator)
    cu_q = torch.tensor([0, qs[0], sum(qs)], dtype=torch.int32)
    cu_k = torch.tensor([0, ks[0], sum(ks)], dtype=torch.int32)
    seq_lens = torch.tensor(ks, dtype=torch.int32, device=device)
    out = torch.empty((sum(qs), 128, 192), dtype=torch.bfloat16, device=device)
    _warm_then_check(
        BatchAttentionWithPagedKVCacheWrapper,
        lambda w: w.plan(cu_q, seq_lens, cu_seqlens_k=cu_k),
        lambda w: w.run(q, kv, indices, lengths, out=out),
    )


def _plan_reused_pinned_then_run_on_side_stream(plan_fn, run_fn, host_offsets, out):
    """Plan from pinned host offsets while the stream is busy, overwrite them
    as a serving loop reusing its buffers would, and run on another stream.

    The run writes ``out`` (prefilled with NaN). Small device blocks freed as
    zeros just before the plan make a run that does not wait for the plan's
    uploads see empty offsets instead of a stale copy of the right ones.
    """
    pinned = [t.pin_memory() for t in host_offsets]
    out.fill_(float("nan"))
    zeros = [torch.zeros(128, dtype=torch.int32, device=out.device) for _ in range(64)]
    del zeros
    torch.cuda.synchronize()
    # Queue the plan's uploads behind ~0.1 s of device work.
    torch.cuda._sleep(200_000_000)
    wrapper = plan_fn(*pinned)
    for t in pinned:
        t.fill_(0)
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        run_fn(wrapper, out)
    torch.cuda.synchronize()
    return out


def test_flat_q8kv4_plan_owns_its_uploads():
    _require_blackwell()
    inputs = make_inputs((7, 19), (513, 771))
    reference = plan(inputs)
    expected = run(reference, inputs)
    torch.cuda.synchronize()

    def plan_fn(cu_q, cu_k):
        wrapper = BatchPrefillWithRaggedKVCacheWrapper()
        wrapper.plan(cu_q, cu_k)
        return wrapper

    actual = _plan_reused_pinned_then_run_on_side_stream(
        plan_fn,
        lambda w, out: run(w, inputs, out=out),
        (inputs.cu_q_host, inputs.cu_k_host),
        torch.empty_like(expected),
    )
    assert torch.equal(actual, expected)


def test_flat_q8kv8_plan_owns_its_uploads():
    device = _require_blackwell()
    generator = torch.Generator(device=device).manual_seed(3)
    qs, ks = (5, 64), (4096, 8192)
    kv = (torch.randn((sum(ks), 1, 256), generator=generator, device=device) * 0.5).to(torch.float8_e4m3fn)
    q = (torch.randn((sum(qs), 128, 256), generator=generator, device=device) * 0.25).to(torch.float8_e4m3fn)
    indices, lengths = _topk(qs, ks, device, generator)
    cu_q = torch.tensor([0, qs[0], sum(qs)], dtype=torch.int32)
    cu_k = torch.tensor([0, ks[0], sum(ks)], dtype=torch.int32)
    seq_lens = torch.tensor(ks, dtype=torch.int32, device=device)

    def plan_fn(host_q, host_k):
        wrapper = BatchAttentionWithPagedKVCacheWrapper()
        wrapper.plan(host_q, seq_lens, cu_seqlens_k=host_k)
        return wrapper

    reference = plan_fn(cu_q, cu_k)
    expected = reference.run(q, kv, indices, lengths)
    torch.cuda.synchronize()
    actual = _plan_reused_pinned_then_run_on_side_stream(
        plan_fn,
        lambda w, out: w.run(q, kv, indices, lengths, out=out),
        (cu_q, cu_k),
        torch.empty_like(expected),
    )
    assert torch.equal(actual, expected)


def test_flat_plan_rejects_device_cumulative_lengths():
    _require_blackwell()
    inputs = make_inputs((7, 19), (513, 771))
    with pytest.raises(ValueError, match="CPU"):
        BatchPrefillWithRaggedKVCacheWrapper().plan(inputs.cu_q, inputs.cu_k)
    with pytest.raises(ValueError, match="CPU"):
        BatchAttentionWithPagedKVCacheWrapper().plan(
            inputs.cu_q_host, inputs.cu_k.diff(), cu_seqlens_k=inputs.cu_k, kv_dtype=torch.uint8
        )


def _failing_check(*args, **kwargs):
    raise AssertionError("content check ran")


def test_debug_switch_runs_the_content_checks_outside_capture(monkeypatch):
    _require_blackwell()
    inputs = make_inputs((7, 19), (513, 771))
    wrapper = plan(inputs)
    run(wrapper, inputs)
    torch.cuda.synchronize()

    # Off (the default): run() never calls the checks.
    monkeypatch.setattr(debug_validate, "ENABLED", False)
    monkeypatch.setattr(wrapper._backend, "validate_metadata", _failing_check)
    run(wrapper, inputs)
    monkeypatch.undo()

    # On: run() checks this layer's TopK and rejects invalid contents.
    monkeypatch.setattr(debug_validate, "ENABLED", True)
    run(wrapper, inputs)
    lengths = inputs.lengths.clone()
    lengths[0, 0] = 129
    with pytest.raises(ValueError, match="topk_length"):
        wrapper.run(inputs.q, inputs.kv, inputs.indices, lengths, kv_scale=inputs.scales)

    # On, inside capture: the checks are skipped, so capture succeeds.
    out = torch.empty((sum(inputs.qs), 128, 192), dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        run(wrapper, inputs, out=out)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, run(wrapper, inputs))


def test_debug_switch_checks_paged_wrapper_runs(monkeypatch):
    inputs = _paged_inputs((1, 2, 1), (600, 700, 800))
    wrapper = BatchAttentionWithPagedKVCacheWrapper()
    wrapper.plan(inputs["cu_q"], inputs["seq_lens"], inputs["pages"])
    wrapper.run(inputs["q"], inputs["paged_kv"], inputs["indices"], inputs["lengths"])
    monkeypatch.setattr(debug_validate, "ENABLED", True)
    indices = inputs["indices"].clone()
    indices[0, 0, 0] = indices[0, 0, 1]
    with pytest.raises(ValueError, match="unique"):
        wrapper.run(inputs["q"], inputs["paged_kv"], indices, inputs["lengths"])
