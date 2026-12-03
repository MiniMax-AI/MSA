"""CUDA Graph replay and compile-cache gates for TP1 paged Q8KV8 attention
planned through BatchAttentionWithPagedKVCacheWrapper."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from inference.msa_v2.common.device_limits import device_sm_count
from inference.msa_v2.attention._dispatch import select_family
from tests.inference.msa_v2.attention.q8kv8.gqa128.decode_utils import (
    PAGE_SIZE,
    assert_topk_contract,
    assert_tp1_decode_close,
    make_tp1_inputs,
    make_tp1_layer,
    tp1_decode_reference,
)

pytestmark = pytest.mark.gpu

LAYERS_PER_STEP = 4


def _require_blackwell() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    device = torch.device("cuda")
    if torch.cuda.get_device_capability(device) not in ((10, 0), (10, 3)):
        pytest.skip("TP1 decode requires SM100 or SM103")
    return device


def _cu_seqlens_q(inputs) -> torch.Tensor:
    batch_size = inputs.page_table.shape[0]
    return torch.arange(batch_size + 1, dtype=torch.int32) * inputs.q_len_per_req


def _pages(inputs) -> torch.Tensor:
    """The ``[pages, 128, 256]`` pool view of the fixture's one-head pages."""

    return inputs.paged_kv.view(-1, *inputs.paged_kv.shape[2:])


def _plan(wrapper, inputs, *, page_table=None, seq_lens=None, sm_scale=None) -> None:
    wrapper.plan(
        _cu_seqlens_q(inputs),
        inputs.seq_lens if seq_lens is None else seq_lens,
        inputs.page_table if page_table is None else page_table,
        sm_scale=inputs.sm_scale if sm_scale is None else sm_scale,
    )


def _run(wrapper, layer, out=None) -> torch.Tensor:
    return wrapper.run(
        layer.q, _pages(layer), layer.topk_indices, layer.topk_length, out=out
    )


def _family(inputs, device: torch.device) -> str:
    """Family the wrapper plans for these inputs on ``device``."""

    batch_size = inputs.page_table.shape[0]
    return select_family(
        (inputs.q_len_per_req,) * batch_size,
        torch.float8_e4m3fn,
        device_sm_count(device),
        torch.cuda.get_device_capability(device),
        capacity=inputs.page_table.shape[1] * PAGE_SIZE,
    )


def _forbid_device_reads(patch: pytest.MonkeyPatch) -> None:
    """Fail on host synchronization and on host reads of CUDA tensors."""

    def fail(*args, **kwargs):
        raise AssertionError("run must not synchronize or read device data")

    def host_only(method):
        def guarded(self, *args, **kwargs):
            if self.is_cuda:
                fail()
            return method(self, *args, **kwargs)

        return guarded

    for name in ("cpu", "item", "tolist"):
        patch.setattr(torch.Tensor, name, host_only(getattr(torch.Tensor, name)))
    patch.setattr(torch.cuda, "synchronize", fail)


def _copy_layer(destination, source) -> None:
    """Rewrite one captured layer's TopK, Q and KV contents in place."""

    for name in ("topk_indices", "topk_length", "q", "paged_kv"):
        getattr(destination, name).copy_(getattr(source, name))


def _assert_empty_rows_are_exact_zero(actual: torch.Tensor, inputs) -> None:
    """Require positive-zero BF16 bits for every query with no selected blocks."""

    empty_rows = inputs.topk_length.view(-1) == 0
    assert bool(empty_rows.any()), "fixture must contain at least one empty query row"
    empty_bits = actual[empty_rows].view(torch.uint16)
    assert torch.equal(empty_bits, torch.zeros_like(empty_bits)), (
        "every empty query row must contain exact positive-zero bits"
    )


@pytest.mark.parametrize(
    ("q_len_per_req", "batch_size", "sm_scale"),
    (
        (8, 1, 5.0 / 64.0),
        (16, 1, 3.0 / 64.0),
        (8, 2, 1.0 / 16.0),
        (16, 2, 5.0 / 64.0),
        (16, 3, 1.0 / 16.0),
        (8, 4, 3.0 / 64.0),
        (16, 4, 1.0 / 16.0),
        (8, 8, 5.0 / 64.0),
        (16, 8, 3.0 / 64.0),
        (8, 16, 1.0 / 16.0),
        (16, 16, 5.0 / 64.0),
        (8, 32, 3.0 / 64.0),
        (16, 32, 1.0 / 16.0),
        (8, 33, 5.0 / 64.0),
        (8, 64, 5.0 / 64.0),
        (16, 64, 3.0 / 64.0),
        (8, 128, 1.0 / 16.0),
    ),
    ids=lambda value: str(value),
)
def test_ragged_page_permuted_batch_graph_replay_is_correct_and_deterministic(
    monkeypatch: pytest.MonkeyPatch,
    q_len_per_req: int,
    batch_size: int,
    sm_scale: float,
) -> None:
    from inference.msa_v2.attention import BatchAttentionWithPagedKVCacheWrapper

    device = _require_blackwell()
    inputs = make_tp1_inputs(
        q_len_per_req,
        device=device,
        batch_size=batch_size,
        sm_scale=sm_scale,
        compact=batch_size > 2,
    )
    # One decode step: the request metadata is shared and every layer brings
    # its own TopK, Q and a KV cache of a different capacity.
    layers = [inputs] + [
        make_tp1_layer(inputs, layer, extra_pages=layer)
        for layer in range(1, LAYERS_PER_STEP)
    ]
    for layer in layers:
        assert_topk_contract(layer)
    expected = tp1_decode_reference(inputs)
    last_expected = tp1_decode_reference(layers[-1])
    wrapper = BatchAttentionWithPagedKVCacheWrapper()
    _plan(wrapper, inputs)
    outs = [
        torch.empty(
            (inputs.q.shape[0], 128, 192),
            dtype=torch.bfloat16,
            device=device,
        )
        for _ in layers
    ]

    def run_step() -> None:
        for layer, out in zip(layers, outs):
            _run(wrapper, layer, out)

    # Compilation, allocation and planning precede capture. Each captured
    # layer is one destination-passing attention that translates its TopK.
    run_step()
    torch.cuda.synchronize()
    assert_tp1_decode_close(outs[0], expected)
    assert_tp1_decode_close(outs[-1], last_expected)
    for layer, out in zip(layers, outs):
        _assert_empty_rows_are_exact_zero(out, layer)
    eager = [out.clone() for out in outs]

    # After warmup a run neither allocates, synchronizes nor reads device
    # data, and returns the caller's output buffer.
    torch.cuda.synchronize()
    allocations = torch.cuda.memory_stats(device)["allocation.all.allocated"]
    with monkeypatch.context() as patch:
        _forbid_device_reads(patch)
        for layer, out in zip(layers, outs):
            assert _run(wrapper, layer, out) is out
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats(device)["allocation.all.allocated"] == allocations
    for out, reference in zip(outs, eager):
        assert torch.equal(out, reference)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_step()

    for out in outs:
        out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    for out, reference in zip(outs, eager):
        assert torch.equal(out, reference), "graph replay must match eager bits"

    graph.replay()
    graph.replay()
    torch.cuda.synchronize()
    for out, reference in zip(outs, eager):
        assert torch.equal(out, reference), "graph replay must be deterministic"

    # A captured step reads every layer's current TopK, Q and KV contents.
    _copy_layer(inputs, make_tp1_layer(inputs, LAYERS_PER_STEP))
    assert_topk_contract(inputs)
    changed_expected = tp1_decode_reference(inputs)
    graph.replay()
    torch.cuda.synchronize()
    assert_tp1_decode_close(outs[0], changed_expected)
    _assert_empty_rows_are_exact_zero(outs[0], inputs)
    assert not torch.equal(outs[0], eager[0])
    for out, reference in zip(outs[1:], eager[1:]):
        assert torch.equal(out, reference)
    changed_eager = torch.empty_like(outs[0])
    _run(wrapper, inputs, changed_eager)
    torch.cuda.synchronize()
    assert torch.equal(outs[0], changed_eager)

    # The next step keeps B, qlen and page-table width: replanning refreshes
    # the plan-owned metadata in place and the old graph stays replayable.
    next_page_table = inputs.page_table.flip(1).contiguous()
    next_seq_lens = inputs.seq_lens - 5
    caller_page_table = next_page_table.clone()
    caller_seq_lens = next_seq_lens.clone()
    state, rows = wrapper._state, wrapper._rows
    plan_page_table = state["page_table"]
    _plan(wrapper, inputs, page_table=caller_page_table, seq_lens=caller_seq_lens)
    assert wrapper._state is state
    assert wrapper._rows is rows
    assert wrapper._state["page_table"] is plan_page_table
    caller_page_table.fill_(-1)
    caller_seq_lens.zero_()
    next_layers = []
    for index, layer in enumerate(layers):
        source = make_tp1_layer(
            inputs,
            LAYERS_PER_STEP + 1 + index,
            page_table=next_page_table,
            seq_lens=next_seq_lens,
            extra_pages=index,
        )
        _copy_layer(layer, source)
        next_layers.append(
            dataclasses.replace(
                layer, page_table=next_page_table, seq_lens=next_seq_lens
            )
        )
        assert_topk_contract(next_layers[-1])
    graph.replay()
    torch.cuda.synchronize()
    assert_tp1_decode_close(outs[0], tp1_decode_reference(next_layers[0]))
    fresh = BatchAttentionWithPagedKVCacheWrapper()
    _plan(fresh, inputs, page_table=next_page_table, seq_lens=next_seq_lens)
    for layer, out in zip(next_layers, outs):
        _assert_empty_rows_are_exact_zero(out, layer)
        assert torch.equal(out, _run(fresh, layer))
    # Captured Graphs bake in the scale, so a new scale never reuses the plan.
    _plan(
        wrapper,
        inputs,
        page_table=next_page_table,
        seq_lens=next_seq_lens,
        sm_scale=inputs.sm_scale * 2,
    )
    assert wrapper._state is not state
    assert wrapper._state["page_table"] is not plan_page_table


@pytest.mark.parametrize(
    "family,configurations",
    (
        # Decode plans that all take the one-wave unsplit grid (more rows than
        # any split cluster family admits, at most one wave of CTAs).
        ("q8kv8_decode", ((10, 8), (9, 16), (18, 8))),
        # Decode plans that all take the 1024-row multi-row variant (more than
        # one wave of rows, at most 1024 rows).
        ("q8kv8_decode", ((10, 16), (16, 16), (24, 8), (31, 8), (64, 16), (128, 8))),
        # Decode plans that all take the 2048-row multi-row variant.
        ("q8kv8_decode", ((65, 16), (80, 16), (128, 16))),
        ("q8kv8_prefill", ((129, 8), (160, 16), (192, 8), (256, 16))),
    ),
    ids=("decode", "decode_multi_row", "decode_multi_row_2048", "paged_prefill"),
)
def test_plan_artifact_reuses_dynamic_batch_qlen_and_page_shapes(
    monkeypatch: pytest.MonkeyPatch,
    family: str,
    configurations: tuple[tuple[int, int], ...],
) -> None:
    from inference.msa_v2.attention import BatchAttentionWithPagedKVCacheWrapper
    from inference.msa_v2.attention.q8kv8.gqa128 import interface as gqa128

    device = _require_blackwell()
    # Keep the plans of each group that run its family on this device (on
    # SM103 the larger decode groups partly or wholly run the paged prefill).
    cases = []
    for batch_size, q_len_per_req in configurations:
        inputs = make_tp1_inputs(
            q_len_per_req,
            device=device,
            batch_size=batch_size,
            compact=True,
        )
        if _family(inputs, device) == family:
            cases.append(inputs)
    if not cases:
        pytest.skip("no plan of this group runs this family on this device")
    real_compile_or_load = gqa128.compile_or_load
    compile_or_load_keys = []

    def counting_compile_or_load(key, compile_fn, log_prefix="aot_cache"):
        compile_or_load_keys.append(key)
        return real_compile_or_load(key, compile_fn, log_prefix=log_prefix)

    monkeypatch.setattr(gqa128, "compile_or_load", counting_compile_or_load)
    gqa128._TP1_DECODE_COMPILE_CACHE.clear()
    gqa128._PREFILL_COMPILE_CACHE.clear()
    expected_route = "decode_rows" if family == "q8kv8_decode" else "paged_rows"
    artifacts = []
    physical_page_counts = set()
    try:
        for inputs in cases:
            expected = tp1_decode_reference(inputs)
            wrapper = BatchAttentionWithPagedKVCacheWrapper()
            _plan(wrapper, inputs)
            assert wrapper.route == expected_route
            physical_page_counts.add(inputs.paged_kv.shape[0])
            actual = _run(wrapper, inputs)
            torch.cuda.synchronize()
            assert_tp1_decode_close(actual, expected)
            _assert_empty_rows_are_exact_zero(actual, inputs)
            compiled = wrapper._state["compiled"]
            if expected_route == "decode_rows":
                artifacts.extend(compiled.values())
            else:
                artifacts.append(compiled)
    finally:
        gqa128._TP1_DECODE_COMPILE_CACHE.clear()
        gqa128._PREFILL_COMPILE_CACHE.clear()

    # One attention artifact, which also translates TopK, serves every batch,
    # query length, page-table width and KV capacity.
    assert len(artifacts) == len(cases)
    assert all(artifact is artifacts[0] for artifact in artifacts)
    assert len(compile_or_load_keys) == 1
    assert len(physical_page_counts) == len(cases)
