"""The unified oracles against the existing references and today's kernels.

Attention: the FP64 oracle must agree with the FP32 references of the current
tests and accept today's TP1 decode/prefill outputs under the TP1 gate.
Indexer: the FP32 score oracle must match the current Q8KV4 reference, and
today's runner must select exactly on its own scores and within tolerance of
the oracle, also when the oracle reads permuted pages in sglang's split scale
order through strided component views.
"""

from __future__ import annotations

import logging
import time

import pytest
import torch

from tests.inference.cases import active_inference_suite
from tests.inference.msa_v2.attention.correctness import attention_reference as fp32_attention_reference
from tests.inference.msa_v2.attention.q8kv4.gqa128.utils import Inputs as Q8Kv4Inputs
from tests.inference.msa_v2.attention.q8kv4.gqa128.utils import reference as q8kv4_reference
from tests.inference.msa_v2.attention.q8kv4.gqa128.utils import timed_run
from tests.inference.msa_v2.attention.q8kv8.gqa128.decode_utils import Tp1Inputs, tp1_decode_reference
from tests.inference.msa_v2.indexer.q8kv4.test_indexer import (
    _expected_selection,
    _reference_topk_score,
)
from tests.inference.msa_v2.unified.attention_oracle import (
    assert_attention_close,
    assert_empty_rows_zero,
    attention_error,
)
from tests.inference.msa_v2.unified.indexer_oracle import (
    check_score_surface,
    check_selection_against_reference,
    check_selection_structure,
    expected_selection,
    fp64_score_deviation,
)
from tests.inference.msa_v2.unified.inputs import (
    make_attention_inputs,
    make_indexer_inputs,
    with_topk,
)
from tests.inference.msa_v2.unified.legacy_entries import (
    LegacyAttention,
    LegacyIndexer,
    attention_route,
)
from tests.inference.msa_v2.unified.metadata import PAGE_SIZE, make_step
from tests.inference.msa_v2.unified.topk import check_topk_contract, make_topk

pytestmark = pytest.mark.gpu
logger = logging.getLogger(__name__)
POOL = dict(min_pool_pages=64)


@pytest.fixture(autouse=True)
def require_blackwell():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("SM100 or SM103 is required")


def _run(run):
    """Warm up (may compile), then a deadline-bounded run; return a snapshot and determinism."""

    start = time.perf_counter()
    first = run()
    torch.cuda.synchronize()
    logger.info("First call (compile + run) took %.3fs", time.perf_counter() - start)
    snapshot = tuple(t.clone() for t in first) if isinstance(first, tuple) else first.clone()
    with timed_run():
        second = run()
    if isinstance(first, tuple):
        return snapshot, all(torch.equal(a, b) for a, b in zip(second, snapshot))
    return snapshot, torch.equal(second, snapshot)


@pytest.mark.parametrize("kv_format", ("q8kv8", "q8kv4"))
@pytest.mark.parametrize(
    "q_lens,kv_lens,mode",
    [
        ((8,) * 3, (513, 4000, 77), "mixed"),
        ((16,), (32768,), "shared"),
        ((0, 7, 0, 3), (1, 17, 129, 33), "mixed"),
        ((23, 5, 61), (789, 101, 1727), "local"),
    ],
)
def test_attention_oracle_matches_fp32_references(kv_format, q_lens, kv_lens, mode):
    step = make_step(q_lens, kv_lens, page_mode="permuted", **POOL, seed=21)
    inputs = make_attention_inputs(step, kv_format, topk_mode=mode, seed=5)
    expected, lse = inputs.reference(return_lse=True)
    paged_kv = inputs.cache.kv.unsqueeze(1)
    paged_scale = None if inputs.cache.kv_scale is None else inputs.cache.kv_scale.unsqueeze(1)
    reference, reference_lse = fp32_attention_reference(
        dict(
            q=inputs.q, indices=inputs.topk_indices, lengths=inputs.topk_length,
            qs=list(q_lens), ks=list(kv_lens), sm_scale=inputs.sm_scale,
            pages=step.page_table, paged_kv=paged_kv, paged_scale=paged_scale,
        )
    )
    torch.testing.assert_close(reference, expected, atol=2e-5, rtol=2e-5)
    finite = torch.isfinite(lse)
    torch.testing.assert_close(reference_lse[finite], lse[finite].float(), atol=2e-5, rtol=2e-5)
    flat_kv, flat_scale = inputs.flat()
    assert torch.equal(inputs.flat_reference(flat_kv, flat_scale), expected)
    if kv_format == "q8kv4":
        legacy = q8kv4_reference(
            Q8Kv4Inputs(
                inputs.q, flat_kv, flat_scale, inputs.topk_indices, inputs.topk_length,
                step.cu_seqlens_q_device, step.cu_seqlens_k, step.page_table,
                tuple(q_lens), tuple(kv_lens), False, step.cu_seqlens_q, step.cu_seqlens_k_host,
            )
        )
        torch.testing.assert_close(legacy, expected.bfloat16(), atol=1e-3, rtol=8e-3)
    if len(set(q_lens)) == 1 and kv_format == "q8kv8":
        legacy = tp1_decode_reference(
            Tp1Inputs(
                inputs.q, paged_kv, inputs.topk_indices, inputs.topk_length,
                step.page_table, step.seq_lens, q_lens[0], inputs.sm_scale,
            )
        )
        torch.testing.assert_close(legacy, expected.bfloat16(), atol=1e-3, rtol=8e-3)


_TODAY_ATTENTION = [
    # kv_format, kv_layout, q_lens, kv_lens, page_mode, topk_mode, topk_order
    ("q8kv8", "paged", (8,) * 3, (513, 4000, 77), "permuted", "mixed", "score"),
    ("q8kv8", "paged", (16,), (32768,), "shared_prefix", "shared", "ascending"),
    ("q8kv8", "paged", (8,) * 20, tuple(2048 + 1999 * b for b in range(20)), "gapped", "uniform", "descending"),
    ("q8kv8", "paged", (8,) * 130, tuple(129 + 61 * b for b in range(130)), "permuted", "mixed", "score"),
    ("q8kv4", "paged", (1,) * 4, (1, 2, 3, 4), "permuted", "mixed", "score"),
    ("q8kv4", "paged", (5,) * 3, (5, 9, 130), "shared_prefix", "uniform", "ascending"),
    ("q8kv4", "paged", (16,) * 9, tuple(2033 + 17 * b for b in range(9)), "gapped", "local", "score"),
    ("q8kv8", "flat", (23, 5, 61), (789, 101, 1727), "permuted", "local", "score"),
    ("q8kv8", "flat", (0, 7, 0, 3), (1, 17, 129, 33), "shared_prefix", "mixed", "ascending"),
    ("q8kv8", "flat", (2049,), (2049,), "gapped", "uniform", "score"),
    ("q8kv8", "flat", (171, 1317), (32170, 49957), "permuted", "shared", "descending"),
    ("q8kv4", "flat", (23, 5, 61), (789, 101, 1727), "permuted", "mixed", "score"),
    ("q8kv4", "flat", (2049,), (2049,), "shared_prefix", "uniform", "ascending"),
    ("q8kv4", "flat", (338,), (74578,), "gapped", "local", "score"),
]


@pytest.mark.parametrize("case", _TODAY_ATTENTION, ids=lambda c: f"{c[0]}_{c[1]}_b{len(c[2])}_q{c[2][0]}")
def test_attention_oracle_accepts_today_kernels(case):
    kv_format, kv_layout, q_lens, kv_lens, page_mode, mode, order = case
    step = make_step(q_lens, kv_lens, page_mode=page_mode, **POOL, seed=31)
    route = attention_route(step, kv_format, kv_layout)
    assert route is not None
    inputs = make_attention_inputs(step, kv_format, topk_mode=mode, topk_order=order, seed=9)
    legacy = LegacyAttention(step, kv_format, route, sm_scale=inputs.sm_scale)
    out, deterministic = _run(legacy.bind(inputs))
    assert deterministic, "today's kernel must be run-to-run bitwise identical"
    expected = inputs.reference()
    metrics = assert_attention_close(out, expected, context=str(case))
    assert_empty_rows_zero(out, inputs.topk_length, context=str(case))
    logger.info("%s: %s", case, metrics)


def test_layer_chain_and_graph_replay_across_steps():
    """Indexer selection feeds attention; one captured graph serves a grown step."""

    step = make_step((8, 8), (40000, 250), max_kv_len=40960, page_mode="permuted", **POOL, seed=41)
    index = make_indexer_inputs(step, scale_order="split", layout="shared_row", seed=3)
    attention = make_attention_inputs(step, "q8kv8", seed=4)
    selection = index.reference()
    chained = with_topk(attention, selection.topk_indices.clone(), selection.topk_length.clone())
    legacy = LegacyAttention(step, "q8kv8", "paged_decode", sm_scale=chained.sm_scale)
    out = torch.empty((step.total_q, 128, 192), dtype=torch.bfloat16, device="cuda")
    run = legacy.bind(chained, out)
    run()
    torch.cuda.synchronize()
    assert_attention_close(out, chained.reference(), context="layer chain")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    # Next step: both requests advance; request 1 crosses its 256-token page.
    new_pages = step.grow((40008, 258))
    assert new_pages.numel() == 1
    attention.cache.fill_pages(new_pages, seed=77)
    grown = make_topk(step, "uniform", seed=12)
    chained.topk_indices.copy_(grown[0])
    chained.topk_length.copy_(grown[1])
    legacy.replan()
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert_attention_close(out, chained.reference(), context="graph replay after growth")


_TODAY_INDEXER = [
    # q_len, kv_len, distribution, page_mode, scale_order, layout
    (8, 32768, "gaussian", "contiguous", "natural", "separate"),
    (2, 4096, "clustered", "contiguous", "natural", "separate"),
    (64, 8193, "clustered", "contiguous", "natural", "separate"),
    (16, 2048, "gaussian", "contiguous", "natural", "separate"),
    (1626, 93146, "gaussian", "contiguous", "natural", "separate"),
    (8, 131072, "clustered", "permuted", "split", "shared_row"),
    (12, 70000, "gaussian", "shared_prefix", "split", "separate"),
    (338, 74578, "gaussian", "gapped", "natural", "shared_row"),
]


@pytest.mark.parametrize("case", _TODAY_INDEXER, ids=lambda c: f"q{c[0]}_k{c[1]}_{c[3]}_{c[4]}")
def test_indexer_oracle_matches_reference_and_today_runner(case):
    q_len, kv_len, distribution, page_mode, scale_order, layout = case
    step = make_step((q_len,), (kv_len,), page_mode=page_mode, **POOL, seed=51)
    inputs = make_indexer_inputs(step, scale_order=scale_order, layout=layout, distribution=distribution, seed=6)
    reference = inputs.reference(max_kv_len=kv_len)
    blocks = (kv_len + 15) // 16
    fp64_score_deviation(reference.scores, inputs.q, inputs.cache, step)
    pages = (kv_len + PAGE_SIZE - 1) // PAGE_SIZE
    centers = inputs.cache.centers(step.page_table[0, :pages].long()).flatten(0, 1)[: blocks * 4]
    visible, existing = _reference_topk_score(inputs.q.float(), centers, q_len, kv_len, inputs.sm_scale)
    torch.testing.assert_close(reference.scores[:, :blocks], existing, atol=1e-5, rtol=1e-5)
    assert torch.equal(visible, reference.visible_blocks.long())
    existing_ids, existing_lengths = _expected_selection(reference.scores[:, :blocks], visible)
    assert torch.equal(existing_ids, reference.topk_indices[0])
    assert torch.equal(existing_lengths, reference.topk_length[0])

    legacy = LegacyIndexer(step)
    (indices, lengths), deterministic = _run(legacy.bind(inputs))
    assert deterministic, "today's indexer must be run-to-run bitwise identical"
    scores = legacy.scores.clone()
    check_selection_structure(indices, lengths, reference.visible_blocks)
    own_indices, own_lengths = expected_selection(scores, reference.visible_blocks)
    assert torch.equal(indices, own_indices) and torch.equal(lengths, own_lengths)
    surface = check_score_surface(scores, reference)
    differing = check_selection_against_reference(indices, reference)
    logger.info("%s: score max_abs %.3e, rows differing within tolerance %d", case, surface["max_abs"], differing)
    legacy.close()


@pytest.mark.parametrize("q_lens,kv_lens", [((1, 4, 2), (2, 100, 1000)), ((3,), (2047,)), ((1,), (1,))])
def test_indexer_oracle_short_kv_selection(q_lens, kv_lens):
    """Score strides below 128 blocks (capacity < 2032 tokens) select every visible block."""

    step = make_step(q_lens, kv_lens, page_mode="permuted", **POOL, seed=71)
    reference = make_indexer_inputs(step, seed=2).reference()
    assert reference.scores.shape[1] == ((max(kv_lens) + 15) // 16 + 31) // 32 * 32
    check_selection_structure(reference.topk_indices, reference.topk_length, reference.visible_blocks)
    visible = reference.visible_blocks.tolist()
    for row, blocks in enumerate(visible):
        expected = list(range(blocks)) + [-1] * (128 - blocks)
        assert reference.topk_indices[0, row].tolist() == expected


@pytest.mark.skipif(active_inference_suite() != "full", reason="1M-token oracles run in the full suite")
def test_oracles_at_one_million_tokens():
    """Generators and both oracles at the 1M-token capacity (65536 blocks), mixed q, strided views."""

    step = make_step((1, 4, 512), (1 << 20, (1 << 20) - 3, 1 << 20), page_mode="permuted", seed=81)
    index = make_indexer_inputs(step, scale_order="split", layout="shared_row", seed=1)
    selection = index.reference()
    assert selection.scores.shape[1] == 65536
    check_selection_structure(selection.topk_indices, selection.topk_length, selection.visible_blocks)
    fp64_score_deviation(selection.scores, index.q, index.cache, step, sample_rows=16)
    attention = make_attention_inputs(step, "q8kv4", layout="shared_row", seed=2)
    check_topk_contract(step, attention.topk_indices, attention.topk_length)
    chained = with_topk(attention, selection.topk_indices, selection.topk_length)
    assert torch.isfinite(chained.reference()).all()


def test_attention_error_metrics():
    expected = torch.randn((4, 128, 192), device="cuda")
    actual = expected.bfloat16()
    metrics = attention_error(actual, expected)
    assert metrics["finite"] and metrics["cosine"] > 0.9999 and 0 < metrics["rel_rmse"] < 5e-3
