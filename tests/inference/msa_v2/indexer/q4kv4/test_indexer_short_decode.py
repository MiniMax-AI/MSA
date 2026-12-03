"""Short-decode path contracts, including graph replay and compile reuse."""

import pytest
import torch

from inference.msa_v2.indexer._backend import PagedIndexer
from inference.msa_v2.indexer.interface import BatchIndexerWithPagedKVCacheWrapper
from tests.inference.msa_v2.indexer.q4kv4.test_indexer_paged import (
    _execution_watchdog,
    _run_q4_case,
)
from tests.inference.msa_v2.unified.indexer_oracle import (
    check_selection_against_reference,
    check_selection_structure,
)
from tests.inference.msa_v2.unified.inputs import make_indexer_inputs
from tests.inference.msa_v2.unified.metadata import make_step

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("scale_order", ["split", "natural"])
@pytest.mark.parametrize(
    "batch,length",
    [(149, 4096), (296, 4096), (297, 4096), (512, 4096),
     (128, 1024), (128, 2048), (128, 8192), (128, 16384), (128, 32768)],
)
def test_short_decode_boundaries(batch, length, scale_order):
    _run_q4_case(
        (1,) * batch, (length,) * batch, max_kv_len=1048576,
        scale_order=scale_order, forced=(1, 9), seed=41,
        q4_options={"short_decode": True},
    )


@pytest.mark.parametrize("use_fp16_score", [False, True])
@pytest.mark.parametrize("scale_order", ["split", "natural"])
def test_short_decode_ragged_and_partial(use_fp16_score, scale_order):
    _run_q4_case(
        (1, 0, 1, 1, 1, 1, 1), (1, 17, 4095, 4096, 4097, 32769, 999983),
        max_kv_len=1048576, scale_order=scale_order,
        use_fp16_score=use_fp16_score, forced=(1, 9), seed=47,
        q4_options={"short_decode": True},
    )


def test_short_decode_compile_reuses_lengths_and_batch():
    compiled = []
    for batch, length in [(149, 4096), (296, 16385)]:
        op, _, _, _ = _run_q4_case(
            (1,) * batch, tuple(length + 17 * i for i in range(batch)),
            max_kv_len=1048576, forced=(1, 9), seed=59,
            q4_options={"short_decode": True},
        )
        compiled.append(op._compiled)
    assert compiled[0] is compiled[1]


def test_short_decode_compile_distinct_from_default():
    """``short_decode`` is its own compilation; ``False`` reuses the default compilation."""
    compiled = []
    for options in ({}, {"short_decode": True}, {"short_decode": False}):
        op, _, _, _ = _run_q4_case(
            (1,) * 4, (129, 511, 1025, 2049), max_kv_len=4096,
            seed=61, q4_options=options,
        )
        compiled.append(op._compiled)
    assert compiled[0] is not compiled[1]
    assert compiled[0] is compiled[2]
    with pytest.raises(ValueError, match="short_decode must be a bool"):
        PagedIndexer(torch.device("cuda"), kv_format="q4kv4", q4_options={"short_decode": 1})
    # Kernel tuning constants and the removed ``adaptive_decode`` are not options.
    for options in ({"k_stages": 10}, {"adaptive_decode": True}):
        with pytest.raises(ValueError, match="unknown q4_options"):
            PagedIndexer(torch.device("cuda"), kv_format="q4kv4", q4_options=options)


def test_short_decode_rejects_multiple_queries():
    step = make_step((1, 2), (17, 4096), device=torch.device("cuda"), max_kv_len=4096)
    op = PagedIndexer(torch.device("cuda"), kv_format="q4kv4",
                      q4_options={"short_decode": True})
    with pytest.raises(ValueError, match="at most one query per request"):
        op.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=4096)


def test_short_decode_public_graph_changed_inputs():
    step = make_step((1, 0, 1, 1, 1), (4095, 17, 4097, 8193, 65537),
                     device=torch.device("cuda"), max_kv_len=1048576, seed=67)
    inputs = make_indexer_inputs(step, q_dtype=torch.bfloat16, seed=67)
    op = BatchIndexerWithPagedKVCacheWrapper(
        kv_format="q4kv4", init_blocks=1, local_blocks=9,
        q4_options={"short_decode": True},
    )
    op.plan(step.cu_seqlens_q.cpu(), step.seq_lens, step.page_table, max_kv_len=1048576)
    op.run(inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        indices, lengths = op.run(inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
    inputs.q.neg_()
    for inner in op._inners:
        inner.score.fill_(float("nan"))
    with _execution_watchdog():
        graph.replay()
    reference = inputs.reference(max_kv_len=1048576, init_blocks=1, local_blocks=9)
    check_selection_structure(indices, lengths, reference.visible_blocks)
    check_selection_against_reference(indices, reference)
