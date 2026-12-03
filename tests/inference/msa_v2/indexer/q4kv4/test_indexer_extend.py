"""Q4KV4 thirty-two-query family: extend, prefill and mixed batches.

Requests of more than sixteen queries are scored in chunks of thirty-two
queries (four eight-query panels); the last chunk of a request may hold fewer
panels and its last panel fewer queries. Every case runs the smaller
families' complete chain; a 64-SM green context makes every CTA range longer
and start inside a chunk's segment.
"""

from contextlib import contextmanager

import pytest
import torch

from inference.msa_v2.indexer._backend import PagedIndexer
from tests.inference.msa_v2.indexer.q4kv4.test_indexer_paged import (
    _execution_watchdog,
    _run_q4_case,
    _warm,
)
from tests.inference.msa_v2.indexer.q8kv4.test_indexer_paged import (
    _check_selection,
    _check_surface,
    _has_sm100,
)
from tests.inference.msa_v2.unified.indexer_oracle import (
    IndexerReference,
    check_selection_against_reference,
    check_selection_structure,
)
from tests.inference.msa_v2.unified.inputs import make_indexer_inputs
from tests.inference.msa_v2.unified.metadata import make_step

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required"),
]


@pytest.mark.parametrize(
    "q_lens,kv_lens,max_kv_len",
    [
        ((17,), (40000,), 65536),
        ((33, 100), (2100, 60000), 65536),
        ((1000,), (65536,), 65536),
        ((2048, 300, 64), (10000, 30000, 5000), 65536),
        ((127, 128, 129), (20000, 128, 50000), 65536),
        ((32,), (32,), 65536),
        ((97,), (100000,), 131072),
    ],
)
def test_extend_requests_p32(q_lens, kv_lens, max_kv_len):
    """Chunked prefill (extend) requests with a prefix, whole and partial last chunks."""
    _run_q4_case(q_lens, kv_lens, max_kv_len=max_kv_len)


@pytest.mark.parametrize(
    "q_lens,kv_lens",
    [
        ((8192,), (8192,)),
        ((4096, 2048), (100000, 2048)),
        ((2048,), (262144,)),
    ],
)
def test_prefill_requests_p32(q_lens, kv_lens):
    """Prefill-sized requests, including the 16384-block selector tier."""
    _run_q4_case(q_lens, kv_lens, max_kv_len=262144)


@pytest.mark.parametrize(
    "q_lens,kv_lens",
    [
        ((1, 300, 4, 0, 16), (30000, 40000, 9000, 500, 60000)),
        ((2, 2, 512, 8), (300, 65536, 1024, 4096)),
    ],
)
@pytest.mark.parametrize("scale_order", ["split", "natural"])
def test_mixed_batches_p32(q_lens, kv_lens, scale_order):
    """Decode, extend and idle requests in one window: the long family serves the short requests too."""
    _run_q4_case(q_lens, kv_lens, max_kv_len=65536, scale_order=scale_order)


@pytest.mark.parametrize("layout", ["separate", "shared_row"])
@pytest.mark.parametrize("page_mode", ["shared_prefix", "gapped"])
def test_page_layouts_p32(layout, page_mode):
    """Page strides, shared prefixes and gapped pages, natural scale order."""
    _run_q4_case(
        (1, 4, 64),
        (20000, 30000, 9000),
        max_kv_len=65536,
        scale_order="natural",
        layout=layout,
        page_mode=page_mode,
        distribution="clustered",
    )


@pytest.mark.parametrize(
    "q_lens,kv_lens",
    [((1, 5, 300, 2), (30000, 1000, 40000, 33)), ((1000,), (60000,))],
)
def test_stale_frontier_p32(q_lens, kv_lens):
    """NaN in the frontier and invisible center rows never reaches a competitor score."""
    _run_q4_case(
        q_lens,
        kv_lens,
        max_kv_len=65536,
        select=False,
        stale="nan_tail",
        distribution="clustered",
    )


def test_million_token_p32():
    """A 512-query request over 1M tokens (65536-block rows, the 65536-block selector tier)."""
    _run_q4_case((512,), (1 << 20,), max_kv_len=1 << 20)


def test_row_window_p32():
    """A row window inside two long requests scores and selects only its rows, into rows r - r0."""
    device = torch.device("cuda")
    q_lens, kv_lens = (1500, 700), (40000, 9000)
    step = make_step(q_lens, kv_lens, device=device, max_kv_len=65536)
    inputs = make_indexer_inputs(step, q_dtype=torch.bfloat16, stale="nan_tail")
    indexer = PagedIndexer(device, kv_format="q4kv4")
    r0, r1 = 1000, 1900
    indexer.plan(
        step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=65536, row_window=(r0, r1)
    )
    assert indexer._q4_panel == 32
    indexer.score.fill_(float("nan"))
    topk_idx, topk_len = _warm(indexer, inputs)
    reference = inputs.reference(max_kv_len=65536)
    _check_surface(indexer.score, reference, step, rows=slice(r0, r1))
    _check_selection(indexer.score, reference.visible_blocks[r0:r1], topk_idx, topk_len)
    window = IndexerReference(
        reference.scores[r0:r1],
        reference.visible_blocks[r0:r1],
        reference.topk_indices[:, r0:r1],
        reference.topk_length[:, r0:r1],
        reference.init_blocks,
        reference.local_blocks,
    )
    check_selection_against_reference(topk_idx, window)


@pytest.mark.parametrize(
    "q_lens,kv_lens,growth",
    [
        (
            (1, 300, 4, 0, 16),
            (3000, 9000, 120, 500, 20000),
            ((3001, 9128, 130, 600, 20300), (4100, 9300, 1000, 700, 21800)),
        ),
        ((40, 33, 1), (3000, 9000, 120), ((3001, 9128, 130), (4100, 9300, 1000))),
    ],
)
def test_graph_refresh_p32(q_lens, kv_lens, growth):
    """One plan serves every layer from a graph; grown lengths and pages replay correctly after a refresh."""
    device = torch.device("cuda")
    step = make_step(q_lens, kv_lens, device=device, max_kv_len=65536, seed=13)
    layers = [
        make_indexer_inputs(step, q_dtype=torch.bfloat16, stale="nan_tail", seed=i)
        for i in range(3)
    ]
    indexer = PagedIndexer(device, kv_format="q4kv4", init_blocks=1, local_blocks=9)
    indexer.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=65536)
    assert indexer._q4_panel == 32
    indexer.score.fill_(float("nan"))
    eager = []
    for inputs in layers:
        ids, lengths = _warm(indexer, inputs)
        eager.append((ids.clone(), lengths.clone()))
    outputs = [(torch.empty_like(ids), torch.empty_like(lengths)) for _ in layers]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        indexer.refresh()
        for i, inputs in enumerate(layers):
            ids, lengths = indexer.run(inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
            outputs[i][0].copy_(ids)
            outputs[i][1].copy_(lengths)
    torch.cuda.current_stream().wait_stream(stream)
    with _execution_watchdog():
        graph.replay()
    for got, want in zip(outputs, eager):
        assert all(torch.equal(a, b) for a, b in zip(got, want))
    for grown in growth:
        table = step.host_page_table()
        last = torch.tensor(
            [int(table[b, (kv - 1) // 128]) for b, kv in enumerate(step.kv_lens)]
        )
        new = step.grow(grown)
        for i, inputs in enumerate(layers):
            inputs.cache.fill_pages(torch.cat((last, new)), seed=sum(grown) + i)
            inputs.cache.poison_tails(step)
            inputs.q.neg_()
        indexer.score.fill_(float("nan"))
        with _execution_watchdog():
            graph.replay()
        for i, inputs in enumerate(layers):
            reference = inputs.reference(max_kv_len=65536, init_blocks=1, local_blocks=9)
            check_selection_structure(outputs[i][0], outputs[i][1], reference.visible_blocks)
            check_selection_against_reference(outputs[i][0], reference)
        _check_surface(
            indexer.score,
            layers[-1].reference(max_kv_len=65536, init_blocks=1, local_blocks=9),
            step,
        )


@pytest.mark.parametrize(
    "first,second,same", [((17,), (33, 100), True), ((16,), (17,), False)]
)
def test_extend_compile_reuses_p32_family(first, second, same):
    """Every request longer than sixteen queries shares the thirty-two-query family's compilation."""
    compiled = []
    for q_lens in (first, second):
        kv_lens = tuple(2049 + 4000 * i for i in range(len(q_lens)))
        step = make_step(q_lens, kv_lens, device=torch.device("cuda"), max_kv_len=65536)
        inputs = make_indexer_inputs(step, q_dtype=torch.bfloat16, seed=19)
        indexer = PagedIndexer(
            torch.device("cuda"), kv_format="q4kv4", init_blocks=1, local_blocks=9
        )
        indexer.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=65536)
        ids, lengths = _warm(indexer, inputs)
        reference = inputs.reference(max_kv_len=65536, init_blocks=1, local_blocks=9)
        check_selection_structure(ids, lengths, reference.visible_blocks)
        check_selection_against_reference(ids, reference)
        compiled.append(indexer._compiled)
    assert (compiled[0] is compiled[1]) == same


@contextmanager
def _green_context_stream(sm_count):
    """A stream of a green context holding ``sm_count`` SMs of the current device."""
    import cuda.bindings.driver as cuda

    def checked(result):
        assert result[0] == cuda.CUresult.CUDA_SUCCESS, result[0]
        return result[1:]

    device = torch.device("cuda")
    torch.cuda.current_stream(device)  # the driver context must exist
    (dev,) = checked(cuda.cuCtxGetDevice())
    (resource,) = checked(
        cuda.cuDeviceGetDevResource(dev, cuda.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM)
    )
    split, _, _ = checked(cuda.cuDevSmResourceSplitByCount(1, resource, 0, sm_count))
    part = split[0]
    (desc,) = checked(cuda.cuDevResourceGenerateDesc([part], 1))
    (green,) = checked(
        cuda.cuGreenCtxCreate(desc, dev, cuda.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM)
    )
    raw_stream = None
    try:
        (raw_stream,) = checked(
            cuda.cuGreenCtxStreamCreate(green, cuda.CUstream_flags.CU_STREAM_NON_BLOCKING, 0)
        )
        stream = torch.cuda.ExternalStream(int(raw_stream), device=device)
        stream.wait_stream(torch.cuda.current_stream())
        yield stream, part.sm.smCount
        stream.synchronize()
    finally:
        if raw_stream is not None:
            checked(cuda.cuStreamDestroy(raw_stream))
        checked(cuda.cuGreenCtxDestroy(green))


@pytest.mark.parametrize(
    "q_lens,kv_lens,max_kv_len",
    [((70,), (8200,), 65536), ((33, 100, 17), (2100, 60000, 40000), 65536)],
)
def test_green_context_p32(q_lens, kv_lens, max_kv_len):
    """On a 64-SM partition every CTA range is longer and starts inside a chunk's segment."""
    with _green_context_stream(64) as (stream, sm_count):
        with torch.cuda.stream(stream):
            indexer, _, _, _ = _run_q4_case(
                q_lens, kv_lens, max_kv_len=max_kv_len, seed=23, forced=(1, 9)
            )
            assert indexer._plan.main.grid_x == sm_count
        print(f"Q4_GREEN_SMS={sm_count}", flush=True)
