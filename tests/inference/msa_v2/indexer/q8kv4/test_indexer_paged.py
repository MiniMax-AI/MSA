"""Multi-request paged Q8KV4 indexer (``PagedIndexer``) correctness gate.

Inputs come from the shared unified-op helpers: sglang-style steps (many
requests with their own query and KV lengths, 128-token pages addressed
through per-request page tables inside a pool twice the live size, page
strides of component views inside wider per-page rows) and both index scale
orders. Pages no request references and the center rows of each request's
incomplete last block and beyond hold NaN (``stale="nan_tail"``), so any read
outside the requests' live pages, or any leak of a stale center into another
block, shows up in the scores.

Checks per case:

* score surface: every competitor slot [0, V - 1) matches the FP32
  page-table oracle (atol/rtol 1e-4; the forced frontier's score is not part
  of the contract) or, for forced init / local blocks, holds the sentinel; slots
  [V, E_b) hold the sentinel, E_b = the request's 32-block-aligned row
  length; slots past E_b hold no score;
* selection (the row-table TopK selector, or the cluster kernels' own select):
  ``topk_idx`` / ``topk_length`` are the exact top-128 of the kernel's own
  stored competitor scores, frontier block always taken;
* determinism: a second run is bitwise identical;
* contiguous single-request plans score bitwise like the bs=1 runner;
* one plan serves every layer of a step, also from a captured CUDA graph;
* the 32768-block TopK tier up to 524288 tokens, and a warm batch wrapper
  run that allocates nothing, makes no host synchronization and returns
  the same plan-owned buffers.
"""

from __future__ import annotations

import math

import pytest
import torch

from inference.msa_v2.indexer._backend import PagedIndexer
from inference.msa_v2.indexer.interface import BatchIndexerWithPagedKVCacheWrapper
from inference.msa_v2.indexer.q8kv4 import InferenceIndexerRunner
from tests.inference.msa_v2.unified.indexer_oracle import (
    INVALID_SCORE,
    expected_selection,
    forced_blocks,
    indexer_reference,
)
from tests.inference.msa_v2.unified.inputs import make_indexer_inputs
from tests.inference.msa_v2.unified.metadata import make_step

pytestmark = pytest.mark.gpu

BLOCK_SIZE = 16
TOPK_CAPACITY = 128


def _has_sm100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


def _row_ends(step, stride: int) -> torch.Tensor:
    """Per-row end of the written score slots (the request's own stride)."""
    kv = torch.tensor(step.kv_lens, dtype=torch.int64)
    ends = ((kv + BLOCK_SIZE - 1) // BLOCK_SIZE + 31) // 32 * 32
    ends = ends.clamp(max=stride)
    q = torch.tensor(step.q_lens, dtype=torch.int64)
    return torch.repeat_interleave(ends, q).to(step.page_table.device)


def _check_surface(score, reference, step, rows: slice | None = None) -> None:
    stride = score.shape[1]
    visible = reference.visible_blocks.long()
    ends = _row_ends(step, stride)
    ref_scores = reference.scores
    if rows is not None:
        visible, ends, ref_scores = visible[rows], ends[rows], ref_scores[rows]
    columns = torch.arange(stride, device=score.device)[None, :]
    forced = forced_blocks(
        visible, stride, init_blocks=reference.init_blocks, local_blocks=reference.local_blocks
    )
    sentinel = -math.inf if score.dtype == torch.float16 else INVALID_SCORE
    assert bool((score.float()[forced] == sentinel).all()), "forced blocks must hold the sentinel"
    # Competitor slots [0, V - 1); the forced frontier's score is unspecified
    # (its centers may not be written yet).
    live = (columns < visible[:, None] - 1) & ~forced
    tail = (columns >= visible[:, None]) & (columns < ends[:, None])
    beyond = columns >= ends[:, None]
    got = score.float()
    want = ref_scores[:, :stride]
    assert bool(torch.isfinite(got[live]).all()), "non-finite visible score"
    error = (got - want).abs()
    # FP16 surfaces round each FP32 score once (half an FP16 ulp, 2^-11).
    rtol = 1e-4 + (2.0**-11 if score.dtype == torch.float16 else 0.0)
    assert bool((error[live] <= 1e-4 + rtol * want.abs()[live]).all()), (
        f"visible score outside tolerance (max {float(error[live].max()):.3e})"
    )
    sentinel = -math.inf if score.dtype == torch.float16 else INVALID_SCORE
    assert bool((got[tail] == sentinel).all()), "tail slots must hold the sentinel"
    # The surface is pre-filled with NaN: slots past the row end are either
    # unwritten or (cluster-selected rows, written whole) the sentinel.
    assert bool(
        (torch.isnan(got[beyond]) | (got[beyond] == sentinel)).all()
    ), "slots past the row end hold scores"


def _check_selection(score, visible, topk_idx, topk_len, forced=(0, 1)) -> None:
    own = score.float().masked_fill(
        torch.arange(score.shape[1], device=score.device)[None, :]
        >= visible.long()[:, None],
        -math.inf,
    )
    want_idx, want_len = expected_selection(own, visible, init_blocks=forced[0], local_blocks=forced[1])
    assert torch.equal(topk_len, want_len), "topk_length mismatch"
    assert torch.equal(topk_idx, want_idx), "selection is not the exact top-128"


def _run_case(
    q_lens,
    kv_lens,
    *,
    max_kv_len,
    scale_order="split",
    layout="shared_row",
    page_mode="permuted",
    distribution="gaussian",
    use_fp16_score=False,
    select=True,
    max_kv_blocks=None,
    stale="nan_tail",
    seed=0,
    forced=(0, 1),
    kv_format="q8kv4",
    q4_options=None,
):
    # ``kv_format="q4kv4"`` runs the same case through the BF16-Q backend
    # (the oracle picks its contract from the Q dtype); ``q4_options`` are its
    # kernel options and are passed only when given.
    device = torch.device("cuda")
    step = make_step(
        q_lens, kv_lens, device=device, page_mode=page_mode, max_kv_len=max_kv_len, seed=seed
    )
    input_options = {"q_dtype": torch.bfloat16} if kv_format == "q4kv4" else {}
    inputs = make_indexer_inputs(
        step,
        scale_order=scale_order,
        layout=layout,
        distribution=distribution,
        stale=stale,
        seed=seed,
        **input_options,
    )
    indexer_options = {} if q4_options is None else {"q4_options": dict(q4_options)}
    indexer = PagedIndexer(
        device,
        kv_format=kv_format,
        scale_order=scale_order,
        use_fp16_score=use_fp16_score,
        init_blocks=forced[0],
        local_blocks=forced[1],
        **indexer_options,
    )
    indexer.plan(
        step.cu_seqlens_q,
        step.seq_lens,
        step.page_table,
        max_kv_len=max_kv_len,
        max_kv_blocks=max_kv_blocks,
    )
    indexer.score.fill_(math.nan)
    topk_idx, topk_len = indexer.run(
        inputs.q, inputs.cache.k_cache, inputs.cache.k_scale, select=select
    )
    torch.cuda.synchronize()
    score = indexer.score.clone()
    first = (topk_idx.clone(), topk_len.clone())
    reference = indexer_reference(
        inputs.q,
        inputs.cache,
        step,
        max_kv_len=max_kv_len,
        init_blocks=forced[0],
        local_blocks=forced[1],
    )
    if step.total_q:
        if use_fp16_score:
            assert score.dtype == torch.float16
        _check_surface(score, reference, step)
    if select and step.total_q:
        _check_selection(score, reference.visible_blocks, topk_idx, topk_len, forced)
    # Determinism: a second run is bitwise identical on every output.
    indexer.run(inputs.q, inputs.cache.k_cache, inputs.cache.k_scale, select=select)
    torch.cuda.synchronize()
    assert torch.equal(
        indexer.score.view(torch.int16 if use_fp16_score else torch.int32),
        score.view(torch.int16 if use_fp16_score else torch.int32),
    )
    if select:
        assert torch.equal(topk_idx, first[0]) and torch.equal(topk_len, first[1])
    return indexer, step, inputs, score


def _decode_lengths(batch, q, max_kv, seed, min_kv=17):
    gen = torch.Generator().manual_seed(seed)
    q_lens = [q] * batch if isinstance(q, int) else [q[i % len(q)] for i in range(batch)]
    kv = torch.randint(min_kv, max_kv + 1, (batch,), generator=gen).tolist()
    return q_lens, [max(k, ql) for k, ql in zip(kv, q_lens)]


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
@pytest.mark.parametrize(
    "batch,q",
    [
        (1, 1),
        (3, 2),
        (17, 1),
        (64, 4),
        (64, (1, 2, 3, 5, 8)),
        (128, 16),
        (256, 1),
        (512, (1, 4)),
        (40, (9, 12, 16, 7)),
    ],
    ids=lambda v: str(v).replace(" ", ""),
)
def test_decode_requests(batch, q):
    """Split-KV decode tasks balanced over SMs, any q <= 16 and KV 17..64K."""
    q_lens, kv_lens = _decode_lengths(batch, q, 65536, seed=batch * 7 + 1)
    _run_case(q_lens, kv_lens, max_kv_len=65536, seed=batch)


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
@pytest.mark.parametrize(
    "q_lens,kv_lens,max_kv_len",
    [
        ((8,), (16384,), 16384),
        ((2, 4, 6), (5000, 16000, 2100), 16384),
        ((16, 8), (12000, 9000), 16384),
        ((4, 8, 2, 6), (4096, 3000, 4000, 2100), 4096),
    ],
)
def test_cluster_select_requests(q_lens, kv_lens, max_kv_len):
    """Short decode rows of several requests score and select in clusters."""
    _run_case(q_lens, kv_lens, max_kv_len=max_kv_len, select=True)


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
@pytest.mark.parametrize(
    "q_lens,kv_lens",
    [
        ((1,), (1,)),
        ((1, 1, 2, 3), (1, 16, 17, 33)),
        ((7, 16), (7, 129)),
        ((4,) * 8, (5, 31, 64, 100, 127, 128, 200, 2047)),
        ((9, 1, 13), (100, 2000, 1500)),
    ],
)
@pytest.mark.parametrize("max_kv_len", [2048, 65536])
def test_short_kv(q_lens, kv_lens, max_kv_len):
    """KV shorter than 2048 tokens (down to one token), any q."""
    _run_case(q_lens, kv_lens, max_kv_len=max_kv_len)


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
@pytest.mark.parametrize(
    "q_lens,kv_lens",
    [
        ((17,), (40000,)),
        ((33, 100), (2100, 60000)),
        ((1000,), (65536,)),
        ((2048, 300, 64), (10000, 30000, 5000)),
        ((127, 128, 129), (20000, 128, 50000)),
    ],
)
def test_extend_requests(q_lens, kv_lens):
    """Chunked prefill (extend) requests with a prefix through the K dequant stage."""
    _run_case(q_lens, kv_lens, max_kv_len=65536)


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
@pytest.mark.parametrize(
    "q_lens,kv_lens",
    [
        ((8192,), (8192,)),
        ((4096, 2048), (100000, 2048)),
        ((2048,), (262144,)),
    ],
)
def test_prefill_requests(q_lens, kv_lens):
    """Prefill-sized requests on the persistent and tiled schedules over the E4M3 workspace."""
    _run_case(q_lens, kv_lens, max_kv_len=262144)


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
@pytest.mark.parametrize(
    "q_lens,kv_lens",
    [
        ((1, 300, 4, 0, 16), (30000, 40000, 9000, 500, 60000)),
        ((2, 2, 512, 8), (300, 65536, 1024, 4096)),
    ],
)
@pytest.mark.parametrize("scale_order", ["split", "natural"])
def test_mixed_batches(q_lens, kv_lens, scale_order):
    """Decode, extend and idle requests in one plan."""
    _run_case(q_lens, kv_lens, max_kv_len=65536, scale_order=scale_order)


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
@pytest.mark.parametrize("layout", ["separate", "shared_row"])
@pytest.mark.parametrize("page_mode", ["shared_prefix", "gapped"])
def test_page_layouts(layout, page_mode):
    """Page strides, shared prefixes and gapped pages, natural scale order."""
    _run_case(
        (1, 4, 64),
        (20000, 30000, 9000),
        max_kv_len=65536,
        scale_order="natural",
        layout=layout,
        page_mode=page_mode,
        distribution="clustered",
    )


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
@pytest.mark.parametrize(
    "q_lens,kv_lens",
    [((2, 8), (16384, 50000)), ((256,), (90000,)), ((3, 1, 7), (129, 2047, 2049))],
)
def test_row_table_selection(q_lens, kv_lens):
    """Score GEMM then the row-table TopK selector, rows above and below 128 blocks."""
    _run_case(q_lens, kv_lens, max_kv_len=131072, distribution="clustered")


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
@pytest.mark.parametrize(
    "q_lens,kv_lens,max_kv_len,select",
    [
        ((1, 3, 16, 8), (3000, 9001, 500, 16384), 16384, True),
        ((2, 8, 4), (5000, 40000, 20000), 131072, True),
        ((1, 5, 300, 2), (30000, 1000, 40000, 33), 65536, False),
        ((1000,), (60000,), 65536, False),
    ],
)
def test_stale_frontier_centers(q_lens, kv_lens, max_kv_len, select):
    """NaN in the frontier and invisible center rows never changes the selection."""
    _run_case(
        q_lens, kv_lens, max_kv_len=max_kv_len, select=select, stale="nan_tail",
        distribution="clustered",
    )


_FORCED_CASES = [
    # Decode panels and many-request decode, short rows included.
    ((1,) * 6, (17, 200, 2047, 2049, 40000, 65536), 65536),
    (tuple([1] * 64), tuple(range(1000, 65000, 1000)), 65536),
    # Verify panels (four, twelve and fourteen queries) and cluster select.
    ((4, 12, 14, 9), (30000, 20000, 9000, 140), 65536),
    ((2, 4, 6), (5000, 16000, 2100), 16384),
    # Extend through the K dequant stage and the persistent schedules; tiled prefill.
    ((33, 100, 17), (2100, 60000, 40000), 65536),
    ((4096, 2048), (100000, 2048), 262144),
    # Rows shorter than the forced blocks, and 1M-token rows.
    ((4,) * 8, (5, 31, 64, 100, 127, 128, 200, 2047), 2048),
    ((1, 1), (1 << 20, 300000), 1 << 20),
]


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
@pytest.mark.parametrize("q_lens,kv_lens,max_kv_len", _FORCED_CASES)
@pytest.mark.parametrize("forced", [(1, 9), (3, 1), (2, 40)])
def test_forced_blocks(q_lens, kv_lens, max_kv_len, forced):
    """Forced init / local blocks hold the sentinel on every schedule family and are always selected."""
    _run_case(q_lens, kv_lens, max_kv_len=max_kv_len, forced=forced, distribution="clustered")


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
def test_forced_blocks_fill_selection():
    """Forced blocks filling all 128 slots on a cluster score + select decode shape: rows rank no block."""
    _run_case((2, 4, 6), (5000, 16000, 2100), max_kv_len=16384, forced=(64, 64), distribution="clustered")


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
def test_forced_blocks_fp16_scores():
    _run_case(
        (1, 8, 300), (40000, 9000, 20000), max_kv_len=65536, use_fp16_score=True, forced=(1, 9), seed=3
    )


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
@pytest.mark.parametrize("scale_order", ["split", "natural"])
def test_index_cache_pool_beyond_2gib(scale_order):
    """Pages past byte offset 2**31 of a pool (and of its scale pool): the same selection as a small pool."""
    device = torch.device("cuda")
    q_lens, kv_lens = (1, 4, 64, 1), (20000, 30000, 9000, 70000)
    step = make_step(q_lens, kv_lens, device=device, page_mode="permuted", max_kv_len=70000, seed=21)
    inputs = make_indexer_inputs(step, scale_order=scale_order, layout="separate", seed=21)
    small = PagedIndexer(device, scale_order=scale_order)
    small.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=70000)
    want = [t.clone() for t in small.run(inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)]
    used = torch.unique(step.page_table[step.page_table >= 0]).long()
    # Every used page lands beyond 2 GiB of packed centers (2 KiB pages); scales follow the same ids.
    pages = (1 << 31) // (32 * 64) + 2 * used.numel()
    k_big = torch.zeros((pages, 32, 64), dtype=torch.uint8, device=device)
    s_big = torch.zeros((pages, *inputs.cache.k_scale.shape[1:]), dtype=inputs.cache.k_scale.dtype, device=device)
    new_ids = pages - 1 - torch.arange(used.numel(), device=device)
    k_big[new_ids] = inputs.cache.k_cache[used]
    s_big[new_ids] = inputs.cache.k_scale[used]
    remap = torch.full((int(used.max()) + 1,), -1, dtype=torch.int64, device=device)
    remap[used] = new_ids
    table = torch.where(step.page_table >= 0, remap[step.page_table.clamp(min=0).long()], -1).to(torch.int32)
    big = PagedIndexer(device, scale_order=scale_order)
    big.plan(step.cu_seqlens_q, step.seq_lens, table, max_kv_len=70000)
    got = big.run(inputs.q, k_big, s_big)
    assert torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
def test_fp16_scores():
    """FP16 surfaces store each FP32 score rounded once."""
    q_lens, kv_lens = (1, 8, 300), (40000, 9000, 20000)
    _, _, _, score16 = _run_case(
        q_lens, kv_lens, max_kv_len=65536, use_fp16_score=True, select=False, seed=3
    )
    _, _, _, score32 = _run_case(q_lens, kv_lens, max_kv_len=65536, select=False, seed=3)
    written = ~torch.isnan(score32)
    assert torch.equal(score16[written], score32[written].to(torch.float16))


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
@pytest.mark.parametrize(
    "q_lens,kv_lens",
    [((1, 1), (1 << 20, 300000)), ((512,), (1 << 20,))],
)
def test_million_token_kv(q_lens, kv_lens):
    """KV up to 1M tokens (65536-block rows, the 65536-block selector tier)."""
    _run_case(q_lens, kv_lens, max_kv_len=1 << 20)


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
def test_row_window():
    """A row window scores and selects only its rows, into rows r - r0."""
    device = torch.device("cuda")
    q_lens, kv_lens = (1500, 700), (40000, 9000)
    step = make_step(q_lens, kv_lens, device=device, max_kv_len=65536)
    inputs = make_indexer_inputs(step, stale="nan_tail")
    indexer = PagedIndexer(device)
    r0, r1 = 1000, 1900
    indexer.plan(
        step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=65536,
        row_window=(r0, r1),
    )
    indexer.score.fill_(math.nan)
    topk_idx, topk_len = indexer.run(
        inputs.q, inputs.cache.k_cache, inputs.cache.k_scale
    )
    torch.cuda.synchronize()
    reference = indexer_reference(inputs.q, inputs.cache, step, max_kv_len=65536)
    _check_surface(indexer.score, reference, step, rows=slice(r0, r1))
    _check_selection(
        indexer.score, reference.visible_blocks[r0:r1], topk_idx, topk_len
    )


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
@pytest.mark.parametrize("q_len,kv_len", [(8, 60000), (2, 4096), (64, 8193), (512, 100096)])
def test_contiguous_matches_runner(q_len, kv_len):
    """One request on contiguous pages scores bitwise like the bs=1 runner."""
    device = torch.device("cuda")
    step = make_step((q_len,), (kv_len,), device=device, page_mode="contiguous")
    inputs = make_indexer_inputs(step, scale_order="natural", layout="separate")
    indexer = PagedIndexer(device, scale_order="natural")
    indexer.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=kv_len)
    indexer.run(inputs.q, inputs.cache.k_cache, inputs.cache.k_scale, select=False)
    pages = (kv_len + 127) // 128
    runner = InferenceIndexerRunner(q_len, kv_len, device)
    runner.run(
        inputs.q,
        inputs.cache.k_cache[:pages].unsqueeze(1),
        inputs.cache.k_scale[:pages].unsqueeze(1),
    )
    torch.cuda.synchronize()
    assert torch.equal(indexer.score, runner.workspace.topk_score)
    runner.close()


def _production_prefill_cases():
    from datas.inference.cases import load_prefill_benchmark_cases

    cases = load_prefill_benchmark_cases(operator="msa_v2_indexer")
    # A stable spread over the 128 production indexer shapes.
    return [
        (item.case.query_lens[0], item.case.query_lens[0] + item.case.prefix_lens[0])
        for item in cases[::8]
    ]


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
@pytest.mark.parametrize("q_len,kv_len", _production_prefill_cases())
def test_production_prefill_matches_runner(q_len, kv_len):
    """Production indexer prefill shapes on paged pages score like the bs=1 runner."""
    test_contiguous_matches_runner(q_len, kv_len)


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
def test_graph_replay_after_refresh():
    """Graphs stay valid while lengths and pages change in place."""
    device = torch.device("cuda")
    q_lens, kv_lens = (1, 4, 2), (3000, 9000, 120)
    step = make_step(q_lens, kv_lens, device=device, max_kv_len=65536)
    inputs = make_indexer_inputs(step, stale="nan_tail")
    indexer = PagedIndexer(device)
    indexer.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=65536)
    args = (inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
    indexer.run(*args, select=False)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        indexer.run(*args, select=False)
        with torch.cuda.graph(graph, stream=stream):
            indexer.refresh()
            indexer.run(*args, select=False)
    torch.cuda.current_stream().wait_stream(stream)
    for grown in ((3001, 9128, 130), (4100, 9300, 1000)):
        table = step.host_page_table()
        last_pages = torch.tensor(
            [int(table[b, (kv - 1) // 128]) for b, kv in enumerate(step.kv_lens)]
        )
        new_pages = step.grow(grown)
        # The step's new tokens: fresh centers in the old last pages and the
        # new pages, then the new incomplete tails go stale again.
        inputs.cache.fill_pages(torch.cat((last_pages, new_pages)), seed=sum(grown))
        inputs.cache.poison_tails(step)
        indexer.score.fill_(math.nan)
        graph.replay()
        torch.cuda.synchronize()
        reference = indexer_reference(inputs.q, inputs.cache, step, max_kv_len=65536)
        _check_surface(indexer.score, reference, step)


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
def test_graph_cycles_layers():
    """One plan serves every layer: a graph of 8 runs cycling over 4 layers."""
    device = torch.device("cuda")
    q_lens, kv_lens = (1, 4, 2, 9), (3000, 9000, 120, 20000)
    step = make_step(q_lens, kv_lens, device=device, max_kv_len=65536)
    layers = [make_indexer_inputs(step, stale="nan_tail", seed=layer) for layer in range(4)]
    indexer = PagedIndexer(device)
    indexer.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=65536)
    eager = []
    for inputs in layers:
        topk_idx, topk_len = indexer.run(
            inputs.q, inputs.cache.k_cache, inputs.cache.k_scale
        )
        eager.append((topk_idx.clone(), topk_len.clone()))
    torch.cuda.synchronize()
    runs = 8
    outs = [(torch.zeros_like(eager[0][0]), torch.zeros_like(eager[0][1])) for _ in range(runs)]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            for r in range(runs):
                inputs = layers[r % len(layers)]
                topk_idx, topk_len = indexer.run(
                    inputs.q, inputs.cache.k_cache, inputs.cache.k_scale
                )
                outs[r][0].copy_(topk_idx)
                outs[r][1].copy_(topk_len)
    torch.cuda.current_stream().wait_stream(stream)
    graph.replay()
    torch.cuda.synchronize()
    for r in range(runs):
        want_idx, want_len = eager[r % len(layers)]
        assert torch.equal(outs[r][0], want_idx) and torch.equal(outs[r][1], want_len)


def forbid_device_reads(patch: pytest.MonkeyPatch) -> None:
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


def assert_warm_run_is_allocation_free(wrapper, args, expected) -> None:
    """A warm ``run`` neither allocates, synchronizes nor reads device data,
    returns the plan-owned outputs of the previous run and reproduces
    ``expected`` bit for bit."""

    previous = wrapper.run(*args)
    torch.cuda.synchronize()
    allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
    with pytest.MonkeyPatch.context() as patch:
        forbid_device_reads(patch)
        got = wrapper.run(*args)
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations
    assert all(a.data_ptr() == b.data_ptr() for a, b in zip(got, previous))
    assert all(torch.equal(a, b) for a, b in zip(got, expected))


_TIER_32768_KV_LEN = 524288


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
@pytest.mark.parametrize(
    "q_lens,kv_lens",
    [((256,), (270089,)), ((64,), (524288,))],
    ids=["q256_kv270089", "q64_kv524288"],
)
@pytest.mark.parametrize("use_fp16_score", [False, True])
def test_32768_block_tier(q_lens, kv_lens, use_fp16_score):
    """FP32 oracle surface and exact selection at the 32768-block TopK tier,
    including the maximum KV length of 524288 tokens."""
    indexer, _, _, _ = _run_case(
        q_lens,
        kv_lens,
        max_kv_len=_TIER_32768_KV_LEN,
        use_fp16_score=use_fp16_score,
        seed=kv_lens[0] % 97,
    )
    assert indexer._max_kv_blocks == 32768


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
def test_wrapper_warm_run_is_allocation_free():
    """Decode, verify and prefill requests at the 32768-block tier through the
    batch wrapper: once warm, a run allocates nothing and makes no host
    synchronization."""
    step = make_step(
        (1, 4, 64),
        (524288, 300017, 270089),
        device=torch.device("cuda"),
        max_kv_len=_TIER_32768_KV_LEN,
        seed=71,
    )
    inputs = make_indexer_inputs(step, layout="sglang", stale="nan_tail", seed=71)
    wrapper = BatchIndexerWithPagedKVCacheWrapper(kv_format="q8kv4")
    wrapper.plan(
        step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=_TIER_32768_KV_LEN
    )
    args = (inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
    expected = tuple(t.clone() for t in wrapper.run(*args))
    torch.cuda.synchronize()
    assert_warm_run_is_allocation_free(wrapper, args, expected)
