"""Paged BF16-Q/NVFP4-K scores and exact selection against the Q4 oracle."""

import faulthandler
import time
from contextlib import contextmanager

import pytest
import torch

from inference.msa_v2.indexer._backend import PagedIndexer
from inference.msa_v2.indexer._runtime import stream_context
from inference.msa_v2.indexer.interface import (
    DEFAULT_INIT_BLOCKS,
    DEFAULT_LOCAL_BLOCKS,
    BatchIndexerWithPagedKVCacheWrapper,
)
from tests.inference.msa_v2.indexer.q8kv4.test_indexer_paged import (
    _check_selection,
    _check_surface,
    _has_sm100,
    assert_warm_run_is_allocation_free,
)
from tests.inference.msa_v2.unified.indexer_oracle import (
    check_selection_against_reference,
    check_selection_structure,
    forced_blocks,
    fp64_score_deviation,
)
from tests.inference.msa_v2.unified.inputs import make_indexer_inputs
from tests.inference.msa_v2.unified.metadata import make_step

pytestmark = pytest.mark.gpu


@contextmanager
def _execution_watchdog():
    faulthandler.dump_traceback_later(30, exit=True)
    try:
        yield
        torch.cuda.synchronize()
    finally:
        faulthandler.cancel_dump_traceback_later()


def _warm(indexer, inputs, *, select=True):
    """Separate compilation from the bounded execution phase."""
    t0 = time.monotonic()
    indexer._bind(
        inputs.q, inputs.cache.k_cache, inputs.cache.k_scale, inputs.sm_scale, select
    )
    print(f"Q4_COMPILE_SECONDS={time.monotonic() - t0:.3f}", flush=True)
    with _execution_watchdog():
        result = indexer.run(
            inputs.q,
            inputs.cache.k_cache,
            inputs.cache.k_scale,
            sm_scale=inputs.sm_scale,
            select=select,
        )
    return result


def _family_panel(largest_q):
    """Queries per task of the family planned for a window whose largest request has ``largest_q``."""
    for panel in (1, 4, 8, 16):
        if largest_q <= panel:
            return panel
    return 32


def _run_q4_case(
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
    stale="nan_tail",
    seed=0,
    forced=(0, 1),
    q4_options=None,
):
    """The Q8 paged gate's case runner for the BF16-Q backend.

    Compilation stays outside the execution watchdog (a compile takes longer
    than the 30 s hang bound); every run is watched. Checks: the complete
    score surface against the FP32 oracle, the exact selection of the
    kernel's own scores, the selection against the oracle within the score
    tolerance, the FP64 bound on the FP32 oracle (FP32 surfaces) and a
    bitwise identical second run. Returns ``(indexer, step, inputs, score)``.
    """
    device = torch.device("cuda")
    step = make_step(
        q_lens, kv_lens, device=device, page_mode=page_mode, max_kv_len=max_kv_len, seed=seed
    )
    inputs = make_indexer_inputs(
        step,
        scale_order=scale_order,
        layout=layout,
        distribution=distribution,
        stale=stale,
        seed=seed,
        q_dtype=torch.bfloat16,
    )
    options = {} if q4_options is None else {"q4_options": dict(q4_options)}
    indexer = PagedIndexer(
        device,
        kv_format="q4kv4",
        scale_order=scale_order,
        use_fp16_score=use_fp16_score,
        init_blocks=forced[0],
        local_blocks=forced[1],
        **options,
    )
    indexer.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=max_kv_len)
    # The family follows the window's largest query count alone.
    assert indexer._q4_panel == _family_panel(max(q_lens, default=0))
    indexer.score.fill_(float("nan"))
    topk_idx, topk_len = _warm(indexer, inputs, select=select)
    score = indexer.score.clone()
    first = (topk_idx.clone(), topk_len.clone())
    bits = torch.int16 if use_fp16_score else torch.int32
    if step.total_q:
        reference = inputs.reference(
            max_kv_len=max_kv_len, init_blocks=forced[0], local_blocks=forced[1]
        )
        if use_fp16_score:
            assert score.dtype == torch.float16
        _check_surface(score, reference, step)
        if select:
            _check_selection(score, reference.visible_blocks, topk_idx, topk_len, forced)
            check_selection_against_reference(
                topk_idx, reference, rtol=1e-4 + (2**-11 if use_fp16_score else 0)
            )
        if not use_fp16_score:
            # Forced blocks hold sentinels, not dot products: calibrate them
            # with the oracle before bounding the FP32 scores in FP64. FP16
            # surfaces round once more than the FP64 bound allows.
            forced_mask = forced_blocks(
                reference.visible_blocks.long(),
                score.shape[1],
                init_blocks=forced[0],
                local_blocks=forced[1],
            )
            calibration = torch.where(
                forced_mask, reference.scores[:, : score.shape[1]], score
            )
            deviation = fp64_score_deviation(
                calibration, inputs.q, inputs.cache, step, sm_scale=inputs.sm_scale
            )
            print(f"Q4_FP64_MAX_RELATIVE={deviation:.3e}", flush=True)
    with _execution_watchdog():
        indexer.run(
            inputs.q,
            inputs.cache.k_cache,
            inputs.cache.k_scale,
            sm_scale=inputs.sm_scale,
            select=select,
        )
    assert torch.equal(indexer.score.view(bits), score.view(bits))
    if select:
        assert torch.equal(topk_idx, first[0]) and torch.equal(topk_len, first[1])
    return indexer, step, inputs, score


@pytest.mark.parametrize("scale_order", ["split", "natural"])
@pytest.mark.parametrize(
    "q_lens,kv_lens,capacity",
    [
        ((1,), (512,), 512),
        ((1, 1, 1), (1, 129, 2049), 4096),
        ((1,) * 16, tuple(4097 + 137 * i for i in range(16)), 8192),
        ((1,) * 512, (512,) * 512, 512),
        ((1,) * 64, tuple(32769 + 137 * i for i in range(64)), 65536),
        ((1,) * 64, tuple(2049 + (7919 * i) % 900000 for i in range(64)), 1048576),
        ((1,), (1048576,), 1048576),
        ((1,) * 4, (1000003, 983041, 917519, 786433), 1048576),
        ((1, 0, 1, 1), (33, 17, 65537, 999983), 1048576),
        ((1, 0, 1, 0), (17, 17, 769, 8192), 8192),
    ],
)
def test_decode_requests(q_lens, kv_lens, capacity, scale_order):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100-class device required")
    step = make_step(
        q_lens,
        kv_lens,
        device=torch.device("cuda"),
        max_kv_len=capacity,
        page_mode="permuted",
        seed=33,
    )
    inputs = make_indexer_inputs(
        step,
        scale_order=scale_order,
        layout="shared_row",
        stale="nan_tail",
        seed=33,
        q_dtype=torch.bfloat16,
    )
    forced = (1, 9)
    indexer = PagedIndexer(
        torch.device("cuda"),
        kv_format="q4kv4",
        scale_order=scale_order,
        init_blocks=forced[0],
        local_blocks=forced[1],
    )
    indexer.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=capacity)
    indexer.score.fill_(float("nan"))
    t0 = time.monotonic()
    q_cute, tail_args = indexer._bind(
        inputs.q, inputs.cache.k_cache, inputs.cache.k_scale, inputs.sm_scale, True
    )
    print(f"Q4_COMPILE_SECONDS={time.monotonic() - t0:.3f}", flush=True)
    torch.cuda.synchronize()
    t0 = time.monotonic()
    faulthandler.dump_traceback_later(30, exit=True)
    try:
        with stream_context(indexer.device):
            indexer._compiled(q_cute, *tail_args)
        torch.cuda.synchronize()
    finally:
        faulthandler.cancel_dump_traceback_later()
    print(f"Q4_RUN_SECONDS={time.monotonic() - t0:.3f}", flush=True)
    first = indexer.score.clone()
    reference = inputs.reference(
        max_kv_len=capacity, init_blocks=forced[0], local_blocks=forced[1]
    )
    _check_surface(indexer.score, reference, step)
    _check_selection(
        indexer.score,
        reference.visible_blocks,
        indexer._topk_idx.unsqueeze(0),
        indexer._topk_len.unsqueeze(0),
        forced=forced,
    )
    check_selection_against_reference(indexer._topk_idx, reference)
    # Forced blocks intentionally hold sentinels, not dot products. Calibrate
    # the computed competitors; their FP32 oracle and kernel also pass the
    # independent complete-surface check above.
    forced_mask = forced_blocks(
        reference.visible_blocks.long(),
        indexer.score.shape[1],
        init_blocks=forced[0],
        local_blocks=forced[1],
    )
    calibration = torch.where(forced_mask, reference.scores, indexer.score)
    deviation = fp64_score_deviation(
        calibration, inputs.q, inputs.cache, step, sm_scale=inputs.sm_scale
    )
    print(f"Q4_FP64_MAX_RELATIVE={deviation:.3e}", flush=True)
    faulthandler.dump_traceback_later(30, exit=True)
    try:
        with stream_context(indexer.device):
            indexer._compiled(q_cute, *tail_args)
        torch.cuda.synchronize()
    finally:
        faulthandler.cancel_dump_traceback_later()
    assert torch.equal(indexer.score.view(torch.int32), first.view(torch.int32))


@pytest.mark.parametrize("scale_order", ["split", "natural"])
@pytest.mark.parametrize(
    "q_lens,kv_lens,capacity",
    [
        ((4,), (2049,), 4096),
        ((1, 2, 3, 4, 0), (511, 2049, 9001, 32769, 17), 65536),
        ((2, 3, 4), (2, 127, 129), 512),
        ((4,) * 64, tuple(32769 + 137 * i for i in range(64)), 65536),
        ((4,), (1048576,), 1048576),
        ((4,) * 8, tuple(999983 - 997 * i for i in range(8)), 1048576),
        ((1, 2, 3, 4, 0), (511, 2049, 65537, 999983, 17), 1048576),
        ((4,) * 512, (512,) * 512, 512),
    ],
)
def test_verify_requests(q_lens, kv_lens, capacity, scale_order):
    # Reuse the complete surface, independent FP64 and selector checks.
    test_decode_requests(q_lens, kv_lens, capacity, scale_order)


def test_verify_compile_reuses_panel_family():
    compiled = []
    for q_lens, kv_lens in [((2,), (257,)), ((3, 4), (769, 2049))]:
        step = make_step(q_lens, kv_lens, device=torch.device("cuda"), max_kv_len=4096)
        inputs = make_indexer_inputs(step, q_dtype=torch.bfloat16, seed=19)
        indexer = PagedIndexer(
            torch.device("cuda"), kv_format="q4kv4", init_blocks=1, local_blocks=9
        )
        indexer.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=4096)
        ids, lengths = _warm(indexer, inputs)
        reference = inputs.reference(max_kv_len=4096, init_blocks=1, local_blocks=9)
        check_selection_structure(ids, lengths, reference.visible_blocks)
        check_selection_against_reference(ids, reference)
        compiled.append(indexer._compiled)
    assert compiled[0] is compiled[1]


@pytest.mark.parametrize(
    "first,second,same",
    [((5,), (6, 8), True), ((9,), (12, 16), True), ((8,), (9,), False),
     ((1,), (1,) * 4, True), ((1,) * 32, (1,) * 64, True),
     ((2,), (3, 4), True), ((1,) * 64, (1,) * 128, True)],
)
@pytest.mark.parametrize("capacity", [4096, 1048576])
def test_family_compile_reuse(first, second, same, capacity):
    """Requests of five to eight queries share the eight-query family's compilation and nine to
    sixteen the sixteen-query family's; the two families are distinct compilations."""
    compiled = []
    for q_lens in (first, second):
        kv_lens = tuple(min(capacity, 769 + 640 * i) for i in range(len(q_lens)))
        step = make_step(q_lens, kv_lens, device=torch.device("cuda"), max_kv_len=capacity)
        inputs = make_indexer_inputs(step, q_dtype=torch.bfloat16, seed=19)
        indexer = PagedIndexer(
            torch.device("cuda"), kv_format="q4kv4", init_blocks=1, local_blocks=9
        )
        indexer.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=capacity)
        assert indexer._q4_panel == _family_panel(max(q_lens))
        ids, lengths = _warm(indexer, inputs)
        reference = inputs.reference(max_kv_len=capacity, init_blocks=1, local_blocks=9)
        check_selection_structure(ids, lengths, reference.visible_blocks)
        check_selection_against_reference(ids, reference)
        compiled.append(indexer._compiled)
    assert (compiled[0] is compiled[1]) == same


@pytest.mark.parametrize("q_lens", [(8,), (1,) * 4, (4,) * 8])
def test_verify_long_graph_changed_inputs(q_lens):
    """Captured long-row selection consumes new layer data."""
    indexer, step, inputs, _ = _run_q4_case(
        q_lens, tuple(65537 + 17 * i for i in range(len(q_lens))),
        max_kv_len=1048576, forced=(1, 9), seed=97
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        got = indexer.run(inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
    inputs.q.neg_()
    indexer.score.fill_(float("nan"))
    with _execution_watchdog():
        graph.replay()
    reference = inputs.reference(max_kv_len=1048576, init_blocks=1, local_blocks=9)
    _check_surface(indexer.score, reference, step)
    _check_selection(indexer.score, reference.visible_blocks, *got, forced=(1, 9))


@pytest.mark.parametrize("scale_order", ["split", "natural"])
@pytest.mark.parametrize("batch", [128, 256])
def test_partitioned_many_row_decode(scale_order, batch):
    """Many decode rows include short direct outputs and ranked rows in one grid."""
    _run_q4_case(
        (1,) * batch, tuple(17 + 137 * i for i in range(batch)),
        max_kv_len=1048576, scale_order=scale_order, forced=(1, 9), seed=53,
    )


@pytest.mark.parametrize(
    "q_lens", [(1, 1, 1), (2, 3, 4), (5, 6, 8), (9, 12, 16), (33, 100, 17)]
)
@pytest.mark.parametrize("forced", [(0, 1), (3, 1), (2, 40)])
@pytest.mark.parametrize("fp16", [False, True])
def test_forced_and_score_storage(forced, fp16, q_lens):
    step = make_step(
        q_lens,
        (511, 9001, 32769),
        device=torch.device("cuda"),
        max_kv_len=65536,
        page_mode="gapped",
        seed=9,
    )
    inputs = make_indexer_inputs(
        step, q_dtype=torch.bfloat16, stale="nan_tail", seed=11
    )
    indexer = PagedIndexer(
        torch.device("cuda"),
        kv_format="q4kv4",
        use_fp16_score=fp16,
        init_blocks=forced[0],
        local_blocks=forced[1],
    )
    indexer.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=65536)
    indexer.score.fill_(float("nan"))
    ids, lengths = _warm(indexer, inputs)
    reference = inputs.reference(
        max_kv_len=65536, init_blocks=forced[0], local_blocks=forced[1]
    )
    _check_surface(indexer.score, reference, step)
    _check_selection(indexer.score, reference.visible_blocks, ids, lengths, forced)
    check_selection_against_reference(
        ids, reference, rtol=1e-4 + (2**-11 if fp16 else 0)
    )
    first = (ids.clone(), lengths.clone(), indexer.score.clone())
    with _execution_watchdog():
        ids, lengths = indexer.run(inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
    assert torch.equal(ids, first[0]) and torch.equal(lengths, first[1])
    bits = torch.int16 if fp16 else torch.int32
    assert torch.equal(indexer.score.view(bits), first[2].view(bits))


@pytest.mark.parametrize("q_lens", [(1, 1, 1, 1), (1, 2, 3, 4)])
def test_graph_refresh_and_changed_layers(q_lens):
    step = make_step(
        q_lens,
        (3000, 9000, 120, 20000),
        device=torch.device("cuda"),
        max_kv_len=65536,
        seed=13,
    )
    layers = [
        make_indexer_inputs(step, q_dtype=torch.bfloat16, stale="nan_tail", seed=i)
        for i in range(3)
    ]
    indexer = PagedIndexer(
        torch.device("cuda"), kv_format="q4kv4", init_blocks=1, local_blocks=9
    )
    indexer.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=65536)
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
            ids, lengths = indexer.run(
                inputs.q, inputs.cache.k_cache, inputs.cache.k_scale
            )
            outputs[i][0].copy_(ids)
            outputs[i][1].copy_(lengths)
    torch.cuda.current_stream().wait_stream(stream)
    with _execution_watchdog():
        graph.replay()
    for got, want in zip(outputs, eager):
        assert all(torch.equal(a, b) for a, b in zip(got, want))
    for grown in ((3001, 9128, 130, 20300), (4100, 9300, 1000, 21800)):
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
            reference = inputs.reference(
                max_kv_len=65536, init_blocks=1, local_blocks=9
            )
            check_selection_structure(
                outputs[i][0], outputs[i][1], reference.visible_blocks
            )
            check_selection_against_reference(outputs[i][0], reference)
        _check_surface(
            indexer.score,
            layers[-1].reference(max_kv_len=65536, init_blocks=1, local_blocks=9),
            step,
        )


@pytest.mark.parametrize("q_lens", [(1,) * 33, (1, 2, 3, 4) * 8 + (0,)])
def test_unified_row_windows(q_lens):
    step = make_step(
        q_lens,
        tuple(9001 + 127 * i for i in range(33)),
        device=torch.device("cuda"),
        max_kv_len=16384,
        seed=7,
    )
    inputs = make_indexer_inputs(step, q_dtype=torch.bfloat16, stale="nan_tail", seed=7)
    args = (inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
    whole = BatchIndexerWithPagedKVCacheWrapper(kv_format="q4kv4")
    windows = BatchIndexerWithPagedKVCacheWrapper(kv_format="q4kv4")
    for wrapper, budget in [(whole, None), (windows, 4 * 1024 * 4)]:
        wrapper.plan(
            step.cu_seqlens_q,
            step.seq_lens,
            step.page_table,
            max_kv_len=16384,
            max_score_bytes=budget,
        )
        for inner in wrapper._inners:
            _warm(inner, inputs)
    with _execution_watchdog():
        want = tuple(t.clone() for t in whole.run(*args))
        got = windows.run(*args)
    assert all(torch.equal(a, b) for a, b in zip(got, want))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        for inner in windows._inners:
            inner.refresh()
        windows.run(*args)
    torch.cuda.current_stream().wait_stream(stream)
    inputs.q.neg_()
    with _execution_watchdog():
        want = tuple(t.clone() for t in whole.run(*args))
        graph.replay()
    assert all(torch.equal(a, b) for a, b in zip(got, want))


def test_green_context_partition():
    import cuda.bindings.driver as cuda

    def checked(result):
        assert result[0] == cuda.CUresult.CUDA_SUCCESS, result[0]
        return result[1:]

    device = torch.device("cuda")
    step = make_step((1,) * 64, (8193,) * 64, device=device, max_kv_len=16384)
    inputs = make_indexer_inputs(
        step, q_dtype=torch.bfloat16, stale="nan_tail", seed=19
    )
    (dev,) = checked(cuda.cuCtxGetDevice())
    (resource,) = checked(
        cuda.cuDeviceGetDevResource(dev, cuda.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM)
    )
    split, _, _ = checked(cuda.cuDevSmResourceSplitByCount(1, resource, 0, 64))
    part = split[0]
    (desc,) = checked(cuda.cuDevResourceGenerateDesc([part], 1))
    (green,) = checked(
        cuda.cuGreenCtxCreate(
            desc, dev, cuda.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM
        )
    )
    raw_stream = None
    try:
        (raw_stream,) = checked(
            cuda.cuGreenCtxStreamCreate(
                green, cuda.CUstream_flags.CU_STREAM_NON_BLOCKING, 0
            )
        )
        stream = torch.cuda.ExternalStream(int(raw_stream), device=device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            indexer = PagedIndexer(
                device, kv_format="q4kv4", init_blocks=1, local_blocks=9
            )
            indexer.plan(
                step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=16384
            )
            assert indexer._plan.main.grid_x == part.sm.smCount
            indexer.score.fill_(float("nan"))
            ids, lengths = _warm(indexer, inputs)
            reference = inputs.reference(
                max_kv_len=16384, init_blocks=1, local_blocks=9
            )
            _check_surface(indexer.score, reference, step)
            _check_selection(
                indexer.score, reference.visible_blocks, ids, lengths, (1, 9)
            )
        print(f"Q4_GREEN_SMS={part.sm.smCount}", flush=True)
        stream.synchronize()
    finally:
        if raw_stream is not None:
            checked(cuda.cuStreamDestroy(raw_stream))
        checked(cuda.cuGreenCtxDestroy(green))


@pytest.mark.parametrize("scale_order", ["split", "natural"])
def test_pool_offsets_beyond_2gib(scale_order):
    step = make_step(
        (1, 1), (20001, 33001), device=torch.device("cuda"), max_kv_len=65536, seed=21
    )
    inputs = make_indexer_inputs(
        step,
        q_dtype=torch.bfloat16,
        scale_order=scale_order,
        layout="separate",
        stale="nan_tail",
        seed=21,
    )
    small = PagedIndexer(
        torch.device("cuda"), kv_format="q4kv4", scale_order=scale_order
    )
    small.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=65536)
    ids, lengths = _warm(small, inputs)
    want = (ids.clone(), lengths.clone())
    used = torch.unique(step.page_table[step.page_table >= 0]).long()
    # Both operands are component views of the same 2304-byte row. Every
    # referenced K and scale address lies past 2 GiB of the backing storage.
    pages = (1 << 31) // 2304 + 2 * used.numel()
    pool = torch.empty((pages, 2304), dtype=torch.uint8, device="cuda")
    k_big = pool[:, :2048].view(pages, 32, 64)
    if scale_order == "split":
        sf_big = pool[:, 2048:].view(pages, 2, 32, 4)
    else:
        sf_big = pool[:, 2048:].view(pages, 32, 8).view(torch.float8_e4m3fn)
    new_ids = pages - 1 - torch.arange(used.numel(), device="cuda")
    k_big[new_ids] = inputs.cache.k_cache[used]
    sf_big[new_ids] = inputs.cache.k_scale[used]
    remap = torch.full((int(used.max()) + 1,), -1, dtype=torch.int64, device="cuda")
    remap[used] = new_ids
    table = torch.where(
        step.page_table >= 0, remap[step.page_table.clamp(min=0).long()], -1
    ).to(torch.int32)
    large = PagedIndexer(
        torch.device("cuda"), kv_format="q4kv4", scale_order=scale_order
    )
    large.plan(step.cu_seqlens_q, step.seq_lens, table, max_kv_len=65536)
    large._bind(inputs.q, k_big, sf_big, inputs.sm_scale, True)
    with _execution_watchdog():
        got = large.run(inputs.q, k_big, sf_big, sm_scale=inputs.sm_scale)
    assert all(torch.equal(a, b) for a, b in zip(got, want))


@pytest.mark.parametrize("packed_value", [0, 255])
def test_long_row_zero_and_negative_ties(packed_value):
    """The long-row selector must also handle flat zero and negative scores."""
    step = make_step(
        (1,), (131089,), device=torch.device("cuda"), max_kv_len=1048576, seed=29
    )
    inputs = make_indexer_inputs(
        step,
        q_dtype=torch.bfloat16,
        scale_order="split",
        layout="separate",
        stale="random",
        seed=29,
    )
    inputs.q.fill_(1)
    inputs.cache.k_cache.fill_(packed_value)
    inputs.cache.k_scale.fill_(0x38)  # E4M3 scale 1, not a special scale contract.
    indexer = PagedIndexer(
        torch.device("cuda"), kv_format="q4kv4", init_blocks=1, local_blocks=9
    )
    indexer.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=1048576)
    indexer.score.fill_(float("nan"))
    ids, lengths = _warm(indexer, inputs)
    reference = inputs.reference(max_kv_len=1048576, init_blocks=1, local_blocks=9)
    _check_surface(indexer.score, reference, step)
    _check_selection(indexer.score, reference.visible_blocks, ids, lengths, (1, 9))
    check_selection_against_reference(ids, reference)


@pytest.mark.parametrize("mostly_long", [False, True])
def test_many_request_selector_paths(mostly_long):
    """Large row tables cover both decisions of the length-based selector split."""
    batch = 4096
    lengths = tuple(
        131089 if (0 < i <= 8) or (mostly_long and i % 2 == 0) else 257
        for i in range(batch)
    )
    step = make_step(
        (1,) * batch, lengths, device=torch.device("cuda"), max_kv_len=1048576, seed=31
    )
    inputs = make_indexer_inputs(
        step, q_dtype=torch.bfloat16, stale="nan_tail", seed=31
    )
    indexer = PagedIndexer(
        torch.device("cuda"), kv_format="q4kv4", init_blocks=1, local_blocks=9
    )
    indexer.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=1048576)
    indexer.score.fill_(float("nan"))
    ids, lengths = _warm(indexer, inputs)
    reference = inputs.reference(max_kv_len=1048576, init_blocks=1, local_blocks=9)
    _check_surface(indexer.score, reference, step)
    _check_selection(indexer.score, reference.visible_blocks, ids, lengths, (1, 9))
    check_selection_against_reference(ids, reference)


# Capacity of the 32768-block selector tier: 32768 blocks of 16 tokens.
_TIER_32768_KV_LEN = 524288


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
@pytest.mark.parametrize(
    "q_lens,kv_lens",
    [((256,), (270089,)), ((64,), (524288,))],
    ids=["q256_kv270089", "q64_kv524288"],
)
def test_32768_block_tier(q_lens, kv_lens):
    """The 32768-block selector tier, from just past the 16384-block tier
    (16881 blocks, a partial frontier block) to its full 524288-token row.

    FP32 and FP16 score storage each pass every check of ``_run_q4_case``
    with the batch wrapper's default forced blocks: the complete surface
    against the FP32 oracle (for the FP32 surface also the FP64 bound on
    that oracle), exact selection on the stored scores, the selection against
    the oracle within the score tolerance and a bitwise identical second
    run. The FP16 surface holds the FP32 surface rounded once, and the batch
    wrapper with FP16 scores selects bit for bit what the FP16 indexer
    selects.
    """
    surfaces = []
    for use_fp16_score in (False, True):
        indexer, step, inputs, score = _run_q4_case(
            q_lens,
            kv_lens,
            max_kv_len=_TIER_32768_KV_LEN,
            use_fp16_score=use_fp16_score,
            forced=(DEFAULT_INIT_BLOCKS, DEFAULT_LOCAL_BLOCKS),
            seed=61,
        )
        assert indexer._max_kv_blocks == 32768
        surfaces.append(score)
    score32, score16 = surfaces
    written = ~torch.isnan(score32)
    assert torch.equal(score16[written], score32[written].to(torch.float16))
    args = (inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
    with _execution_watchdog():
        want = tuple(t.clone() for t in indexer.run(*args, sm_scale=inputs.sm_scale))
    wrapper = BatchIndexerWithPagedKVCacheWrapper(kv_format="q4kv4", use_fp16_score=True)
    wrapper.plan(
        step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=_TIER_32768_KV_LEN
    )
    for inner in wrapper._inners:
        _warm(inner, inputs)
    with _execution_watchdog():
        got = wrapper.run(*args)
    assert all(torch.equal(a, b) for a, b in zip(got, want))


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
def test_32768_block_tier_mixed_batch():
    """The batch wrapper with FP16 scores at the 32768-block tier: a decode
    request at the full 524288 tokens and a verify request share the
    four-query family's row window, a prefill request has the
    thirty-two-query family's. The selection holds the default forced blocks,
    matches the FP32 oracle within the score tolerance and is bitwise
    identical on a second run. Once warm, a run allocates nothing and makes
    no host synchronization.
    """
    q_lens = (1, 4, 64)
    step = make_step(
        q_lens,
        (524288, 300017, 270089),
        device=torch.device("cuda"),
        max_kv_len=_TIER_32768_KV_LEN,
        seed=67,
    )
    inputs = make_indexer_inputs(
        step, q_dtype=torch.bfloat16, layout="sglang", stale="nan_tail", seed=67
    )
    wrapper = BatchIndexerWithPagedKVCacheWrapper(kv_format="q4kv4", use_fp16_score=True)
    wrapper.plan(
        step.cu_seqlens_q, step.seq_lens, step.page_table, max_kv_len=_TIER_32768_KV_LEN
    )
    assert [inner._q4_panel for inner in wrapper._inners] == [
        _family_panel(4),
        _family_panel(64),
    ]
    assert all(inner._max_kv_blocks == 32768 for inner in wrapper._inners)
    for inner in wrapper._inners:
        _warm(inner, inputs)
    args = (inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
    with _execution_watchdog():
        ids, lengths = (t.clone() for t in wrapper.run(*args))
    reference = inputs.reference(
        max_kv_len=_TIER_32768_KV_LEN,
        init_blocks=DEFAULT_INIT_BLOCKS,
        local_blocks=DEFAULT_LOCAL_BLOCKS,
    )
    check_selection_structure(ids, lengths, reference.visible_blocks)
    check_selection_against_reference(ids, reference, rtol=1e-4 + 2**-11)
    with _execution_watchdog():
        again = wrapper.run(*args)
    assert torch.equal(again[0], ids) and torch.equal(again[1], lengths)
    assert_warm_run_is_allocation_free(wrapper, args, (ids, lengths))
