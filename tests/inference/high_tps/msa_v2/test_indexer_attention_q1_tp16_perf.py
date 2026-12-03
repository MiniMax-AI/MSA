"""Per-step timing of the single-token TP16 Indexer + Attention decode layer (the draft step)
on 16 SM103 GPUs.

For every tested history length ``P`` each rank plans eight independent weight sets, each
paired with its own draft-step inputs (one token) and KV cache, and checks the eager
outputs of each. The headline metric is the steady-state per-call latency of one CUDA graph
holding 128 consecutive ``run()`` calls that rotate over the eight sets (call ``i`` uses set
``i % 8``); the secondary metric times single-launch graph replays. The outputs must be
finite and byte-identical on all ranks; no numerical reference is evaluated here.

The history lengths cover the dense / sparse boundary (2047 / 2048), the kernel-image
boundaries of the indexer (4863 / 4864, 9727 / 9728, 19455 / 19456) and the block count at
which the selection switches to its four-CTA form (65519 / 65520), besides the headline
lengths 4096 / 16384 / 196608.

Three eager-only checks complement the timing: the captured launch graph of one ``run()``
(two kernel nodes joined by one programmatic dependency edge on rank 0, one kernel node on
the attention ranks, and replay equal to the eager call), the force-window edges, and a
directed fixture of exactly
tied index scores (whole blocks of identical index-cache rows) that drives the block
selection through its tie-breaking endpoints on both selection paths. A fourth check plans
once at cache capacity 196623 and runs the device-tensor form of ``past`` on the multi-wave
indexer image at the short sparse histories (see ``MULTIWAVE_PAST_VALUES``).
"""

from __future__ import annotations

import functools
import itertools
import os
import re
import tempfile

import pytest
import torch
import torch.distributed as dist

from tests.inference.high_tps.msa_v2.common import (
    BLOCK_TOKENS,
    DRAFT_TOKENS,
    E4M3_SCALE_HIGH,
    E4M3_SCALE_LOW,
    IDX_FORCE_BEGIN,
    IDX_FORCE_END,
    INDEX_CACHE_BYTES,
    INDEX_CACHE_SCALES,
    INDEXER_ATTENTION_PAST_VALUES,
    STEP_DEADLINE_SECONDS,
    Tp16Context,
    WARMUP_REPLAYS,
    WEIGHT_SETS,
    WORLD_SIZE,
    _byte_range,
    _random_bytes,
    assert_finite,
    assert_identical_across_ranks,
    cache_capacity_for,
    capture_graph,
    capture_rotating_graph,
    deadline,
    format_timing_report,
    gather_to_rank0,
    make_generator,
    make_indexer_attention_step_inputs,
    make_indexer_attention_weights,
    tensor_digest,
    time_graph_replays,
    time_rotating_graph,
)

pytestmark = [pytest.mark.gpu, pytest.mark.high_tps_perf]

STEP_SEED = 1901
WEIGHT_SEED = 2601
TOP_K_BLOCKS = 128

# Indexer kernel-image boundaries (quarter -> half -> single -> multi wave) and the first
# block count of the four-CTA selection (C = P // 16 + 1 = 4096).
IMAGE_BOUNDARY_PAST_VALUES = (4863, 4864, 9727, 9728, 19455, 19456, 65519, 65520)
PAST_VALUES = tuple(
    sorted(set(INDEXER_ATTENTION_PAST_VALUES) | set(IMAGE_BOUNDARY_PAST_VALUES))
)
# Eager-only fixtures: a short-path sparse row and the first four-CTA selection row.
TIE_PAST_VALUES = (4096, 65520)
LAUNCH_GRAPH_PAST = 4096
# (idx_force_begin, idx_force_end): the fewest forced blocks (the frontier block only; the
# API requires idx_force_end >= 1), the fixed window, and the all-forced plan.
FORCE_WINDOWS = ((0, 1), (IDX_FORCE_BEGIN, IDX_FORCE_END), (64, 64), (TOP_K_BLOCKS - 1, 1))


def _check_outputs(step, tag: str) -> None:
    assert_finite(step.attn_out, f"attn_out[{tag}]")
    assert_finite(step.residual_out, f"residual_out[{tag}]")
    assert_identical_across_ranks(step.attn_out, f"attn_out[{tag}]")
    assert_identical_across_ranks(step.residual_out, f"residual_out[{tag}]")


def _plan_one(tp16: Tp16Context, past: int, weight_set: int = 0):
    from inference.high_tps.msa_v2.tp16.indexer_attention_q1 import (
        IndexerAttentionDraftDecodeTp16Wrapper,
    )

    seed = WEIGHT_SEED + 100 * weight_set + tp16.rank
    weights = make_indexer_attention_weights(tp16.rank, tp16.device, seed=seed)
    wrapper = IndexerAttentionDraftDecodeTp16Wrapper()
    wrapper.plan(
        rank=tp16.rank,
        world_size=WORLD_SIZE,
        device=tp16.device,
        cache_capacity=cache_capacity_for(past),
        **weights,
    )
    return wrapper


@pytest.mark.parametrize("past", PAST_VALUES, ids=lambda past: f"P{past}")
def test_indexer_attention_draft_step_timing(
    tp16: Tp16Context, timing_samples: int, graph_launches: int, past: int
) -> None:
    from inference.high_tps.msa_v2.tp16.indexer_attention_q1 import (
        IndexerAttentionDraftDecodeTp16Wrapper,
    )

    capacity = cache_capacity_for(past)
    label = f"P={past}"
    wrappers: list[IndexerAttentionDraftDecodeTp16Wrapper] = []
    inputs = []
    try:
        with deadline(STEP_DEADLINE_SECONDS, f"IndexerAttn draft {label}"):
            for weight_set in range(WEIGHT_SETS):
                seed = WEIGHT_SEED + 100 * weight_set + tp16.rank
                weights = make_indexer_attention_weights(tp16.rank, tp16.device, seed=seed)
                wrapper = IndexerAttentionDraftDecodeTp16Wrapper()
                wrapper.plan(
                    rank=tp16.rank,
                    world_size=WORLD_SIZE,
                    device=tp16.device,
                    cache_capacity=capacity,
                    **weights,
                )
                wrappers.append(wrapper)
                del weights
                inputs.append(
                    make_indexer_attention_step_inputs(
                        tp16.rank,
                        tp16.device,
                        past=past,
                        seed=STEP_SEED + WEIGHT_SETS * past + weight_set,
                        tokens=DRAFT_TOKENS,
                    )
                )
            torch.cuda.synchronize()
            dist.barrier()

            # One closure per set: its own weights, draft-step inputs and KV cache.
            steps = [
                lambda w=wrapper, s=step: w.run(s.x, s.residual, **s.run_kwargs())
                for wrapper, step in zip(wrappers, inputs)
            ]
            graphs = []
            for index, run_step in enumerate(steps):
                graphs.append(capture_graph(run_step))
                _check_outputs(inputs[index], f"{label} eager set {index}")

            # Headline: steady-state graph of graph_launches calls rotating over the sets.
            steady_graph = capture_rotating_graph(steps, launches=graph_launches)
            steady = time_rotating_graph(
                steady_graph,
                launches=graph_launches,
                warmup=WARMUP_REPLAYS,
                samples=timing_samples,
            )
            for index, step in enumerate(inputs):
                _check_outputs(step, f"{label} steady replay set {index}")

            # Secondary: single-launch graphs replayed round-robin.
            dist.barrier()
            launch = time_graph_replays(
                graphs, warmup=WARMUP_REPLAYS, samples=timing_samples
            )
            for index, step in enumerate(inputs):
                _check_outputs(step, f"{label} single-launch replay set {index}")

            steady_rows = gather_to_rank0(steady)
            launch_rows = gather_to_rank0(launch.as_dict())
            if steady_rows is not None:
                print(
                    format_timing_report(
                        f"IndexerAttn draft {label}", steady_rows, launch_rows
                    )
                )
    finally:
        for wrapper in wrappers:
            wrapper.close()
        torch.cuda.synchronize()


# ------------------------------------------------------------------ launch graph
_DOT_NODE = re.compile(r'^\s*"[^"]+"\s*\[')
_DOT_EDGE = re.compile(r'^\s*"[^"]+"\s*->\s*"[^"]+"')


def _graph_census(dot: str) -> dict:
    """Kernel nodes, edges and edge annotations of a ``CUDAGraph.debug_dump`` DOT file."""

    nodes = 0
    edges = 0
    edge_attrs: set[str] = set()
    for line in dot.splitlines():
        if _DOT_EDGE.match(line):
            edges += 1
            if "[" in line:
                edge_attrs.add(line[line.index("[") :].strip()[:160])
        elif _DOT_NODE.match(line) and "->" not in line:
            nodes += 1
    return {
        "nodes": nodes,
        "edges": edges,
        "edge_attrs": sorted(edge_attrs),
        "programmatic": "programmatic" in dot.lower(),
    }


CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC = 1


def _graph_edge_types(graph: torch.cuda.CUDAGraph) -> list[tuple[int, int, int]] | None:
    """(from_port, to_port, type) of every edge of the captured graph through the driver API
    (``cuGraphGetEdges_v2``), or ``None`` when the graph handle or libcuda is not reachable."""

    import ctypes

    raw = getattr(graph, "raw_cuda_graph", None)
    if raw is None:
        return None
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
        handle = ctypes.c_void_p(int(raw()))
    except (OSError, RuntimeError, TypeError):
        return None

    class EdgeData(ctypes.Structure):
        _fields_ = [
            ("from_port", ctypes.c_ubyte),
            ("to_port", ctypes.c_ubyte),
            ("type", ctypes.c_ubyte),
            ("reserved", ctypes.c_ubyte * 5),
        ]

    get_edges = cuda.cuGraphGetEdges_v2
    get_edges.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    count = ctypes.c_size_t(0)
    if get_edges(handle, None, None, None, ctypes.byref(count)) != 0:
        return None
    n = count.value
    sources = (ctypes.c_void_p * max(n, 1))()
    targets = (ctypes.c_void_p * max(n, 1))()
    data = (EdgeData * max(n, 1))()
    if get_edges(handle, sources, targets, data, ctypes.byref(count)) != 0:
        return None
    return [(data[i].from_port, data[i].to_port, data[i].type) for i in range(n)]


def test_indexer_attention_draft_step_launch_graph(tp16: Tp16Context) -> None:
    """One ``run()`` captures to two kernel nodes on rank 0 (indexer, exchange) joined by one
    programmatic dependency edge and to one kernel node on the attention ranks (the persistent
    attention kernel performs its own operand transfers and the exchange receive); the graph
    replay reproduces the eager outputs byte for byte."""

    past = LAUNCH_GRAPH_PAST
    label = f"P={past}"
    wrapper = _plan_one(tp16, past)
    try:
        with deadline(STEP_DEADLINE_SECONDS, f"IndexerAttn draft {label} launch graph"):
            step = make_indexer_attention_step_inputs(
                tp16.rank, tp16.device, past=past, seed=STEP_SEED + 7, tokens=DRAFT_TOKENS
            )
            run_step = lambda: wrapper.run(step.x, step.residual, **step.run_kwargs())
            run_step()
            torch.cuda.synchronize()
            dist.barrier()
            _check_outputs(step, f"{label} eager")
            eager = (tensor_digest(step.attn_out), tensor_digest(step.residual_out))

            try:
                graph = torch.cuda.CUDAGraph(keep_graph=True)  # keeps cudaGraph_t readable
            except TypeError:
                graph = torch.cuda.CUDAGraph()
            graph.enable_debug_mode()  # keeps the captured graph for debug_dump
            with torch.cuda.graph(graph):
                run_step()
            with tempfile.TemporaryDirectory() as tmp:
                dot_path = os.path.join(tmp, f"ia_q1_rank{tp16.rank}.dot")
                graph.debug_dump(dot_path)
                with open(dot_path, encoding="utf-8", errors="replace") as handle:
                    census = _graph_census(handle.read())
            census["edge_types"] = _graph_edge_types(graph)
            graph.replay()
            torch.cuda.synchronize()
            dist.barrier()
            _check_outputs(step, f"{label} replay")
            replay = (tensor_digest(step.attn_out), tensor_digest(step.residual_out))

            # Collective verdict: every rank judges the same gathered rows, so no rank can
            # fail alone and leave the others waiting at a later barrier.
            census["replay_equals_eager"] = replay == eager
            rows: list[dict | None] = [None] * dist.get_world_size()
            dist.all_gather_object(rows, census)
            failures = []
            for rank, row in enumerate(rows):
                expected_nodes, expected_edges = (2, 1) if rank == 0 else (1, 0)
                if row["nodes"] != expected_nodes or row["edges"] != expected_edges:
                    failures.append(
                        f"rank {rank}: {row['nodes']} kernel nodes / {row['edges']} edges, "
                        f"expected {expected_nodes} / {expected_edges}"
                    )
                if not row["replay_equals_eager"]:
                    failures.append(f"rank {rank}: graph replay differs from the eager call")
                types = row["edge_types"]
                if types is not None and (
                    len(types) != expected_edges
                    or any(t != CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC for _, _, t in types)
                ):
                    # Every kernel -> kernel edge of the step is a programmatic dependency.
                    failures.append(f"rank {rank}: edge (from_port, to_port, type) = {types}")
            if tp16.rank == 0:
                attention = rows[1]
                print(
                    f"IndexerAttn draft {label} launch graph: rank 0 nodes {rows[0]['nodes']} "
                    f"edges {rows[0]['edges']} {rows[0]['edge_types']}; attention ranks nodes "
                    f"{attention['nodes']} edges {attention['edges']} {attention['edge_types']} "
                    f"(from_port, to_port, type; type 1 = programmatic); replay == eager on "
                    f"{sum(1 for row in rows if row['replay_equals_eager'])}/{len(rows)} ranks"
                )
            assert not failures, "; ".join(failures)
    finally:
        wrapper.close()
        torch.cuda.synchronize()


# ------------------------------------------------------------------ multi-wave image, short rows
# The device-tensor form of ``past`` selects the indexer image on the host from ``past_max``, so
# one plan at a long-context capacity runs the generic multi-wave image at every shorter history.
# With C = P // 16 + 1 visible blocks (4 compact index rows each) the host takes the first image
# whose tiles fit the 152-CTA grid: quarter-wave (32-row tiles, P <= 19455), half-wave (64-row
# tiles, P <= 38911), single-wave (128-row tiles and C < 4096, P <= 65519), else multi-wave, so
# past_max 196608 selects the multi-wave image. These P run it on a sparse row that first needs
# the block selection (2048), on both sides of every boundary of the image the int form picks for
# P alone (19455 / 19456, 38911 / 38912, 65519 / 65520; the last also moves the TopK from the
# short to the split path) and at the first length with a second SCORE tile on one CTA
# (77823 / 77824). The int form of ``past`` at the same P is the bitwise reference. (The check guards
# against a multi-wave image hang at short rows.)
MULTIWAVE_PAST_MAX = 196608
MULTIWAVE_PAST_VALUES = (2048, 19455, 19456, 38911, 38912, 65519, 65520, 77823, 77824)
MULTIWAVE_P_DEADLINE_SECONDS = 180.0


def _rehost_caches(kwargs: dict, capacity: int) -> None:
    """Move this rank's fixture cache rows into zero-filled buffers planned for ``capacity`` tokens:
    ``capacity`` token rows for the attention cache, one row per 16-token block for the compact
    index cache and its scales."""

    for name in ("cache", "idx_cache", "idx_cache_scales"):
        src = kwargs[name]
        if src is None:
            continue
        rows = capacity if name == "cache" else (capacity + BLOCK_TOKENS - 1) // BLOCK_TOKENS
        full = torch.zeros((rows, *src.shape[1:]), dtype=src.dtype, device=src.device)
        full[: src.shape[0]].copy_(src)
        kwargs[name] = full


def test_indexer_attention_draft_step_multiwave_image_short_rows(tp16: Tp16Context) -> None:
    """One plan at cache capacity 196623 (``past_max`` 196608: the multi-wave indexer image) runs
    the device-tensor form of ``past`` at the short sparse lengths of ``MULTIWAVE_PAST_VALUES``:
    both sides of every int-form image boundary and of the one-tile-per-CTA limit. Every eager call and one graph replay per P must finish inside the per-P
    deadline (the rank aborts otherwise instead of hanging the job); the outputs must be finite,
    byte-identical across ranks and equal to the int-form call of the same P."""

    from inference.high_tps.msa_v2.tp16.indexer_attention_q1 import (
        IndexerAttentionDraftDecodeTp16Wrapper,
    )

    capacity = cache_capacity_for(MULTIWAVE_PAST_MAX)
    wrapper = IndexerAttentionDraftDecodeTp16Wrapper()
    try:
        with deadline(STEP_DEADLINE_SECONDS, "IndexerAttn draft multi-wave plan"):
            weights = make_indexer_attention_weights(
                tp16.rank, tp16.device, seed=WEIGHT_SEED + tp16.rank
            )
            wrapper.plan(
                rank=tp16.rank,
                world_size=WORLD_SIZE,
                device=tp16.device,
                cache_capacity=capacity,
                **weights,
            )
            del weights
            torch.cuda.synchronize()
            dist.barrier()
        for past in MULTIWAVE_PAST_VALUES:
            label = f"P={past} past_max={MULTIWAVE_PAST_MAX}"
            with deadline(MULTIWAVE_P_DEADLINE_SECONDS, f"IndexerAttn draft {label}"):
                step = make_indexer_attention_step_inputs(
                    tp16.rank,
                    tp16.device,
                    past=past,
                    seed=STEP_SEED + 19 + past,
                    tokens=DRAFT_TOKENS,
                )
                int_kwargs = step.run_kwargs()
                _rehost_caches(int_kwargs, capacity)
                dev_kwargs = dict(int_kwargs)
                dev_kwargs["past"] = torch.tensor([past], dtype=torch.int32, device=tp16.device)
                dev_kwargs["past_max"] = MULTIWAVE_PAST_MAX

                # Reference: the int form, whose image is the one P alone selects.
                wrapper.run(step.x, step.residual, **int_kwargs)
                torch.cuda.synchronize()
                dist.barrier()
                _check_outputs(step, f"{label} int form")
                reference = (tensor_digest(step.attn_out), tensor_digest(step.residual_out))

                # The device form on the multi-wave image: eager, then one captured graph replayed.
                run_step = functools.partial(wrapper.run, step.x, step.residual, **dev_kwargs)
                run_step()
                torch.cuda.synchronize()
                dist.barrier()
                _check_outputs(step, f"{label} device form eager")
                eager = (tensor_digest(step.attn_out), tensor_digest(step.residual_out))
                graph = capture_graph(run_step)
                graph.replay()
                torch.cuda.synchronize()
                dist.barrier()
                _check_outputs(step, f"{label} device form replay")
                replay = (tensor_digest(step.attn_out), tensor_digest(step.residual_out))

                # Collective verdict (see the launch-graph test).
                verdict = (eager == reference, replay == reference)
                verdicts: list[tuple[bool, bool] | None] = [None] * dist.get_world_size()
                dist.all_gather_object(verdicts, verdict)
                failures = [
                    f"rank {rank}: eager == int form {row[0]}, replay == int form {row[1]}"
                    for rank, row in enumerate(verdicts)
                    if not all(row)
                ]
                if tp16.rank == 0:
                    print(
                        f"IndexerAttn draft {label} multi-wave image: tiles "
                        f"{(past // BLOCK_TOKENS + 1 + 31) // 32}, blocks {past // BLOCK_TOKENS + 1}, "
                        f"device form == int form on "
                        f"{sum(1 for row in verdicts if all(row))}/{len(verdicts)} ranks"
                    )
                assert not failures, f"{label}: " + "; ".join(failures)
                del graph, run_step, step, int_kwargs, dev_kwargs
    finally:
        wrapper.close()
        torch.cuda.synchronize()


# ------------------------------------------------------------------ force window
@pytest.mark.parametrize(
    "force", FORCE_WINDOWS, ids=lambda force: f"force{force[0]}_{force[1]}"
)
def test_indexer_attention_draft_step_force_window(
    tp16: Tp16Context, force: tuple[int, int]
) -> None:
    """Eager step at P = 4096 for the force-window edges (none, the fixed window, two
    all-forced plans); outputs finite and byte-identical across ranks."""

    past = LAUNCH_GRAPH_PAST
    label = f"P={past} force={force[0]}/{force[1]}"
    wrapper = _plan_one(tp16, past)
    try:
        with deadline(STEP_DEADLINE_SECONDS, f"IndexerAttn draft {label}"):
            step = make_indexer_attention_step_inputs(
                tp16.rank, tp16.device, past=past, seed=STEP_SEED + 11, tokens=DRAFT_TOKENS
            )
            kwargs = step.run_kwargs()
            kwargs["idx_force_begin"], kwargs["idx_force_end"] = force
            for repeat in range(2):
                wrapper.run(step.x, step.residual, **kwargs)
                torch.cuda.synchronize()
                dist.barrier()
                _check_outputs(step, f"{label} call {repeat}")
    finally:
        wrapper.close()
        torch.cuda.synchronize()


# ------------------------------------------------------------------ tied scores
# Free (non-forced) blocks are tiled with three distinct index-cache row patterns in block
# order; every row of a block is the pattern row, so whole blocks score exactly equal.
# With 128 selected blocks and the fixed window (1 + 9 forced), 118 blocks are chosen by
# score. The two count families place, for the pattern that happens to score highest, either
# 117 blocks (one more block is needed from the next bin of 3 tied blocks) or 116 blocks (two
# of the next bin's 3 tied blocks are needed, one is dropped). Running every permutation of
# the counts over the three patterns reaches both states whatever the patterns' score order.
TIE_COUNT_FAMILIES = ((117, 3), (116, 3))


def _tied_block_layouts(blocks: int):
    free_begin, free_end = IDX_FORCE_BEGIN, blocks - IDX_FORCE_END
    free = free_end - free_begin
    for family in TIE_COUNT_FAMILIES:
        counts = (*family, free - sum(family))
        # the remainder alone must be able to fill the 118 scored slots (generic path when it ranks first)
        assert counts[-1] >= TOP_K_BLOCKS - IDX_FORCE_BEGIN - IDX_FORCE_END, (
            f"row too short for the tie fixture: {blocks} blocks"
        )
        for order in itertools.permutations(range(3)):
            # pattern order[k] occupies counts[k] consecutive free blocks
            yield free_begin, tuple(zip(order, counts))


def _apply_tied_blocks(step, layout, patterns, capacity: int) -> None:
    free_begin, runs = layout
    device = step.idx_cache.device
    # Compressed index cache: one [4 centroid rows] entry per 16-token block.
    block_pattern = torch.full((step.idx_cache.shape[0],), -1, dtype=torch.int64, device=device)
    block = free_begin
    for pattern, count in runs:
        block_pattern[block : block + count] = pattern
        block += count
    mask = block_pattern >= 0
    codes, scales = patterns
    step.idx_cache[mask] = codes[block_pattern[mask]].unsqueeze(1)
    step.idx_cache_scales[mask] = scales[block_pattern[mask]].unsqueeze(1)


@pytest.mark.parametrize("past", TIE_PAST_VALUES, ids=lambda past: f"P{past}")
def test_indexer_attention_draft_step_tied_scores(tp16: Tp16Context, past: int) -> None:
    """Directed exact-tie fixture on the short selection path (P = 4096) and the four-CTA
    path (P = 65520): every layout runs eagerly; outputs finite and byte-identical across
    ranks, and the two eager calls of one layout agree byte for byte."""

    capacity = cache_capacity_for(past)
    blocks = past // BLOCK_TOKENS + 1
    label = f"P={past} ties"
    wrapper = _plan_one(tp16, past)
    try:
        with deadline(STEP_DEADLINE_SECONDS, f"IndexerAttn draft {label}"):
            step = make_indexer_attention_step_inputs(
                tp16.rank, tp16.device, past=past, seed=STEP_SEED + 13, tokens=DRAFT_TOKENS
            )
            patterns = None
            if tp16.rank == 0:
                gen = make_generator(tp16.device, STEP_SEED + 17)
                patterns = (
                    _random_bytes((3, INDEX_CACHE_BYTES), gen),
                    _byte_range((3, INDEX_CACHE_SCALES), gen, E4M3_SCALE_LOW, E4M3_SCALE_HIGH),
                )
            for index, layout in enumerate(_tied_block_layouts(blocks)):
                if tp16.rank == 0:
                    _apply_tied_blocks(step, layout, patterns, capacity)
                digests = []
                for repeat in range(2):
                    wrapper.run(step.x, step.residual, **step.run_kwargs())
                    torch.cuda.synchronize()
                    dist.barrier()
                    _check_outputs(step, f"{label} layout {index} call {repeat}")
                    digests.append(tensor_digest(step.attn_out))
                # Collective verdict (see the launch-graph test).
                stable: list[bool | None] = [None] * dist.get_world_size()
                dist.all_gather_object(stable, digests[0] == digests[1])
                assert all(stable), (
                    f"{label} layout {index} differs between two eager calls on ranks "
                    f"{[rank for rank, ok in enumerate(stable) if not ok]}"
                )
    finally:
        wrapper.close()
        torch.cuda.synchronize()
