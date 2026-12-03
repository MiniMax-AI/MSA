"""Compact Indexer device metadata, capacity and transfer contracts."""

import math
import os
import subprocess
import sys

import pytest
import torch

from msa_v2 import indexer
from msa_v2.indexer import interface
from tests.training.msa_v2.cute.testing import launch_and_sync


def _prefix(lengths):
    result = [0]
    for length in lengths:
        result.append(result[-1] + length)
    return result


def _reference(q, k, ki, roots):
    """Independent host enumeration of work and visible candidate storage."""
    tasks = []
    lengths = []
    offsets = [0]
    for b, root in enumerate(roots):
        sq, sk = q[b + 1] - q[b], k[b + 1] - k[root]
        for local in range(sq):
            visible = min(sk, max(0, sk - sq + local + 1))
            length = (visible + 15) // 16
            lengths.append(length)
            offsets.append(offsets[-1] + (length + 31) // 32 * 32)
        for start in range(0, sq, 16):
            visible = min(sk, max(0, sk - sq + min(sq, start + 16)))
            tasks.append((b, start, (visible + 511) // 512))
    cap = max(128, math.ceil(sum(t[2] for t in tasks) / 256))
    records, merge = [], []
    partial_count = 0
    for b, start, tiles in tasks:
        chunks = max(1, math.ceil(tiles / cap))
        first = partial_count
        if chunks > 1:
            merge.append(
                [q[b] + start, min(16, q[b + 1] - q[b] - start), first, chunks]
            )
            partial_count += chunks
        begin = 0
        for chunk in range(chunks):
            size = tiles // chunks + int(chunk < tiles % chunks)
            root = roots[b]
            records.append(
                [
                    q[b],
                    ki[root],
                    q[b + 1] - q[b],
                    k[b + 1] - k[root],
                    start,
                    size,
                    begin,
                    first + chunk if chunks > 1 else -1,
                ]
            )
            begin += size
    records.sort(key=lambda row: -row[5])
    return records, merge, partial_count, lengths, offsets


@pytest.mark.parametrize("half", [False, True])
def test_compact_schedule_reference_and_reuse(cuda_device, half):
    """Cross scan/radix boundaries, split thresholds and large-to-small reuse."""
    storage = None
    cache = None
    for q_lengths, k_lengths, shared in (
        ([17, 0, 65] * 45, [1025, 1, 70001] * 45, False),
        ([19, 3, 35], [17, 0, 529], True),
        ([33] * 128, [1048576] * 128, False),
        ([65537], [1048576], False),
        ([519] * 8, [0, 1, 15, 16, 17, 511, 512, 513], False),
        ([3], [1048577], False),
    ):
        q, k = _prefix(q_lengths), _prefix(k_lengths)
        roots = [0, 0, 2] if shared else list(range(len(q_lengths)))
        ki = _prefix([(x + 3) // 4 + 2 for x in k_lengths])
        tensors = [
            torch.tensor(x, dtype=torch.int32, device=cuda_device)
            for x in (q, k, ki, roots)
        ]
        storage = launch_and_sync(
            "compact-device-schedule",
            lambda: indexer.prepare_indexer_schedule(
                tensors[0],
                tensors[1],
                total_q=q[-1],
                cu_seqlens_ki=tensors[2],
                fragment_indices=tensors[3],
                schedule=storage,
                use_fp16_score=half,
            ),
        )
        reference, merge, partials, lengths, offsets = _reference(q, k, ki, roots)
        header = storage.c4_task_info[-8:].tolist()
        assert header[:3] == [len(reference), partials, len(merge)]
        assert header[3] == int(sum(row[5] for row in reference) < 256 * len(reference))
        actual = storage.c4_task_info[:-8].reshape(-1, 8).cpu()
        assert actual[: len(reference)].tolist() == reference
        assert (actual[len(reference) :, 4] == -1).all()
        assert (actual[len(reference) :, 7] == -1).all()
        assert storage.c4_merge_table.reshape(-1, 4)[: len(merge)].tolist() == merge
        assert (storage.c4_merge_table.reshape(-1, 4)[len(merge) :, 1] == 0).all()
        assert storage.score_row_lengths.tolist() == lengths
        assert storage.score_row_offsets.tolist() == offsets
        expected = {512: set(), 65536: set()}
        group = 4 if half else 2
        for b, sq in enumerate(q_lengths):
            for start in range(0, sq, group):
                length = lengths[q[b] + min(sq, start + group) - 1]
                capacity = 512 if length <= 512 else 65536
                encoded = (sq + 3) // 4 * 4 - 4 - start if half else start
                expected[capacity].add((b, encoded))
        for capacity, batches, starts in storage.score_topk_buckets:
            actual_pairs = [
                (b, start)
                for b, start in zip(batches.tolist(), starts.tolist())
                if b >= 0
            ]
            assert len(actual_pairs) == len(set(actual_pairs))
            assert set(actual_pairs) == expected[capacity]
        if cache is None:
            cache = set(interface._compile_cache)
        else:
            assert set(interface._compile_cache) == cache


@pytest.mark.parametrize("half", [False, True])
def test_compact_capacity_graph_and_no_transfers(cuda_device, half, monkeypatch):
    q = torch.tensor([0, 19, 57], dtype=torch.int32, device=cuda_device)
    k = torch.tensor([0, 17, 546], dtype=torch.int32, device=cuda_device)
    ki_offsets = torch.tensor([0, 5, 138], dtype=torch.int32, device=cuda_device)
    generator = torch.Generator(device=cuda_device).manual_seed(418)
    qi = torch.randn(
        57, 16, 128, dtype=torch.bfloat16, device=cuda_device, generator=generator
    )
    ki = torch.randn(
        138, 1, 128, dtype=torch.bfloat16, device=cuda_device, generator=generator
    )
    kwargs = dict(
        cu_seqlens_q=q,
        cu_seqlens_kv=k,
        cu_seqlens_ki=ki_offsets,
        max_seqlen_q=38,
        max_seqlen_kv=529,
        sm_scale=128**-0.5,
        deterministic=True,
        use_fp16_score=half,
    )
    expected = tuple(
        t.clone()
        for t in launch_and_sync(
            "compact-auto-capacity", lambda: indexer.forward(qi, ki, **kwargs)
        )
    )
    capacity = _reference([0, 19, 57], [0, 17, 546], [0, 5, 138], [0, 1])[-1][-1]
    schedule = indexer.prepare_indexer_schedule(
        q,
        k,
        total_q=57,
        cu_seqlens_ki=ki_offsets,
        use_fp16_score=half,
        score_capacity=capacity,
    )
    workspace = interface.allocate_indexer_workspace(
        total_q=57,
        max_seqlen_k=529,
        device=cuda_device,
        init_blocks=0,
        local_blocks=1,
        use_fp16_score=half,
    )

    def launch():
        return indexer.forward(qi, ki, schedule=schedule, workspace=workspace, **kwargs)

    actual = launch_and_sync("compact-explicit-capacity", launch)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert workspace.topk_score.numel() == capacity
    with pytest.raises(ValueError, match="score_capacity"):
        indexer.forward(
            qi, ki, schedule=schedule, score_capacity=capacity + 32, **kwargs
        )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = launch()
    pointers = tuple(t.data_ptr() for t in captured)

    def forbidden(*args, **kwargs):
        raise AssertionError("production code attempted a host tensor read")

    with monkeypatch.context() as patch:
        for name in ("tolist", "item", "cpu", "numpy", "__bool__"):
            patch.setattr(torch.Tensor, name, forbidden)
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            # Include the automatic first-call planning/allocation path.
            cold = indexer.forward(qi, ki, **kwargs)
            indexer.prepare_indexer_schedule(
                q,
                k,
                total_q=57,
                cu_seqlens_ki=ki_offsets,
                use_fp16_score=half,
                schedule=schedule,
                score_capacity=capacity,
            )
            launch()
            graph.replay()
        names = [e.name.lower() for e in prof.events()]
        assert not any(
            "htod" in n or "dtoh" in n or "_local_scalar_dense" in n for n in names
        )
    torch.cuda.synchronize()
    assert tuple(t.data_ptr() for t in captured) == pointers
    for a, b in zip(captured, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for a, b in zip(cold, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    # Keep pointers and allocation capacity while changing logical visibility.
    k[-1].fill_(145)
    launch_and_sync(
        "compact-update-visibility",
        lambda: indexer.prepare_indexer_schedule(
            q,
            k,
            total_q=57,
            cu_seqlens_ki=ki_offsets,
            use_fp16_score=half,
            schedule=schedule,
            score_capacity=capacity,
        ),
    )
    updated = launch_and_sync(
        "compact-update-reference", lambda: indexer.forward(qi, ki, **kwargs)
    )
    launch_and_sync("compact-updated-graph", graph.replay)
    assert tuple(t.data_ptr() for t in captured) == pointers
    assert not torch.equal(captured[1], expected[1])
    for a, b in zip(captured, updated):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize(
    "failure", ["root", "monotonic", "ki-short", "ki-size", "capacity", "max-k"]
)
def test_compact_device_errors_are_async(cuda_device, failure):
    """Device faults run in children because they invalidate the CUDA context."""
    code = r"""
import sys, torch
from msa_v2 import indexer
failure = sys.argv[1]
q = torch.tensor([0, 19], device='cuda', dtype=torch.int32)
k = torch.tensor([0, 67], device='cuda', dtype=torch.int32)
ki = torch.tensor([0, 17], device='cuda', dtype=torch.int32)
roots = torch.tensor([1 if failure == 'root' else 0], device='cuda', dtype=torch.int32)
if failure == 'monotonic': k[0] = 68
if failure == 'ki-short': ki[1] = 16
s = indexer.prepare_indexer_schedule(q, k, total_q=19, cu_seqlens_ki=ki, fragment_indices=roots,
                                   score_capacity=0 if failure == 'capacity' else None)
torch.cuda.synchronize()
qi = torch.randn(19, 16, 128, dtype=torch.bfloat16, device='cuda')
values = torch.randn(16 if failure == 'ki-size' else 17, 1, 128, dtype=torch.bfloat16, device='cuda')
indexer.forward(qi, values, cu_seqlens_q=q, cu_seqlens_kv=k, cu_seqlens_ki=ki, fragment_indices=roots,
                schedule=s, max_seqlen_q=19, max_seqlen_kv=16 if failure == 'max-k' else 67, sm_scale=0.1)
torch.cuda.synchronize()
"""
    result = subprocess.run(
        [sys.executable, "-c", code, failure],
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode != 0
    assert "CUDA" in result.stderr or "cuda" in result.stderr, result.stderr
    assert (
        "illegal instruction" in result.stderr.lower()
        or "device-side assert" in result.stderr.lower()
        or "unspecified launch failure" in result.stderr.lower()
        or "error code: 719" in result.stderr.lower()
    ), result.stderr


def test_compact_workspace_streams_and_lifetime(cuda_device):
    """Independent plans own storage and release it after concurrent use."""
    import gc
    import weakref

    q = torch.tensor([0, 19, 57], dtype=torch.int32, device=cuda_device)
    k = torch.tensor([0, 17, 546], dtype=torch.int32, device=cuda_device)
    ki_offsets = torch.tensor([0, 5, 138], dtype=torch.int32, device=cuda_device)
    qi = torch.randn(57, 16, 128, dtype=torch.bfloat16, device=cuda_device)
    ki = torch.randn(138, 1, 128, dtype=torch.bfloat16, device=cuda_device)
    kwargs = dict(
        cu_seqlens_q=q,
        cu_seqlens_kv=k,
        cu_seqlens_ki=ki_offsets,
        max_seqlen_q=38,
        max_seqlen_kv=529,
        sm_scale=0.1,
        deterministic=True,
    )
    expected = tuple(
        t.clone()
        for t in launch_and_sync(
            "compact-lifetime-warmup", lambda: indexer.forward(qi, ki, **kwargs)
        )
    )
    gc.collect()
    torch.cuda.synchronize()
    initial_bytes = torch.cuda.memory_allocated(cuda_device)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    plans, workspaces, outputs, references = [], [], [], []
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            plan = indexer.prepare_indexer_schedule(
                q, k, total_q=57, cu_seqlens_ki=ki_offsets
            )
            workspace = interface.allocate_indexer_workspace(
                total_q=57,
                max_seqlen_k=529,
                device=cuda_device,
                init_blocks=0,
                local_blocks=1,
            )
            output = indexer.forward(
                qi, ki, schedule=plan, workspace=workspace, **kwargs
            )
            plans.append(plan)
            workspaces.append(workspace)
            outputs.append(output)
            references.extend(weakref.ref(t) for t in plan._compact_buffers)
    torch.cuda.synchronize()
    assert plans[0].c4_task_info.data_ptr() != plans[1].c4_task_info.data_ptr()
    assert workspaces[0].topk_score.data_ptr() != workspaces[1].topk_score.data_ptr()
    for output in outputs:
        for actual, reference in zip(output, expected):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    del actual, reference, output, plan, workspace, plans, workspaces, outputs
    gc.collect()
    torch.cuda.synchronize()
    assert all(ref() is None for ref in references)
    assert torch.cuda.memory_allocated(cuda_device) == initial_bytes


def test_score_capacity_host_contract(cuda_device):
    q = torch.tensor([0, 1], dtype=torch.int32, device=cuda_device)
    k = torch.tensor([0, 4], dtype=torch.int32, device=cuda_device)
    ki = torch.tensor([0, 1], dtype=torch.int32, device=cuda_device)
    for capacity in (-1, True, 1.5, 1 << 63):
        with pytest.raises(ValueError, match="score_capacity"):
            indexer.prepare_indexer_schedule(
                q, k, total_q=1, cu_seqlens_ki=ki, score_capacity=capacity
            )
    with pytest.raises(ValueError, match="requires cu_seqlens_ki"):
        indexer.prepare_indexer_schedule(q, k, total_q=1, score_capacity=32)
    plan = launch_and_sync(
        "compact-capacity-small",
        lambda: indexer.prepare_indexer_schedule(
            q, k, total_q=1, cu_seqlens_ki=ki, score_capacity=8192
        ),
    )
    q_large = torch.tensor([0, 257], dtype=torch.int32, device=cuda_device)
    resized = launch_and_sync(
        "compact-capacity-grow",
        lambda: indexer.prepare_indexer_schedule(
            q_large, k, total_q=257, cu_seqlens_ki=ki, schedule=plan
        ),
    )
    assert resized is not plan
    assert resized.score_capacity == 8192
