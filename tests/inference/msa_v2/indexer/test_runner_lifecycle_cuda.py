"""Regression tests for caller-owned MSA v2 indexer workspace."""

from __future__ import annotations

import gc
import weakref

import pytest
import torch

from inference.msa_v2.indexer.q8kv4 import (
    InferenceIndexerRunner as Q8Kv4IndexerRunner,
)
from tests.inference.msa_v2.attention.test_pdl import producer  # noqa: F401

pytestmark = pytest.mark.gpu

_Q_LEN = 8
_KV_LEN = 4096
_KV_CAPACITY = _KV_LEN + 7
_VARIANTS = (pytest.param("q8kv4", Q8Kv4IndexerRunner, id="q8kv4"),)


def _device() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) not in {(10, 0), (10, 3)}:
        pytest.skip("MSA v2 indexer requires SM100 or SM103")
    return device


def _workspace_names(variant: str) -> tuple[str, ...]:
    return ("topk_score", "topk_idx", "topk_length", "k_e4m3")


def _inputs(variant: str, seed: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device=device).manual_seed(seed)
    q = (
        torch.randn((_Q_LEN, 16, 128), generator=generator, device=device)
        .mul_(0.5)
        .to(torch.float8_e4m3fn)
    )
    pages = (_KV_LEN + 127) // 128
    k_packed = torch.randint(
        0,
        256,
        (pages, 1, 32, 64),
        generator=generator,
        dtype=torch.uint8,
        device=device,
    )
    k_scale = (
        torch.rand((pages, 1, 32, 8), generator=generator, device=device)
        .add_(0.5)
        .to(torch.float8_e4m3fn)
    )
    return q, k_packed, k_scale


@pytest.mark.parametrize("variant,runner_type", _VARIANTS)
def test_adjacent_kv_lengths_reuse_capacity_storage(variant, runner_type) -> None:
    device = _device()
    runner = runner_type(
        _Q_LEN,
        _KV_LEN,
        device,
        q_capacity=_Q_LEN,
        kv_capacity=_KV_CAPACITY,
    )
    workspace = runner.workspace
    assert workspace is not None
    storage_ptrs = {
        name: getattr(workspace, name).data_ptr() for name in _workspace_names(variant)
    }
    allocated = torch.cuda.memory_allocated(device)

    same_workspace = runner.workspace
    runner.plan(_Q_LEN, _KV_LEN)
    assert runner.workspace is same_workspace
    for kv_len in range(_KV_LEN + 1, _KV_CAPACITY + 1):
        runner.plan(_Q_LEN, kv_len)
        assert torch.cuda.memory_allocated(device) == allocated
        workspace = runner.workspace
        assert workspace is not None
        assert storage_ptrs == {
            name: getattr(workspace, name).data_ptr()
            for name in _workspace_names(variant)
        }

    # A rejected shape fails loudly: the runner is left unplanned instead of
    # silently executing the previous shape, and a valid plan restores it on
    # the same storage.
    with pytest.raises(ValueError, match="exceeds runner capacity"):
        runner.plan(_Q_LEN, _KV_CAPACITY + 1)
    assert runner.workspace is None
    with pytest.raises(RuntimeError, match=r"plan\(\) must be called"):
        runner.run(*_inputs(variant, 7, device))
    runner.plan(_Q_LEN, _KV_LEN)
    assert runner.workspace is not None
    assert storage_ptrs == {
        name: getattr(runner.workspace, name).data_ptr()
        for name in _workspace_names(variant)
    }

    # The active shape is smaller than the capacity (score stride 256 in
    # storage sized for stride 288): results must match an exact-shape runner.
    args = _inputs(variant, 7, device)
    grown = tuple(t.clone() for t in runner.run(*args))
    exact = runner_type(_Q_LEN, _KV_LEN, device)
    exact_out = exact.run(*args)
    torch.cuda.synchronize(device)
    assert all(torch.equal(a, b) for a, b in zip(grown, exact_out))
    assert torch.equal(runner.workspace.topk_score, exact.workspace.topk_score)
    exact.close()
    runner.close()


@pytest.mark.parametrize("variant,runner_type", _VARIANTS)
def test_compile_cache_does_not_retain_runner_workspace(variant, runner_type) -> None:
    device = _device()
    runner = runner_type(_Q_LEN, _KV_LEN, device)
    runner.run(*_inputs(variant, 101, device))
    torch.cuda.synchronize(device)

    workspace = runner.workspace
    assert workspace is not None
    runner_ref = weakref.ref(runner)
    workspace_refs = [
        weakref.ref(getattr(workspace, name)) for name in _workspace_names(variant)
    ]
    del workspace
    del runner
    gc.collect()

    assert runner_ref() is None
    assert all(ref() is None for ref in workspace_refs)


@pytest.mark.parametrize("variant,runner_type", _VARIANTS)
def test_two_graph_owners_do_not_alias_workspace(variant, runner_type) -> None:
    device = _device()
    runners = [runner_type(_Q_LEN, _KV_LEN, device) for _ in range(2)]
    args = [_inputs(variant, seed, device) for seed in (201, 202)]

    for name in _workspace_names(variant):
        assert (
            getattr(runners[0].workspace, name).data_ptr()
            != getattr(runners[1].workspace, name).data_ptr()
        )

    graphs = []
    streams = []
    expected = []
    for runner, inputs in zip(runners, args):
        runner.run(*inputs)
        torch.cuda.synchronize(device)
        expected.append(tuple(t.clone() for t in runner.run(*inputs)))
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            runner.run(*inputs)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                runner.run(*inputs)
        graphs.append(graph)
        streams.append(stream)

    for runner, graph, stream in zip(runners, graphs, streams):
        with torch.cuda.stream(stream):
            runner.workspace.topk_idx.fill_(-1)
            runner.workspace.topk_length.zero_()
            graph.replay()
    for stream in streams:
        stream.synchronize()

    for runner, (expected_idx, expected_length) in zip(runners, expected):
        assert torch.equal(runner.workspace.topk_idx.unsqueeze(0), expected_idx)
        assert torch.equal(runner.workspace.topk_length.unsqueeze(0), expected_length)

    for graph in graphs:
        graph.reset()
    for runner in runners:
        runner.close()


@pytest.mark.parametrize("variant,runner_type", _VARIANTS)
def test_run_waits_for_pdl_input_producer(variant, runner_type, producer) -> None:
    """The first indexer kernel waits for a PDL caller that writes Q/K late."""

    device = _device()
    fresh_inputs = _inputs(variant, 301, device)
    runner = runner_type(_Q_LEN, _KV_LEN, device)
    expected = tuple(t.clone() for t in runner.run(*fresh_inputs))
    fresh = torch.cat([t.view(torch.uint8).flatten() for t in fresh_inputs])
    storage = torch.zeros_like(fresh)
    inputs, offset = [], 0
    for tensor in fresh_inputs:
        size = tensor.numel() * tensor.element_size()
        inputs.append(
            storage[offset : offset + size].view(tensor.dtype).view(tensor.shape)
        )
        offset += size
    torch.cuda.synchronize(device)

    def call():
        rc = producer.launch_input(
            storage.data_ptr(),
            fresh.data_ptr(),
            fresh.numel(),
            torch.cuda.current_stream(device).cuda_stream,
        )
        assert rc == 0
        return runner.run(*inputs)

    for mode in ("eager", "graph"):
        storage.zero_()
        runner.workspace.topk_idx.fill_(-1)
        runner.workspace.topk_length.zero_()
        torch.cuda.synchronize(device)
        if mode == "graph":
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                call()
            storage.zero_()
            torch.cuda.synchronize(device)
            graph.replay()
        else:
            call()
        torch.cuda.synchronize(device)
        assert torch.equal(storage, fresh)
        assert torch.equal(runner.workspace.topk_idx.unsqueeze(0), expected[0])
        assert torch.equal(runner.workspace.topk_length.unsqueeze(0), expected[1])
    runner.close()
