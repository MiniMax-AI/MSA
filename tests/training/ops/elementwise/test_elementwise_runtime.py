"""Elementwise runtime contract: autograd, CUDA Graph capture, workspace reuse, compile-cache reuse across sizes,
die-striped outputs (with and without domain information) and concurrent streams."""

from __future__ import annotations

import pytest
import torch

from ops import elementwise
from ops.common import die_queue, locality
from tests.training.ops.elementwise.reference import nvfp4_dequant_reference, random_nvfp4, same_bits

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("bounded_test")]


def test_gradients_pass_through(cuda_device) -> None:
    workspace = elementwise.DieQueueWorkspace(cuda_device)
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(1)
    a, b, c = [torch.randn(64, 256, device=cuda_device, generator=generator).to(torch.bfloat16).requires_grad_(True)
               for _ in range(3)]
    grad = torch.randn(64, 256, device=cuda_device, generator=generator).to(torch.bfloat16)
    elementwise.residual_add(a, b, c, workspace=workspace).backward(grad)
    assert all(t.grad is not None and same_bits(t.grad, grad) for t in (a, b, c))
    a.grad = b.grad = None
    elementwise.residual_add(a, b, workspace=workspace).backward(grad)
    assert same_bits(a.grad, grad) and same_bits(b.grad, grad)

    x = torch.randn(64, 256, device=cuda_device, generator=generator).to(torch.bfloat16).requires_grad_(True)
    y = elementwise.widening_cast(x, torch.float32, workspace=workspace)
    assert y.requires_grad and y.dtype == torch.float32
    g32 = torch.randn(64, 256, device=cuda_device, generator=generator)
    y.backward(g32)
    assert same_bits(x.grad, g32.to(torch.bfloat16))

    out = torch.empty(64, 256, dtype=torch.bfloat16, device=cuda_device)
    with pytest.raises(RuntimeError, match="out= does not support automatic differentiation"):
        elementwise.residual_add(a, b, out=out, workspace=workspace)
    with torch.no_grad():
        elementwise.residual_add(a, b, out=out, workspace=workspace)
    assert same_bits(out, (a + b).detach())


def test_cuda_graph_replays_every_operator(cuda_device, timed_run) -> None:
    workspace = elementwise.DieQueueWorkspace(cuda_device)
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(2)
    x8 = torch.empty(777, 7168, dtype=torch.float8_e4m3fn, device=cuda_device)
    a, b, c = [torch.empty(777, 7168, dtype=torch.bfloat16, device=cuda_device) for _ in range(3)]
    data, scales, amax, row_scale = random_nvfp4(generator, 2900, 7168, 448)

    def refill():
        x8.copy_(torch.randn(777, 7168, device=cuda_device, generator=generator) * 3)
        for t in (a, b, c):
            t.copy_(torch.randn(777, 7168, device=cuda_device, generator=generator))
        data.copy_(torch.randint(0, 256, data.shape, device=cuda_device, generator=generator, dtype=torch.int32))
        row_scale.copy_(torch.rand(2900, device=cuda_device, generator=generator) + 0.5)

    def run():
        return (
            elementwise.widening_cast(x8, torch.bfloat16, workspace=workspace),
            elementwise.widening_cast(a, torch.float32, workspace=workspace),
            elementwise.residual_add(a, b, c, workspace=workspace),
            elementwise.nvfp4_dequant_rows(data, scales, amax, row_scale=row_scale, workspace=workspace),
        )

    refill()
    run()  # compile outside capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = run()
    for step in range(3):
        refill()
        timed_run(f"graph replay {step}", graph.replay)
        cast8, cast16, added, dequant = outputs
        assert same_bits(cast8, x8.to(torch.bfloat16)) and same_bits(cast16, a.float())
        assert same_bits(added, (a + b) + c)
        assert same_bits(dequant, nvfp4_dequant_reference(data, scales, amax, 448, row_scale))
        assert not workspace.counters.any()


def test_calls_with_outputs_allocate_nothing(cuda_device) -> None:
    workspace = elementwise.DieQueueWorkspace(cuda_device)
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(6)
    a, b, c = [torch.randn(777, 7168, device=cuda_device, generator=generator).to(torch.bfloat16) for _ in range(3)]
    x8 = (torch.randn(777, 7168, device=cuda_device, generator=generator) * 3).to(torch.float8_e4m3fn)
    data, scales, amax, row_scale = random_nvfp4(generator, 777, 7168, 448)
    out16, out32 = torch.empty_like(a), torch.empty(777, 7168, dtype=torch.float32, device=cuda_device)

    def run():
        elementwise.widening_cast(x8, torch.bfloat16, out=out16, workspace=workspace)
        elementwise.widening_cast(a, torch.float32, out=out32, workspace=workspace)
        elementwise.residual_add(a, b, c, out=out16, workspace=workspace)
        elementwise.nvfp4_dequant_rows(data, scales, amax, row_scale=row_scale, out=out16, workspace=workspace)

    run()  # warm: compile once
    torch.cuda.synchronize()
    start = torch.cuda.memory_stats(cuda_device)["allocation.all.allocated"]
    for _ in range(5):
        run()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats(cuda_device)["allocation.all.allocated"] == start
    assert same_bits(out16, nvfp4_dequant_reference(data, scales, amax, 448, row_scale))
    assert not workspace.counters.any()


def test_compile_cache_is_reused_across_sizes(cuda_device) -> None:
    workspace = elementwise.DieQueueWorkspace(cuda_device)
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(3)
    for first in (True, False):
        for numel in ((16, 4096 * 3, 999 * 16) if first else (32, 7168 * 777, 12288 * 16 + 48)):
            a, b = [torch.randn(numel, device=cuda_device, generator=generator).to(torch.bfloat16) for _ in range(2)]
            assert same_bits(elementwise.residual_add(a, b, workspace=workspace), a + b)
            assert same_bits(elementwise.widening_cast(a, torch.float32, workspace=workspace), a.float())
        for rows, hidden in ((3, 64), (100, 7168)) if first else ((7, 64), (513, 5120), (1, 7168)):
            data, scales, amax, _ = random_nvfp4(generator, rows, hidden, 448)
            got = elementwise.nvfp4_dequant_rows(data, scales, amax, workspace=workspace)
            assert same_bits(got, nvfp4_dequant_reference(data, scales, amax, 448, None))
        if first:
            keys = set(die_queue._COMPILED)
    assert set(die_queue._COMPILED) == keys


@pytest.mark.parametrize("numel", [16, 777 * 7168, 12288 * 7168])
def test_striped_outputs_match_ordinary_memory(numel, domain_device, ops_suite, timed_run) -> None:
    if ops_suite == "smoke" and numel > 777 * 7168:
        pytest.skip("full suite only")
    generator = torch.Generator(device=domain_device)
    generator.manual_seed(4)
    workspaces = {
        "domain-aware": elementwise.DieQueueWorkspace(domain_device),
        "no domain information": elementwise.DieQueueWorkspace(
            domain_device, sm_table=torch.zeros(die_queue.SM_TABLE_SIZE, dtype=torch.int32, device=domain_device)
        ),
    }
    a, b, c = [torch.randn(numel, device=domain_device, generator=generator).to(torch.bfloat16) for _ in range(3)]
    x8 = (torch.randn(numel, device=domain_device, generator=generator) * 3).to(torch.float8_e4m3fn)
    rows = numel // 7168 if numel >= 7168 else 1
    hidden = numel // rows
    data, scales, amax, row_scale = random_nvfp4(generator, rows, hidden, 256)
    pool = locality.DieStripedPool(domain_device)
    spacers = []
    for name, workspace in workspaces.items():
        # Outputs allocated inside the pool: chunk queues per domain; the extra offset starts them inside a stripe.
        with pool:
            spacers.append(torch.empty(3 << 20, dtype=torch.uint8, device=domain_device))
            added = elementwise.residual_add(a, b, c, workspace=workspace)
            cast8 = elementwise.widening_cast(x8, torch.bfloat16, workspace=workspace)
            bf16_buffer = torch.empty(numel + 16, dtype=torch.bfloat16, device=domain_device)
            f32_buffer = torch.empty(numel + 16, dtype=torch.float32, device=domain_device)
            dequant = torch.empty(rows, hidden, dtype=torch.bfloat16, device=domain_device)
        # Caller outputs 16 bytes into their buffers: vector aligned, not a multiple of 16 elements (64 bytes for FP32).
        added_into = bf16_buffer[8:8 + numel]
        cast16 = f32_buffer[4:4 + numel]
        assert die_queue.plan_chunk_queues(added).striped and die_queue.plan_chunk_queues(cast16).striped
        assert die_queue.plan_chunk_queues(added_into).offset_elems % 16 == 8
        timed_run(f"striped cast ({name})",
                  lambda: elementwise.widening_cast(a, torch.float32, out=cast16, workspace=workspace))
        elementwise.residual_add(a, b, out=added_into, workspace=workspace)
        elementwise.nvfp4_dequant_rows(data, scales, amax, e4m3_max=256, row_scale=row_scale, out=dequant,
                                       workspace=workspace)
        assert same_bits(added, (a + b) + c) and same_bits(cast8, x8.to(torch.bfloat16)), name
        assert same_bits(cast16, a.float()) and same_bits(added_into, a + b), name
        assert same_bits(dequant, nvfp4_dequant_reference(data, scales, amax, 256, row_scale)), name
        assert not workspace.counters.any()
    pool.close()


def test_concurrent_streams_with_separate_workspaces(cuda_device) -> None:
    workspaces = [elementwise.DieQueueWorkspace(cuda_device) for _ in range(2)]
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(5)
    operands = [[torch.randn(6000, 7168, device=cuda_device, generator=generator).to(torch.bfloat16)
                 for _ in range(3)] for _ in range(2)]
    expected = [(ops[0] + ops[1]) + ops[2] for ops in operands]
    streams = [torch.cuda.Stream(cuda_device) for _ in range(2)]
    torch.cuda.synchronize()
    results = []
    for _ in range(4):
        for stream, workspace, ops in zip(streams, workspaces, operands):
            with torch.cuda.stream(stream):
                results.append(elementwise.residual_add(*ops, workspace=workspace))
    torch.cuda.synchronize()
    assert all(same_bits(out, expected[index % 2]) for index, out in enumerate(results))
    assert not any(workspace.counters.any() for workspace in workspaces)
