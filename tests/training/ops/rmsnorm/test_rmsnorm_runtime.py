"""RMSNorm runtime contract: CUDA Graph capture, workspace reuse and release, compile-cache reuse across row counts,
concurrent streams with separate workspaces."""

from __future__ import annotations

import gc

import pytest
import torch

from ops import rmsnorm
from ops.common import die_queue, locality
from tests.training.ops.rmsnorm.reference import assert_backward_close, backward_reference, make_inputs

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("bounded_test")]

EPS = 1e-6


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)


def test_cuda_graph_replays_forward_and_backward(cuda_device, timed_run) -> None:
    hidden, rows = 7168, 777
    workspace = rmsnorm.RMSNormWorkspace(hidden, cuda_device)
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(8)
    x, dz, weight = make_inputs(generator, rows, hidden, device=cuda_device)
    static_x, static_dz = x.clone(), dz.clone()
    rmsnorm.rmsnorm_fwd(static_x, weight, EPS, True, workspace=workspace)  # compile outside capture
    rmsnorm.rmsnorm_bwd(static_dz, static_x, torch.ones(rows, device=cuda_device), weight, True, workspace=workspace)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        z, rstd = rmsnorm.rmsnorm_fwd(static_x, weight, EPS, True, workspace=workspace)
        dx, dgamma = rmsnorm.rmsnorm_bwd(static_dz, static_x, rstd, weight, True, workspace=workspace)
    for step in range(3):
        x_new, dz_new, _ = make_inputs(generator, rows, hidden, device=cuda_device)
        static_x.copy_(x_new)
        static_dz.copy_(dz_new)
        timed_run(f"graph replay {step}", graph.replay)
        z_eager, rstd_eager = rmsnorm.rmsnorm_fwd(x_new, weight, EPS, True, workspace=workspace)
        dx_eager, _ = rmsnorm.rmsnorm_bwd(dz_new, x_new, rstd_eager, weight, True, workspace=workspace)
        assert torch.equal(_bits(z), _bits(z_eager)) and torch.equal(_bits(rstd), _bits(rstd_eager))
        assert torch.equal(_bits(dx), _bits(dx_eager))
        assert_backward_close(dx, dgamma, *backward_reference(dz_new, x_new, weight, EPS, True))
        assert not workspace.queues.counters.any()


def _allocations(device) -> int:
    return torch.cuda.memory_stats(device)["allocation.all.allocated"]


def test_workspace_is_reused_without_allocation_and_released_with_its_owner(cuda_device) -> None:
    hidden = 4096
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(9)
    x, dz, weight = make_inputs(generator, 1000, hidden, device=cuda_device)
    gc.collect()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated(cuda_device)
    workspace = rmsnorm.RMSNormWorkspace(hidden, cuda_device)
    owned = torch.cuda.memory_allocated(cuda_device) - before
    assert owned >= workspace.dgamma_partials.numel() * 4
    z, rstd = rmsnorm.rmsnorm_fwd(x, weight, EPS, workspace=workspace)  # warm: compile and plan once
    rmsnorm.rmsnorm_bwd(dz, x, rstd, weight, workspace=workspace)
    torch.cuda.synchronize()
    calls = 5
    start = _allocations(cuda_device)
    for _ in range(calls):
        z, rstd = rmsnorm.rmsnorm_fwd(x, weight, EPS, workspace=workspace)
        dx, dgamma = rmsnorm.rmsnorm_bwd(dz, x, rstd, weight, workspace=workspace)
    torch.cuda.synchronize()
    # Only the four returned tensors (z, rstd, dx, dgamma) are allocated per call: no per-call workspace.
    assert _allocations(cuda_device) - start == 4 * calls
    assert_backward_close(dx, dgamma, *backward_reference(dz, x, weight, EPS, False))
    del z, rstd, dx, dgamma, workspace
    gc.collect()
    assert torch.cuda.memory_allocated(cuda_device) - before <= 0


def test_compile_cache_is_reused_across_row_counts(cuda_device) -> None:
    hidden = 3072
    workspace = rmsnorm.RMSNormWorkspace(hidden, cuda_device)
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(10)
    x, dz, weight = make_inputs(generator, 2, hidden, device=cuda_device)
    z, rstd = rmsnorm.rmsnorm_fwd(x, weight, EPS, workspace=workspace)
    rmsnorm.rmsnorm_bwd(dz, x, rstd, weight, workspace=workspace)
    keys = set(die_queue._COMPILED)
    for rows in (1, 3, 77, 2049, 5000):
        x, dz, weight = make_inputs(generator, rows, hidden, device=cuda_device)
        z, rstd = rmsnorm.rmsnorm_fwd(x, weight, EPS, workspace=workspace)
        dx, dgamma = rmsnorm.rmsnorm_bwd(dz, x, rstd, weight, workspace=workspace)
        assert_backward_close(dx, dgamma, *backward_reference(dz, x, weight, EPS, False))
    assert set(die_queue._COMPILED) == keys
    assert {key[0] for key in keys} >= {"rmsnorm_fwd", "rmsnorm_bwd", "rmsnorm_dgamma_reduce"}


def test_concurrent_streams_with_separate_workspaces(cuda_device) -> None:
    hidden, rows = 7168, 6000
    workspaces = [rmsnorm.RMSNormWorkspace(hidden, cuda_device) for _ in range(2)]
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(11)
    inputs = [make_inputs(generator, rows, hidden, device=cuda_device) for _ in range(2)]
    expected = [
        rmsnorm.rmsnorm_fwd(x, weight, EPS, workspace=workspaces[0]) for x, _, weight in inputs
    ]
    streams = [torch.cuda.Stream(cuda_device) for _ in range(2)]
    torch.cuda.synchronize()
    results = []
    for _ in range(5):
        for stream, workspace, (x, _, weight) in zip(streams, workspaces, inputs):
            with torch.cuda.stream(stream):
                results.append(rmsnorm.rmsnorm_fwd(x, weight, EPS, workspace=workspace))
    torch.cuda.synchronize()
    for index, (z, rstd) in enumerate(results):
        z_ref, rstd_ref = expected[index % 2]
        assert torch.equal(_bits(z), _bits(z_ref)) and torch.equal(_bits(rstd), _bits(rstd_ref))
    for workspace in workspaces:
        assert not workspace.queues.counters.any()


def test_deterministic_backward_is_bitwise_invariant_across_schedules_and_graphs(
    cuda_device, monkeypatch, timed_run
) -> None:
    """With deterministic=True, dgamma is bitwise identical across SM-to-domain tables, concurrent GPU load,
    asymmetric two-die stripe splits, compile-cache reuse across row counts, and CUDA Graph replays."""
    hidden = 7168
    stripe = 2 << 20
    monkeypatch.setattr(
        locality,
        "stripe_info",
        lambda t: locality.StripeInfo(t.data_ptr() & ~((2 * stripe) - 1), stripe, 0)
        if isinstance(t, torch.Tensor) and t.is_cuda and t.numel() > 0
        else None,
    )
    sm_count = torch.cuda.get_device_properties(cuda_device).multi_processor_count
    tables = [
        torch.tensor([i % 2 if i < sm_count else 0 for i in range(die_queue.SM_TABLE_SIZE)], dtype=torch.int32,
                     device=cuda_device),
        torch.tensor([(i + 1) % 2 if i < sm_count else 0 for i in range(die_queue.SM_TABLE_SIZE)], dtype=torch.int32,
                     device=cuda_device),
        torch.zeros(die_queue.SM_TABLE_SIZE, dtype=torch.int32, device=cuda_device),
    ]
    workspaces = [rmsnorm.RMSNormWorkspace(hidden, cuda_device, sm_table=t) for t in tables]
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(29)

    # Row counts covering: 1 row, single-stripe + 1-ticket second domain, odd multi-stripe, and large two-die queues.
    rows_per_stripe = stripe // (hidden * 2)
    row_cases = (1, rows_per_stripe + 1, 777, 4097)
    x_big, dz_big, weight = make_inputs(generator, max(row_cases) + 37, hidden, device=cuda_device)

    # Warm once so compilation is cached, then verify zero new compilations and zero extra allocations across shapes.
    z0, rstd0 = rmsnorm.rmsnorm_fwd(x_big[:2], weight, EPS, True, workspace=workspaces[0])
    rmsnorm.rmsnorm_bwd(dz_big[:2], x_big[:2], rstd0, weight, True, workspace=workspaces[0], deterministic=True)
    keys = set(die_queue._COMPILED)

    noise_stream = torch.cuda.Stream(cuda_device)
    noise_a = torch.randn(2048, 2048, dtype=torch.bfloat16, device=cuda_device)
    for rows in row_cases:
        x = x_big[37 : 37 + rows]
        dz = dz_big[37 : 37 + rows]
        z, rstd = rmsnorm.rmsnorm_fwd(x, weight, EPS, True, workspace=workspaces[0])
        dx_ref, dgamma_ref = backward_reference(dz, x, weight, EPS, True)
        baseline = None
        for idx, ws in enumerate(workspaces):
            if idx == 1:
                with torch.cuda.stream(noise_stream):
                    _ = noise_a @ noise_a
            dx, dgamma = timed_run(
                f"det rmsnorm_bwd {rows} ws={idx}",
                lambda ws=ws: rmsnorm.rmsnorm_bwd(dz, x, rstd, weight, True, workspace=ws, deterministic=True),
            )
            assert_backward_close(dx, dgamma, dx_ref, dgamma_ref)
            assert not ws.queues.counters.any()
            if baseline is None:
                baseline = (_bits(dx).clone(), _bits(dgamma).clone())
            else:
                assert torch.equal(_bits(dx), baseline[0])
                assert torch.equal(_bits(dgamma), baseline[1])
    noise_stream.synchronize()
    assert set(die_queue._COMPILED) == keys

    # CUDA Graph replay and allocation check for deterministic=True.
    rows = 777
    static_x = x_big[:rows].clone()
    static_dz = dz_big[:rows].clone()
    z_warm, rstd_warm = rmsnorm.rmsnorm_fwd(static_x, weight, EPS, True, workspace=workspaces[0])
    start_allocs = _allocations(cuda_device)
    dx_eager, dg_eager = rmsnorm.rmsnorm_bwd(
        static_dz, static_x, rstd_warm, weight, True, workspace=workspaces[0], deterministic=True
    )
    torch.cuda.synchronize()
    assert _allocations(cuda_device) - start_allocs == 2

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        zg, rstdg = rmsnorm.rmsnorm_fwd(static_x, weight, EPS, True, workspace=workspaces[0])
        dxg, dgg = rmsnorm.rmsnorm_bwd(
            static_dz, static_x, rstdg, weight, True, workspace=workspaces[0], deterministic=True
        )
    graph.replay()
    assert torch.equal(_bits(zg), _bits(z_warm)) and torch.equal(_bits(dxg), _bits(dx_eager))
    assert torch.equal(_bits(dgg), _bits(dg_eager))

    # Placement/address invariance across shifted stripe offsets & unplaced tensors under deterministic algorithms.
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    prev_fill = torch.utils.deterministic.fill_uninitialized_memory
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.utils.deterministic.fill_uninitialized_memory = True
        z_modes, dx_modes, dg_modes = [], [], []
        for mode in ("stripe0", "stripe_shifted", "unplaced"):
            if mode == "stripe0":
                fn = lambda t: locality.StripeInfo(t.data_ptr() & ~((2 * stripe) - 1), stripe, 0)
            elif mode == "stripe_shifted":
                fn = lambda t: locality.StripeInfo((t.data_ptr() - stripe // 3) & ~((2 * stripe) - 1), stripe, 1)
            else:
                fn = lambda _t: None
            monkeypatch.setattr(
                locality,
                "stripe_info",
                lambda t, f=fn: f(t) if isinstance(t, torch.Tensor) and t.is_cuda and t.numel() > 0 else None,
            )
            ws_m = rmsnorm.RMSNormWorkspace(hidden, cuda_device, sm_table=tables[0])
            zm, rstdm = rmsnorm.rmsnorm_fwd(static_x, weight, EPS, True, workspace=ws_m)
            dxm, dgm = rmsnorm.rmsnorm_bwd(
                static_dz, static_x, rstdm, weight, True, workspace=ws_m, deterministic=True
            )
            z_modes.append(_bits(zm).clone())
            dx_modes.append(_bits(dxm).clone())
            dg_modes.append(_bits(dgm).clone())
        assert torch.equal(z_modes[0], z_modes[1]) and torch.equal(z_modes[0], z_modes[2])
        assert torch.equal(dx_modes[0], dx_modes[1]) and torch.equal(dx_modes[0], dx_modes[2])
        assert torch.equal(dg_modes[0], dg_modes[1]) and torch.equal(dg_modes[0], dg_modes[2])
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
        torch.utils.deterministic.fill_uninitialized_memory = prev_fill
