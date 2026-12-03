"""Runtime contract of the die-aware GEMMs: CUDA Graph capture and replay, capture without a prior call, plan and
workspace reuse across sizes with bounded memory, compile-cache reuse and stream ordering."""

from __future__ import annotations

import pytest
import torch

from ops.gemm import DieAwareGemm, DieAwareGroupedGemm, jit
from tests.training.ops.gemm.reference import (
    BF16,
    FP32,
    assert_bf16_close,
    assert_fp32_close,
    matmul_ref,
    mxfp8_dequant,
    mxfp8_operand,
    nvfp4_tensor,
    rand_bf16,
)
from tests.training.ops.gemm.test_nvfp4_expert_gemm import check_dgrad, check_fprop

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("bounded_test")]


@pytest.fixture(scope="module")
def gemm(cuda_device):
    return DieAwareGemm(cuda_device)


@pytest.fixture(scope="module")
def grouped(cuda_device):
    return DieAwareGroupedGemm(cuda_device)


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _capture(run) -> torch.cuda.CUDAGraph:
    run()  # plans and workspaces are created outside the capture
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    return graph


def test_cuda_graph_dense_operators(gemm, cuda_device, timed_run) -> None:
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(31)
    T, n_out, k_in = 3000, 1000, 2056
    W = torch.empty(n_out, k_in, dtype=BF16, device=cuda_device)
    dY = torch.empty(T, n_out, dtype=BF16, device=cuda_device)
    x = torch.empty(T, k_in, dtype=BF16, device=cuda_device)
    out = torch.empty(T, k_in, dtype=BF16, device=cuda_device)
    main = torch.zeros(n_out, k_in, dtype=FP32, device=cuda_device)
    xq, xs = mxfp8_operand(gen, 2000, 1536, cuda_device)
    wq, ws = mxfp8_operand(gen, 2080, 1536, cuda_device)
    out8 = torch.empty(2000, 2080, dtype=BF16, device=cuda_device)

    def refill():
        for t, scale in ((W, 0.05), (dY, 0.5), (x, 1.0)):
            t.copy_(rand_bf16(gen, *t.shape, scale, cuda_device))
        for t in (xq, wq):
            t.copy_(mxfp8_operand(gen, *t.shape, cuda_device)[0])

    def run():
        gemm.dgrad(W, dY, out)
        gemm.wgrad(x, dY, main, accumulate=False)
        gemm.mxfp8_fprop(wq, ws, xq, xs, out8)

    refill()
    graph = _capture(run)
    for step in range(3):
        refill()
        out.fill_(float("nan"))
        main.fill_(float("nan"))
        timed_run(f"dense graph replay {step}", graph.replay)
        ref, mag = matmul_ref(dY, W)
        assert_bf16_close(out, ref, mag, f"graph dgrad {step}")
        ref, mag = matmul_ref(dY.t(), x)
        assert_fp32_close(main, ref, mag, f"graph wgrad {step}")
        ref, mag = matmul_ref(mxfp8_dequant(xq, xs), mxfp8_dequant(wq, ws).t())
        assert_bf16_close(out8, ref, mag, f"graph mxfp8 {step}")


def test_cuda_graph_grouped_operators(grouped, cuda_device, timed_run) -> None:
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(32)
    rows = [700, 0, 1300, 64]
    weights = [nvfp4_tensor(gen, 1024, 2048, cuda_device) for _ in rows]
    inputs = [nvfp4_tensor(gen, m, 2048, cuda_device) for m in rows]
    out = torch.empty(sum(rows), 1024, dtype=BF16, device=cuda_device)
    dweights = [nvfp4_tensor(gen, 2048, 3072, cuda_device, amax_scale=1.0) for _ in rows]
    dy = torch.empty(sum(rows), 2048, dtype=BF16, device=cuda_device)
    grad_input = torch.empty(sum(rows), 3072, dtype=BF16, device=cuda_device)
    workspace = torch.empty(3 * 2048 * 3072, dtype=BF16, device=cuda_device)

    def refill():
        for t in [*weights, *inputs, *dweights]:
            t.data.copy_(torch.randint(0, 256, t.data.shape, device=cuda_device, generator=gen, dtype=torch.int32))
        dy.copy_(rand_bf16(gen, *dy.shape, 0.3, cuda_device))

    def run():
        grouped.nvfp4_expert_fprop(weights, inputs, out)
        grouped.nvfp4_expert_dgrad(dweights, dy, grad_input, rows, workspace)

    refill()
    graph = _capture(run)
    previous = None
    for step in range(4):  # consecutive replays with fresh inputs, and one with unchanged inputs
        if step != 3:
            refill()
        out.fill_(float("nan"))
        grad_input.fill_(float("nan"))
        timed_run(f"grouped graph replay {step}", graph.replay)
        check_fprop(grouped, timed_run, weights, inputs, f"graph {step}", out=out)
        check_dgrad(grouped, timed_run, dweights, dy, rows, f"graph {step}", grad_input, workspace)
        if step == 3:
            assert _same_bits(out, previous[0]) and _same_bits(grad_input, previous[1])
        previous = (out.clone(), grad_input.clone())


def test_capture_without_prior_call_raises(cuda_device) -> None:
    gemm, grouped = DieAwareGemm(cuda_device), DieAwareGroupedGemm(cuda_device)
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(33)
    W, dY = rand_bf16(gen, 256, 512, 0.05, cuda_device), rand_bf16(gen, 300, 256, 0.5, cuda_device)
    out = torch.empty(300, 512, dtype=BF16, device=cuda_device)
    weights = [nvfp4_tensor(gen, 256, 512, cuda_device)]
    inputs = [nvfp4_tensor(gen, 100, 512, cuda_device)]
    out4 = torch.empty(100, 256, dtype=BF16, device=cuda_device)
    main = torch.zeros(256, 512, dtype=FP32, device=cuda_device)
    torch.cuda.synchronize()
    for call in (
        lambda: gemm.dgrad(W, dY, out),
        lambda: gemm.wgrad(out, dY, main),
        lambda: grouped.nvfp4_expert_fprop(weights, inputs, out4),
    ):
        graph = torch.cuda.CUDAGraph()
        with pytest.raises(RuntimeError, match="cannot be built during CUDA Graph capture"):
            with torch.cuda.graph(graph):
                call()
    gemm.dgrad(W, dY, out)  # the objects stay usable
    ref, mag = matmul_ref(dY, W)
    assert_bf16_close(out, ref, mag, "dgrad after a refused capture")


def test_plans_and_workspaces_are_reused_with_bounded_memory(cuda_device) -> None:
    """Calls of many sizes and operand addresses through objects with two cached plans: results stay correct, and
    once the workspaces have their size, new plans replace old ones without growing device memory."""
    gemm = DieAwareGemm(cuda_device, plan_cache_size=2)
    grouped = DieAwareGroupedGemm(cuda_device, plan_cache_size=2)
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(34)
    R = 2600  # rows of every activation buffer: the largest call plus the largest row offset
    W, dY, x = rand_bf16(gen, 1024, 2048, 0.05, cuda_device), rand_bf16(gen, R, 1024, 0.5, cuda_device), \
        rand_bf16(gen, R, 2048, 1.0, cuda_device)
    out = torch.empty(R, 2048, dtype=BF16, device=cuda_device)
    main = torch.empty(1024, 2048, dtype=FP32, device=cuda_device)
    xq, xs = mxfp8_operand(gen, R, 1024, cuda_device)
    wq, ws = mxfp8_operand(gen, 1024, 1024, cuda_device)
    out8 = torch.empty(R, 1024, dtype=BF16, device=cuda_device)
    weights = [nvfp4_tensor(gen, 512, 1024, cuda_device) for _ in range(3)]
    inputs = [nvfp4_tensor(gen, R, 1024, cuda_device) for _ in range(3)]
    out4 = torch.empty(R, 512, dtype=BF16, device=cuda_device)
    dweights = [nvfp4_tensor(gen, 512, 1024, cuda_device, amax_scale=1.0) for _ in range(3)]
    grad_input = torch.empty(R, 1024, dtype=BF16, device=cuda_device)
    workspace = torch.empty(3 * 512 * 1024, dtype=BF16, device=cuda_device)

    def cycle(off: int, check: bool) -> None:
        for T in (8, 300, 1000, 1500, 2056, 2500):
            rows = slice(off, off + T)
            gemm.dgrad(W, dY[rows], out[rows])
            gemm.wgrad(x[rows], dY[rows], main, accumulate=False)
            if check:
                ref, mag = matmul_ref(dY[rows].t(), x[rows])
                assert_fp32_close(main, ref, mag, f"wgrad T={T}")
            gemm.mxfp8_fprop(wq, ws, xq[rows], xs[rows], out8[rows])
            m = [T // 3, T // 3, T - 2 * (T // 3)]
            ins = [type(t)(t.data[off : off + r], t.scale[off : off + r], t.amax) for t, r in zip(inputs, m)]
            grouped.nvfp4_expert_fprop(weights, ins, out4[rows])
            grouped.nvfp4_expert_dgrad(dweights, dY[rows, :512], grad_input[rows], m, workspace)
            if check:
                ref, mag = matmul_ref(dY[rows], W)
                assert_bf16_close(out[rows], ref, mag, f"dgrad T={T}")
                ref, mag = matmul_ref(mxfp8_dequant(xq[rows], xs[rows]), mxfp8_dequant(wq, ws).t())
                assert_bf16_close(out8[rows], ref, mag, f"mxfp8 T={T}")
                check_fprop(grouped, None, weights, ins, f"T={T}", out=out4[rows])
                check_dgrad(grouped, None, dweights, dY[rows, :512], m, f"T={T}", grad_input[rows], workspace)

    cycle(0, True)
    cycle(8, False)
    torch.cuda.synchronize()
    settled = torch.cuda.memory_allocated(cuda_device)
    for off in (16, 24, 32, 40):
        cycle(off, off == 40)
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated(cuda_device) <= settled


def test_compile_cache_is_reused_across_sizes(gemm, grouped, cuda_device, monkeypatch) -> None:
    from torch.utils import cpp_extension

    builds = []
    real_load = cpp_extension.load
    monkeypatch.setattr(cpp_extension, "load", lambda *args, **kwargs: builds.append(1) or real_load(*args, **kwargs))
    assert jit.load_extension(cuda_device) is jit.load_extension(cuda_device)
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(35)
    other = DieAwareGemm(cuda_device)
    for T, n_out, k_in in ((1, 8, 8), (777, 1000, 2056), (5000, 7168, 512)):
        W, dY = rand_bf16(gen, n_out, k_in, 0.05, cuda_device), rand_bf16(gen, T, n_out, 0.5, cuda_device)
        for g in (gemm, other):
            out = g.dgrad(W, dY, torch.empty(T, k_in, dtype=BF16, device=cuda_device))
            ref, mag = matmul_ref(dY, W)
            assert_bf16_close(out, ref, mag, f"dgrad {T}x{n_out}x{k_in}")
    for rows in ([5], [300, 0, 1000]):
        weights = [nvfp4_tensor(gen, 512, 768, cuda_device) for _ in rows]
        inputs = [nvfp4_tensor(gen, m, 768, cuda_device) for m in rows]
        out = torch.empty(sum(rows), 512, dtype=BF16, device=cuda_device)
        grouped.nvfp4_expert_fprop(weights, inputs, out)
        check_fprop(grouped, None, weights, inputs, f"{rows}", out=out)
    assert not builds


def test_stream_ordered_calls_on_another_stream(gemm, grouped, cuda_device) -> None:
    """A plan built on one stream serves a later call on another stream ordered after it."""
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(36)
    W, dY = rand_bf16(gen, 2048, 1536, 0.05, cuda_device), rand_bf16(gen, 5000, 2048, 0.5, cuda_device)
    out = torch.empty(5000, 1536, dtype=BF16, device=cuda_device)
    rows = [1000, 2000]
    weights = [nvfp4_tensor(gen, 1024, 2048, cuda_device) for _ in rows]
    inputs = [nvfp4_tensor(gen, m, 2048, cuda_device) for m in rows]
    out4 = torch.empty(3000, 1024, dtype=BF16, device=cuda_device)
    gemm.dgrad(W, dY, out)
    grouped.nvfp4_expert_fprop(weights, inputs, out4)
    side = torch.cuda.Stream(cuda_device)
    main = torch.cuda.current_stream(cuda_device)
    for _ in range(2):
        side.wait_stream(main)
        with torch.cuda.stream(side):
            out.fill_(float("nan"))
            out4.fill_(float("nan"))
            gemm.dgrad(W, dY, out)
            grouped.nvfp4_expert_fprop(weights, inputs, out4)
        main.wait_stream(side)
        ref, mag = matmul_ref(dY, W)
        assert_bf16_close(out, ref, mag, "dgrad on a side stream")
        check_fprop(grouped, None, weights, inputs, "side stream", out=out4)


def test_calls_require_the_objects_device(gemm, cuda_device) -> None:
    if torch.cuda.device_count() < 2:
        pytest.skip("needs a second CUDA device")
    other = (cuda_device.index + 1) % torch.cuda.device_count()
    W = torch.zeros(64, 64, dtype=BF16, device=cuda_device)
    out = torch.zeros(64, 64, dtype=BF16, device=cuda_device)
    with torch.cuda.device(other):
        with pytest.raises(RuntimeError, match="current CUDA device"):
            gemm.dgrad(W, W, out)
