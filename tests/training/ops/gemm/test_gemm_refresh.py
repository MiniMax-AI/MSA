"""Cached plans and captured graphs with operands updated in place: new scale contents (and amax) between launches of
the same plan, eager and in CUDA Graph replays, plan P -> plan Q -> plan P over the shared scale buffers, relaunches of
die-striped plans, and the scale buffer growing on a side stream while an earlier launch still uses it."""

from __future__ import annotations

import pytest
import torch

from ops.common import locality
from ops.gemm import DieAwareGemm, DieAwareGroupedGemm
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
    refresh_mxfp8,
    refresh_nvfp4,
)
from tests.training.ops.gemm.test_nvfp4_expert_gemm import check_dgrad, check_fprop

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("bounded_test")]


def _check_mxfp8(out, x, xs, w, ws, what):
    ref, mag = matmul_ref(mxfp8_dequant(x, xs), mxfp8_dequant(w, ws).t())
    assert_bf16_close(out, ref, mag, what)


def _mxfp8_case(gen, device, T, N, K):
    x, xs = mxfp8_operand(gen, T, K, device)
    w, ws = mxfp8_operand(gen, N, K, device)
    return x, xs, w, ws, torch.empty(T, N, dtype=BF16, device=device)


def _fprop_case(gen, device, N, K, rows):
    weights = [nvfp4_tensor(gen, N, K, device) for _ in rows]
    inputs = [nvfp4_tensor(gen, m, K, device) for m in rows]
    return weights, inputs, torch.empty(sum(rows), N, dtype=BF16, device=device)


def _dgrad_case(gen, device, n_out, k_in, rows):
    weights = [nvfp4_tensor(gen, n_out, k_in, device, amax_scale=1.0) for _ in rows]
    dy = rand_bf16(gen, sum(rows), n_out, 0.3, device)
    grad_input = torch.empty(sum(rows), k_in, dtype=BF16, device=device)
    workspace = torch.empty(sum(1 for m in rows if m) * n_out * k_in, dtype=BF16, device=device)
    return weights, dy, grad_input, workspace


def test_scale_updates_between_eager_launches(cuda_device) -> None:
    """Plan P with new scales and amax at every launch, interleaved with plan Q (which rewrites the shared buffers of
    the converted scales): every result follows the current contents."""
    gemm, grouped = DieAwareGemm(cuda_device), DieAwareGroupedGemm(cuda_device)
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(51)
    mx_p, mx_q = _mxfp8_case(gen, cuda_device, 2000, 2080, 1536), _mxfp8_case(gen, cuda_device, 3000, 1032, 1536)
    fp_p = _fprop_case(gen, cuda_device, 1024, 2048, [700, 0, 1300, 64])
    fp_q = _fprop_case(gen, cuda_device, 1024, 2048, [1500, 900])
    dg = _dgrad_case(gen, cuda_device, 2048, 3072, [700, 0, 1300])
    for step in range(3):
        for x, xs, w, ws, out in (mx_p, mx_q):
            refresh_mxfp8(gen, x, xs)
            refresh_mxfp8(gen, w, ws)
            out.fill_(float("nan"))
            gemm.mxfp8_fprop(w, ws, x, xs, out)
        for x, xs, w, ws, out in (mx_p, mx_q):
            _check_mxfp8(out, x, xs, w, ws, f"mxfp8 step {step}")
        for weights, inputs, out in (fp_p, fp_q):
            for t in weights + inputs:
                refresh_nvfp4(gen, t)
            out.fill_(float("nan"))
            grouped.nvfp4_expert_fprop(weights, inputs, out)
        for weights, inputs, out in (fp_p, fp_q):
            check_fprop(grouped, None, weights, inputs, f"step {step}", out=out)
        weights, dy, grad_input, workspace = dg
        for t in weights:
            refresh_nvfp4(gen, t)
        grad_input.fill_(float("nan"))
        grouped.nvfp4_expert_dgrad(weights, dy, grad_input, [700, 0, 1300], workspace)
        check_dgrad(grouped, None, weights, dy, [700, 0, 1300], f"step {step}", grad_input, workspace)


def test_scale_updates_between_graph_replays(cuda_device) -> None:
    """A captured graph of plans P and Q replayed after the scales, amax and data were rewritten in place."""
    gemm, grouped = DieAwareGemm(cuda_device), DieAwareGroupedGemm(cuda_device)
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(52)
    mx_p, mx_q = _mxfp8_case(gen, cuda_device, 2000, 2080, 1536), _mxfp8_case(gen, cuda_device, 3000, 1032, 1536)
    fp_p = _fprop_case(gen, cuda_device, 1024, 2048, [700, 0, 1300, 64])
    fp_q = _fprop_case(gen, cuda_device, 1024, 2048, [1500, 900])
    weights_d, dy, grad_input, workspace = _dgrad_case(gen, cuda_device, 2048, 3072, [700, 0, 1300])

    def run():
        for x, xs, w, ws, out in (mx_p, mx_q, mx_p):
            gemm.mxfp8_fprop(w, ws, x, xs, out)
        for weights, inputs, out in (fp_p, fp_q, fp_p):
            grouped.nvfp4_expert_fprop(weights, inputs, out)
        grouped.nvfp4_expert_dgrad(weights_d, dy, grad_input, [700, 0, 1300], workspace)

    run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for step in range(3):
        for x, xs, w, ws, out in (mx_p, mx_q):
            refresh_mxfp8(gen, x, xs)
            refresh_mxfp8(gen, w, ws)
            out.fill_(float("nan"))
        for weights, inputs, out in (fp_p, fp_q):
            for t in weights + inputs:
                refresh_nvfp4(gen, t)
            out.fill_(float("nan"))
        for t in weights_d:
            refresh_nvfp4(gen, t)
        grad_input.fill_(float("nan"))
        graph.replay()
        for x, xs, w, ws, out in (mx_p, mx_q):
            _check_mxfp8(out, x, xs, w, ws, f"graph mxfp8 step {step}")
        for weights, inputs, out in (fp_p, fp_q):
            check_fprop(grouped, None, weights, inputs, f"graph step {step}", out=out)
        check_dgrad(grouped, None, weights_d, dy, [700, 0, 1300], f"graph step {step}", grad_input, workspace)


def test_scale_buffer_grows_on_a_side_stream_while_in_use(cuda_device) -> None:
    """The converted-scale buffer is allocated on the default stream, used by a launch on a side stream that is still
    queued, then replaced by a larger one; memory allocated meanwhile on the default stream must not alias the old
    buffer before the side stream's launch has run."""
    gemm = DieAwareGemm(cuda_device)
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(53)
    small = _mxfp8_case(gen, cuda_device, 4096, 2048, 2048)
    large = _mxfp8_case(gen, cuda_device, 12288, 2048, 2048)
    x, xs, w, ws, out = small
    gemm.mxfp8_fprop(w, ws, x, xs, out)  # buffer allocated on the default stream
    torch.cuda.synchronize()
    side = torch.cuda.Stream(cuda_device)
    main = torch.cuda.current_stream(cuda_device)
    side.wait_stream(main)
    with torch.cuda.stream(side):
        torch.cuda._sleep(50_000_000)  # keeps the next launch queued
        out.fill_(float("nan"))
        gemm.mxfp8_fprop(w, ws, x, xs, out)  # uses the small buffer
        xl, xsl, wl, wsl, outl = large
        gemm.mxfp8_fprop(wl, wsl, xl, xsl, outl)  # grows: the small buffer is released
    garbage = [torch.full((1 << 20,), 0xFF, dtype=torch.uint8, device=cuda_device) for _ in range(16)]
    main.wait_stream(side)
    torch.cuda.synchronize()
    del garbage
    _check_mxfp8(out, x, xs, w, ws, "side-stream launch behind a buffer growth")
    _check_mxfp8(outl, xl, xsl, wl, wsl, "launch that grew the buffer")


def test_die_striped_plans_relaunched_and_replayed(domain_device) -> None:
    """Plans with two non-empty die lists, launched three times with NaN-filled outputs and captured once: the
    self-resetting claim counters of both dies serve every launch and replay."""
    gemm, grouped = DieAwareGemm(domain_device), DieAwareGroupedGemm(domain_device)
    pool = locality.DieStripedPool(domain_device)
    gen = torch.Generator(device=domain_device)
    gen.manual_seed(54)
    T, n_out, k_in = 5000, 2048, 3072
    rows = [700, 0, 1300, 64]
    with pool:
        W = rand_bf16(gen, n_out, k_in, 0.05, domain_device)
        dY = rand_bf16(gen, T, n_out, 0.5, domain_device)
        x = rand_bf16(gen, T, k_in, 1.0, domain_device)
        out = torch.empty(T, k_in, dtype=BF16, device=domain_device)
        main = torch.empty(n_out, k_in, dtype=FP32, device=domain_device)
        mx = _mxfp8_case(gen, domain_device, T, 2080, 3072)
        fp = _fprop_case(gen, domain_device, 1024, 2048, rows)
        dg = _dgrad_case(gen, domain_device, 2048, 2048, rows)
    assert locality.stripe_info(dY) is not None and locality.stripe_info(dg[3]) is not None

    def run():
        gemm.dgrad(W, dY, out)
        gemm.wgrad(x, dY, main, accumulate=False)
        gemm.mxfp8_fprop(mx[2], mx[3], mx[0], mx[1], mx[4])
        grouped.nvfp4_expert_fprop(fp[0], fp[1], fp[2])
        grouped.nvfp4_expert_dgrad(dg[0], dg[1], dg[2], rows, dg[3])

    def check(what):
        ref, mag = matmul_ref(dY, W)
        assert_bf16_close(out, ref, mag, f"dgrad {what}")
        ref, mag = matmul_ref(dY.t(), x)
        assert_fp32_close(main, ref, mag, f"wgrad {what}")
        _check_mxfp8(mx[4], mx[0], mx[1], mx[2], mx[3], f"mxfp8 {what}")
        check_fprop(grouped, None, fp[0], fp[1], what, out=fp[2])
        check_dgrad(grouped, None, dg[0], dg[1], rows, what, dg[2], dg[3])

    def poison():
        for t in (out, main, mx[4], fp[2], dg[2]):
            t.fill_(float("nan"))

    for launch in range(3):
        poison()
        run()
        check(f"striped launch {launch}")
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for replay in range(2):
        refresh_mxfp8(gen, mx[0], mx[1])
        for t in fp[0] + fp[1] + dg[0]:
            refresh_nvfp4(gen, t)
        poison()
        graph.replay()
        check(f"striped replay {replay}")
