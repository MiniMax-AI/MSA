"""MXFP8 forward GEMM: full-output accuracy against an fp32 GEMM of the exact dequantized operands."""

from __future__ import annotations

import pytest
import torch

from ops.common import locality
from ops.gemm import DieAwareGemm
from tests.training.ops.gemm.reference import BF16, assert_bf16_close, matmul_ref, mxfp8_dequant, mxfp8_operand

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("bounded_test")]

# (T, N, K): the MXFP8 linear layers of a decoder layer at 12288 tokens
WORKLOAD = [(12288, 33024, 7168), (12288, 7168, 24576), (12288, 10240, 7168), (12288, 7168, 5120),
            (12288, 2048, 7168), (12288, 128, 7168)]
SMOKE_WORKLOAD = [(12288, 7168, 5120), (12288, 128, 7168)]
# T around tiles, N multiples of 8 that are not unit multiples, K one or a few k-tiles
IRREGULAR = [(1, 8, 128), (32, 32, 128), (64, 384, 128), (320, 160, 512), (288, 640, 1024), (300, 264, 384),
             (777, 136, 640), (1000, 1000, 2176), (4096, 2080, 3072), (12288, 7200, 7168)]
SMOKE_IRREGULAR = [(1, 8, 128), (320, 160, 512), (4096, 2080, 3072)]


@pytest.fixture(scope="module")
def gemm(cuda_device):
    return DieAwareGemm(cuda_device)


def _check(gemm, timed_run, x, xs, w, ws, label):
    T, N = x.shape[0], w.shape[0]
    out = torch.full((T, N), float("nan"), dtype=BF16, device=x.device)
    timed_run(f"mxfp8 {label}", lambda: gemm.mxfp8_fprop(w, ws, x, xs, out))
    ref, mag = matmul_ref(mxfp8_dequant(x, xs), mxfp8_dequant(w, ws).t())
    assert_bf16_close(out, ref, mag, f"mxfp8 {label}")
    return out


@pytest.mark.parametrize("kind", ["workload", "irregular"])
def test_mxfp8_fprop_shapes(gemm, cuda_device, ops_suite, timed_run, kind) -> None:
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(11)
    if kind == "workload":
        shapes = WORKLOAD if ops_suite == "full" else SMOKE_WORKLOAD
    else:
        shapes = IRREGULAR if ops_suite == "full" else SMOKE_IRREGULAR
    for T, N, K in shapes:
        x, xs = mxfp8_operand(gen, T, K, cuda_device)
        w, ws = mxfp8_operand(gen, N, K, cuda_device)
        _check(gemm, timed_run, x, xs, w, ws, f"{T}x{N}x{K}")


def test_padded_scales_strided_rows_and_dtypes(gemm, cuda_device, timed_run) -> None:
    """Scale tensors larger than [rows, K / 32], data rows inside wider rows, and the float8 dtypes of the same bytes
    give the same result."""
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(12)
    T, N, K = 700, 520, 1536
    xb, xs = mxfp8_operand(gen, T, K + 256, cuda_device, pad_rows=5, pad_cols=7)
    wb, ws = mxfp8_operand(gen, N, K + 128, cuda_device, pad_rows=1, pad_cols=3)
    x, w = xb[:, :K], wb[:, :K]
    out = _check(gemm, timed_run, x, xs, w, ws, "padded")
    if hasattr(torch, "float8_e8m0fnu"):
        out8 = torch.empty_like(out)
        gemm.mxfp8_fprop(w.view(torch.float8_e4m3fn), ws.view(torch.float8_e8m0fnu), x.view(torch.float8_e4m3fn),
                         xs.view(torch.float8_e8m0fnu), out8)
        assert torch.equal(out8.view(torch.int16), out.view(torch.int16))


def test_repeated_calls_are_identical(gemm, cuda_device) -> None:
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(13)
    x, xs = mxfp8_operand(gen, 3000, 2048, cuda_device)
    w, ws = mxfp8_operand(gen, 1536, 2048, cuda_device)
    outs = [torch.empty(3000, 1536, dtype=BF16, device=cuda_device) for _ in range(3)]
    for out in outs:
        gemm.mxfp8_fprop(w, ws, x, xs, out)
    assert all(torch.equal(o.view(torch.int16), outs[0].view(torch.int16)) for o in outs[1:])


def test_zero_tokens(gemm, cuda_device) -> None:
    w = torch.zeros(256, 512, dtype=torch.uint8, device=cuda_device)
    ws = torch.full((256, 16), 127, dtype=torch.uint8, device=cuda_device)
    x = torch.empty(0, 512, dtype=torch.uint8, device=cuda_device)
    xs = torch.empty(0, 16, dtype=torch.uint8, device=cuda_device)
    out = torch.empty(0, 256, dtype=BF16, device=cuda_device)
    assert gemm.mxfp8_fprop(w, ws, x, xs, out) is out


def test_die_striped_placement(gemm, domain_device, ops_suite, timed_run) -> None:
    no_domains = DieAwareGemm(domain_device, sm_table=torch.zeros(256, dtype=torch.int32, device=domain_device))
    pool = locality.DieStripedPool(domain_device)
    gen = torch.Generator(device=domain_device)
    gen.manual_seed(14)
    shapes = [(5000, 2080, 3072)]
    if ops_suite == "full":
        shapes += [(12288, 10240, 7168), (300, 264, 384)]
    for T, N, K in shapes:
        with pool:
            x, xs = mxfp8_operand(gen, T, K, domain_device)
            w, ws = mxfp8_operand(gen, N, K, domain_device)
        assert locality.stripe_info(x) is not None
        _check(gemm, timed_run, x, xs, w, ws, f"striped {T}x{N}x{K}")
        _check(no_domains, timed_run, x, xs, w, ws, f"striped without domains {T}x{N}x{K}")
