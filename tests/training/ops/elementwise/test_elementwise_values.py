"""Elementwise results bitwise against the PyTorch expressions they replace: widening casts, BF16 residual adds and
NVFP4 row dequantization, over sizes, special values and scale ranges."""

from __future__ import annotations

import pytest
import torch

from ops import elementwise
from tests.training.ops.elementwise.reference import (
    nvfp4_dequant_reference,
    random_nvfp4,
    same_bits,
    same_bits_or_both_nan,
)

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("bounded_test")]

SIZES = [(16,), (3, 4096), (777, 7168), (5, 1000, 16), (12288, 7168)]
SMOKE_SIZES = [(16,), (3, 4096), (777, 7168)]
SPECIALS = (float("inf"), float("-inf"), float("nan"), -0.0, 0.0, 3.3e38, -3.3e38, 1e-40, -1e-40)


@pytest.fixture(scope="module")
def workspace(cuda_device):
    return elementwise.DieQueueWorkspace(cuda_device)


def _sizes(ops_suite):
    return SIZES if ops_suite == "full" else SMOKE_SIZES


def test_e4m3_to_bf16_every_code_and_random(workspace, cuda_device, ops_suite, timed_run) -> None:
    codes = torch.arange(256, dtype=torch.int32, device=cuda_device).to(torch.uint8).repeat(3).view(torch.float8_e4m3fn)
    got = timed_run("e4m3 codes", lambda: elementwise.widening_cast(codes, torch.bfloat16, workspace=workspace))
    assert same_bits_or_both_nan(got, codes.to(torch.bfloat16))
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(1)
    for shape in _sizes(ops_suite):
        for scale in (3.0, 1e-3, 300.0):
            x = (torch.randn(shape, device=cuda_device, generator=generator) * scale).to(torch.float8_e4m3fn)
            got = timed_run(f"e4m3 {shape}", lambda: elementwise.widening_cast(x, torch.bfloat16, workspace=workspace))
            assert got.shape == x.shape and same_bits_or_both_nan(got, x.to(torch.bfloat16)), (shape, scale)


def test_bf16_to_fp32_with_special_values(workspace, cuda_device, ops_suite, timed_run) -> None:
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(2)
    for shape in _sizes(ops_suite):
        x = (torch.randn(shape, device=cuda_device, generator=generator) * 7).to(torch.bfloat16)
        flat = x.view(-1)
        flat[: len(SPECIALS)] = torch.tensor(SPECIALS, device=cuda_device)[: flat.numel()].to(torch.bfloat16)
        got = timed_run(f"bf16 {shape}", lambda: elementwise.widening_cast(x, torch.float32, workspace=workspace))
        assert same_bits_or_both_nan(got, x.float()), shape


@pytest.mark.parametrize("operands", [2, 3])
def test_residual_add_matches_torch_roundings(operands, workspace, cuda_device, ops_suite, timed_run) -> None:
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(operands)
    for shape in _sizes(ops_suite):
        for scale in (2.0, 1e-30, 1e30):
            tensors = [(torch.randn(shape, device=cuda_device, generator=generator) * scale).to(torch.bfloat16)
                       for _ in range(operands)]
            tensors[0].view(-1)[:4] = torch.tensor([float("inf"), 3.0e38, -0.0, float("nan")], device=cuda_device)
            tensors[1].view(-1)[:4] = torch.tensor([float("-inf"), 3.0e38, -0.0, 1.0], device=cuda_device)
            got = timed_run(f"add {shape}", lambda: elementwise.residual_add(*tensors, workspace=workspace))
            expected = tensors[0] + tensors[1]
            if operands == 3:
                expected = expected + tensors[2]
            assert same_bits_or_both_nan(got, expected), (shape, scale)


@pytest.mark.parametrize("e4m3_max", [448, 256])
def test_nvfp4_dequant_matches_reference(e4m3_max, workspace, cuda_device, ops_suite, timed_run) -> None:
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(e4m3_max)
    shapes = [(1, 16), (5, 7168), (2900, 7168), (6000, 5120), (3, 48)]
    if ops_suite == "full":
        shapes.append((12288, 7168))
    for rows, hidden in shapes:
        data, scales, amax, row_scale = random_nvfp4(generator, rows, hidden, e4m3_max, padded_rows=3)
        # zero, NaN and negative-zero scales
        scales.view(-1)[:3] = torch.tensor([0, 0x7F, 0x80], dtype=torch.uint8, device=cuda_device)
        for rs in (None, row_scale):
            got = timed_run(f"dequant {rows}x{hidden}", lambda: elementwise.nvfp4_dequant_rows(
                data, scales, amax, e4m3_max=e4m3_max, row_scale=rs, workspace=workspace))
            expected = nvfp4_dequant_reference(data, scales, amax, e4m3_max, rs)
            assert got.shape == (rows, hidden) and got.dtype == torch.bfloat16
            assert same_bits_or_both_nan(got, expected), (rows, hidden, rs is not None)
    # e4m3 scales given as float8_e4m3fn and an amax of zero
    data, scales, amax, _ = random_nvfp4(generator, 64, 1024, e4m3_max)
    zero = torch.zeros_like(amax)
    got = elementwise.nvfp4_dequant_rows(data, scales.view(torch.float8_e4m3fn), zero, e4m3_max=e4m3_max,
                                         workspace=workspace)
    assert same_bits(got, nvfp4_dequant_reference(data, scales, zero, e4m3_max, None))


def test_outputs_given_by_the_caller(workspace, cuda_device) -> None:
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(5)
    x = (torch.randn(777, 7168, device=cuda_device, generator=generator) * 3).to(torch.float8_e4m3fn)
    out = torch.empty(777, 7168, dtype=torch.bfloat16, device=cuda_device)
    assert elementwise.widening_cast(x, torch.bfloat16, out=out, workspace=workspace) is out
    assert same_bits(out, x.to(torch.bfloat16))
    a, b = [torch.randn(4096, device=cuda_device, generator=generator).to(torch.bfloat16) for _ in range(2)]
    out = torch.empty_like(a)
    assert elementwise.residual_add(a, b, out=out, workspace=workspace) is out and same_bits(out, a + b)
    data, scales, amax, row_scale = random_nvfp4(generator, 300, 2048, 448)
    out = torch.empty(300, 2048, dtype=torch.bfloat16, device=cuda_device)
    result = elementwise.nvfp4_dequant_rows(data, scales, amax, row_scale=row_scale, out=out, workspace=workspace)
    assert result is out and same_bits(out, nvfp4_dequant_reference(data, scales, amax, 448, row_scale))


def test_empty_tensors(workspace, cuda_device) -> None:
    x = torch.empty(0, 7168, dtype=torch.bfloat16, device=cuda_device)
    assert elementwise.widening_cast(x, torch.float32, workspace=workspace).shape == (0, 7168)
    assert elementwise.residual_add(x, x, x, workspace=workspace).shape == (0, 7168)
    data = torch.empty(0, 512, dtype=torch.uint8, device=cuda_device)
    scales = torch.empty(0, 64, dtype=torch.uint8, device=cuda_device)
    amax = torch.ones(1, device=cuda_device)
    assert elementwise.nvfp4_dequant_rows(data, scales, amax, workspace=workspace).shape == (0, 1024)
