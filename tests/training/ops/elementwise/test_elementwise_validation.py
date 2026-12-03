"""Elementwise argument validation: unsupported casts, dtypes, shapes, layouts, alignment, devices and outputs."""

from __future__ import annotations

import pytest
import torch

from ops import elementwise

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("bounded_test")]


@pytest.fixture(scope="module")
def workspace(cuda_device):
    return elementwise.DieQueueWorkspace(cuda_device)


def _misaligned(numel, dtype, device):
    return torch.empty(numel + 1, dtype=dtype, device=device)[1:]


def test_cast_rejections(workspace, cuda_device) -> None:
    x = torch.randn(64, device=cuda_device).to(torch.bfloat16)
    for src, dst in ((torch.bfloat16, torch.bfloat16), (torch.float32, torch.bfloat16), (torch.bfloat16, torch.float16),
                     (torch.float8_e5m2, torch.bfloat16)):
        with pytest.raises(ValueError, match="unsupported cast"):
            elementwise.widening_cast(x.to(src), dst, workspace=workspace)
    with pytest.raises(ValueError, match="multiple of 16 elements"):
        elementwise.widening_cast(x[:40], torch.float32, workspace=workspace)
    with pytest.raises(ValueError, match="must be contiguous"):
        elementwise.widening_cast(x.view(8, 8).t(), torch.float32, workspace=workspace)
    with pytest.raises(ValueError, match="16-byte aligned"):
        elementwise.widening_cast(_misaligned(64, torch.bfloat16, cuda_device), torch.float32, workspace=workspace)
    with pytest.raises(ValueError, match="is on cpu"):
        elementwise.widening_cast(x.cpu(), torch.float32, workspace=workspace)
    with pytest.raises(TypeError, match="out must be torch.float32"):
        elementwise.widening_cast(x, torch.float32, out=torch.empty_like(x), workspace=workspace)
    with pytest.raises(ValueError, match="out has shape"):
        elementwise.widening_cast(x, torch.float32, out=torch.empty(32, device=cuda_device), workspace=workspace)
    with pytest.raises(TypeError, match="workspace must be a DieQueueWorkspace"):
        elementwise.widening_cast(x, torch.float32, workspace=None)


def test_residual_add_rejections(workspace, cuda_device) -> None:
    a = torch.randn(64, device=cuda_device).to(torch.bfloat16)
    with pytest.raises(ValueError, match="b has shape"):
        elementwise.residual_add(a, a.view(8, 8), workspace=workspace)
    with pytest.raises(TypeError, match="c must be torch.bfloat16"):
        elementwise.residual_add(a, a, a.float(), workspace=workspace)
    with pytest.raises(ValueError, match="16-byte aligned"):
        elementwise.residual_add(a, _misaligned(64, torch.bfloat16, cuda_device), workspace=workspace)
    with pytest.raises(ValueError, match="multiple of 16 elements"):
        elementwise.residual_add(a[:8], a[8:16], workspace=workspace)


def test_nvfp4_dequant_rejections(workspace, cuda_device) -> None:
    data = torch.zeros(4, 512, dtype=torch.uint8, device=cuda_device)
    scales = torch.zeros(4, 64, dtype=torch.uint8, device=cuda_device)
    amax = torch.ones(1, device=cuda_device)
    with pytest.raises(TypeError, match="data must be a 2-D uint8 tensor"):
        elementwise.nvfp4_dequant_rows(data.view(-1), scales, amax, workspace=workspace)
    with pytest.raises(ValueError, match="multiple of 16"):
        elementwise.nvfp4_dequant_rows(data[:, :12], scales, amax, workspace=workspace)
    with pytest.raises(ValueError, match="scales must be a contiguous"):
        elementwise.nvfp4_dequant_rows(data, scales[:3], amax, workspace=workspace)
    with pytest.raises(ValueError, match="scales must be a contiguous"):
        elementwise.nvfp4_dequant_rows(data, scales[:, :32], amax, workspace=workspace)
    with pytest.raises(TypeError, match="scales must be a uint8 or float8_e4m3fn tensor"):
        elementwise.nvfp4_dequant_rows(data, scales.to(torch.int8), amax, workspace=workspace)
    with pytest.raises(TypeError, match="amax must be an FP32 tensor with one element"):
        elementwise.nvfp4_dequant_rows(data, scales, torch.ones(2, device=cuda_device), workspace=workspace)
    with pytest.raises(ValueError, match="e4m3_max must be one of"):
        elementwise.nvfp4_dequant_rows(data, scales, amax, e4m3_max=240, workspace=workspace)
    with pytest.raises(ValueError, match="row_scale must be a contiguous tensor of shape"):
        elementwise.nvfp4_dequant_rows(data, scales, amax, row_scale=torch.ones(3, device=cuda_device),
                                       workspace=workspace)
    with pytest.raises(TypeError, match="row_scale must be an FP32 tensor"):
        elementwise.nvfp4_dequant_rows(data, scales, amax, row_scale=torch.ones(4, device=cuda_device).double(),
                                       workspace=workspace)
    with pytest.raises(ValueError, match="data must be contiguous with 16-byte aligned storage"):
        elementwise.nvfp4_dequant_rows(_misaligned(4 * 512, torch.uint8, cuda_device).view(4, 512), scales, amax,
                                       workspace=workspace)
    with pytest.raises(ValueError, match="out has shape"):
        elementwise.nvfp4_dequant_rows(data, scales, amax, out=torch.empty(4, 512, dtype=torch.bfloat16,
                                                                           device=cuda_device), workspace=workspace)
