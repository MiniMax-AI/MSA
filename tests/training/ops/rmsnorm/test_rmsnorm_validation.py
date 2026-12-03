"""RMSNorm argument validation: unsupported hidden sizes, dtypes, layouts, alignment, devices and workspaces."""

from __future__ import annotations

import pytest
import torch

from ops import rmsnorm

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("bounded_test")]


@pytest.mark.parametrize("hidden", [0, 4, 12, 8200, 16384])
def test_rejects_unsupported_hidden_sizes(hidden, cuda_device) -> None:
    with pytest.raises(ValueError, match="hidden_size must be a multiple of 8"):
        rmsnorm.RMSNormWorkspace(hidden, cuda_device)
    with pytest.raises(ValueError, match="hidden_size must be a multiple of 8"):
        rmsnorm.RMSNorm(hidden, device=cuda_device)
    with pytest.raises(TypeError):
        rmsnorm.RMSNormWorkspace(1024.0, cuda_device)


def test_rejects_invalid_tensors(cuda_device) -> None:
    hidden = 1024
    workspace = rmsnorm.RMSNormWorkspace(hidden, cuda_device)
    x = torch.randn(8, hidden, device=cuda_device).to(torch.bfloat16)
    weight = torch.ones(hidden, dtype=torch.bfloat16, device=cuda_device)

    with pytest.raises(TypeError, match="x must be BF16"):
        rmsnorm.rmsnorm_fwd(x.float(), weight, 1e-6, workspace=workspace)
    with pytest.raises(TypeError, match="weight must be BF16"):
        rmsnorm.rmsnorm_fwd(x, weight.float(), 1e-6, workspace=workspace)
    with pytest.raises(ValueError, match=r"x must have shape \[\.\.\., 1024\]"):
        rmsnorm.rmsnorm_fwd(x[:, :512], weight, 1e-6, workspace=workspace)
    with pytest.raises(ValueError, match="for hidden size 1024, the weight has 512"):
        rmsnorm.rmsnorm_fwd(x, weight[:512], 1e-6, workspace=workspace)
    with pytest.raises(ValueError, match="weight must be 1-D"):
        rmsnorm.rmsnorm_fwd(x, weight.view(2, 512).view(1, 1024), 1e-6, workspace=workspace)
    with pytest.raises(ValueError, match="x must be contiguous"):
        rmsnorm.rmsnorm_fwd(torch.randn(hidden, 8, device=cuda_device).to(torch.bfloat16).t(), weight, 1e-6,
                            workspace=workspace)
    misaligned = torch.empty(8 * hidden + 1, dtype=torch.bfloat16, device=cuda_device)[1:].view(8, hidden)
    with pytest.raises(ValueError, match="x must have 16-byte aligned storage"):
        rmsnorm.rmsnorm_fwd(misaligned, weight, 1e-6, workspace=workspace)
    with pytest.raises(ValueError, match="is on cpu"):
        rmsnorm.rmsnorm_fwd(x.cpu(), weight, 1e-6, workspace=workspace)
    with pytest.raises(TypeError, match="workspace must be an RMSNormWorkspace"):
        rmsnorm.rmsnorm_fwd(x, weight, 1e-6, workspace=object())

    z, rstd = rmsnorm.rmsnorm_fwd(x, weight, 1e-6, workspace=workspace)
    with pytest.raises(ValueError, match="dz has shape"):
        rmsnorm.rmsnorm_bwd(z[:4], x, rstd, weight, workspace=workspace)
    with pytest.raises(ValueError, match="rstd must be a contiguous FP32 tensor"):
        rmsnorm.rmsnorm_bwd(z, x, rstd[:4], weight, workspace=workspace)
    with pytest.raises(ValueError, match="rstd must be a contiguous FP32 tensor"):
        rmsnorm.rmsnorm_bwd(z, x, rstd.double(), weight, workspace=workspace)
    with pytest.raises(TypeError, match="dz must be BF16"):
        rmsnorm.rmsnorm_bwd(z.float(), x, rstd, weight, workspace=workspace)
    for bad in (1, "yes", None):
        with pytest.raises(TypeError, match="deterministic must be a bool"):
            rmsnorm.rmsnorm_bwd(z, x, rstd, weight, workspace=workspace, deterministic=bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="deterministic must be a bool"):
            rmsnorm.rmsnorm(x, weight, 1e-6, workspace=workspace, deterministic=bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="deterministic must be a bool"):
            rmsnorm.RMSNorm(hidden, device=cuda_device, deterministic=bad)  # type: ignore[arg-type]


def test_rejects_other_architectures(cuda_device, monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    with pytest.raises(RuntimeError, match="require SM100 or SM103"):
        rmsnorm.RMSNormWorkspace(1024, cuda_device)
