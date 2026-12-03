"""Independent FP64 references and input builders for the RMSNorm tests (they never call the kernels)."""

from __future__ import annotations

import torch

# z = bf16(g * (rstd * x)): one BF16 rounding (2**-9 relative) on top of FP32 arithmetic and an approximate rsqrt.
Z_RELATIVE = 2.0**-8
Z_ABSOLUTE = 2.0**-126
# rstd: FP32 sum of up to 8192 squares and the hardware reciprocal square root.
RSTD_RELATIVE = 1e-4
# dx / dgamma: BF16 outputs of FP32 sums (rel-L2 of uniform BF16 rounding is about 1.2e-3).
GRAD_REL_L2 = 4e-3
GRAD_ROW_REL_L2 = 1e-2


def make_inputs(generator: torch.Generator, rows: int, hidden: int, kind: str = "randn", device=None):
    """BF16 (x, dz, weight). kind: randn (scale 3), mixed (per-row scales over ~10 decades, a zero row and
    zero columns), large (1e15), tiny (1e-22)."""
    x = torch.randn(rows, hidden, device=device, generator=generator, dtype=torch.float32)
    if kind == "randn":
        x = x * 3
    elif kind == "mixed":
        x = x * torch.exp(torch.randn(rows, 1, device=device, generator=generator) * 4)
        if rows > 2:
            x[1] = 0
            x[2, ::3] = 0
    elif kind == "large":
        x = x * 1e15
    elif kind == "tiny":
        x = x * 1e-22
    else:
        raise ValueError(kind)
    dz = torch.randn(rows, hidden, device=device, generator=generator) * 0.5
    weight = torch.randn(hidden, device=device, generator=generator) * 0.1
    return x.to(torch.bfloat16), dz.to(torch.bfloat16), weight.to(torch.bfloat16)


def forward_reference(x: torch.Tensor, weight: torch.Tensor, eps: float, zero_centered_gamma: bool):
    """(z, rstd) in FP64 over the last dimension."""
    x64 = x.double()
    rstd = torch.rsqrt(x64.square().mean(dim=-1) + eps)
    gamma = weight.double() + (1.0 if zero_centered_gamma else 0.0)
    return x64 * rstd.unsqueeze(-1) * gamma, rstd


def backward_reference(
    dz: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, eps: float, zero_centered_gamma: bool
):
    """(dx, dgamma) in FP64 from the analytic RMSNorm gradient."""
    x64, dz64 = x.double().reshape(-1, x.shape[-1]), dz.double().reshape(-1, x.shape[-1])
    rstd = torch.rsqrt(x64.square().mean(dim=-1, keepdim=True) + eps)
    y = x64 * rstd
    gamma = weight.double() + (1.0 if zero_centered_gamma else 0.0)
    dy = dz64 * gamma
    dx = rstd * (dy - (dy * y).mean(dim=-1, keepdim=True) * y)
    return dx.reshape(x.shape), (dz64 * y).sum(dim=0)


def rel_l2(actual: torch.Tensor, reference: torch.Tensor) -> float:
    norm = reference.norm().item()
    error = (actual.double() - reference).norm().item()
    return error / norm if norm > 0 else error


def row_rel_l2(actual: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    actual = actual.double().reshape(-1, actual.shape[-1])
    reference = reference.reshape(-1, reference.shape[-1])
    return (actual - reference).norm(dim=-1) / reference.norm(dim=-1).clamp_min(1e-300)


def assert_z_close(z: torch.Tensor, z_ref: torch.Tensor) -> None:
    assert torch.isfinite(z).all()
    error = (z.double() - z_ref).abs()
    bound = Z_RELATIVE * z_ref.abs() + Z_ABSOLUTE
    assert (error <= bound).all(), f"z: max excess {(error - bound).max().item():.3e}"


def assert_forward_close(z: torch.Tensor, rstd: torch.Tensor, z_ref: torch.Tensor, rstd_ref: torch.Tensor) -> None:
    assert_z_close(z, z_ref)
    assert torch.isfinite(rstd).all()
    rstd_error = ((rstd.double() - rstd_ref).abs() / rstd_ref).max().item()
    assert rstd_error <= RSTD_RELATIVE, f"rstd relative error {rstd_error:.3e}"


def assert_backward_close(dx, dgamma, dx_ref, dgamma_ref) -> None:
    assert torch.isfinite(dx).all() and torch.isfinite(dgamma).all()
    assert rel_l2(dx, dx_ref) <= GRAD_REL_L2, rel_l2(dx, dx_ref)
    nonzero_rows = dx_ref.reshape(-1, dx_ref.shape[-1]).norm(dim=-1) > 0
    worst_row = row_rel_l2(dx, dx_ref)[nonzero_rows].max().item() if nonzero_rows.any() else 0.0
    assert worst_row <= GRAD_ROW_REL_L2, worst_row
    assert rel_l2(dgamma, dgamma_ref) <= GRAD_REL_L2, rel_l2(dgamma, dgamma_ref)
