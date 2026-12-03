"""RMSNorm forward and backward against FP64 references over hidden sizes, row counts, scales and gamma modes."""

from __future__ import annotations

import pytest
import torch

from ops import rmsnorm
from tests.training.ops.rmsnorm.reference import (
    assert_backward_close,
    assert_forward_close,
    backward_reference,
    forward_reference,
    make_inputs,
)

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("bounded_test")]

EPS = 1e-6
HIDDEN_SIZES = (7168, 5000, 8192, 1024, 520, 8)
SMOKE_HIDDEN_SIZES = (7168, 5000)
ROWS = (1, 2, 777, 3000, 4097, 12288)
SMOKE_ROWS = (1, 777, 3000)


@pytest.mark.parametrize("zero_centered_gamma", [True, False], ids=["zero_centered", "plain"])
@pytest.mark.parametrize("hidden", HIDDEN_SIZES)
def test_forward_and_backward_match_fp64(hidden, zero_centered_gamma, cuda_device, ops_suite, timed_run) -> None:
    if ops_suite == "smoke" and hidden not in SMOKE_HIDDEN_SIZES:
        pytest.skip("full suite only")
    workspace = rmsnorm.RMSNormWorkspace(hidden, cuda_device)
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(hidden * 2 + zero_centered_gamma)
    for rows in ROWS if ops_suite == "full" else SMOKE_ROWS:
        if rows * hidden > 12288 * 8192 or (hidden < 1024 and rows > 3000):
            continue
        x, dz, weight = make_inputs(generator, rows, hidden, device=cuda_device)
        z, rstd = timed_run(
            f"rmsnorm_fwd {rows}x{hidden}",
            lambda: rmsnorm.rmsnorm_fwd(x, weight, EPS, zero_centered_gamma, workspace=workspace),
        )
        assert z.shape == x.shape and rstd.shape == (rows,)
        assert_forward_close(z, rstd, *forward_reference(x, weight, EPS, zero_centered_gamma))
        dx, dgamma = timed_run(
            f"rmsnorm_bwd {rows}x{hidden}",
            lambda: rmsnorm.rmsnorm_bwd(dz, x, rstd, weight, zero_centered_gamma, workspace=workspace),
        )
        assert dx.shape == x.shape and dgamma.shape == (hidden,) and dgamma.dtype == torch.bfloat16
        assert_backward_close(dx, dgamma, *backward_reference(dz, x, weight, EPS, zero_centered_gamma))


@pytest.mark.parametrize("kind", ["mixed", "large", "tiny"])
def test_varied_scales_and_zero_rows(kind, cuda_device, timed_run) -> None:
    hidden = 7168
    workspace = rmsnorm.RMSNormWorkspace(hidden, cuda_device)
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(17)
    for zero_centered_gamma in (True, False):
        x, dz, weight = make_inputs(generator, 777, hidden, kind, device=cuda_device)
        z, rstd = timed_run(kind, lambda: rmsnorm.rmsnorm_fwd(x, weight, EPS, zero_centered_gamma, workspace=workspace))
        assert_forward_close(z, rstd, *forward_reference(x, weight, EPS, zero_centered_gamma))
        dx, dgamma = rmsnorm.rmsnorm_bwd(dz, x, rstd, weight, zero_centered_gamma, workspace=workspace)
        assert_backward_close(dx, dgamma, *backward_reference(dz, x, weight, EPS, zero_centered_gamma))


def test_zero_input_and_extreme_weights(cuda_device, timed_run) -> None:
    hidden = 1024
    workspace = rmsnorm.RMSNormWorkspace(hidden, cuda_device)
    x = torch.zeros(5, hidden, dtype=torch.bfloat16, device=cuda_device)
    weight = torch.full((hidden,), 3.0e38, dtype=torch.bfloat16, device=cuda_device)
    z, rstd = timed_run("zeros", lambda: rmsnorm.rmsnorm_fwd(x, weight, 1e-5, workspace=workspace))
    assert not z.view(torch.int16).any(), "zero rows normalize to +0"
    expected = torch.rsqrt(torch.tensor(1e-5, dtype=torch.float64))
    assert ((rstd.double() - expected).abs() / expected).max() <= 1e-6
    dz = torch.ones_like(x)
    unit = torch.ones_like(weight)
    dx, dgamma = rmsnorm.rmsnorm_bwd(dz, x, rstd, unit, workspace=workspace)
    assert not dgamma.view(torch.int16).any()
    assert torch.equal(dx, torch.full_like(dx, rstd[0].item()).to(torch.bfloat16)), "dx = rstd * dz on zero rows"


def test_zero_eps_subnormal_mean_square_and_zero_row(cuda_device, timed_run) -> None:
    """eps = 0: a row of constant 2**-66 (FP32-subnormal mean square) keeps a finite rstd of about 2**66; an all-zero
    row gives rstd = inf and NaN outputs."""
    hidden = 7168
    workspace = rmsnorm.RMSNormWorkspace(hidden, cuda_device)
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(23)
    x, dz, weight = make_inputs(generator, 6, hidden, device=cuda_device)
    x[0] = 2.0**-66
    x[1] = 0
    for zero_centered_gamma in (True, False):
        z, rstd = timed_run("zero eps", lambda: rmsnorm.rmsnorm_fwd(x, weight, 0.0, zero_centered_gamma,
                                                                     workspace=workspace))
        z_ref, rstd_ref = forward_reference(x, weight, 0.0, zero_centered_gamma)
        assert abs(rstd[0].item() / 2.0**66 - 1) <= 1e-4 and torch.isfinite(z[0]).all()
        assert rstd[1].item() == float("inf") and torch.isnan(z[1]).all()
        keep = [0, 2, 3, 4, 5]
        assert_forward_close(z[keep], rstd[keep], z_ref[keep], rstd_ref[keep])
        dx, _ = rmsnorm.rmsnorm_bwd(dz, x, rstd, weight, zero_centered_gamma, workspace=workspace)
        dx_ref, _ = backward_reference(dz, x, weight, 0.0, zero_centered_gamma)
        assert torch.isnan(dx[1]).all() and torch.isfinite(dx[keep]).all()
        assert (dx[keep].double() - dx_ref[keep]).norm() / dx_ref[keep].norm() <= 4e-3


def test_leading_dimensions_flatten_into_rows(cuda_device) -> None:
    hidden = 5000
    workspace = rmsnorm.RMSNormWorkspace(hidden, cuda_device)
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(5)
    x, dz, weight = make_inputs(generator, 6 * 37, hidden, device=cuda_device)
    x3, dz3 = x.view(6, 37, hidden), dz.view(6, 37, hidden)
    z3, rstd3 = rmsnorm.rmsnorm_fwd(x3, weight, EPS, workspace=workspace)
    z2, rstd2 = rmsnorm.rmsnorm_fwd(x, weight, EPS, workspace=workspace)
    assert z3.shape == x3.shape and rstd3.shape == (6, 37)
    assert torch.equal(z3.view(-1, hidden).view(torch.int16), z2.view(torch.int16))
    assert torch.equal(rstd3.view(-1).view(torch.int32), rstd2.view(torch.int32))
    dx3, dgamma3 = rmsnorm.rmsnorm_bwd(dz3, x3, rstd3, weight, workspace=workspace)
    assert dx3.shape == x3.shape
    assert_backward_close(dx3, dgamma3, *backward_reference(dz3, x3, weight, EPS, False))


def test_empty_input(cuda_device) -> None:
    workspace = rmsnorm.RMSNormWorkspace(1024, cuda_device)
    x = torch.empty(0, 1024, dtype=torch.bfloat16, device=cuda_device)
    weight = torch.ones(1024, dtype=torch.bfloat16, device=cuda_device)
    z, rstd = rmsnorm.rmsnorm_fwd(x, weight, EPS, workspace=workspace)
    assert z.shape == (0, 1024) and rstd.shape == (0,)
    dx, dgamma = rmsnorm.rmsnorm_bwd(x, x, rstd, weight, workspace=workspace)
    assert dx.shape == (0, 1024) and not dgamma.view(torch.int16).any()
