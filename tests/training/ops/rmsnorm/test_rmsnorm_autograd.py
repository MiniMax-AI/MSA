"""The differentiable entry point and the RMSNorm module: gradients, initialization, workspace ownership."""

from __future__ import annotations

import pytest
import torch

from ops import rmsnorm
from tests.training.ops.rmsnorm.reference import (
    assert_backward_close,
    assert_z_close,
    backward_reference,
    forward_reference,
    make_inputs,
)

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("bounded_test")]


@pytest.mark.parametrize("zero_centered_gamma", [True, False], ids=["zero_centered", "plain"])
def test_module_forward_and_gradients(zero_centered_gamma, cuda_device, timed_run) -> None:
    hidden, eps = 7168, 1e-6
    module = rmsnorm.RMSNorm(hidden, eps=eps, zero_centered_gamma=zero_centered_gamma, device=cuda_device)
    initial = 0.0 if zero_centered_gamma else 1.0
    assert module.weight.dtype == torch.bfloat16 and torch.equal(module.weight, torch.full_like(module.weight, initial))
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(3)
    x, dz, weight = make_inputs(generator, 2 * 777, hidden, device=cuda_device)
    with torch.no_grad():
        module.weight.copy_(weight)
    x = x.view(2, 777, hidden).requires_grad_(True)
    z = timed_run("module forward", lambda: module(x))
    assert_z_close(z.detach(), forward_reference(x.detach(), weight, eps, zero_centered_gamma)[0])
    timed_run("module backward", lambda: z.backward(dz.view_as(z)))
    dx_ref, dgamma_ref = backward_reference(dz.view_as(z), x.detach(), weight, eps, zero_centered_gamma)
    assert x.grad.shape == x.shape and module.weight.grad.shape == (hidden,)
    assert_backward_close(x.grad, module.weight.grad, dx_ref, dgamma_ref)


def test_functional_entry_matches_explicit_forward_and_backward(cuda_device) -> None:
    hidden, eps = 5000, 1e-5
    workspace = rmsnorm.RMSNormWorkspace(hidden, cuda_device)
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(4)
    x, dz, weight = make_inputs(generator, 333, hidden, device=cuda_device)
    xg, wg = x.clone().requires_grad_(True), weight.clone().requires_grad_(True)
    z = rmsnorm.rmsnorm(xg, wg, eps, True, workspace=workspace)
    z.backward(dz)
    z_ref, rstd = rmsnorm.rmsnorm_fwd(x, weight, eps, True, workspace=workspace)
    dx_ref, _ = rmsnorm.rmsnorm_bwd(dz, x, rstd, weight, True, workspace=workspace)
    assert torch.equal(z.detach().view(torch.int16), z_ref.view(torch.int16))
    assert torch.equal(xg.grad.view(torch.int16), dx_ref.view(torch.int16)), "dx is computed row by row"
    assert_backward_close(xg.grad, wg.grad, *backward_reference(dz, x, weight, eps, True))


def test_strided_incoming_gradient_is_accepted(cuda_device) -> None:
    hidden = 1024
    workspace = rmsnorm.RMSNormWorkspace(hidden, cuda_device)
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(6)
    x, _, weight = make_inputs(generator, 64, hidden, device=cuda_device)
    xg = x.clone().requires_grad_(True)
    z = rmsnorm.rmsnorm(xg, weight, 1e-6, workspace=workspace)
    wide = torch.randn(64, 2 * hidden, device=cuda_device, generator=generator).to(torch.bfloat16)
    dz = wide[:, ::2]
    assert not dz.is_contiguous()
    z.backward(dz)
    dx_ref, _ = backward_reference(dz.contiguous(), x, weight, 1e-6, False)
    assert torch.isfinite(xg.grad).all()
    assert (xg.grad.double() - dx_ref).norm() / dx_ref.norm() <= 4e-3


def test_module_owns_a_workspace_on_its_device(cuda_device) -> None:
    module = rmsnorm.RMSNorm(1024, device=cuda_device)
    workspace = module.workspace
    assert isinstance(workspace, rmsnorm.RMSNormWorkspace) and workspace.device == cuda_device
    assert module.workspace is workspace
    meta = rmsnorm.RMSNorm(1024)
    assert meta.weight.device.type == "cpu"
    meta.to(cuda_device)
    assert meta.workspace.device == cuda_device
    x = torch.randn(4, 1024, device=cuda_device).to(torch.bfloat16)
    assert meta(x).shape == x.shape
    assert "1024" in repr(meta)
    det = rmsnorm.RMSNorm(1024, zero_centered_gamma=True, device=cuda_device, deterministic=True)
    assert det.deterministic and "deterministic=True" in repr(det)
    generator = torch.Generator(device=cuda_device)
    generator.manual_seed(12)
    x_in, dz_in, w_in = make_inputs(generator, 1537, 1024, device=cuda_device)
    with torch.no_grad():
        det.weight.copy_(w_in)
    grads = []
    for _ in range(3):
        det.zero_grad(set_to_none=True)
        xi = x_in.clone().requires_grad_(True)
        det(xi).backward(dz_in)
        grads.append((xi.grad.view(torch.int16).clone(), det.weight.grad.view(torch.int16).clone()))
    for dx_bits, dg_bits in grads[1:]:
        assert torch.equal(dx_bits, grads[0][0]) and torch.equal(dg_bits, grads[0][1])
