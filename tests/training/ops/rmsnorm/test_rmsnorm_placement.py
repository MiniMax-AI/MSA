"""RMSNorm on die-striped memory: per-domain row queues give the same rows the same values as one queue, with and
without domain information, also for row ranges that start inside a stripe."""

from __future__ import annotations

import pytest
import torch

from ops import rmsnorm
from ops.common import die_queue, locality
from tests.training.ops.rmsnorm.reference import assert_backward_close, backward_reference, make_inputs

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("bounded_test")]

EPS = 1e-6


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)


@pytest.mark.parametrize("rows", [1, 777, 12288])
def test_striped_rows_match_ordinary_memory(rows, domain_device, ops_suite, timed_run) -> None:
    if ops_suite == "smoke" and rows > 777:
        pytest.skip("full suite only")
    hidden = 7168
    generator = torch.Generator(device=domain_device)
    generator.manual_seed(rows)
    x, dz, weight = make_inputs(generator, rows + 300, hidden, device=domain_device)
    pool = locality.DieStripedPool(domain_device)
    with pool:
        x_striped, dz_striped = x.clone(), dz.clone()
    # Start 300 rows into the allocation: the first row lies inside a stripe, not at its start.
    x, dz = x[300:], dz[300:]
    x_striped, dz_striped = x_striped[300:], dz_striped[300:]
    assert die_queue.plan_row_queues(x_striped).striped and not die_queue.plan_row_queues(x).striped

    workspace = rmsnorm.RMSNormWorkspace(hidden, domain_device)
    no_domains = rmsnorm.RMSNormWorkspace(
        hidden, domain_device, sm_table=torch.zeros(die_queue.SM_TABLE_SIZE, dtype=torch.int32, device=domain_device)
    )
    z, rstd = rmsnorm.rmsnorm_fwd(x, weight, EPS, True, workspace=workspace)
    dx, _ = rmsnorm.rmsnorm_bwd(dz, x, rstd, weight, True, workspace=workspace)
    for name, ws in (("domain-aware", workspace), ("no domain information", no_domains)):
        zs, rstds = timed_run(f"striped forward ({name})",
                              lambda: rmsnorm.rmsnorm_fwd(x_striped, weight, EPS, True, workspace=ws))
        dxs, dgammas = timed_run(f"striped backward ({name})",
                                 lambda: rmsnorm.rmsnorm_bwd(dz_striped, x_striped, rstds, weight, True, workspace=ws))
        assert torch.equal(_bits(zs), _bits(z)) and torch.equal(_bits(rstds), _bits(rstd)), name
        assert torch.equal(_bits(dxs), _bits(dx)), name
        assert_backward_close(dxs, dgammas, *backward_reference(dz, x, weight, EPS, True))
    pool.close()
