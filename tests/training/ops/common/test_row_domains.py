"""row_domains on irregular layouts, against the driver's domain of every row's first byte."""

from __future__ import annotations

import pytest
import torch

from ops.common import locality
from tests.training.ops.common.reference import driver_row_domains, stripe_domain

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("bounded_test")]

MiB = 1 << 20


def _layouts(device: torch.device) -> dict[str, torch.Tensor]:
    """Tensors allocated in the active pool, with row sizes below, across and above the stripe."""
    hidden = torch.empty(3000, 7168, dtype=torch.bfloat16, device=device)
    return {
        "hidden": hidden,
        "hidden_offset_view": hidden[7:, 5:],
        "hidden_transposed": hidden.t(),
        "rows_above_stripe": torch.empty(24, 3 * MiB + 64, dtype=torch.uint8, device=device),
        "vector": torch.empty(600_000, dtype=torch.int64, device=device),
        "single_row": torch.empty(1, 4096, dtype=torch.float32, device=device),
        "odd_rows": torch.empty(777, 3, 1001, dtype=torch.float16, device=device),
    }


@pytest.mark.parametrize("stripe_bytes", [1, locality.DEFAULT_STRIPE_BYTES], ids=["granularity", "default"])
def test_row_domains_match_the_driver(domain_device, timed_run, stripe_bytes) -> None:
    pool = locality.DieStripedPool(domain_device, stripe_bytes=stripe_bytes)
    with pool:
        layouts = _layouts(domain_device)
    for name, tensor in layouts.items():
        runs = timed_run(f"row_domains {name}", lambda: locality.row_domains(tensor))
        assert runs == driver_row_domains(tensor), name
        assert runs[0][0] == 0 and runs[-1][1] == tensor.shape[0], name
        assert all(a[1] == b[0] and a[2] != b[2] for a, b in zip(runs, runs[1:])), name
        info = locality.stripe_info(tensor)
        row_bytes = tensor.stride(0) * tensor.element_size()
        for lo, _, domain in runs:
            assert stripe_domain(info, tensor.data_ptr() + lo * row_bytes) == domain, name
    large = layouts["rows_above_stripe"]
    if pool.stripe_bytes < large.stride(0):
        assert len(locality.row_domains(large)) > 1
    del layouts
    pool.close()


def test_rows_without_placement(domain_device) -> None:
    pool = locality.DieStripedPool(domain_device)
    with pool:
        empty = torch.empty(0, 128, device=domain_device)
        broadcast = torch.empty(1, 4096, device=domain_device).expand(64, 4096)
        striped = torch.empty(64, 4096, device=domain_device)
    assert locality.row_domains(empty) == [(0, 0, None)]
    assert locality.row_domains(broadcast) == [(0, 64, None)]
    assert locality.row_domains(striped)[0][2] in (0, 1)
    ordinary = torch.empty(64, 4096, device=domain_device)
    assert locality.row_domains(ordinary) == [(0, 64, None)]
    del empty, broadcast, striped
    pool.close()
