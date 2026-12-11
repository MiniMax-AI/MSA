"""Host-only checks of the mega dense MLP kernel selection over every DP2 request layout."""

import pytest

from inference.high_tps.msa_v1.mega_dense_mlp.dispatch import CAPACITY, KERNELS, MAX_GROUP_REQUESTS, fits, select_kernel


def expected(requests0, requests1):
    total = requests0 + requests1
    if min(requests0, requests1) == 0 or max(requests0, requests1) > MAX_GROUP_REQUESTS or total > 64:
        return None
    if total == 2:
        return "b2"
    return "b3_4" if total <= 4 else "b5_16" if total <= 16 else "b17_32" if total <= 32 else "b33_64"


LAYOUTS = [(a, b) for a in range(MAX_GROUP_REQUESTS + 2) for b in range(MAX_GROUP_REQUESTS + 2)]


@pytest.mark.parametrize("requests", LAYOUTS)
def test_every_layout(requests):
    want = expected(*requests)
    if want is None:
        with pytest.raises(ValueError):
            select_kernel(*requests)
        return
    kernel = select_kernel(*requests)
    assert kernel == want and kernel in KERNELS
    assert fits(kernel, *requests)
    group, total = CAPACITY[kernel]
    assert max(requests) <= group and sum(requests) <= total
    assert select_kernel(*reversed(requests)) == kernel


@pytest.mark.parametrize("bad", [(-1, 1), (1.0, 1), (True, 1), ("1", 1), (1, None)])
def test_rejects_non_integer_counts(bad):
    with pytest.raises(ValueError):
        select_kernel(*bad)


def test_capacity_holds_only_its_layouts():
    assert fits("b2", 1, 1) and not fits("b2", 1, 2)
    assert fits("b33_64", 1, 32) and not fits("b33_64", 1, 33)
    assert fits("b33_64", 2, 2) and not fits("b3_4", 1, 4)
