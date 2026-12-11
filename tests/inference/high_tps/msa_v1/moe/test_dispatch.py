"""Host-only checks of the non-mega MoE kernel selection over every DP2 request layout."""

import pytest

from inference.high_tps.msa_v1.moe.dispatch import (
    CAPACITY,
    KERNELS,
    MAX_GROUP_REQUESTS,
    MAX_REQUESTS,
    MIN_MULTI_REQUESTS,
    fits,
    select_kernel,
)


def expected(requests0, requests1):
    total, largest, smallest = requests0 + requests1, max(requests0, requests1), min(requests0, requests1)
    if total == 1:
        return "b1"
    if total < MIN_MULTI_REQUESTS or smallest == 0 or largest > MAX_GROUP_REQUESTS or total > MAX_REQUESTS:
        return None
    if largest <= 16:
        return "b7_16" if total <= 16 else "b17_32"
    return "b64" if total == 64 else "b33_63"


LAYOUTS = [(a, b) for a in range(MAX_GROUP_REQUESTS + 2) for b in range(MAX_GROUP_REQUESTS + 2)]


@pytest.mark.parametrize("requests", LAYOUTS)
def test_every_layout(requests):
    want = expected(*requests)
    if want is None:
        with pytest.raises(ValueError):
            select_kernel(*requests)
        return
    kernel = select_kernel(*requests)
    assert kernel == want
    assert kernel in KERNELS
    assert fits(kernel, *requests)
    group, total = CAPACITY[kernel]
    assert max(requests) <= group and sum(requests) <= total
    assert kernel == "b1" or min(requests) >= 1 and sum(requests) >= MIN_MULTI_REQUESTS


@pytest.mark.parametrize("requests", [(1, 1), (2, 1), (1, 2), (3, 3), (2, 4), (5, 1), (1, 5)])
def test_two_to_six_requests_are_rejected(requests):
    with pytest.raises(ValueError, match="1 or 7 to 64"):
        select_kernel(*requests)
    assert not any(fits(kernel, *requests) for kernel in KERNELS)


def test_layouts_are_symmetric():
    for requests0, requests1 in LAYOUTS:
        try:
            forward = select_kernel(requests0, requests1)
        except ValueError:
            with pytest.raises(ValueError):
                select_kernel(requests1, requests0)
            continue
        assert select_kernel(requests1, requests0) == forward


@pytest.mark.parametrize("requests", [(16, 17), (1, 32), (31, 32), (17, 1)])
def test_explicit_64_request_kernel_serves_33_to_64(requests):
    assert select_kernel(*requests) == "b33_63"
    assert fits("b64", *requests)


@pytest.mark.parametrize("bad", [(-1, 1), (1.0, 1), (True, 1), ("1", 1), (1, None)])
def test_rejects_non_integer_counts(bad):
    with pytest.raises(ValueError):
        select_kernel(*bad)
