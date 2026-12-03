"""Host-only checks of the mega MoE kernel selection over every DP2 request layout."""

import pytest

from inference.high_tps.msa_v1.mega_moe.dispatch import (
    ALL_KERNELS,
    CAPACITY,
    KERNELS,
    LOCALITY_VARIANTS,
    MAX_GROUP_REQUESTS,
    fits,
    select_kernel,
)

# Per-group and total request limits of each kernel's native API.
LIMITS = {"b3_4": (4, 6), "b5_16": (16, 32), "b17_64": (32, 64)}


def expected(requests0, requests1):
    total, largest, smallest = requests0 + requests1, max(requests0, requests1), min(requests0, requests1)
    if total == 1:
        return "b1"
    if requests0 == requests1 == 1:
        return "b2"
    if smallest == 0 or largest > MAX_GROUP_REQUESTS:
        return None
    if total <= 4:
        return "b3_4"
    if total <= 16:
        return "b5_16"
    return "b17_64"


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
    if kernel in LIMITS:
        group, total = LIMITS[kernel]
        assert 1 <= min(requests) and max(requests) <= group and sum(requests) <= total
    # The kernel of 3 or 4 requests serves no other call; the kernel of 17 to 64 requests never serves 16
    # or fewer.
    assert kernel != "b3_4" or 3 <= sum(requests) <= 4
    assert kernel != "b17_64" or sum(requests) >= 17
    # Locality domains replace only the kernel of 17 to 64 requests, by its variant of the same capacity.
    variant = select_kernel(*requests, locality_domains=True)
    assert variant == LOCALITY_VARIANTS.get(kernel, kernel)
    assert CAPACITY[variant] == CAPACITY[kernel]
    assert fits(kernel, *requests) and fits(variant, *requests)


def test_layouts_are_symmetric():
    for requests0, requests1 in LAYOUTS:
        try:
            forward = select_kernel(requests0, requests1)
        except ValueError:
            with pytest.raises(ValueError):
                select_kernel(requests1, requests0)
            continue
        assert select_kernel(requests1, requests0) == forward


@pytest.mark.parametrize("bad", [(-1, 1), (1.0, 1), (True, 1), ("1", 1), (1, None)])
def test_rejects_non_integer_counts(bad):
    with pytest.raises(ValueError):
        select_kernel(*bad)


def test_kernel_names():
    assert len(set(ALL_KERNELS)) == len(ALL_KERNELS) == len(KERNELS) + len(LOCALITY_VARIANTS)
    assert set(CAPACITY) == set(ALL_KERNELS)
    assert set(LOCALITY_VARIANTS) <= set(KERNELS)


@pytest.mark.parametrize("requests", [(9, 8), (16, 1), (1, 16), (16, 16)])
def test_explicit_locality_kernel_fits_layouts_of_its_default_kernel(requests):
    assert select_kernel(*requests) == "b17_64"
    assert fits("b17_64_ld", *requests)
