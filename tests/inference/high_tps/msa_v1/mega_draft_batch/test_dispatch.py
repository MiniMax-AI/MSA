"""Host-only checks of the multi-request draft backbone's kernel selection."""

import pytest

from inference.high_tps.msa_v1.mega_draft_batch import KERNELS, select_kernel
from inference.high_tps.msa_v1.mega_draft_batch.interface import CAPACITY


@pytest.mark.parametrize("requests", range(1, 33))
def test_every_request_count(requests):
    kernel = select_kernel(requests)
    want = "b1" if requests == 1 else "b2_4" if requests <= 4 else "b5_16" if requests <= 16 else "b17_32"
    assert kernel == want and kernel in KERNELS
    assert requests <= CAPACITY[kernel]


@pytest.mark.parametrize("bad", [0, 33, -1, 1.0, True, "1", None])
def test_rejects_other_counts(bad):
    with pytest.raises(ValueError):
        select_kernel(bad)
