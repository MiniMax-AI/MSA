"""Q4KV4 eight- and sixteen-query families (verify and MTP windows) against the Q4 oracle.

Every case runs the one- and four-query gate's complete chain: the score
surface against the FP32 page-table oracle, the exact selection of the
kernel's own scores, the selection against the oracle within tolerance, the
FP64 bound on the FP32 oracle and a bitwise identical second run. Requests
whose query count is not a multiple of the eight-query panel leave queries of
their last panel absent, and requests of nine to sixteen queries fill one or
two panels; the absent-panel cases also cover the predicated issue path and
the last chunk of requests spanning several thirty-two-query chunks.
"""

import pytest

from tests.inference.msa_v2.indexer.q4kv4.test_indexer_paged import _run_q4_case
from tests.inference.msa_v2.indexer.q8kv4.test_indexer_paged import (
    _decode_lengths,
    _has_sm100,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required"),
]

_VERIFY_KV_64 = tuple(32769 + 137 * i for i in range(64))


@pytest.mark.parametrize("scale_order", ["split", "natural"])
@pytest.mark.parametrize(
    "q_lens,kv_lens,capacity",
    [
        ((8,), (2049,), 4096),
        ((5, 6, 7, 8, 0), (511, 2049, 9001, 32769, 17), 65536),
        ((8,) * 64, _VERIFY_KV_64, 65536),
        ((8,), (1048576,), 1048576),
        ((8,) * 4, (1000003, 983041, 917519, 786433), 1048576),
        ((5, 6, 7, 8, 0), (2049, 65537, 524291, 999983, 17), 1048576),
        ((8,) * 512, (512,) * 512, 512),
        ((1, 2, 5, 8), (4096, 300, 65536, 20000), 65536),
    ],
)
def test_verify_p8_requests(q_lens, kv_lens, capacity, scale_order):
    """Five to eight queries per request: one panel, absent queries inside it."""
    _run_q4_case(
        q_lens, kv_lens, max_kv_len=capacity, scale_order=scale_order, forced=(1, 9), seed=33
    )


@pytest.mark.parametrize("scale_order", ["split", "natural"])
@pytest.mark.parametrize(
    "q_lens,kv_lens,capacity",
    [
        ((16,), (2049,), 4096),
        ((9, 12, 16, 7, 0), (30000, 20000, 9000, 140, 17), 65536),
        ((16,) * 64, _VERIFY_KV_64, 65536),
        ((16,), (1048576,), 1048576),
        ((16,) * 512, (512,) * 512, 512),
        ((1, 4, 8, 16, 0), (4096, 300, 65536, 20000, 17), 65536),
        ((1, 2, 5, 9, 16), (511, 2049, 9001, 32769, 300), 65536),
    ],
)
def test_verify_p16_requests(q_lens, kv_lens, capacity, scale_order):
    """Nine to sixteen queries per request: two panels, the second absent for shorter requests."""
    _run_q4_case(
        q_lens, kv_lens, max_kv_len=capacity, scale_order=scale_order, forced=(1, 9), seed=33
    )


@pytest.mark.parametrize(
    "batch,q",
    [(64, (1, 2, 3, 5, 8)), (128, 16), (40, (9, 12, 16, 7)), (512, (1, 4))],
    ids=lambda v: str(v).replace(" ", ""),
)
def test_decode_lengths_mixed_q(batch, q):
    """Many requests of mixed q <= 16 over random KV lengths 17..64K."""
    q_lens, kv_lens = _decode_lengths(batch, q, 65536, seed=batch * 7 + 1)
    _run_q4_case(q_lens, kv_lens, max_kv_len=65536, seed=batch)


@pytest.mark.parametrize(
    "q_lens,kv_lens,max_kv_len",
    [
        ((9,), (9001,), 16384),
        ((17,), (9001,), 16384),
        ((25, 33), (2049, 70000), 131072),
        ((31, 33, 65), (4096,) * 3, 4096),
    ],
)
def test_absent_panels(q_lens, kv_lens, max_kv_len):
    """Tasks with two, three and four live panels, and one-panel last chunks of longer requests."""
    _run_q4_case(q_lens, kv_lens, max_kv_len=max_kv_len, forced=(1, 9), seed=5)
