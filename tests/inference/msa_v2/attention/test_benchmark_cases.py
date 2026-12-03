"""Unit tests for the inference attention benchmark case generators (CPU)."""

from __future__ import annotations

from benchmarks.inference.msa_v2.attention.cases import (
    prefill_cases,
)


def test_prefill_uses_shared_real_selection() -> None:
    full = prefill_cases("full")
    smoke = prefill_cases("smoke")
    representative = [case for case in full if "representative" in case.tags]
    assert len(full) == 128
    assert len(smoke) == 18
    assert {case.batch for case in smoke} == set(range(1, 19))
    assert len(representative) == 66
    assert sum(case.representative_weight or 0 for case in representative) == 14_805
    assert all(case.useful_flops >= 0 for case in full)


def test_sink_local_reference_vector_and_request_reset() -> None:
    import hashlib

    import numpy as np

    from benchmarks.sparse_indices import SEED_STRIDE, inference_topk

    seed = 20261062
    ids, counts = inference_topk([8, 0, 3], [61105, 128, 33], seed)
    assert hashlib.sha256(ids[:8].tobytes()).hexdigest() == (
        "d02fce6d3297274cb390b73eb4a35f802828a92c0f6770be1885312d0efc23bf"
    )
    assert np.all(counts[:8] == 128)
    tail, lengths = inference_topk([3], [33], seed + 2 * SEED_STRIDE)
    np.testing.assert_array_equal(ids[8:], tail)
    np.testing.assert_array_equal(counts[8:], lengths)
    assert counts[-3:].tolist() == [2, 2, 3]
    assert ids[-1, :3].tolist() == [0, 1, 2]
    assert np.all(ids[-1, 3:] == -1)


def test_cp_sampler_advances_across_skipped_positions() -> None:
    from types import SimpleNamespace

    import numpy as np

    from benchmarks.sparse_indices import inference_topk, training_topk

    fragments = [
        SimpleNamespace(document_id=0, local_begin=2045, local_end=2065),
        SimpleNamespace(document_id=0, local_begin=2100, local_end=2108),
        SimpleNamespace(document_id=1, local_begin=0, local_end=9),
    ]
    case = SimpleNamespace(fragments=fragments, sparse_spec=SimpleNamespace(block_size=16))
    ids, counts = training_topk(case, seed=123)
    all_ids, all_counts = inference_topk([2108, 9], [2108, 9], seed=123)
    positions = np.r_[2045:2065, 2100:2117]
    np.testing.assert_array_equal(ids, all_ids[positions])
    np.testing.assert_array_equal(counts, all_counts[positions])
