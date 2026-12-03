"""Shared workload contracts for the additional training package."""
from benchmarks.training.msa_v1.cases import benchmark_manifest as v1_benchmark
from benchmarks.training.msa_v2.cases import benchmark_manifest as v2_benchmark
from datas.training.cases import MSA_V2_SPEC, selected_rank_cases


def test_real_rank_cases_use_twelve_chunks():
    rank_cases = selected_rank_cases("full_gpu", sparse_spec=MSA_V2_SPEC)
    assert len(rank_cases) == 1500
    assert all(len(case.chunk_ids) == 12 for _, case in rank_cases)
    assert all(case.total_q == 12 * 1024 for _, case in rank_cases)


def test_v1_v2_benchmarks_share_real_selection_and_weights() -> None:
    v1 = v1_benchmark()
    v2 = v2_benchmark()
    assert len(v1) == len(v2) == 32
    assert [
        (item.rank_case.case_id, item.rank_case.rank) for item in v1
    ] == [
        (item.rank_case.case_id, item.rank_case.rank) for item in v2
    ]
    assert [item.representative_weight for item in v1] == [
        item.representative_weight for item in v2
    ]
    assert sum(item.representative_weight for item in v1) == 1500
