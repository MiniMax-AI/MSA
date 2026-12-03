"""Additional indexer workload selection contracts."""
from datas.inference.cases import load_prefill_benchmark_cases


def test_indexer_prefill_selections():
    cases = load_prefill_benchmark_cases(operator="msa_v2_indexer")
    assert all(case.case.batch_size == 1 and case.case.query_lens[0] % 2 == 0
               and (case.case.prefix_lens[0] + 16) // 16 >= 128
               and case.case.final_kv_lens[0] <= 1048576 for case in cases)
    representative = [case for case in cases if case.is_representative]
    assert len(cases) == 128
    assert len(representative) == 16
    assert sum(case.representative_weight or 0 for case in representative) == 7734
