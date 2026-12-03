"""Pinned training benchmark manifest for MSA v2."""

from datas.training.cases import DEFAULT_SCENARIO, MSA_V2_SPEC
from benchmarks.training.cases import (
    BENCHMARK_CASE_COUNT,
    MsaBenchmarkCase,
    benchmark_manifest as _benchmark_manifest,
    benchmark_manifest_digest,
)

EXPECTED_BENCHMARK_DIGEST = (
    "06913a83e52d2be02ae2ab87f945a1f890d892836dfda9ea33297af636e4b12b"
)


def benchmark_manifest(
    name: str = DEFAULT_SCENARIO,
    *,
    synthetic: bool = False,
) -> tuple[MsaBenchmarkCase, ...]:
    return _benchmark_manifest(name, MSA_V2_SPEC, synthetic=synthetic)


__all__ = [
    "BENCHMARK_CASE_COUNT",
    "EXPECTED_BENCHMARK_DIGEST",
    "MsaBenchmarkCase",
    "benchmark_manifest",
    "benchmark_manifest_digest",
]
