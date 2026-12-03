"""Deterministic benchmark cases for inference prefill."""

from __future__ import annotations

from dataclasses import dataclass

from datas.inference.cases import (
    InferencePrefillBenchmarkCase,
    InferencePrefillCase,
    load_prefill_benchmark_cases,
    load_prefill_cases,
)

TOPK_CAPACITY = 128
BLOCK_SIZE = 16
PREFILL_QHEADS = 128
HEAD_DIM = 256
HEAD_DIM_V = 192


@dataclass(frozen=True)
class PrefillBenchCase:
    shape: InferencePrefillCase
    tags: tuple[str, ...] = ()
    representative_weight: int | None = None
    stratum: str | None = None

    @property
    def name(self) -> str:
        return self.shape.case_id

    @property
    def batch(self) -> int:
        return self.shape.batch_size

    @property
    def query_lens(self) -> tuple[int, ...]:
        return self.shape.query_lens

    @property
    def prefix_lens(self) -> tuple[int, ...]:
        return self.shape.prefix_lens

    @property
    def final_kv_lens(self) -> tuple[int, ...]:
        return self.shape.final_kv_lens

    @property
    def total_q(self) -> int:
        return self.shape.total_q

    @property
    def total_k(self) -> int:
        return sum(self.final_kv_lens)

    @property
    def seed(self) -> int:
        return self.shape.seed

    @property
    def selected_tokens(self) -> int:
        total = 0
        for query_len, prefix_len in zip(
            self.query_lens, self.prefix_lens, strict=True
        ):
            for query_idx in range(query_len):
                position = prefix_len + query_idx
                local_block, local_offset = divmod(position, BLOCK_SIZE)
                valid_blocks = min(TOPK_CAPACITY, local_block + 1)
                total += (valid_blocks - 1) * BLOCK_SIZE + local_offset + 1
        return total

    @property
    def useful_flops(self) -> int:
        return (
            2
            * (HEAD_DIM + HEAD_DIM_V)
            * PREFILL_QHEADS
            * self.selected_tokens
        )


def _from_selection(selection: InferencePrefillBenchmarkCase) -> PrefillBenchCase:
    return PrefillBenchCase(
        selection.case,
        selection.tags,
        selection.representative_weight,
        selection.stratum,
    )


def prefill_cases(suite: str) -> list[PrefillBenchCase]:
    if suite not in {"smoke", "full"}:
        raise ValueError("suite must be 'smoke' or 'full'")
    cases = [_from_selection(item) for item in load_prefill_benchmark_cases()]
    if suite == "smoke":
        cases = [case for case in cases if "batch_anchor" in case.tags]
    return cases


def prefill_warmup_case() -> PrefillBenchCase:
    return PrefillBenchCase(
        min(
            load_prefill_cases(),
            key=lambda case: (case.total_q * case.max_final_kv, case.case_id),
        )
    )
