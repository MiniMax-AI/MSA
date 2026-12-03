"""Workload selection and logical-work accounting for TP1 Q8KV8 decode."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from benchmarks.inference.msa_v1.decode.cases import (
    DEFAULT_SEED,
    SEQ_LENGTHS,
    DecodeBenchmarkCase,
    benchmark_cases as canonical_benchmark_cases,
    make_seq_lens as make_canonical_seq_lens,
)

FORMAL_CASE_SOURCE = "benchmarks.inference.msa_v1.decode.cases"
DIAGNOSTIC_BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64)
DIAGNOSTIC_Q_LENGTHS = (8, 16)

SPARSE_BLOCK_SIZE = 16
TOPK_CAPACITY = 128
NUM_Q_HEADS = 128
HEAD_DIM = 256
HEAD_DIM_V = 192


@dataclass(frozen=True)
class DecodeBenchmarkSelection:
    """One canonical formal case or an explicitly unweighted diagnostic case."""

    workload: DecodeBenchmarkCase
    category: str
    production_weight: int | None

    @property
    def name(self) -> str:
        prefix = "" if self.category == "formal" else "diagnostic_"
        return f"{prefix}{self.workload.name}"

    @property
    def batch_size(self) -> int:
        return self.workload.batch_size

    @property
    def nominal_seq_len(self) -> int:
        return self.workload.nominal_seq_len

    @property
    def q_len_per_req(self) -> int:
        return self.workload.q_len_per_req

    @property
    def seed(self) -> int:
        return self.workload.seed


@dataclass(frozen=True)
class LogicalWork:
    selected_blocks: int
    selected_tokens: int
    useful_flops: int
    logical_bytes: int


def _formal_cases(suite: str) -> tuple[DecodeBenchmarkSelection, ...]:
    canonical_suite = "smoke" if suite == "formal-smoke" else "full"
    return tuple(
        DecodeBenchmarkSelection(
            workload=case,
            category="formal",
            production_weight=case.weight,
        )
        for case in canonical_benchmark_cases(canonical_suite)
        if case.batch_size != 8 and case.nominal_seq_len != 1_000
    )


def _diagnostic_cases() -> tuple[DecodeBenchmarkSelection, ...]:
    nominal_seq_len = max(SEQ_LENGTHS)
    return tuple(
        DecodeBenchmarkSelection(
            workload=DecodeBenchmarkCase(
                batch_size=batch_size,
                nominal_seq_len=nominal_seq_len,
                q_len_per_req=q_len_per_req,
                seed=DEFAULT_SEED,
                weight=0,
            ),
            category="diagnostic",
            production_weight=None,
        )
        for batch_size in DIAGNOSTIC_BATCH_SIZES
        for q_len_per_req in DIAGNOSTIC_Q_LENGTHS
    )


def benchmark_cases(suite: str) -> tuple[DecodeBenchmarkSelection, ...]:
    """Return formal workloads or the unweighted batch/QLen diagnostic grid."""

    if suite in {"formal-smoke", "formal-full"}:
        return _formal_cases(suite)
    if suite == "diagnostic":
        return _diagnostic_cases()
    raise ValueError("suite must be 'formal-smoke', 'formal-full', or 'diagnostic'")


def make_seq_lens(selection: DecodeBenchmarkSelection) -> torch.Tensor:
    """Use the canonical varlen generator, extending it only to the B=1 anchor."""

    if selection.batch_size == 1:
        return torch.tensor([selection.nominal_seq_len], dtype=torch.int32)
    return make_canonical_seq_lens(selection.workload)


def logical_work(
    selection: DecodeBenchmarkSelection,
    seq_lens: torch.Tensor,
) -> LogicalWork:
    """Count causal sparse QK/PV work using the Jerry MSA convention."""

    query_offsets = torch.arange(selection.q_len_per_req, dtype=torch.int64)
    query_positions = (
        seq_lens.to(torch.int64).reshape(-1, 1)
        - selection.q_len_per_req
        + query_offsets.reshape(1, -1)
    )
    local_blocks = torch.div(
        query_positions,
        SPARSE_BLOCK_SIZE,
        rounding_mode="floor",
    )
    live_blocks = (local_blocks + 1).clamp(max=TOPK_CAPACITY)
    selected_blocks = int(live_blocks.sum())
    selected_tokens = int(
        (
            (live_blocks - 1) * SPARSE_BLOCK_SIZE
            + query_positions.remainder(SPARSE_BLOCK_SIZE)
            + 1
        ).sum()
    )
    total_q = selection.batch_size * selection.q_len_per_req
    useful_flops = 2 * (HEAD_DIM + HEAD_DIM_V) * NUM_Q_HEADS * selected_tokens
    # The local block contributes only its causal prefix to useful FLOPs, but
    # the kernel still reads the complete 16-token unified QK/V block.
    logical_kv_bytes = selected_blocks * SPARSE_BLOCK_SIZE * HEAD_DIM
    logical_q_bytes = total_q * NUM_Q_HEADS * HEAD_DIM
    logical_out_bytes = total_q * NUM_Q_HEADS * HEAD_DIM_V * 2
    return LogicalWork(
        selected_blocks=selected_blocks,
        selected_tokens=selected_tokens,
        useful_flops=useful_flops,
        logical_bytes=logical_kv_bytes + logical_q_bytes + logical_out_bytes,
    )


assert len(DIAGNOSTIC_BATCH_SIZES) * len(DIAGNOSTIC_Q_LENGTHS) == 14


__all__ = [
    "DIAGNOSTIC_BATCH_SIZES",
    "DIAGNOSTIC_Q_LENGTHS",
    "FORMAL_CASE_SOURCE",
    "HEAD_DIM",
    "HEAD_DIM_V",
    "LogicalWork",
    "NUM_Q_HEADS",
    "SPARSE_BLOCK_SIZE",
    "TOPK_CAPACITY",
    "DecodeBenchmarkSelection",
    "benchmark_cases",
    "logical_work",
    "make_seq_lens",
]
