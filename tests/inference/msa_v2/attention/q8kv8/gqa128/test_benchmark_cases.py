"""CPU tests for the TP1 Q8KV8 decode benchmark workload contract."""

from __future__ import annotations

import torch

from benchmarks.inference.msa_v1.decode.cases import FULL_CASES, SEQ_LENGTHS
from benchmarks.inference.msa_v2.attention.q8kv8.gqa128.benchmark import (
    GRAPH_CALLS,
    SPARSE_BLOCK_SIZE,
    _make_page_table,
    _make_slots,
    _make_topk,
    _schedule,
)
from benchmarks.inference.msa_v2.attention.q8kv8.gqa128.cases import (
    DIAGNOSTIC_BATCH_SIZES,
    DIAGNOSTIC_Q_LENGTHS,
    HEAD_DIM,
    HEAD_DIM_V,
    NUM_Q_HEADS,
    TOPK_CAPACITY,
    benchmark_cases,
    logical_work,
    make_seq_lens,
)


def test_formal_cases_are_the_canonical_manifest_with_original_weights() -> None:
    selections = benchmark_cases("formal-full")
    assert tuple(selection.workload for selection in selections) == tuple(
        case for case in FULL_CASES
        if case.batch_size != 8 and case.nominal_seq_len != 1_000
    )
    assert len(selections) == 18
    assert {case.batch_size for case in selections} == {32, 64, 128}
    assert {selection.q_len_per_req for selection in selections} == {8}
    assert sum(selection.production_weight or 0 for selection in selections) == 6_500


def test_diagnostic_grid_is_q8_q16_batch_ladder_without_weights() -> None:
    selections = benchmark_cases("diagnostic")
    assert DIAGNOSTIC_BATCH_SIZES == (1, 2, 4, 8, 16, 32, 64)
    assert len(selections) == 14
    assert {selection.batch_size for selection in selections} == set(
        DIAGNOSTIC_BATCH_SIZES
    )
    assert {selection.q_len_per_req for selection in selections} == set(
        DIAGNOSTIC_Q_LENGTHS
    )
    assert {selection.nominal_seq_len for selection in selections} == {max(SEQ_LENGTHS)}
    assert all(selection.production_weight is None for selection in selections)
    assert len({selection.name for selection in selections}) == len(selections)


def test_sequence_lengths_remain_varlen_with_exact_nominal_mean() -> None:
    for selection in benchmark_cases("formal-smoke") + benchmark_cases("diagnostic"):
        seq_lens = make_seq_lens(selection)
        assert seq_lens.dtype == torch.int32
        assert tuple(seq_lens.shape) == (selection.batch_size,)
        assert int(seq_lens.sum()) == (selection.batch_size * selection.nominal_seq_len)
        assert int(seq_lens.min()) >= selection.q_len_per_req
        if selection.batch_size > 1:
            assert int(seq_lens.min()) < int(seq_lens.max())


def test_logical_work_counts_partial_local_blocks_and_qk_pv_flops() -> None:
    selection = benchmark_cases("diagnostic")[0]
    seq_lens = torch.tensor([17], dtype=torch.int32)
    work = logical_work(selection, seq_lens)
    query_positions = torch.arange(9, 17, dtype=torch.int64)
    expected_selected_tokens = int((query_positions + 1).sum())
    expected_flops = (
        2 * (HEAD_DIM + HEAD_DIM_V) * NUM_Q_HEADS * expected_selected_tokens
    )
    expected_blocks = int(
        torch.div(query_positions, SPARSE_BLOCK_SIZE, rounding_mode="floor")
        .add(1)
        .clamp(max=TOPK_CAPACITY)
        .sum()
    )
    expected_bytes = (
        expected_blocks * SPARSE_BLOCK_SIZE * HEAD_DIM
        + selection.batch_size * selection.q_len_per_req * NUM_Q_HEADS * HEAD_DIM
        + selection.batch_size * selection.q_len_per_req * NUM_Q_HEADS * HEAD_DIM_V * 2
    )
    assert work.selected_blocks == expected_blocks
    assert work.selected_tokens == expected_selected_tokens
    assert work.useful_flops == expected_flops
    assert work.logical_bytes == expected_bytes


def test_benchmark_topk_is_unique_ascending_causal_and_local_last() -> None:
    diagnostic_cases = benchmark_cases("diagnostic")
    for selection in (diagnostic_cases[0], diagnostic_cases[-1]):
        seq_lens = make_seq_lens(selection)
        topk, topk_length, working_set_bytes = _make_topk(selection, seq_lens, 0)
        assert working_set_bytes > 0
        for row in range(topk.shape[1]):
            batch_idx = row // selection.q_len_per_req
            query_idx = row % selection.q_len_per_req
            query_position = (
                int(seq_lens[batch_idx]) - selection.q_len_per_req + query_idx
            )
            local_block = query_position // SPARSE_BLOCK_SIZE
            live = int(topk_length[0, row])
            selected = topk[0, row, :live].tolist()
            assert len(selected) == len(set(selected))
            assert selected[-1] == local_block
            assert all(block < local_block for block in selected[:-1])
            assert selected == sorted(selected)


def test_physical_page_banks_are_one_to_one_disjoint_and_graph_aligned() -> None:
    selection = benchmark_cases("diagnostic")[0]
    seq_lens = make_seq_lens(selection)
    first_table, first_end = _make_page_table(selection, seq_lens, slot=0, page_begin=0)
    second_table, second_end = _make_page_table(
        selection, seq_lens, slot=1, page_begin=first_end
    )
    first_pages = first_table[first_table >= 0]
    second_pages = second_table[second_table >= 0]
    assert int(torch.unique(first_pages).numel()) == int(first_pages.numel())
    assert int(torch.unique(second_pages).numel()) == int(second_pages.numel())
    assert int(first_pages.max()) < int(second_pages.min())
    assert second_end > first_end

    l2_bytes = 1_000_000
    slots, reuse_distance = _make_slots(selection, seq_lens, l2_bytes=l2_bytes)
    schedule = _schedule(len(slots))
    assert all(len(slot_indices) == GRAPH_CALLS for slot_indices in schedule)
    assert reuse_distance > 2 * l2_bytes
    assert len(slots) <= GRAPH_CALLS and GRAPH_CALLS % len(slots) == 0

    multi_graph_schedule = _schedule(2 * GRAPH_CALLS)
    assert len(multi_graph_schedule) == 2
    assert tuple(index for graph in multi_graph_schedule for index in graph) == tuple(
        range(2 * GRAPH_CALLS)
    )
