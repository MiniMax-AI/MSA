"""Multi-row TP1 paged decode gates: any query mix, KV length and page stride."""

from __future__ import annotations

import pytest
import torch

from inference.msa_v2.common.device_limits import device_limits
from tests.inference.msa_v2.attention.q8kv8.gqa128.decode_utils import (
    HEAD_DIM,
    HEAD_DIM_V,
    PAGE_SIZE,
    SPARSE_BLOCK_SIZE,
    assert_tp1_decode_close,
    make_tp1_row_inputs,
    tp1_row_reference,
)

pytestmark = pytest.mark.gpu


def _decode_row_metadata(cu_seqlens_q, seq_lens):
    """Per-row request and local-block valid count of a ragged decode plan (device int32).

    Row i of request b sits at the bottom-right causal position ``seq_lens[b] - q_b + i``; ``cu_seqlens_q``
    is the host ``[batch + 1]`` prefix of the per-request query counts.
    """
    cu_q = cu_seqlens_q.to(torch.int64)
    q_lens = cu_q[1:] - cu_q[:-1]
    row_request = torch.repeat_interleave(torch.arange(q_lens.numel(), dtype=torch.int64), q_lens)
    rows_to_end = cu_q[1:][row_request] - torch.arange(int(cu_q[-1]))
    device = seq_lens.device
    row_request = row_request.to(device)
    query_position = seq_lens.to(torch.int64)[row_request] - rows_to_end.to(device)
    row_local_valid = query_position.remainder(SPARSE_BLOCK_SIZE).add(1)
    return row_request.to(torch.int32), row_local_valid.to(torch.int32)


def _require_blackwell() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    device = torch.device("cuda")
    if torch.cuda.get_device_capability(device) not in ((10, 0), (10, 3)):
        pytest.skip("TP1 decode requires SM100 or SM103")
    return device


def _raw_bytes(tensor: torch.Tensor) -> torch.Tensor:
    """Bitwise view, so uninitialized default outputs compare reliably."""

    return tensor.reshape(-1).view(torch.uint8)


# Page pools: canonical pages, padded pages, and a K component view (16-byte
# offset inside wider per-page rows).
_CANONICAL_PAGES = dict(page_stride=PAGE_SIZE * HEAD_DIM, kv_offset=0)
_PADDED_PAGES = dict(page_stride=PAGE_SIZE * HEAD_DIM + 4096, kv_offset=0)
_COMPONENT_PAGES = dict(page_stride=2 * PAGE_SIZE * HEAD_DIM + 48, kv_offset=32)


def _mixed_query_counts(batch_size: int, seed: int) -> list[int]:
    generator = torch.Generator().manual_seed(seed)
    counts = torch.randint(0, 17, (batch_size,), generator=generator).tolist()
    counts[0] = max(counts[0], 1)
    return counts


def _mixed_kv_lengths(q_lens: list[int], max_kv: int, seed: int) -> list[int]:
    generator = torch.Generator().manual_seed(seed + 1)
    lengths = []
    for q_len in q_lens:
        low = max(q_len, 1)
        lengths.append(int(torch.randint(low, max_kv + 1, (1,), generator=generator)))
    return lengths


# (q_lens, seq_lens, page layout, every row at full TopK) spanning every
# decode variant (by row count), q = 0..16 uniform and mixed in one launch,
# KV lengths 1 .. 1M, permuted/shared pages, page strides, and TopK lengths
# 0 / short / step boundaries / 128.
_ROW_CASES = {
    "q1_b1_kv17": ([1], [17], _CANONICAL_PAGES, False),
    "q1_b3_tiny": ([1, 1, 1], [1, 15, 2049], _COMPONENT_PAGES, False),
    "q8_b1_kv4104": ([8], [4104], _CANONICAL_PAGES, False),
    "mix_r8_q0": ([1, 4, 0, 3], [40, 300, 77, 1500], _COMPONENT_PAGES, False),
    "q7_b1": ([7], [1000], _PADDED_PAGES, True),
    "q9_b1": ([9], [9], _CANONICAL_PAGES, False),
    "q15_b1": ([15], [6000], _COMPONENT_PAGES, False),
    "q16_b1": ([16], [131072], _CANONICAL_PAGES, True),
    "q2_b5": ([2] * 5, [33, 129, 1024, 2047, 5000], _PADDED_PAGES, False),
    "q3_b7": ([3] * 7, [3, 30, 300, 3000, 30000, 2048, 2049], _COMPONENT_PAGES, False),
    "q4_b8": ([4] * 8, [8192] * 8, _CANONICAL_PAGES, True),
    # 17 and 18 rows run (4, 2) where the device holds their 34 and 36 4-CTA
    # clusters at once, (2, 2) elsewhere.
    "q1_b17": ([1] * 17, None, _CANONICAL_PAGES, False),
    "q2_b9": ([2] * 9, [32768] * 9, _PADDED_PAGES, True),
    "mix_r60": (_mixed_query_counts(9, 11), None, _COMPONENT_PAGES, False),
    "q1_b64": ([1] * 64, None, _PADDED_PAGES, False),
    "q16_b4": ([16] * 4, [32768] * 4, _CANONICAL_PAGES, True),
    "q1_b128": ([1] * 128, None, _COMPONENT_PAGES, False),
    "q4_b37": ([4] * 37, None, _CANONICAL_PAGES, False),
    "mix_r100": (_mixed_query_counts(13, 13), None, _PADDED_PAGES, False),
    "q1_b256": ([1] * 256, None, _CANONICAL_PAGES, False),
    "q4_b256": ([4] * 256, None, _COMPONENT_PAGES, False),
    "q8_b128": ([8] * 128, [8192] * 128, _CANONICAL_PAGES, True),
    "mix_r1700": (_mixed_query_counts(200, 17), None, _COMPONENT_PAGES, False),
    "q16_b128": ([16] * 128, None, _PADDED_PAGES, False),
    "q4_b1_kv1m": ([4], [1 << 20], _COMPONENT_PAGES, True),
    "q1_b2_kv1m": ([1, 1], [1 << 20, 300_001], _CANONICAL_PAGES, False),
}


@pytest.mark.parametrize("case", tuple(_ROW_CASES))
def test_decode_rows_serve_any_query_mix_kv_length_and_page_stride(case: str) -> None:
    """Each row is an independent problem: rows take their request from the
    plan's row table, KV is gathered in place from a strided page pool, and
    nothing outside the live pages' K/V components is read (it holds NaN)."""

    from inference.msa_v2.attention.q8kv8.gqa128 import interface

    device = _require_blackwell()
    q_lens, seq_lens, layout, full_topk = _ROW_CASES[case]
    if seq_lens is None:
        seq_lens = _mixed_kv_lengths(q_lens, 20_000, sum(q_lens))
    inputs = make_tp1_row_inputs(
        q_lens,
        seq_lens,
        device=device,
        seed=len(q_lens),
        full_topk=full_topk,
        stale_nan=True,
        **layout,
    )
    total_rows = inputs.q.shape[0]
    assert inputs.kv_pool.stride(0) == layout["page_stride"]
    variant = interface._select_tp1_decode_variant(
        total_rows, device_limits(device)
    )
    contiguous_pages = interface._tp1_decode_contiguous_pages(inputs.kv_pool)
    assert contiguous_pages == (layout is _CANONICAL_PAGES)
    compiled = interface._compile_tp1_decode(device, variant, contiguous_pages)
    row_request, row_local_valid = _decode_row_metadata(
        inputs.cu_seqlens_q, inputs.seq_lens
    )
    outputs = []
    for _ in range(3):
        out = torch.full(
            (total_rows, 128, HEAD_DIM_V), float("nan"), dtype=torch.bfloat16, device=device
        )
        interface._launch_tp1_decode(
            compiled,
            inputs.q,
            inputs.kv_pool,
            inputs.topk_indices,
            inputs.topk_length,
            row_local_valid,
            row_request,
            inputs.page_table,
            out,
            inputs.sm_scale,
        )
        outputs.append(out)
    torch.cuda.synchronize()
    for repeat in outputs[1:]:
        assert torch.equal(_raw_bytes(repeat), _raw_bytes(outputs[0]))
    actual = outputs[0]
    empty = inputs.topk_length.view(-1) == 0
    empty_bits = actual[empty].view(torch.uint16)
    assert torch.equal(empty_bits, torch.zeros_like(empty_bits))
    assert_tp1_decode_close(actual, tp1_row_reference(inputs))


# The capture check raises before any work is recorded, leaving an empty graph.
