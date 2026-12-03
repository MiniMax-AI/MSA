"""TP1 Q8KV8 paged prefill/extend kernel on per-row metadata.

Rows of any request mix (prefill chunks with a prefix, verify windows, single
decode rows, empty requests, short KV) read a strided ``[pages, 128, 256]``
cache view in place through a per-request page table. Every cache byte a row
must not use (pages outside the step, page slots past a request's KV length)
holds E4M3 NaN, so any over-read or stale ``0 * NaN`` product shows up as a
non-finite output. Gates: full-output FP32 oracle, bitwise equality with the
flat kernel on the same logical inputs (its numerics are the reference
implementation), run-to-run determinism, exact zero rows, and CUDA Graph
replay after an in-place metadata refresh.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass

import pytest
import torch

from tests.inference.cases import selected_msa_v1_prefill_test_cases

pytestmark = pytest.mark.gpu

logger = logging.getLogger(__name__)

HEAD_DIM = 256
HEAD_DIM_V = 192
PAGE_SIZE = 128
BLOCK_SIZE = 16
TOPK_CAPACITY = 128
DENSE_PAGE_BYTES = PAGE_SIZE * HEAD_DIM
EDGE_LENGTHS = (0, 1, 2, 7, 8, 9, 15, 16, 17, 64, 96, 127, 128)
E4M3_NAN = 0x7F


def _require_blackwell() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    device = torch.device("cuda")
    if torch.cuda.get_device_capability(device) not in ((10, 0), (10, 3)):
        pytest.skip("TP1 paged prefill requires SM100 or SM103")
    return device


@dataclass
class PagedCase:
    q_lens: list[int]
    seq_lens: list[int]
    q: torch.Tensor
    kv_pages: torch.Tensor
    page_table: torch.Tensor
    topk_indices: torch.Tensor
    topk_length: torch.Tensor
    row_request: torch.Tensor
    row_local_valid: torch.Tensor
    row_visible_blocks: torch.Tensor
    sm_scale: float = 1.0 / 16.0


def _row_metadata(q_lens, seq_lens, device):
    """Bottom-right causal row positions: pos = seq_len - q_len + i."""

    request, position = [], []
    for batch, (q_len, seq_len) in enumerate(zip(q_lens, seq_lens)):
        request += [batch] * q_len
        position += range(seq_len - q_len, seq_len)
    request = torch.tensor(request, dtype=torch.int32, device=device)
    position = torch.tensor(position, dtype=torch.int64, device=device)
    return (
        request,
        (position % BLOCK_SIZE + 1).to(torch.int32),
        (position // BLOCK_SIZE + 1).to(torch.int32),
    )


def _make_topk(visible, lengths, generator):
    """Unique causal blocks in random order, local block last, -1 padding."""

    rows = visible.numel()
    device = visible.device
    topk = torch.full((rows, TOPK_CAPACITY), -1, dtype=torch.int32, device=device)
    for start in range(0, rows, 256):
        stop = min(rows, start + 256)
        history = (visible[start:stop] - 1).long()
        width = max(int(history.max()), 1)
        keys = torch.rand(stop - start, width, generator=generator, device=device)
        keys.masked_fill_(torch.arange(width, device=device) >= history[:, None], 2.0)
        picks = keys.topk(min(width, TOPK_CAPACITY - 1), dim=1, largest=False).indices
        count = (lengths[start:stop] - 1).clamp(min=0).long()
        slots = torch.arange(picks.shape[1], device=device)
        topk[start:stop, : picks.shape[1]] = torch.where(
            slots < count[:, None], picks.to(torch.int32), -1
        )
        live = lengths[start:stop] > 0
        local = torch.where(live, history, -1).to(torch.int32)
        topk[start:stop].scatter_(1, count[:, None], local[:, None])
    return topk


def _make_case(
    q_lens,
    seq_lens,
    *,
    seed: int,
    page_bytes: int = DENSE_PAGE_BYTES,
    base_offset: int = 0,
    shared_prefix: bool = False,
    edge_lengths: bool = False,
    device: torch.device,
) -> PagedCase:
    """Random pool, permuted (optionally shared) pages and stale table tails."""

    generator = torch.Generator(device=device).manual_seed(seed)
    host = torch.Generator().manual_seed(seed)
    pages = [(seq_len + PAGE_SIZE - 1) // PAGE_SIZE for seq_len in seq_lens]
    shared = min(seq_lens) // PAGE_SIZE if shared_prefix else 0
    total_pages = sum(count - shared for count in pages) + shared + 2
    order = torch.randperm(total_pages, generator=host)
    width = max(max(pages), 1)
    page_table = torch.empty((len(q_lens), width), dtype=torch.int32)
    cursor = shared
    for batch, count in enumerate(pages):
        own = order[cursor : cursor + count - shared]
        cursor += count - shared
        page_table[batch, :count] = torch.cat((order[:shared], own))
        # Columns past the request hold stale pages; nothing may read them.
        page_table[batch, count:] = order[: width - count]
    storage = torch.empty(
        total_pages * page_bytes + base_offset, dtype=torch.uint8, device=device
    )
    for start in range(0, storage.numel(), 1 << 24):
        stop = min(storage.numel(), start + (1 << 24))
        noise = torch.randn(stop - start, generator=generator, device=device) * 0.25
        storage[start:stop].copy_(noise.to(torch.float8_e4m3fn).view(torch.uint8))
    kv_pages = torch.as_strided(
        storage.view(torch.float8_e4m3fn),
        (total_pages, PAGE_SIZE, HEAD_DIM),
        (page_bytes, HEAD_DIM, 1),
        base_offset,
    )
    # Stale bytes: NaN in every page outside the step and in every slot past
    # a request's KV length on its last page.
    stale = kv_pages.view(torch.uint8)
    live = torch.zeros(total_pages, dtype=torch.bool)
    for batch, count in enumerate(pages):
        live[page_table[batch, :count].long()] = True
    stale[(~live).nonzero().flatten().to(device)] = E4M3_NAN
    for batch, (count, seq_len) in enumerate(zip(pages, seq_lens)):
        if count and seq_len % PAGE_SIZE:
            stale[int(page_table[batch, count - 1]), seq_len % PAGE_SIZE :] = E4M3_NAN
    rows = sum(q_lens)
    q = (torch.randn(rows, 128, HEAD_DIM, generator=generator, device=device) * 0.25)
    request, local_valid, visible = _row_metadata(q_lens, seq_lens, device)
    lengths = visible.clamp(max=TOPK_CAPACITY)
    if edge_lengths:
        cycle = torch.tensor(EDGE_LENGTHS, dtype=torch.int32, device=device)
        lengths = torch.minimum(cycle[torch.arange(rows, device=device) % cycle.numel()], lengths)
    return PagedCase(
        q_lens=list(q_lens),
        seq_lens=list(seq_lens),
        q=q.to(torch.float8_e4m3fn),
        kv_pages=kv_pages,
        page_table=page_table.to(device),
        topk_indices=_make_topk(visible, lengths, generator)[None].contiguous(),
        topk_length=lengths.to(torch.int32)[None].contiguous(),
        row_request=request,
        row_local_valid=local_valid,
        row_visible_blocks=visible,
    )


def _gather_tokens(case: PagedCase, request: torch.Tensor, tokens: torch.Tensor):
    page = case.page_table[request[:, None], tokens // PAGE_SIZE].long()
    return case.kv_pages[page, tokens % PAGE_SIZE]


def _reference(case: PagedCase) -> torch.Tensor:
    """FP32 oracle over every row and head (E4M3 inputs, FP32 QK/softmax/PV)."""

    rows = case.q.shape[0]
    device = case.q.device
    out = torch.zeros(rows, 128, HEAD_DIM_V, device=device)
    request = case.row_request.long()
    position = (case.row_visible_blocks.long() - 1) * BLOCK_SIZE + case.row_local_valid.long() - 1
    offsets = torch.arange(BLOCK_SIZE, device=device)
    slots = torch.arange(TOPK_CAPACITY, device=device)
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for start in range(0, rows, 16):
            stop = min(rows, start + 16)
            blocks = case.topk_indices[0, start:stop].long()
            tokens = (blocks.clamp(min=0)[..., None] * BLOCK_SIZE + offsets).flatten(1)
            live = (slots < case.topk_length[0, start:stop, None]).repeat_interleave(
                BLOCK_SIZE, -1
            )
            valid = live & (tokens <= position[start:stop, None])
            # Invisible tokens carry no weight; never multiply their (stale) bytes.
            keys = _gather_tokens(case, request[start:stop], tokens).float()
            keys = keys.masked_fill(~valid[..., None], 0.0)
            scores = torch.bmm(case.q[start:stop].float(), keys.transpose(1, 2))
            scores = (scores * case.sm_scale).masked_fill(~valid[:, None], -math.inf)
            empty = ~valid.any(-1)
            scores[empty] = 0
            probabilities = scores.softmax(-1)
            probabilities[empty] = 0
            out[start:stop] = torch.bmm(probabilities, keys[..., HEAD_DIM - HEAD_DIM_V :])
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
    return out


def _run_paged(case: PagedCase, out: torch.Tensor | None = None) -> torch.Tensor:
    from inference.msa_v2.attention.q8kv8.gqa128 import interface

    compiled = interface._compile_prefill(
        case.q.device,
        return_lse=False,
        single_sequence_direct_map=False,
        paged_kv=True,
    )
    if out is None:
        out = torch.empty(
            case.q.shape[0], 128, HEAD_DIM_V, dtype=torch.bfloat16, device=case.q.device
        )
    interface._launch_paged_prefill(
        compiled,
        case.q,
        case.kv_pages,
        case.topk_indices,
        case.topk_length,
        out,
        case.sm_scale,
        case.row_request,
        case.row_local_valid,
        case.row_visible_blocks,
        case.page_table,
    )
    return out


def _run_flat(case: PagedCase) -> torch.Tensor:
    """The flat kernel on each request's gathered KV and cu_seqlens."""

    from inference.msa_v2.attention.q8kv8.gqa128 import interface

    device = case.q.device
    chunks = []
    for batch, seq_len in enumerate(case.seq_lens):
        request = torch.full((1,), batch, device=device)
        chunks.append(_gather_tokens(case, request, torch.arange(seq_len, device=device)[None])[0])
    kv = torch.cat(chunks)[:, None].contiguous()
    cu_q = torch.tensor([0, *torch.tensor(case.q_lens).cumsum(0).tolist()], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, *torch.tensor(case.seq_lens).cumsum(0).tolist()], dtype=torch.int32, device=device)
    compiled = interface._compile_prefill(
        device,
        return_lse=False,
        single_sequence_direct_map=len(case.q_lens) == 1,
    )
    # NaN-filled, so a row the flat kernel never writes cannot match.
    out = torch.full(
        (case.q.shape[0], 128, HEAD_DIM_V), float("nan"), dtype=torch.bfloat16, device=device
    )
    interface._launch_prefill(
        compiled,
        0,
        case.q,
        kv,
        case.topk_indices,
        case.topk_length,
        cu_q,
        cu_k,
        out,
        case.sm_scale,
    )
    return out


def _assert_paged_contract(case: PagedCase, context: str) -> None:
    torch.cuda.synchronize()
    started = time.time()
    out = _run_paged(case)
    torch.cuda.synchronize()
    logger.info("%s: ran in %.3fms", context, (time.time() - started) * 1e3)
    first = out.clone()
    for _ in range(2):
        out.fill_(float("nan"))
        _run_paged(case, out)
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), first.view(torch.int16)), (
            f"{context}: paged prefill is not bitwise deterministic"
        )
    flat = _run_flat(case)
    torch.cuda.synchronize()
    assert torch.equal(first.view(torch.int16), flat.view(torch.int16)), (
        f"{context}: paged rows differ from the flat kernel on the same inputs"
    )
    expected = _reference(case)
    assert torch.isfinite(first.float()).all(), f"{context}: non-finite output"
    error = (first.float() - expected).abs()
    assert bool((error <= 0.03 + 0.1 * expected.abs()).all()), (
        f"{context}: max error {float(error.max()):.4g} vs the FP32 oracle"
    )
    empty = (case.topk_length[0] == 0).nonzero().flatten()
    assert bool((first[empty].view(torch.int16) == 0).all()), (
        f"{context}: empty rows must be exact zeros"
    )


@pytest.mark.parametrize(
    ("q_lens", "seq_lens", "options"),
    (
        # Prefill chunk with a prefix, single decode rows, an odd verify
        # window, KV shorter than one TopK row, and an empty request.
        (
            [0, 384, 1, 7, 16, 3],
            [129, 384 + 5000, 70000, 2051, 17, 3],
            dict(page_bytes=DENSE_PAGE_BYTES + 16, base_offset=16),
        ),
        # Chunked prefill at the 1M-token KV bound.
        ([640], [1 << 20], dict(page_bytes=2 * DENSE_PAGE_BYTES)),
        # First chunk (no prefix) mixed with decode rows behind it.
        ([2048] + [1] * 24, [2048] + [3000 + 911 * i for i in range(24)], {}),
        # Requests sharing their prefix pages.
        ([5] * 24 + [300], [4100 + 7 * i for i in range(24)] + [9000], dict(shared_prefix=True)),
        # Partial final steps and empty rows across every TopK length class.
        ([96, 40, 9], [2100, 90000, 9], dict(edge_lengths=True, page_bytes=DENSE_PAGE_BYTES + 4096)),
        # More requests than one 32-entry cu_seqlens window, rows past the
        # SM count: the flat kernel resolves each row's request by a warp
        # scan that must also find lane 31.
        ([8] * 48 + [1] * 16, [700 + 37 * i for i in range(64)], {}),
    ),
    ids=(
        "mixed_extend_decode",
        "chunk_prefix_1m",
        "first_chunk_and_decode",
        "shared_prefix",
        "edge_lengths",
        "many_requests",
    ),
)
def test_paged_rows_match_oracle_and_flat_kernel(q_lens, seq_lens, options) -> None:
    device = _require_blackwell()
    case = _make_case(q_lens, seq_lens, seed=sum(seq_lens) % 10007, device=device, **options)
    _assert_paged_contract(case, f"q={q_lens[:4]} kv={seq_lens[:4]}")


@pytest.mark.parametrize("case", selected_msa_v1_prefill_test_cases(), ids=lambda c: c.case_id)
def test_paged_rows_on_production_prefill_shapes(case) -> None:
    device = _require_blackwell()
    paged = _make_case(
        list(case.query_lens),
        list(case.final_kv_lens),
        seed=case.seed % (1 << 31),
        page_bytes=DENSE_PAGE_BYTES + 16 * (case.seed % 5),
        device=device,
    )
    _assert_paged_contract(paged, case.case_id)


def test_graph_replay_follows_in_place_metadata_refresh() -> None:
    """A captured call keeps serving after the plan rewrites its metadata."""

    device = _require_blackwell()
    q_lens = [300, 1, 4, 16]
    step0 = _make_case(q_lens, [2000, 4096, 777, 30000], seed=11, device=device)
    # The next step: every request grew and its pages moved.
    step1 = _make_case(q_lens, [2300, 4097, 781, 30016], seed=12, device=device)
    live = _make_case(q_lens, [2000, 4096, 777, 30000], seed=11, device=device)
    pages = max(step1.kv_pages.shape[0], live.kv_pages.shape[0])
    pool = torch.empty((pages, PAGE_SIZE, HEAD_DIM), dtype=torch.float8_e4m3fn, device=device)
    pool[: live.kv_pages.shape[0]].copy_(live.kv_pages)
    live.kv_pages = pool
    width = max(step0.page_table.shape[1], step1.page_table.shape[1])
    table = torch.zeros((len(q_lens), width), dtype=torch.int32, device=device)
    table[:, : live.page_table.shape[1]].copy_(live.page_table)
    live.page_table = table
    out = _run_paged(live)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        _run_paged(live, out)
    torch.cuda.current_stream().wait_stream(stream)
    for step in (step1, step0):
        live.kv_pages[: step.kv_pages.shape[0]].copy_(step.kv_pages)
        live.page_table.zero_()
        live.page_table[:, : step.page_table.shape[1]].copy_(step.page_table)
        for name in ("q", "topk_indices", "topk_length", "row_request", "row_local_valid", "row_visible_blocks"):
            getattr(live, name).copy_(getattr(step, name))
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        step.kv_pages = live.kv_pages[: step.kv_pages.shape[0]]
        expected = _run_paged(step)
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
