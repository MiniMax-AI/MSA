"""CPU round trip of the draft head's weight-page layout (no GPU, no process group).

``HeadDraftDecodeTp16Wrapper.plan()`` re-lays this rank's BF16 [12504, 7168] lm_head shard into
the module's stream items. The map is documented by ``common.head_draft_page_source_blocks``;
these tests check that it is a bijection of the shard's 16-byte blocks, that packing and
unpacking by the map round-trip every byte, and that each ``ldmatrix.x4`` register the kernel
loads (one lane's 2 x 2 BF16 values of a 16 x 16 tile) holds exactly the m16n8k16 A fragment the
kernel expects at those rows and that K -- for the base tiles and for the four-row tail tasks
-- so the layout is lossless and in the kernel's order.
"""

from __future__ import annotations

import torch

from tests.inference.high_tps.msa_v2.common import (
    HEAD_DRAFT_PAGE_BLOCKS,
    HEAD_VOCAB_SHARD,
    HIDDEN,
    head_draft_pack_pages,
    head_draft_page_source_blocks,
    head_draft_unpack_pages,
)

BLOCKS_PER_ROW = HIDDEN // 8
UNIT_BYTES = 114688
GRID, TILES, QUARTERS, WARPS, STEPS, LANES, REGISTERS = 152, 5, 4, 8, 14, 32, 4
TAIL_TASKS, TAIL_STEPS, TAIL_TASK_BYTES = 86, 14, 57344


def test_page_source_blocks_form_a_bijection() -> None:
    source = head_draft_page_source_blocks()
    assert source.shape == (HEAD_DRAFT_PAGE_BLOCKS,) and HEAD_DRAFT_PAGE_BLOCKS == HEAD_VOCAB_SHARD * BLOCKS_PER_ROW
    assert int(source.min()) == 0 and int(source.max()) == HEAD_DRAFT_PAGE_BLOCKS - 1
    assert torch.unique(source).numel() == HEAD_DRAFT_PAGE_BLOCKS


def test_pack_unpack_round_trip() -> None:
    gen = torch.Generator().manual_seed(9801)
    shard = torch.randn((HEAD_VOCAB_SHARD, HIDDEN), generator=gen).to(torch.bfloat16)
    pages = head_draft_pack_pages(shard)
    assert pages.dtype == torch.uint8 and pages.numel() == 2 * HEAD_VOCAB_SHARD * HIDDEN
    assert torch.equal(head_draft_unpack_pages(pages), shard)
    # Every bit pattern (including NaN / inf payloads and -0) survives: the map moves bytes only.
    raw = torch.randint(-32768, 32768, (HEAD_VOCAB_SHARD * HIDDEN,), generator=gen, dtype=torch.int32).to(torch.int16)
    raw = raw.view(torch.bfloat16).view(HEAD_VOCAB_SHARD, HIDDEN)
    back = head_draft_unpack_pages(head_draft_pack_pages(raw))
    assert torch.equal(back.view(torch.int16), raw.view(torch.int16))


def _ldmatrix_blocks(step_byte: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """16-byte block read by register ``i`` of lane ``L`` for every step: lane ``8 i + (L >> 2)`` supplies the row."""

    lane = torch.arange(LANES, dtype=torch.int64).view(-1, 1)
    reg = torch.arange(REGISTERS, dtype=torch.int64).view(1, -1)
    supplier = 8 * reg + (lane >> 2)
    row_byte = step_byte[..., None, None] + (supplier >> 3) * 128 + (supplier & 7) * 16
    return row_byte // 16, lane, reg


def test_pages_hold_the_kernel_a_fragments() -> None:
    """Base tiles: register ``i`` of lane ``L`` at step ``j`` of quarter ``h`` of warp ``w`` holds shard row
    ``u0 * 8 + (L >> 2) + 8 (i & 1)`` at K ``896 w + 16 (14 h + j) + 8 (i >> 1) + 2 (L & 3)``, i.e. the
    m16n8k16 A fragment ``{a0 = (g8, 2t), a1 = (g8 + 8, 2t), a2 = (g8, 2t + 8), a3 = (g8 + 8, 2t + 8)}``."""

    source = head_draft_page_source_blocks()
    tile, quarter, warp, step = torch.meshgrid(
        torch.arange(TILES), torch.arange(QUARTERS), torch.arange(WARPS), torch.arange(STEPS), indexing="ij"
    )
    for cta in range(GRID):
        u0 = 10 * cta + 2 * tile
        step_byte = u0 * UNIT_BYTES + (quarter * 4 + warp // 2) * 14336 + (warp % 2) * 7168 + step * 512
        blocks, lane, reg = _ldmatrix_blocks(step_byte)
        got = source[blocks]
        expected_row = u0[..., None, None] * 8 + (lane >> 2) + 8 * (reg & 1)
        expected_k = warp[..., None, None] * 896 + 16 * (14 * quarter[..., None, None] + step[..., None, None]) + 8 * (reg >> 1)
        assert torch.equal(got, expected_row * BLOCKS_PER_ROW + expected_k // 8), f"base A fragments of CTA {cta}"


def test_tail_pages_hold_the_diagonal_segments() -> None:
    """Tail tasks: matrix row ``m = (L >> 2) + 8 (i & 1)`` of the 16-row A tile encodes vocabulary row ``m % 4`` of the
    task and K segment ``m // 4``: register ``i`` of lane ``L`` at step ``j`` of warp ``w`` holds shard row
    ``unit * 8 + 4 row_half + m % 4`` at K ``896 w + 224 (m // 4) + 16 j + 8 (i >> 1) + 2 (L & 3)``; the four
    segments partition the warp's 896-wide K slice."""

    source = head_draft_page_source_blocks()
    task, warp, step = torch.meshgrid(torch.arange(TAIL_TASKS), torch.arange(WARPS), torch.arange(TAIL_STEPS), indexing="ij")
    unit, row_half = 1520 + (task >> 1), task & 1
    step_byte = unit * UNIT_BYTES + row_half * TAIL_TASK_BYTES + (warp // 2) * 14336 + (warp % 2) * 7168 + step * 512
    blocks, lane, reg = _ldmatrix_blocks(step_byte)
    got = source[blocks]
    m = (lane >> 2) + 8 * (reg & 1)
    expected_row = unit[..., None, None] * 8 + row_half[..., None, None] * 4 + m % 4
    expected_k = warp[..., None, None] * 896 + 224 * (m // 4) + 16 * step[..., None, None] + 8 * (reg >> 1)
    assert torch.equal(got, expected_row * BLOCKS_PER_ROW + expected_k // 8)
    assert torch.equal(torch.cat([torch.arange(s * 224, s * 224 + 224) for s in range(4)]), torch.arange(896))
