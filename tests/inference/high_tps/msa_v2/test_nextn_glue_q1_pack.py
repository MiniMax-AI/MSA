"""CPU round trip of the single-token NextN glue weight-page layout (no GPU, no process group).

``NextnGlueDraftDecodeTp16Wrapper.plan()`` re-lays this rank's BF16 [448, 14336] eh_proj slice
into tensor-core pages of 16 rows x 448 K. The map is documented by
``common.nextn_glue_draft_page_source_index``; these tests check that it is a bijection of the
slice elements, that packing and unpacking by the map round-trip every byte, and that each
16-byte vector the kernel loads (one lane's k16 fragment of a 16-row tile) holds exactly the
m16n8k16 A fragment the kernel expects at those rows and that K -- so the layout is lossless and
in the kernel's order.
"""

from __future__ import annotations

import torch

from tests.inference.high_tps.msa_v2.common import (
    NEXTN_GLUE_DRAFT_PAGE_K,
    NEXTN_GLUE_DRAFT_PAGE_ROWS,
    NEXTN_GLUE_OWNER_ROWS,
    NEXTN_GLUE_PROJ_K,
    nextn_glue_draft_pack_pages,
    nextn_glue_draft_page_source_index,
    nextn_glue_draft_unpack_pages,
)

ELEMENTS = NEXTN_GLUE_OWNER_ROWS * NEXTN_GLUE_PROJ_K
TILES = NEXTN_GLUE_OWNER_ROWS // NEXTN_GLUE_DRAFT_PAGE_ROWS
K_BLOCKS = NEXTN_GLUE_PROJ_K // NEXTN_GLUE_DRAFT_PAGE_K
PAGES = TILES * K_BLOCKS
PAGE_ELEMENTS = NEXTN_GLUE_DRAFT_PAGE_ROWS * NEXTN_GLUE_DRAFT_PAGE_K
SPLITS = 4  # CTAs per tile cluster
PAGES_PER_SPLIT = K_BLOCKS // SPLITS
MATH_WARPS = 7
STEPS_PER_WARP = NEXTN_GLUE_DRAFT_PAGE_K // 16 // MATH_WARPS


def test_page_source_index_is_a_bijection() -> None:
    source = nextn_glue_draft_page_source_index()
    assert source.shape == (ELEMENTS,)
    assert int(source.min()) == 0 and int(source.max()) == ELEMENTS - 1
    assert torch.unique(source).numel() == ELEMENTS


def test_pack_unpack_round_trip() -> None:
    gen = torch.Generator().manual_seed(9702)
    shard = torch.randn((NEXTN_GLUE_OWNER_ROWS, NEXTN_GLUE_PROJ_K), generator=gen).to(torch.bfloat16)
    pages = nextn_glue_draft_pack_pages(shard)
    assert pages.dtype == torch.uint8 and pages.numel() == 2 * ELEMENTS
    assert torch.equal(nextn_glue_draft_unpack_pages(pages), shard)
    # Every bit pattern (including NaN / inf payloads and -0) survives: the map moves bytes only.
    raw = torch.randint(-32768, 32768, (ELEMENTS,), generator=gen, dtype=torch.int32).to(torch.int16)
    raw = raw.view(torch.bfloat16).view(NEXTN_GLUE_OWNER_ROWS, NEXTN_GLUE_PROJ_K)
    back = nextn_glue_draft_unpack_pages(nextn_glue_draft_pack_pages(raw))
    assert torch.equal(back.view(torch.int16), raw.view(torch.int16))


def test_pages_hold_the_kernel_a_fragments() -> None:
    """Each 16-byte load of the kernel returns the A fragment of the rows and K it accumulates.

    The CTA (tile, split) of a cluster streams the pages ``32 tile + 8 split + p`` (``p`` in 0..7);
    its math warp ``w`` reads k16 step ``4 w + i`` (``i`` in 0..3) of every page, lane ``lane``:
    eight BF16 values. Expected: rows ``16 tile + g8 (+ 8)`` and K
    ``448 (8 split + p) + 16 (4 w + i) + 2 t (+ 1, + 8, + 9)``, and the B operand of that step
    is the same K (step ``28 p + 4 w + i`` of the split's 3584-element window).
    """

    source = nextn_glue_draft_page_source_index().view(PAGES, PAGE_ELEMENTS)
    tile, split, p, warp, i, lane, e = torch.meshgrid(
        torch.arange(TILES),
        torch.arange(SPLITS),
        torch.arange(PAGES_PER_SPLIT),
        torch.arange(MATH_WARPS),
        torch.arange(STEPS_PER_WARP),
        torch.arange(32),
        torch.arange(8),
        indexing="ij",
    )
    page = K_BLOCKS * tile + PAGES_PER_SPLIT * split + p
    step = STEPS_PER_WARP * warp + i
    position = (step * 32 + lane) * 8 + e
    got = source[page, position]
    g8, t = lane >> 2, lane & 3
    expected_row = NEXTN_GLUE_DRAFT_PAGE_ROWS * tile + g8 + 8 * ((e // 2) % 2)
    k_offset = torch.tensor([0, 1, 0, 1, 8, 9, 8, 9])[e]
    expected_col = NEXTN_GLUE_DRAFT_PAGE_K * (PAGES_PER_SPLIT * split + p) + 16 * step + 2 * t + k_offset
    assert torch.equal(got // NEXTN_GLUE_PROJ_K, expected_row)
    assert torch.equal(got % NEXTN_GLUE_PROJ_K, expected_col)
    # The split's K window starts at 3584 split; the B fragment of the step is read at window step 28 p + 4 w + i.
    split_k = PAGES_PER_SPLIT * NEXTN_GLUE_DRAFT_PAGE_K
    window_step = (expected_col - split_k * split) // 16
    assert torch.equal(window_step, (NEXTN_GLUE_DRAFT_PAGE_K // 16) * p + step)
