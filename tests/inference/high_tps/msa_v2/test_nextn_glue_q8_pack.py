"""CPU round trip of the NextN glue weight-page layout (no GPU, no process group).

``NextnGlueDecodeTp16Wrapper.plan()`` re-lays this rank's BF16 [448, 14336] eh_proj slice into
tensor-core pages. The map is documented by ``common.nextn_glue_page_source_index``; these tests
check that it is a bijection of the slice elements, that packing and unpacking by the map
round-trip every byte, and that each 32-byte vector the kernel loads (one lane's two adjacent
k16 fragments of a 16-row subtile) holds exactly the m16n8k16 A fragment the kernel expects at
those rows and that K -- so the layout is lossless and in the kernel's order.
"""

from __future__ import annotations

import torch

from tests.inference.high_tps.msa_v2.common import (
    NEXTN_GLUE_OWNER_ROWS,
    NEXTN_GLUE_PAGE_K,
    NEXTN_GLUE_PROJ_K,
    NEXTN_GLUE_TILE_ROWS,
    nextn_glue_pack_pages,
    nextn_glue_page_source_index,
    nextn_glue_unpack_pages,
)

ELEMENTS = NEXTN_GLUE_OWNER_ROWS * NEXTN_GLUE_PROJ_K
PAGES = (NEXTN_GLUE_OWNER_ROWS // NEXTN_GLUE_TILE_ROWS) * (NEXTN_GLUE_PROJ_K // NEXTN_GLUE_PAGE_K)
PAGE_ELEMENTS = NEXTN_GLUE_TILE_ROWS * NEXTN_GLUE_PAGE_K


def test_page_source_index_is_a_bijection() -> None:
    source = nextn_glue_page_source_index()
    assert source.shape == (ELEMENTS,)
    assert int(source.min()) == 0 and int(source.max()) == ELEMENTS - 1
    assert torch.unique(source).numel() == ELEMENTS


def test_pack_unpack_round_trip() -> None:
    gen = torch.Generator().manual_seed(9701)
    shard = torch.randn((NEXTN_GLUE_OWNER_ROWS, NEXTN_GLUE_PROJ_K), generator=gen).to(torch.bfloat16)
    pages = nextn_glue_pack_pages(shard)
    assert pages.dtype == torch.uint8 and pages.numel() == 2 * ELEMENTS
    assert torch.equal(nextn_glue_unpack_pages(pages), shard)
    # Every bit pattern (including NaN / inf payloads and -0) survives: the map moves bytes only.
    raw = torch.randint(-32768, 32768, (ELEMENTS,), generator=gen, dtype=torch.int32).to(torch.int16)
    raw = raw.view(torch.bfloat16).view(NEXTN_GLUE_OWNER_ROWS, NEXTN_GLUE_PROJ_K)
    back = nextn_glue_unpack_pages(nextn_glue_pack_pages(raw))
    assert torch.equal(back.view(torch.int16), raw.view(torch.int16))


def test_pages_hold_the_kernel_a_fragments() -> None:
    """Each 32-byte load of the kernel returns the A fragment of the rows and K it accumulates.

    GEMM CTA (tile, split) warp w reads page ``16 tile + 2 split + w // 4``, subtile ``sub``, step
    pair ``7 (w % 4) + j`` (``j`` in 0..6), lane ``lane``: 16 BF16 values = the even and the odd
    k16 step of that pair. Expected: rows ``32 tile + 16 sub + g8 (+ 8)`` and K
    ``896 (2 split + w // 4) + 16 step + 2 t (+ 1, + 8, + 9)``.
    """

    source = nextn_glue_page_source_index().view(PAGES, PAGE_ELEMENTS)
    tile, split, warp, sub, j, lane, e = torch.meshgrid(
        torch.arange(NEXTN_GLUE_OWNER_ROWS // NEXTN_GLUE_TILE_ROWS),
        torch.arange(8),
        torch.arange(8),
        torch.arange(2),
        torch.arange(7),
        torch.arange(32),
        torch.arange(16),
        indexing="ij",
    )
    page = 16 * tile + 2 * split + warp // 4
    pair = 7 * (warp % 4) + j
    position = sub * (NEXTN_GLUE_PAGE_K * 16) + pair * 512 + lane * 16 + e
    got = source[page, position]
    step, q = 2 * pair + e // 8, e % 8
    g8, t = lane >> 2, lane & 3
    expected_row = NEXTN_GLUE_TILE_ROWS * tile + 16 * sub + g8 + 8 * ((q // 2) % 2)
    k_offset = torch.tensor([0, 1, 0, 1, 8, 9, 8, 9])[q]
    expected_col = NEXTN_GLUE_PAGE_K * (2 * split + warp // 4) + 16 * step + 2 * t + k_offset
    assert torch.equal(got // NEXTN_GLUE_PROJ_K, expected_row)
    assert torch.equal(got % NEXTN_GLUE_PROJ_K, expected_col)
    # Warp w owns the contiguous k16 steps 14 w .. 14 w + 13 of its split (A and B meet at the same K).
    split_step = 56 * (warp // 4) + step
    assert torch.equal(split_step, 14 * warp + 2 * j + e // 8)
