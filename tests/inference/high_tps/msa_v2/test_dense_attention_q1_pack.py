"""CPU round trip of the single-token dense attention weight-page layout (no GPU, no process group).

``DenseAttentionDecodeQ1Tp16Wrapper.plan()`` re-lays this rank's MXFP8 projection weights into kernel
pages: the rows [wq (2048); wk (256); wv (256)] as 160 tiles of 16 rows x 7 K-pages of 1024 (the
Q / K / V projection pages) and the 7168 x 2048 output projection as 448 tiles of 16 rows x one
2048-wide K-page. Every tile is stored in m16n8k32 E4M3 A-fragment order followed by its sixteen
UE8M0 scale bytes as eight row pairs. The maps are documented by ``common.mxfp8_page_payload_source``
and ``common.mxfp8_page_scale_source``; these tests check that the payload map is a bijection of the
weight bytes, that packing and unpacking round-trip every payload and scale byte, that every page
byte holds the element the kernel's fragment formula addresses, and that the two page families have
the module's sizes.
"""

from __future__ import annotations

import pytest
import torch

from tests.inference.high_tps.msa_v2.common import (
    DENSE_ATTENTION_Q1_QK_PAGES,
    DENSE_ATTENTION_Q1_WO_PAGES,
    MXFP8_GROUP,
    mxfp8_fragment_byte,
    mxfp8_pack_pages,
    mxfp8_page_bytes,
    mxfp8_page_payload_source,
    mxfp8_page_scale_source,
    mxfp8_unpack_pages,
)

FAMILIES = {"qk": DENSE_ATTENTION_Q1_QK_PAGES, "wo": DENSE_ATTENTION_Q1_WO_PAGES}
# (pages, bytes per page) of the module's two page families
EXPECTED_GEOMETRY = {"qk": (160 * 7, 16896), "wo": (448, 33792)}


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_page_maps_are_bijections(family: str) -> None:
    rows, K, rows_per_page, k_per_page = FAMILIES[family]
    payload_source = mxfp8_page_payload_source(rows, K, rows_per_page, k_per_page)
    assert torch.equal(payload_source.reshape(-1).sort().values, torch.arange(rows * K))
    scale_source = mxfp8_page_scale_source(rows, K, rows_per_page, k_per_page)
    assert torch.equal(
        scale_source.reshape(-1).sort().values, torch.arange(rows * (K // MXFP8_GROUP))
    )


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_pack_unpack_round_trip(family: str) -> None:
    rows, K, rows_per_page, k_per_page = FAMILIES[family]
    gen = torch.Generator().manual_seed(9901)
    payload = torch.randint(0, 256, (rows, K), generator=gen, dtype=torch.int32).to(torch.uint8)
    scales = torch.randint(0, 255, (rows, K // MXFP8_GROUP), generator=gen, dtype=torch.int32).to(torch.uint8)
    pages = mxfp8_pack_pages(payload, scales, rows_per_page, k_per_page)
    expected_pages, page_bytes = EXPECTED_GEOMETRY[family]
    assert pages.dtype == torch.uint8 and tuple(pages.shape) == (expected_pages, page_bytes)
    assert page_bytes == mxfp8_page_bytes(rows_per_page, k_per_page)
    back_payload, back_scales = mxfp8_unpack_pages(pages, rows, K, rows_per_page, k_per_page)
    assert torch.equal(back_payload, payload)
    assert torch.equal(back_scales, scales)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_pages_hold_the_kernel_fragments(family: str) -> None:
    """Element (r, k) of the weight sits in page ``(r // rows_per_page) k_blocks + k // k_per_page`` at the
    byte the kernel's fragment formula addresses: tile ``(r % rows_per_page) // 16``, group
    ``(k % k_per_page) // 32`` and, inside the 512-byte fragment, lane ``(rr & 7) 4 + (kk & 15) / 4``,
    register ``(kk / 16) 2 + rr / 8``, byte ``kk & 3`` for ``rr = r % 16``, ``kk = k % 32``."""

    rows, K, rows_per_page, k_per_page = FAMILIES[family]
    payload_source = mxfp8_page_payload_source(rows, K, rows_per_page, k_per_page)
    groups, k_blocks = k_per_page // MXFP8_GROUP, K // k_per_page
    r = torch.arange(rows, dtype=torch.int64).view(-1, 1)
    k = torch.arange(K, dtype=torch.int64).view(1, -1)
    page = (r // rows_per_page) * k_blocks + k // k_per_page
    tile, group = (r % rows_per_page) // 16, (k % k_per_page) // MXFP8_GROUP
    offset = (tile * groups + group) * 512 + mxfp8_fragment_byte(r % 16, k % MXFP8_GROUP)
    assert torch.equal(payload_source[page, offset], r * K + k)


def test_scale_pairs_follow_the_tile_rows() -> None:
    """Pair ``p`` of (tile, group) holds the scales of tile rows ``p`` and ``p + 8`` at that global K group."""

    rows, K, rows_per_page, k_per_page = DENSE_ATTENTION_Q1_QK_PAGES
    scale_source = mxfp8_page_scale_source(rows, K, rows_per_page, k_per_page)
    groups, k_blocks = k_per_page // MXFP8_GROUP, K // k_per_page
    pages, pairs, _ = scale_source.shape
    assert pairs == (rows_per_page // 16) * groups * 8
    page = torch.arange(pages, dtype=torch.int64).view(-1, 1)
    pair = torch.arange(pairs, dtype=torch.int64).view(1, -1)
    row_block, k_block = page // k_blocks, page % k_blocks
    tile, group, p = pair // (groups * 8), (pair // 8) % groups, pair % 8
    row = row_block * rows_per_page + tile * 16 + p
    global_group = k_block * groups + group
    assert torch.equal(scale_source[..., 0], row * (K // MXFP8_GROUP) + global_group)
    assert torch.equal(scale_source[..., 1], (row + 8) * (K // MXFP8_GROUP) + global_group)
