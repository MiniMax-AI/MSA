"""CPU round trip of the single-token dense MLP weight-page layouts (no GPU, no process group).

``DenseMlpDecodeQ1Tp16Wrapper.plan()`` re-lays this rank's MXFP8 weight slices into kernel pages: the
gate / up rows [gate (896); up (896)] as 112 tiles of 16 rows (eight gate channels and the same eight
up channels) x 4 K-pages of 1792, and the 7168 x 896 down projection as 224 pages of 32 rows x the full
896-wide K. Every tile is stored in m16n8k32 E4M3 A-fragment order; the sixteen UE8M0 scale bytes of a
(tile, group) follow as eight row pairs, each byte stored as the exact BF16 bit pattern of its power of
two. The maps are documented by ``common.mxfp8_page_payload_source`` / ``mxfp8_page_scale_source`` and
the scale encoding by ``common.ue8m0_bf16_bits``; these tests check the gate / up row interleave, that
the payload maps are bijections of the weight bytes, that packing and unpacking round-trip every byte,
that the scale encoding is exact and injective, that every page byte holds the element the kernel's
fragment formula addresses, and that the page families have the module's sizes.
"""

from __future__ import annotations

import pytest
import torch

from tests.inference.high_tps.msa_v2.common import (
    DENSE_MLP_Q1_DOWN_PAGES,
    DENSE_MLP_Q1_GU_PAGES,
    DENSE_MLP_SLICE,
    MXFP8_GROUP,
    mxfp8_fragment_byte,
    mxfp8_pack_pages,
    mxfp8_page_bytes,
    mxfp8_page_payload_source,
    mxfp8_page_rows,
    mxfp8_page_scale_source,
    mxfp8_unpack_pages,
    ue8m0_bf16_bits,
)

# family -> (geometry, gate_up)
FAMILIES = {"gu": (DENSE_MLP_Q1_GU_PAGES, True), "down": (DENSE_MLP_Q1_DOWN_PAGES, False)}
# (pages, bytes per page) of the module's two page families
EXPECTED_GEOMETRY = {"gu": (112 * 4, 30464), "down": (224, 30464)}


def test_gate_up_tiles_interleave_the_channels() -> None:
    """Tile ``t`` holds gate channels ``8 t .. 8 t + 7`` as page rows 0..7 and up channels (``896`` rows
    further down the slice) ``8 t .. 8 t + 7`` as page rows 8..15."""

    rows, _, rows_per_page, _ = DENSE_MLP_Q1_GU_PAGES
    page_rows = mxfp8_page_rows(rows, rows_per_page, gate_up=True)
    assert tuple(page_rows.shape) == (rows // 16, 16)
    tile = torch.arange(rows // 16, dtype=torch.int64).view(-1, 1)
    channel = torch.arange(8, dtype=torch.int64).view(1, -1)
    assert torch.equal(page_rows[:, :8], 8 * tile + channel)
    assert torch.equal(page_rows[:, 8:], DENSE_MLP_SLICE + 8 * tile + channel)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_page_maps_are_bijections(family: str) -> None:
    (rows, K, rows_per_page, k_per_page), gate_up = FAMILIES[family]
    payload_source = mxfp8_page_payload_source(rows, K, rows_per_page, k_per_page, gate_up=gate_up)
    assert torch.equal(payload_source.reshape(-1).sort().values, torch.arange(rows * K))
    scale_source = mxfp8_page_scale_source(rows, K, rows_per_page, k_per_page, gate_up=gate_up)
    assert torch.equal(
        scale_source.reshape(-1).sort().values, torch.arange(rows * (K // MXFP8_GROUP))
    )


def test_scale_encoding_is_exact_and_injective() -> None:
    """Byte ``e`` becomes the BF16 bits of ``2^(e - 127)``; byte 0 becomes the subnormal ``2^-127`` (0x0040)."""

    codes = torch.arange(255, dtype=torch.int32).to(torch.uint8)
    bits = ue8m0_bf16_bits(codes)
    assert int(bits[0]) == 0x0040
    values = bits.to(torch.int16).view(torch.bfloat16).to(torch.float64)
    expected = torch.tensor([2.0 ** (e - 127) for e in range(255)], dtype=torch.float64)
    assert torch.equal(values, expected)
    assert torch.unique(bits).numel() == 255


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_pack_unpack_round_trip(family: str) -> None:
    (rows, K, rows_per_page, k_per_page), gate_up = FAMILIES[family]
    gen = torch.Generator().manual_seed(9902)
    payload = torch.randint(0, 256, (rows, K), generator=gen, dtype=torch.int32).to(torch.uint8)
    scales = torch.randint(0, 255, (rows, K // MXFP8_GROUP), generator=gen, dtype=torch.int32).to(torch.uint8)
    pages = mxfp8_pack_pages(payload, scales, rows_per_page, k_per_page, gate_up=gate_up, bf16_scales=True)
    expected_pages, page_bytes = EXPECTED_GEOMETRY[family]
    assert pages.dtype == torch.uint8 and tuple(pages.shape) == (expected_pages, page_bytes)
    assert page_bytes == mxfp8_page_bytes(rows_per_page, k_per_page, bf16_scales=True)
    back_payload, back_scales = mxfp8_unpack_pages(
        pages, rows, K, rows_per_page, k_per_page, gate_up=gate_up, bf16_scales=True
    )
    assert torch.equal(back_payload, payload)
    assert torch.equal(back_scales, scales)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_pages_hold_the_kernel_fragments(family: str) -> None:
    """Page row ``rr`` of tile ``t`` of page ``(rb, kb)`` and K ``k`` sit at the byte the kernel's fragment
    formula addresses (lane ``(rr & 7) 4 + (kk & 15) / 4``, register ``(kk / 16) 2 + rr / 8``, byte
    ``kk & 3`` of the 512-byte fragment of (tile, group), ``kk = k % 32``); the source row follows the
    page row map (plain rows for the down pages, the gate / up interleave for the gate / up pages)."""

    (rows, K, rows_per_page, k_per_page), gate_up = FAMILIES[family]
    payload_source = mxfp8_page_payload_source(rows, K, rows_per_page, k_per_page, gate_up=gate_up)
    page_rows = mxfp8_page_rows(rows, rows_per_page, gate_up=gate_up)
    groups, k_blocks = k_per_page // MXFP8_GROUP, K // k_per_page
    row_block = torch.arange(page_rows.shape[0], dtype=torch.int64).view(-1, 1, 1)
    page_row = torch.arange(rows_per_page, dtype=torch.int64).view(1, -1, 1)
    k = torch.arange(K, dtype=torch.int64).view(1, 1, -1)
    page = row_block * k_blocks + k // k_per_page
    tile, group = page_row // 16, (k % k_per_page) // MXFP8_GROUP
    offset = (tile * groups + group) * 512 + mxfp8_fragment_byte(page_row % 16, k % MXFP8_GROUP)
    source_row = page_rows[row_block, page_row]
    assert torch.equal(payload_source[page, offset], source_row * K + k)
