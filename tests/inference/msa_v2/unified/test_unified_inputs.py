"""Invariants of the shared unified-op inputs: metadata, pages, caches, TopK, manifests."""

from __future__ import annotations

import pytest
import torch

from tests.inference.msa_v2.unified.caches import (
    COMPONENT_GAP_BYTES,
    FREE_PAGE_BYTE,
    make_attention_cache,
    make_index_cache,
)
from tests.inference.msa_v2.unified.metadata import PAGE_MODES, PAGE_SIZE, make_step
from tests.inference.msa_v2.unified.scenarios import (
    ANCHOR_OPS,
    SCENARIO_CLASSES,
    anchor_scenarios,
    class_weights,
    coverage_scenarios,
    ruler_scenarios,
)
from tests.inference.msa_v2.unified.topk import (
    CORRUPTIONS,
    TOPK_MODES,
    TOPK_ORDERS,
    check_topk_contract,
    corrupt_topk,
    make_topk,
)

MIXED = ((1, 4, 0, 17, 3, 600), (100000, 2000, 3, 4096, 9, 1600))


def _device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    return torch.device("cuda")


def _host_rows(q_lens, kv_lens):
    rows = []
    for b, (q_len, kv_len) in enumerate(zip(q_lens, kv_lens)):
        for i in range(q_len):
            position = kv_len - q_len + i
            rows.append((b, position, position + 1, position % 16 + 1, position // 16 + 1))
    return rows


@pytest.mark.parametrize("page_mode", PAGE_MODES)
def test_step_metadata_and_pages(page_mode):
    device = _device()
    q_lens, kv_lens = MIXED
    step = make_step(q_lens, kv_lens, device=device, page_mode=page_mode, min_pool_pages=64, seed=3)
    rows = step.rows
    got = list(
        zip(*(t.tolist() for t in (rows.request, rows.position, rows.kv_len, rows.local_valid, rows.visible_blocks)))
    )
    assert got == _host_rows(q_lens, kv_lens)
    table = step.host_page_table()
    live = [table[b, : (kv + PAGE_SIZE - 1) // PAGE_SIZE].tolist() for b, kv in enumerate(kv_lens)]
    flat = [page for pages in live for page in pages]
    assert step.num_pages >= 2 * len(set(flat))
    assert all(0 <= page < step.num_pages and page != step.scratch_page for page in flat)
    for b, kv in enumerate(kv_lens):
        assert bool((table[b, (kv + PAGE_SIZE - 1) // PAGE_SIZE :] == step.scratch_page).all())
    if page_mode == "shared_prefix":
        assert len(set(flat)) < len(flat)
        assert live[0][:4] == live[1][:4] if len(live[1]) > 4 else True
    else:
        assert len(set(flat)) == len(flat)
    if page_mode == "contiguous":
        assert flat == list(range(len(flat)))
    if page_mode == "gapped":
        assert flat == sorted(flat)


def test_single_request_shared_page():
    step = make_step((8,), (1000,), device=_device(), page_mode="shared_prefix", min_pool_pages=16)
    table = step.host_page_table()[0]
    assert table[0] == table[1] and len(set(table[:8].tolist())) == 7


def test_grow_updates_metadata_in_place():
    device = _device()
    step = make_step((1, 4), (127, 250), device=device, max_kv_len=1024, min_pool_pages=32, seed=5)
    addresses = [t.data_ptr() for t in (step.page_table, step.seq_lens, step.rows.position)]
    before = step.host_page_table()
    step.grow((129, 260))
    assert addresses == [t.data_ptr() for t in (step.page_table, step.seq_lens, step.rows.position)]
    after = step.host_page_table()
    assert torch.equal(after[0, :1], before[0, :1]) and after[0, 1] != step.scratch_page
    assert after[0, 1].item() not in before.flatten().tolist()
    assert torch.equal(step.page_table.cpu(), after)
    assert step.seq_lens.tolist() == [129, 260]
    assert step.rows.position.tolist() == [128, 256, 257, 258, 259]


@pytest.mark.parametrize("mode", TOPK_MODES)
@pytest.mark.parametrize("order", TOPK_ORDERS)
def test_topk_contract(mode, order):
    device = _device()
    step = make_step(*MIXED, device=device, min_pool_pages=64, seed=7)
    indices, lengths = make_topk(step, mode, order=order, seed=11)
    check_topk_contract(step, indices, lengths)
    visible = step.rows.visible_blocks
    if mode != "mixed":
        assert torch.equal(lengths[0], visible.clamp(max=128))
    else:
        assert bool((lengths == 0).any())
    if order == "ascending":
        live = torch.arange(128, device=device)[None, :] < lengths[0, :, None]
        ids = indices[0].long().masked_fill(~live, 1 << 40)
        assert torch.equal(ids, ids.sort(dim=-1).values)
    again = make_topk(step, mode, order=order, seed=11)
    assert torch.equal(again[0], indices) and torch.equal(again[1], lengths)


@pytest.mark.parametrize("kind", CORRUPTIONS)
def test_topk_corruptions_break_the_contract(kind):
    step = make_step((8, 1), (5000, 200), device=_device(), min_pool_pages=64)
    indices, lengths = make_topk(step, "uniform", seed=1)
    bad_indices, bad_lengths, _ = corrupt_topk(step, indices, lengths, kind)
    with pytest.raises(AssertionError):
        check_topk_contract(step, bad_indices, bad_lengths)


@pytest.mark.parametrize("kv_format", ("q8kv8", "q8kv4"))
@pytest.mark.parametrize("layout", ("separate", "shared_row", "sglang"))
def test_attention_cache_layouts(kv_format, layout):
    step = make_step(*MIXED, device=_device(), min_pool_pages=64, seed=9)
    cache = make_attention_cache(step, kv_format, layout=layout, seed=2, stale="nan")
    width = 256 if kv_format == "q8kv8" else 128
    assert tuple(cache.kv.shape) == (step.num_pages, PAGE_SIZE, width)
    assert cache.kv.stride()[1:] == (width, 1)
    components = [cache.kv] + ([cache.kv_scale] if cache.kv_scale is not None else [])
    for view in components:
        page_bytes = view[0].numel() * view.element_size()
        stride = view.stride(0) * view.element_size()
        if layout == "shared_row":
            assert stride > page_bytes and stride % COMPONENT_GAP_BYTES == 0
            assert view.data_ptr() % COMPONENT_GAP_BYTES == 0 and view.data_ptr() % 128 != 0
        elif layout == "sglang":
            # One 128-byte aligned row per page holds every component; the Q8KV8 KV is its only one.
            row = sum(-(-v[0].numel() * v.element_size() // 128) * 128 for v in components)
            assert stride == row and view.data_ptr() % 128 == 0
        else:
            assert stride == page_bytes
    free = torch.ones(step.num_pages, dtype=torch.bool, device=step.page_table.device)
    free[step.live_page_ids.to(free.device)] = False
    assert bool((cache.kv[free].view(torch.uint8) == FREE_PAGE_BYTE).all())
    live = step.live_page_ids.to(free.device)
    tokens = torch.arange(PAGE_SIZE, device=free.device)
    assert torch.isfinite(cache.tokens(live[:4, None], tokens)).all()
    stale = make_attention_cache(step, kv_format, layout=layout, seed=2)
    assert torch.isfinite(stale.tokens(torch.nonzero(free)[:4], tokens)).all()


@pytest.mark.parametrize("kv_format", ("q8kv8", "q8kv4"))
@pytest.mark.parametrize("scale_order", ("split", "natural"))
def test_nan_tail_stale_mode(kv_format, scale_order):
    """Strict tails: slots past each request's KV length are NaN, everything before stays finite."""

    step = make_step((1, 3, 2), (129, 256, 1005), device=_device(), min_pool_pages=64, seed=17)
    cache = make_attention_cache(step, kv_format, layout="shared_row", seed=3, stale="nan_tail")
    index = make_index_cache(step, scale_order=scale_order, layout="shared_row", seed=3, stale="nan_tail")
    table = step.host_page_table()
    tokens = torch.arange(PAGE_SIZE, device=step.page_table.device)
    for b, kv_len in enumerate(step.kv_lens):
        last = (kv_len - 1) // PAGE_SIZE
        values = cache.tokens(table[b, last].to(tokens.device), tokens)
        live = kv_len - last * PAGE_SIZE
        assert torch.isfinite(values[:live]).all() and torch.isnan(values[live:]).all()
        complete = kv_len // 16
        pages = (kv_len + PAGE_SIZE - 1) // PAGE_SIZE
        if complete == pages * 8:
            assert torch.isfinite(index.centers(table[b, pages - 1].to(tokens.device))).all()
            continue
        centers = index.centers(table[b, complete // 8].to(tokens.device))
        row = complete % 8 * 4
        assert torch.isfinite(centers[:row]).all() and torch.isnan(centers[row:]).all()


@pytest.mark.parametrize("layout", ("separate", "shared_row"))
def test_index_cache_scale_orders(layout):
    step = make_step(*MIXED, device=_device(), min_pool_pages=64, seed=13)
    split = make_index_cache(step, scale_order="split", layout=layout, seed=4)
    natural = make_index_cache(step, scale_order="natural", layout=layout, seed=4)
    assert tuple(split.k_scale.shape) == (step.num_pages, 2, 32, 4)
    assert split.k_scale.stride()[1:] == (128, 4, 1)
    assert tuple(natural.k_scale.shape) == (step.num_pages, 32, 8)
    live = step.live_page_ids.to(split.k_cache.device)
    assert torch.equal(split.k_cache[live], natural.k_cache[live])
    decoded = split.natural_scale(live).view(torch.uint8)
    assert torch.equal(decoded, natural.k_scale[live].view(torch.uint8))
    # Byte address of row r's scale j of K step s inside a page: s * 128 + r * 4 + j.
    page_bytes = split.k_scale[live[0]].reshape(-1)
    for r, s, j in ((0, 0, 0), (5, 1, 3), (31, 1, 0), (17, 0, 2)):
        assert decoded[0, r, s * 4 + j] == page_bytes[s * 128 + r * 4 + j]


def test_scenario_manifest():
    rows = ruler_scenarios()
    names = [row.name for row in rows]
    assert len(names) == len(set(names))
    assert {row.kind for row in rows} == set(SCENARIO_CLASSES)
    weights = class_weights(rows)
    for kind in SCENARIO_CLASSES:
        share = sum(weights[row.name] for row in rows if row.kind == kind)
        assert abs(share - 1.0) < 1e-9, kind
    smoke = {row.name for row in ruler_scenarios(tier="smoke")}
    assert smoke < set(names)
    assert {row.kind for row in ruler_scenarios(tier="smoke")} == set(SCENARIO_CLASSES)
    for row in rows + coverage_scenarios("full") + [r for op in ANCHOR_OPS for r in anchor_scenarios(op)]:
        assert all(0 <= q <= kv <= 1 << 20 and kv >= 1 for q, kv in zip(row.q_lens, row.kv_lens)), row.name
    assert max(row.max_kv for row in rows) == 1 << 20
    assert any(row.max_kv < 2048 for row in rows if row.kind == "short_kv")
    assert any(0 in row.q_lens for row in rows if row.kind == "mixed")
    assert sum(row.weight for row in rows if row.kind == "prefill") == 14805
    for op in ("q8kv8_decode", "q8kv4_decode"):
        assert all(len(set(row.q_lens)) == 1 for row in anchor_scenarios(op))
    for row in anchor_scenarios("indexer"):
        q_len, kv_len = row.q_lens[0], row.kv_lens[0]
        assert row.batch_size == 1 and q_len % 2 == 0 and (kv_len - q_len) // 16 + 1 >= 128, row.name
