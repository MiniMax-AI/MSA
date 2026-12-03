"""CPU contracts of the MSA v2 indexer TopK synthetic cases and input generation."""

from __future__ import annotations

import json
import random

import pytest
import torch

from datas.inference.msa_v2_topk_inputs import (
    CASES_PATH,
    DATASET,
    INVALID_SCORE,
    NUM_LAYERS,
    TopkCase,
    indexer_inputs,
    layer_seed,
    load_topk_cases,
    load_topk_profile,
    score_surface,
)
from tests.inference.msa_v2.unified.caches import decode_nvfp4

# Small cases: a multimodal decode step long enough for screenshot spans and
# a text extend window with a short second request.
DECODE = TopkCase("small-decode", "decode", "multimodal", 7, (8, 8, 8), (3000, 1800, 900))
EXTEND = TopkCase("small-extend", "extend", "text", 3, (40, 8), (700, 300))


def test_manifest_suites():
    full = load_topk_cases("full")
    smoke = load_topk_cases("smoke")
    manifest = json.loads(CASES_PATH.read_text())
    assert manifest["dataset"] == DATASET
    for case, spec in zip(full, manifest["cases"], strict=True):
        assert set(spec) == {"case_id", "workload", "modality", "seed", "batch_size", "query_length", "kv_range"}
        rng = random.Random(spec["seed"])
        assert case.seq_lens == tuple(rng.randint(*spec["kv_range"]) for _ in range(spec["batch_size"]))
    assert len(full) == 26 and len(smoke) == 9
    assert len({c.case_id for c in full}) == len(full)
    assert {c.case_id for c in smoke} <= {c.case_id for c in full}
    decode = [c for c in full if c.workload == "decode"]
    assert len(decode) == 10
    assert all(set(c.q_lens) == {8} for c in decode)
    assert any(len(set(c.seq_lens)) > 1 for c in decode)
    assert {c.modality for c in full} == {"text", "multimodal"}
    assert all((c.init_blocks, c.local_blocks) == (1, 9) for c in full)
    assert all(max(c.seq_lens) <= 524288 for c in full)
    with pytest.raises(ValueError):
        load_topk_cases("formal")


def test_profile_layers():
    synthetic = load_topk_profile()
    assert synthetic["dataset"] == DATASET
    profile = synthetic["modalities"]
    for modality in ("text", "multimodal"):
        assert len(profile[modality]["layers"]) == NUM_LAYERS
        assert profile[modality]["latent_templates"]
    assert "vision_blocks" in profile["multimodal"]
    assert "vision_blocks" not in profile["text"]


@pytest.mark.parametrize("layer", [0, 33, 67])
def test_score_surface_layout(layer):
    scores, visible = score_surface(DECODE, layer, device="cpu")
    assert scores.dtype == torch.float32
    assert tuple(scores.shape) == (DECODE.rows, DECODE.kv_block_stride)
    assert visible.dtype == torch.int32 and visible.tolist() == DECODE.visible_blocks()
    columns = torch.arange(scores.shape[1])[None, :]
    v = visible.long()[:, None]
    forced = (columns < DECODE.init_blocks) | ((columns >= v - DECODE.local_blocks) & (columns < v))
    sentinel = (columns >= v) | forced
    assert bool((scores[sentinel] == INVALID_SCORE).all())
    ranked = scores[~sentinel]
    assert bool(torch.isfinite(ranked).all()) and bool((ranked > -1.0e20).all())
    again, _ = score_surface(DECODE, layer, device="cpu")
    assert torch.equal(scores, again)


def test_score_surface_layers_and_stride():
    a, _ = score_surface(EXTEND, 5, device="cpu")
    b, _ = score_surface(EXTEND, 6, device="cpu")
    assert not torch.equal(a, b)
    assert layer_seed(EXTEND, 5) != layer_seed(EXTEND, 6)
    wide, _ = score_surface(EXTEND, 5, device="cpu", kv_block_stride=EXTEND.kv_block_stride + 32)
    assert torch.equal(wide[:, : a.shape[1]], a)
    assert bool((wide[:, a.shape[1] :] == INVALID_SCORE).all())
    with pytest.raises(ValueError):
        score_surface(EXTEND, 5, device="cpu", kv_block_stride=8)


def test_indexer_inputs_contract():
    a = indexer_inputs(EXTEND, 16, device="cpu")
    b = indexer_inputs(EXTEND, 32, device="cpu")
    pages = [(k + 127) // 128 for k in EXTEND.seq_lens]
    num_pages = sum(pages) + 1
    assert a["q"].dtype == torch.bfloat16 and tuple(a["q"].shape) == (EXTEND.rows, 16, 128)
    assert a["k_cache"].dtype == torch.uint8 and tuple(a["k_cache"].shape) == (num_pages, 32, 64)
    assert a["k_scale"].dtype == torch.uint8 and tuple(a["k_scale"].shape) == (num_pages, 2, 32, 4)
    assert a["cu_seqlens_q"].tolist() == [0, 40, 48] and a["cu_seqlens_q"].device.type == "cpu"
    assert a["seq_lens"].tolist() == list(EXTEND.seq_lens)
    table = a["page_table"]
    assert table.dtype == torch.int32 and tuple(table.shape) == (2, EXTEND.max_kv_len // 128)
    live = torch.cat([row[:n] for row, n in zip(table, pages)])
    assert live.unique().numel() == sum(pages)
    assert int(live.min()) >= 1 and int(live.max()) < num_pages
    assert int(table[1, pages[1] :].abs().sum()) == 0
    # Every layer shares the page table; the latents differ.
    assert torch.equal(a["page_table"], b["page_table"])
    assert not torch.equal(a["k_cache"], b["k_cache"]) and not torch.equal(a["q"], b["q"])
    again = indexer_inputs(EXTEND, 16, device="cpu")
    assert all(torch.equal(a[k], again[k]) for k in a)
    # Pages outside the tables stay zero; live centers decode to finite values.
    natural = a["k_scale"].permute(0, 2, 1, 3).reshape(num_pages, 32, 8).view(torch.float8_e4m3fn)
    centers = decode_nvfp4(a["k_cache"], natural)
    assert bool(torch.isfinite(centers).all())
    assert int(a["k_cache"][0].to(torch.int32).sum()) == 0
    assert float(centers[live.long()].abs().amax()) > 0
