"""Per-forward cutoffs of the shared TopK stage's one-row dispatch (host only, no GPU).

The SM103 65536-block FP32 dispatch of ``InferenceIndexerTopkSm100`` has two
cutoffs: ``wide_one_row_max_rows`` (row-table launches below it select every
row on one doubled-thread CTA) and ``word_prefilter_min_words`` (rows of at
least that many ranked 32-block words bound their selection by the word maxima
before any radix pass). Both are static host configuration of the forward that
builds the stage: the Q8KV4 forward keeps the stage's defaults, the Q4KV4
paged forward passes its own. With faked device limits and no CUDA device,
this checks that the defaults are the module values, that explicit cutoffs are
kept and inherited by every one-row CTA variant the dispatch launches, that
invalid cutoffs are rejected, and that the two indexers' forwards configure
their TopK stage as intended. It also checks that the staged-row selectors
bound their shared-memory slot by the tier.
"""

from __future__ import annotations

import cuda.bindings.driver as driver
import pytest

from inference.msa_v2.indexer.common import topk
from inference.msa_v2.indexer.common.topk import (
    HYBRID_RADIX_MIN_BLOCKS,
    InferenceIndexerTopkSm100,
    _BulkRowSelector,
    _DeviceLimits,
    _SplitRowSelector,
)
from inference.msa_v2.indexer.q4kv4.score_topk import (
    Q4_TOPK_WORD_PREFILTER_MIN_WORDS,
    TOPK_WIDE_ONE_ROW_MAX_ROWS,
    InferenceIndexerQ4ForwardSm100,
)
from inference.msa_v2.indexer.q8kv4 import score as q8_score
from inference.msa_v2.indexer.q8kv4.score_topk import (
    InferenceIndexerForwardSm100 as Q8InferenceIndexerForwardSm100,
)
from tests.inference.msa_v2.device_limits_fixtures import B300_LIMITS

TIERS = (4096, 8192, 16384, 32768, 65536)
# An SM103 device as the selector queries it: the measured 148-SM part.
SM103_LIMITS = _DeviceLimits(
    sm_count=B300_LIMITS.sm_count,
    max_threads_per_sm=2048,
    max_smem_per_sm=233472,
    max_regs_per_sm=65536,
    max_smem_per_cta=232448,
    max_ctas_per_sm=32,
    l2_bytes=132644864,
    native_sm103=True,
)


def _selector(max_kv_blocks: int = 65536, **cutoffs) -> InferenceIndexerTopkSm100:
    """The Q8KV4 / Q4KV4 forwards' TopK configuration on the faked device."""

    return InferenceIndexerTopkSm100(
        use_pdl=True,
        max_kv_blocks=max_kv_blocks,
        threads_per_cta=256 if max_kv_blocks <= 8192 else 512,
        stage_row_in_smem=True,
        few_row_selector=True,
        few_row_bulk_rows=True,
        _device_limits=SM103_LIMITS,
        **cutoffs,
    )


def _fake_sm103_device(monkeypatch) -> None:
    """Answer the forwards' construction-time device queries without a GPU."""

    monkeypatch.setattr(topk, "_query_device_limits", lambda: SM103_LIMITS)
    # The Q8KV4 score GEMM sizes its grids from the SM and CTA-pair counts.
    monkeypatch.setattr(
        q8_score,
        "device_capacity",
        lambda: (B300_LIMITS.sm_count, B300_LIMITS.clusters[2]),
    )
    attribute = driver.CUdevice_attribute
    capability = {
        attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: 10,
        attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: 3,
    }
    monkeypatch.setattr(
        driver,
        "cuCtxGetDevice",
        lambda: (driver.CUresult.CUDA_SUCCESS, driver.CUdevice(0)),
    )
    monkeypatch.setattr(
        driver,
        "cuDeviceGetAttribute",
        lambda name, device: (driver.CUresult.CUDA_SUCCESS, capability[name]),
    )


def test_default_cutoffs_are_the_module_values():
    selector = _selector()
    assert selector.wide_one_row_max_rows == topk.WIDE_ONE_ROW_MAX_ROWS == 0
    assert selector.word_prefilter_min_words == topk.WORD_PREFILTER_MIN_WORDS == 1024


def test_explicit_cutoffs_reach_every_one_row_variant():
    selector = _selector(wide_one_row_max_rows=2048, word_prefilter_min_words=256)
    assert (selector.wide_one_row_max_rows, selector.word_prefilter_min_words) == (2048, 256)
    # The variants ``_dispatch`` launches on the 65536-block tier: solo and
    # regular doubled-thread CTAs, regular one-row CTAs, and the one-row CTAs
    # of the hybrid launch that leave short rows to the warp-per-row grid.
    variants = (
        selector._one_row_variant(1024, solo_row=True),
        selector._one_row_variant(1024),
        selector._one_row_variant(512),
        selector._one_row_variant(512, min_row_blocks=HYBRID_RADIX_MIN_BLOCKS),
    )
    for variant in variants:
        assert variant.q_per_cta == 1
        assert variant.word_prefilter, "SM103 one-row CTAs of the tier prefilter by word maxima"
        assert (variant.wide_one_row_max_rows, variant.word_prefilter_min_words) == (2048, 256)
    assert variants[0].solo_row and not variants[1].solo_row
    assert variants[3].min_row_blocks == HYBRID_RADIX_MIN_BLOCKS


def test_word_prefilter_cutoff_accepts_the_ranked_slots():
    # 128 - init_blocks - local_blocks ranked slots: the bound is their count-th
    # largest word maximum, so that many words is the smallest valid cutoff.
    selector = _selector(word_prefilter_min_words=127)
    assert selector.need == 127
    assert selector.word_prefilter_min_words == 127


@pytest.mark.parametrize(
    "cutoffs",
    [
        {"wide_one_row_max_rows": -1},
        {"wide_one_row_max_rows": True},
        {"wide_one_row_max_rows": 2048.0},
        {"word_prefilter_min_words": 126},
        {"word_prefilter_min_words": 0},
        {"word_prefilter_min_words": 256.0},
    ],
)
def test_invalid_cutoffs_are_rejected(cutoffs):
    with pytest.raises(ValueError):
        _selector(**cutoffs)


@pytest.mark.parametrize("max_kv_blocks", TIERS)
def test_q4kv4_forward_passes_its_cutoffs(monkeypatch, max_kv_blocks):
    _fake_sm103_device(monkeypatch)
    # The paged / row-window forward of the unified indexer.
    forward = InferenceIndexerQ4ForwardSm100(max_kv_blocks=max_kv_blocks, sm103=True)
    assert forward.topk.wide_one_row_max_rows == TOPK_WIDE_ONE_ROW_MAX_ROWS == 2048
    # It bounds rows by word maxima from 512 words.
    assert forward.topk.word_prefilter_min_words == Q4_TOPK_WORD_PREFILTER_MIN_WORDS == 512


@pytest.mark.parametrize("max_kv_blocks", TIERS)
def test_q8kv4_forward_keeps_the_stage_defaults(monkeypatch, max_kv_blocks):
    _fake_sm103_device(monkeypatch)
    forward = Q8InferenceIndexerForwardSm100(
        max_kv_blocks=max_kv_blocks, paged=True, scale_split=True
    )
    assert forward.topk.wide_one_row_max_rows == topk.WIDE_ONE_ROW_MAX_ROWS == 0
    assert forward.topk.word_prefilter_min_words == topk.WORD_PREFILTER_MIN_WORDS == 1024


@pytest.mark.parametrize("tier", TIERS[:-1])
def test_staged_row_slot_holds_at_most_the_tier(tier):
    """A staged row never reaches past the tier's blocks, so its slot fits one
    CTA on any score-row stride; a slot of the 1M-token capacity stride does not."""

    device = dict(
        topk=128,
        block_size=16,
        max_kv_blocks=tier,
        use_pdl=True,
        sm_count=SM103_LIMITS.sm_count,
        max_smem_per_sm=SM103_LIMITS.max_smem_per_sm,
        max_smem_per_cta=SM103_LIMITS.max_smem_per_cta,
        max_ctas_per_sm=SM103_LIMITS.max_ctas_per_sm,
    )
    selectors = (
        _BulkRowSelector(**device),
        _SplitRowSelector(row_warps=4, **device),
        _SplitRowSelector(row_warps=16, cta_resolve=True, chunked_stage=True, **device),
    )
    for selector in selectors:
        assert selector.max_slot_elems == tier
        assert selector.slot_offset + 4 * tier <= SM103_LIMITS.max_smem_per_cta
        assert selector.slot_offset + 4 * TIERS[-1] > SM103_LIMITS.max_smem_per_cta
