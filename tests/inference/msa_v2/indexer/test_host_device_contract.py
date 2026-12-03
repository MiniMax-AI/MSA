"""Host/device contract of the public indexer wrapper.

Once the compile and occupancy caches are warm, a fresh ``plan()`` and its
runs pass under ``torch.cuda.set_sync_debug_mode("error")``. The content
check of ``validate_metadata()`` runs from ``plan()``/``refresh()`` only
behind ``MSA_V2_DEBUG_VALIDATE``.
"""

from __future__ import annotations

import pytest
import torch

from inference.msa_v2 import _debug_validate as debug_validate
from inference.msa_v2.indexer import BatchIndexerWithPagedKVCacheWrapper
from tests.inference.msa_v2.unified.inputs import make_indexer_inputs
from tests.inference.msa_v2.unified.metadata import make_step

pytestmark = pytest.mark.gpu


@pytest.fixture(params=["q8kv4", "q4kv4"])
def kv_format(request):
    return request.param


def _require_blackwell():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100 or SM103 is required")


def _inputs(kv_format):
    step = make_step((1, 4, 0, 7), (100, 5000, 64, 33333), seed=17)
    q_dtype = torch.bfloat16 if kv_format == "q4kv4" else torch.float8_e4m3fn
    inputs = make_indexer_inputs(step, layout="sglang", seed=17, q_dtype=q_dtype)
    return step, inputs


def test_plan_and_run_never_sync(kv_format):
    _require_blackwell()
    step, inputs = _inputs(kv_format)

    def plan_and_run():
        wrapper = BatchIndexerWithPagedKVCacheWrapper(kv_format=kv_format)
        wrapper.plan(step.cu_seqlens_q, step.seq_lens, step.page_table)
        indices, lengths = wrapper.run(inputs.q, inputs.cache.k_cache, inputs.cache.k_scale)
        return indices.clone(), lengths.clone()

    expected = plan_and_run()
    torch.cuda.synchronize()
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        actual = plan_and_run()
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    torch.cuda.synchronize()
    assert torch.equal(actual[0], expected[0]) and torch.equal(actual[1], expected[1])


def test_debug_switch_checks_plan_metadata(monkeypatch, kv_format):
    _require_blackwell()
    step, _ = _inputs(kv_format)
    calls = []
    original = BatchIndexerWithPagedKVCacheWrapper.validate_metadata

    def counting(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(BatchIndexerWithPagedKVCacheWrapper, "validate_metadata", counting)
    wrapper = BatchIndexerWithPagedKVCacheWrapper(kv_format=kv_format)
    monkeypatch.setattr(debug_validate, "ENABLED", False)
    wrapper.plan(step.cu_seqlens_q, step.seq_lens, step.page_table)
    assert not calls
    monkeypatch.setattr(debug_validate, "ENABLED", True)
    wrapper.refresh(step.seq_lens)
    assert calls == [1]
    # A KV length shorter than its request's queries is rejected.
    short = step.seq_lens.clone()
    short[3] = 1
    with pytest.raises(ValueError, match="seq_lens"):
        wrapper.refresh(short)
