"""Host/device contract of the FlashInfer sparse decode wrappers.

``plan()`` and ``run()`` never read device tensors back to the host: once the
backend is loaded, a fresh plan and its runs pass under
``torch.cuda.set_sync_debug_mode("error")``. Metadata content checks and the
K/V page coverage check run only behind ``MSA_V1_DEBUG_VALIDATE`` and are
skipped during CUDA Graph capture.
"""

from __future__ import annotations

import pytest
import torch

from inference.msa_v1 import _debug_validate as debug_validate
from inference.msa_v1.attention.decode import bf16, q8kv8
from tests.inference.msa_v1.attention.decode.q8kv8.real_cases import (
    make_decode_attention_inputs,
)
from tests.inference.msa_v1.attention.decode.q8kv8.runtime import compile_module

pytestmark = pytest.mark.gpu

_WRAPPERS = {
    torch.bfloat16: bf16.BatchDecodeWithPagedKVCacheWrapper,
    torch.float8_e4m3fn: q8kv8.BatchDecodeWithPagedKVCacheWrapper,
}


def _require_backend() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    device = torch.device("cuda")
    if torch.cuda.get_device_capability(device) not in {(10, 0), (10, 3)}:
        pytest.skip("FlashInfer block-sparse decode requires SM100 or SM103")
    compile_module()
    return device


def _inputs(device, dtype, *, q_len=4, lengths=(385, 257, 1029)):
    return make_decode_attention_inputs(
        torch.tensor(lengths, dtype=torch.int32),
        seed=4242,
        device=device,
        q_len_per_req=q_len,
        page_layout="permuted",
        num_q_heads=64,
        num_kv_heads=4,
        dtype=dtype,
    )


def _plan(wrapper, inputs, *, seq_lens=None):
    wrapper.plan(
        inputs.topk_indices,
        inputs.page_table,
        inputs.seq_lens if seq_lens is None else seq_lens,
        q_len_per_req=inputs.q_len_per_req,
    )


def _run(wrapper, inputs, *, out=None, k_cache=None, v_cache=None):
    k_cache = inputs.k_cache if k_cache is None else k_cache
    v_cache = inputs.v_cache if v_cache is None else v_cache
    return wrapper.run(inputs.q, (k_cache, v_cache), out=out)


@pytest.mark.parametrize("dtype", _WRAPPERS, ids=("bf16", "q8kv8"))
def test_plan_and_run_never_sync(dtype):
    device = _require_backend()
    inputs = _inputs(device, dtype)
    warm = _WRAPPERS[dtype]()
    _plan(warm, inputs)
    expected = _run(warm, inputs).clone()
    torch.cuda.synchronize()

    fresh = _WRAPPERS[dtype]()
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        _plan(fresh, inputs)
        _run(fresh, inputs)
        actual = _run(fresh, inputs)
    finally:
        torch.cuda.set_sync_debug_mode(previous)
    torch.cuda.synchronize()
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("dtype", _WRAPPERS, ids=("bf16", "q8kv8"))
def test_debug_switch_runs_the_content_checks_outside_capture(monkeypatch, dtype):
    device = _require_backend()
    inputs = _inputs(device, dtype)
    wrapper = _WRAPPERS[dtype]()
    short = torch.zeros_like(inputs.seq_lens)
    pages = inputs.k_cache.shape[0]
    small_k = inputs.k_cache[: pages // 2]
    small_v = inputs.v_cache[: pages // 2]

    # Off (the default): plan() checks shapes only and accepts the contents.
    monkeypatch.setattr(debug_validate, "ENABLED", False)
    _plan(wrapper, inputs, seq_lens=short)
    torch.cuda.synchronize()

    # On: invalid metadata and an uncovering K/V cache are rejected.
    monkeypatch.setattr(debug_validate, "ENABLED", True)
    with pytest.raises(ValueError, match="full query chunk"):
        _plan(wrapper, inputs, seq_lens=short)
    duplicated = inputs.topk_indices.clone()
    duplicated[-1, 0, 0] = duplicated[-1, 0, 1]
    with pytest.raises(ValueError, match="unique"):
        wrapper.plan(
            duplicated,
            inputs.page_table,
            inputs.seq_lens,
            q_len_per_req=inputs.q_len_per_req,
        )
    _plan(wrapper, inputs)
    with pytest.raises(ValueError, match="does not cover"):
        _run(wrapper, inputs, k_cache=small_k, v_cache=small_v)
    expected = _run(wrapper, inputs).clone()

    # On, inside capture: the checks are skipped, so capture succeeds.
    out = torch.empty_like(expected)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        _run(wrapper, inputs, out=out)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, expected)
