"""API-contract validation for the inference prefill attention entry point."""

from __future__ import annotations

import pytest
import torch

from inference.msa_v2.attention import sparse_attn_fp8_prefill_func
from tests.inference.msa_v2.attention.reference import (
    make_full_span_topk,
    make_qkv,
)

pytestmark = pytest.mark.gpu

_KV_LEN = 4099


def _decode_inputs(qlen: int = 16):
    device = torch.device("cuda")
    q, kv = make_qkv(qlen, _KV_LEN, seed=0xC0, device=device)
    topk = make_full_span_topk(qlen, _KV_LEN, device=device)
    lengths = torch.full((1, qlen), 128, dtype=torch.int32, device=device)
    return q, kv, topk, lengths


def test_prefill_rejects_misaligned_topk() -> None:
    _decode_q, kv, topk, lengths = _decode_inputs()
    # Prefill q carries all 128 query heads of the single KV head.
    q = torch.empty((16, 128, 256), dtype=torch.float8_e4m3fn, device=kv.device)
    padded = torch.empty(topk.numel() + 4, dtype=torch.int32, device=kv.device)
    misaligned = padded[1 : 1 + topk.numel()].view(topk.shape)
    misaligned.copy_(topk)
    assert misaligned.is_contiguous() and misaligned.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="16-byte"):
        sparse_attn_fp8_prefill_func(q, kv, misaligned, topk_length=lengths)
