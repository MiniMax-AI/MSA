"""Regression for the full public softmax-scale domain of empty rows."""

import pytest
import torch
from tests.inference.msa_v2.attention.q8kv8.gqa128.test_paged_prefill import (
    _make_case,
    _require_blackwell,
)


pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("sm_scale", [1.0 / 16.0, 1.0, 2.0])
def test_paged_empty_rows_with_custom_softmax_scale(sm_scale):
    device = _require_blackwell()
    from inference.msa_v2.attention.interface import BatchAttentionWithPagedKVCacheWrapper

    # 257 query rows run the paged prefill on SM100 and SM103 alike.
    case = _make_case([257], [512], seed=731, device=device)
    case.topk_length.zero_()
    case.topk_indices.fill_(1000000)
    op = BatchAttentionWithPagedKVCacheWrapper()
    op.plan(
        torch.tensor([0, 257], dtype=torch.int32),
        torch.tensor([512], dtype=torch.int32, device=device),
        case.page_table,
        kv_dtype=case.kv_pages.dtype,
        sm_scale=sm_scale,
        max_kv_len=512,
    )
    result = op.run(case.q, case.kv_pages, case.topk_indices, case.topk_length)
    torch.cuda.synchronize()
    assert op._route == "paged_rows"
    assert torch.isfinite(result).all()
    assert (result.view(torch.int16) == 0).all()
