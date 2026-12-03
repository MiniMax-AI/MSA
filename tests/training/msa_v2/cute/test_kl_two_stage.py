"""Two-stage KL public API, scaling, masking, and invocation ownership."""

import inspect

import pytest
import torch

from msa_v2 import kl
from msa_v2.kl.interface import _TWO_STAGE_COMPILE_CACHE
from tests.training.msa_v2.cute.testing import launch_and_sync, cosine_similarity


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("nonlocal_only", [False, True])
@pytest.mark.parametrize("scale_factor,loss_coeff", [(1.0, 1.0), (0.7, -0.3)])
@torch.inference_mode()
def test_two_stage_contract(
    cuda_device, shared, nonlocal_only, scale_factor, loss_coeff
):
    assert inspect.signature(kl.backward).parameters["method"].default == "2-k"
    torch.manual_seed(315)
    qlens, klens = [3, 5], [19, 33]
    nq, nk = sum(qlens), sum(klens)
    cu_q = torch.tensor([0, 3, nq], dtype=torch.int32, device=cuda_device)
    cu_k = torch.tensor([0, 19, nk], dtype=torch.int32, device=cuda_device)
    fragments = (
        torch.tensor([0, 0], dtype=torch.int32, device=cuda_device) if shared else None
    )
    q = torch.randn(nq, 128, 256, dtype=torch.bfloat16, device=cuda_device)
    k = torch.randn(nk, 1, 256, dtype=torch.bfloat16, device=cuda_device)
    qi = torch.randn(nq, 16, 128, dtype=torch.bfloat16, device=cuda_device)
    ki = torch.randn(nk, 1, 128, dtype=torch.bfloat16, device=cuda_device)
    topk = torch.full((1, nq, 128), -777, dtype=torch.int32, device=cuda_device)
    lengths = torch.empty((1, nq), dtype=torch.int32, device=cuda_device)
    lse = torch.empty(nq, 128, device=cuda_device)
    lsei = torch.empty(nq, 16, device=cuda_device)
    dqi_ref, dki_ref = (
        torch.zeros_like(qi, dtype=torch.float32),
        torch.zeros_like(ki, dtype=torch.float32),
    )
    st, si = 256**-0.5 * scale_factor, 128**-0.5 / scale_factor
    for row in range(nq):
        doc = int(row >= 3)
        kb = 0 if shared or doc == 0 else 19
        ke, qb = (19, 0) if doc == 0 else (nk, 3)
        visible = ke - kb - qlens[doc] + row - qb + 1
        local = (visible - 1) // 16
        blocks = list(reversed(range(local))) + [local]
        topk[0, row, : len(blocks)] = torch.tensor(blocks, device=cuda_device)
        lengths[0, row] = len(blocks)
        end = local * 16 if nonlocal_only else visible
        tq = q[row].float() @ k[kb : kb + end, 0].float().T * st
        sq = qi[row].float() @ ki[kb : kb + end, 0].float().T * si
        lse[row], lsei[row] = tq.logsumexp(-1), sq.logsumexp(-1)
        delta = (
            (sq.softmax(-1) - tq.softmax(-1).view(16, 8, end).mean(1))
            .bfloat16()
            .float()
        )
        dqi_ref[row] = delta @ ki[kb : kb + end, 0].float() * (si * loss_coeff / nq)
        dki_ref[kb : kb + end, 0] += delta.T @ qi[row].float() * (si * loss_coeff / nq)

    def launch(method="2-k", deterministic=False):
        return kl.backward(
            q,
            k,
            lse,
            qi,
            ki,
            lsei,
            topk,
            lengths,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_k,
            fragment_indices=fragments,
            sm_scale=st,
            sm_scale_i=si,
            loss_coeff=loss_coeff,
            ignore_local_block=nonlocal_only,
            method=method,
            deterministic=deterministic,
        )

    actual = launch_and_sync("two-stage-api", launch)
    for a, b in zip(actual, (dqi_ref, dki_ref)):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-3)
        assert cosine_similarity(a, b) >= 0.99999
    with pytest.raises(ValueError, match="requires method"):
        launch(deterministic=True)
    with pytest.raises(ValueError, match="method must"):
        launch(method="invalid")
    count = len(_TWO_STAGE_COMPILE_CACHE)
    other = launch_and_sync("two-stage-repeat", launch)
    assert len(_TWO_STAGE_COMPILE_CACHE) == count
    assert all(a.data_ptr() != b.data_ptr() for a, b in zip(actual, other))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        streamed = launch()
    stream.synchronize()
    for a, b in zip(streamed, (dqi_ref, dki_ref)):
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-3)
    if shared and nonlocal_only and scale_factor == 1.0:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = launch()
        saved_lengths = lengths.clone()
        lengths.zero_()
        graph.replay()
        torch.cuda.synchronize()
        for value in captured:
            assert torch.count_nonzero(value) == 0
        lengths.copy_(saved_lengths)
        graph.replay()
        torch.cuda.synchronize()
        for a, b in zip(captured, (dqi_ref, dki_ref)):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-3)
