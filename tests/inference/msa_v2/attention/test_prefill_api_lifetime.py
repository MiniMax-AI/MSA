"""Prefill public API and split lifetime regressions (suite lives in the CLI)."""

from __future__ import annotations

import pytest
import torch

from inference.msa_v2.attention import sparse_attn_fp8_prefill_func
from tests.inference.msa_v2.attention.correctness import check_attention
from tests.inference.msa_v2.attention.reference import make_boundary_topk

pytestmark = pytest.mark.gpu

PREFILL_HEADS = 128
HEAD_DIM = 256


@pytest.fixture(autouse=True)
def _fp32_reference_matmul():
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def _fp32_prefill_reference(q, kv, topk, lengths, cu_q, cu_k, scale):
    """Compute all output elements without rounding the oracle to BF16."""
    result = torch.empty(
        (q.shape[0], PREFILL_HEADS, 192), device=q.device, dtype=torch.float32
    )
    query_bounds, kv_bounds = cu_q.cpu().tolist(), cu_k.cpu().tolist()
    offsets = torch.arange(16, device=q.device)
    slots = torch.arange(128, device=q.device)
    for qs, qe, ks, ke in zip(query_bounds, query_bounds[1:], kv_bounds, kv_bounds[1:]):
        for start in range(qs, qe, 64):
            stop = min(qe, start + 64)
            positions = (topk[0, start:stop].long()[..., None] * 16 + offsets).flatten(
                1
            )
            live = (slots[None, :] < lengths[0, start:stop, None]).repeat_interleave(
                16, -1
            )
            causal = (
                ke
                - ks
                - (qe - qs)
                + torch.arange(start - qs, stop - qs, device=q.device)
            )
            valid = (
                live
                & (positions >= 0)
                & (positions < ke - ks)
                & (positions <= causal[:, None])
            )
            selected = (
                kv[:, 0]
                .index_select(0, (positions.clamp(0, ke - ks - 1) + ks).flatten())
                .reshape(stop - start, -1, HEAD_DIM)
                .float()
            )
            scores = torch.bmm(q[start:stop].float(), selected.transpose(1, 2)) * scale
            scores.masked_fill_(~valid[:, None, :], -torch.inf)
            empty = ~valid.any(-1)
            scores[empty] = 0
            probabilities = torch.softmax(scores, dim=-1)
            probabilities[empty] = 0
            result[start:stop] = torch.bmm(probabilities, selected[..., 64:])
    return result


def _prefill_inputs(q_len: int, kv_len: int, *, seed: int):
    device = torch.device("cuda")
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    q = (
        torch.randn(
            (q_len, PREFILL_HEADS, HEAD_DIM), generator=generator, device=device
        )
        * 0.5
    ).to(torch.float8_e4m3fn)
    kv = (
        torch.randn((kv_len, 1, HEAD_DIM), generator=generator, device=device) * 0.5
    ).to(torch.float8_e4m3fn)
    topk = torch.full((1, q_len, 128), -1, dtype=torch.int32, device=device)
    lengths = torch.empty((1, q_len), dtype=torch.int32, device=device)
    for token in range(q_len):
        local_block = (kv_len - q_len + token) // 16
        history = torch.randperm(
            local_block,
            generator=generator,
            device=device,
            dtype=torch.int64,
        )[:127]
        length = history.numel() + 1
        topk[0, token, : length - 1] = history.to(torch.int32)
        topk[0, token, length - 1] = local_block
        lengths[0, token] = length
    cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, kv_len], dtype=torch.int32, device=device)
    return q, kv, topk, lengths, cu_q, cu_k


def test_prefill_default_cu_seqlens_single_sequence() -> None:
    q_len, kv_len = 333, 4096
    q, kv, topk, lengths, cu_q, cu_k = _prefill_inputs(q_len, kv_len, seed=0x9F44)
    explicit = sparse_attn_fp8_prefill_func(
        q, kv, topk, topk_length=lengths, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k
    )
    defaulted = sparse_attn_fp8_prefill_func(q, kv, topk, topk_length=lengths)
    torch.cuda.synchronize()
    assert torch.equal(explicit, defaulted)


def test_prefill_return_lse_shapes() -> None:
    q_len, kv_len = 333, 4096
    q, kv, topk, lengths, _, _ = _prefill_inputs(q_len, kv_len, seed=0x9F55)
    out, lse = sparse_attn_fp8_prefill_func(
        q, kv, topk, topk_length=lengths, return_lse=True
    )
    torch.cuda.synchronize()
    assert out.shape == (q_len, PREFILL_HEADS, 192) and out.dtype == torch.bfloat16
    assert lse.shape == (q_len, PREFILL_HEADS) and lse.dtype == torch.float32
    assert torch.isfinite(lse).all()


@pytest.mark.parametrize(
    "q_lens,kv_lens",
    [
        ([1], [8192]),
        ([16], [8192]),
        ([0, 3, 0, 13], [17, 4097, 0, 8192]),
    ],
)
@pytest.mark.parametrize("partial", [False, True], ids=["full", "partial"])
def test_prefill_smallq_cluster_lifetime(q_lens, kv_lens, partial) -> None:
    """Run with racecheck to cover peer publication and inactive split CTAs."""
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(0x9F77 + partial)
    q = (
        torch.randn((sum(q_lens), 128, 256), device=device, generator=generator) * 0.5
    ).to(torch.float8_e4m3fn)
    kv = (
        torch.randn((sum(kv_lens), 1, 256), device=device, generator=generator) * 0.5
    ).to(torch.float8_e4m3fn)
    cu_q, cu_k = [0], [0]
    topk_parts, length_parts = [], []
    boundaries = (0, 1, 8, 9, 16, 17, 24, 25, 32, 33, 64, 65, 127, 128)
    scale = 0.046875
    for q_len, kv_len in zip(q_lens, kv_lens):
        live = [
            boundaries[i % len(boundaries)] if partial else 128 for i in range(q_len)
        ]
        topk, lengths = make_boundary_topk(q_len, kv_len, live, device=device)
        topk_parts.append(topk)
        length_parts.append(lengths)
        cu_q.append(cu_q[-1] + q_len)
        cu_k.append(cu_k[-1] + kv_len)
    topk = torch.cat(topk_parts, dim=1)
    lengths = torch.cat(length_parts, dim=1)
    cu_q = torch.tensor(cu_q, device=device, dtype=torch.int32)
    cu_k = torch.tensor(cu_k, device=device, dtype=torch.int32)
    expected = _fp32_prefill_reference(q, kv, topk, lengths, cu_q, cu_k, scale)
    out = torch.empty_like(expected, dtype=torch.bfloat16)
    first = None
    for _ in range(3):
        out.fill_(float("nan"))
        returned = sparse_attn_fp8_prefill_func(
            q,
            kv,
            topk,
            topk_length=lengths,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            softmax_scale=scale,
            out=out,
        )
        torch.cuda.synchronize()
        assert returned is out
        result = check_attention(out, expected, "prefill")
        assert result["passed"], result
        assert bool((out[lengths[0] == 0] == 0).all())
        if first is None:
            first = out.clone()
        else:
            assert torch.equal(out, first)
