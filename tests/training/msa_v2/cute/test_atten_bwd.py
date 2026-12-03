"""Full real-case correctness suite for attention backward."""

from __future__ import annotations

import itertools
import math

import pytest
import torch

from msa_v2 import attention
from msa_v2.attention import interface as attention_interface
from msa_v2.attention.bwd import fp8_probability
from msa_v2.attention.bwd.fp8_probability import (
    FP8_P_LOG2_BIAS,
    FP8_P_REBASE_LOG2_MARGIN,
)
from msa_v2.attention.fwd.atten_fwd_fp8_sm100 import SparseAttentionForwardSm100Fp8
from tests.training.msa_v2.cute.cases import MsaTestCase
from tests.training.msa_v2.cute.testing import (
    BLOCK_SIZE,
    HEAD_DIM,
    HEAD_DIM_V,
    Q_HEADS,
    assert_zero,
    attention_bwd_full_reference,
    case_seed,
    cosine_similarity,
    cuda_generator,
    launch_and_sync,
    materialize_metadata,
    random_bf16,
    selected_token_counts,
)

pytestmark = [pytest.mark.gpu, pytest.mark.acceptance]


def _fp8_probability_ste_reference(
    q: torch.Tensor,
    kv: torch.Tensor,
    topk: torch.Tensor,
    topk_length: torch.Tensor,
    *,
    q_offset: int,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replay the native FP8 forward and expose logical-P STE gradients."""

    outputs = []
    lses = []
    token_in_block = torch.arange(BLOCK_SIZE, device=q.device)
    scale_log2 = softmax_scale * math.log2(math.e)
    margin_score = FP8_P_REBASE_LOG2_MARGIN / scale_log2
    for q_idx in range(q.shape[0]):
        length = int(topk_length[0, q_idx].item())
        block_ids = topk[0, q_idx, :length].long()
        token_ids = (
            block_ids[:, None] * BLOCK_SIZE + token_in_block[None, :]
        ).flatten()
        valid = (token_ids < q_offset + q_idx + 1) & (token_ids < kv.shape[0])
        q_row = q[q_idx].float()
        k_rows = kv[token_ids.clamp(max=kv.shape[0] - 1), 0].float()
        raw_scores = torch.mm(q_row, k_rows.T)
        scores = raw_scores * softmax_scale
        scores = scores.masked_fill(~valid[None, :], -torch.inf)
        lse = torch.logsumexp(scores, dim=-1)
        logical_probability = torch.exp(scores - lse[:, None])

        source_steps = (length + 7) // 8
        masked_steps = []
        full_steps = []
        for source_step in range(source_steps):
            step_begin = source_step * 128
            step_end = min(step_begin + 128, token_ids.numel())
            step_is_full = step_end - step_begin == 128 and bool(
                valid[step_begin:step_end].all().item()
            )
            (full_steps if step_is_full else masked_steps).append(source_step)
        issued_steps = masked_steps + full_steps

        quantized_probability = torch.zeros_like(logical_probability)
        running_max = torch.full_like(lse, -torch.inf)
        lse_log2 = lse * math.log2(math.e)
        for source_step in issued_steps:
            step_begin = source_step * 128
            step_end = min(step_begin + 128, token_ids.numel())
            step_valid = valid[step_begin:step_end]
            step_scores = raw_scores[:, step_begin:step_end].masked_fill(
                ~step_valid[None, :], -torch.inf
            )
            tile_max = step_scores.amax(dim=-1)
            running_max = torch.where(
                tile_max > running_max + margin_score,
                tile_max,
                running_max,
            )
            numerator = torch.exp2(
                step_scores * scale_log2
                - running_max[:, None] * scale_log2
                + FP8_P_LOG2_BIAS
            )
            numerator = numerator.to(torch.float8_e4m3fn).float()
            row_scale = torch.exp2(
                running_max * scale_log2 - lse_log2 - FP8_P_LOG2_BIAS
            )
            quantized_probability[:, step_begin:step_end] = (
                numerator * row_scale[:, None]
            )

        probability = logical_probability + (
            quantized_probability - logical_probability
        ).detach()
        v_rows = k_rows[:, HEAD_DIM - HEAD_DIM_V :]
        outputs.append(torch.mm(probability, v_rows))
        lses.append(lse)
    return torch.stack(outputs), torch.stack(lses)


@torch.inference_mode()
@pytest.mark.parametrize(
    "deterministic",
    [False, True],
    ids=["atomic", "deterministic"],
)
def test_atten_bwd_real_cases(
    msa_case: MsaTestCase,
    cuda_device: torch.device,
    deterministic: bool,
) -> None:
    case = msa_case.rank_case
    generator = cuda_generator(cuda_device, case_seed(msa_case, 29))
    cu_q, cu_kv, fragments, topk, topk_length = materialize_metadata(case, cuda_device)
    shape_q = (case.total_q, Q_HEADS, HEAD_DIM)
    shape_kv = (case.total_kv, 1, HEAD_DIM)
    if msa_case.structured:
        q = torch.zeros(shape_q, dtype=torch.bfloat16, device=cuda_device)
        kv = torch.zeros(shape_kv, dtype=torch.bfloat16, device=cuda_device)
    else:
        q = random_bf16(shape_q, device=cuda_device, generator=generator)
        kv = random_bf16(shape_kv, device=cuda_device, generator=generator)
    dout_shape = (case.total_q, Q_HEADS, HEAD_DIM_V)

    if msa_case.structured:
        out = torch.zeros(dout_shape, dtype=torch.bfloat16, device=cuda_device)
        dout = torch.zeros_like(out)
        lse = (
            selected_token_counts(case, cuda_device)
            .float()
            .log()[:, None]
            .expand(-1, Q_HEADS)
            .clone()
        )
        dq_ref = None
        dkv_ref = None
    else:
        dout = random_bf16(
            dout_shape, device=cuda_device, generator=generator, scale=0.1
        )
        out, lse, dq_ref, dkv_ref = attention_bwd_full_reference(
            q, kv, dout, case, topk, topk_length
        )

    dkv_accum = None
    if msa_case.item_id % 8 == 0:
        padded_total_k = case.total_kv + len(case.fragments) * 64
        dkv_accum = torch.zeros(
            (1, padded_total_k * HEAD_DIM),
            dtype=torch.float32,
            device=cuda_device,
        )

    def launch():
        if dkv_accum is not None:
            dkv_accum.zero_()
        return attention.backward(
            q,
            kv,
            dout,
            out,
            lse,
            topk,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            fragment_indices=fragments,
            topk_length=topk_length,
            dkv_accum=dkv_accum,
            max_seqlen_kv=case.max_seqlen_kv,
            deterministic=deterministic,
        )

    dq, dkv = launch_and_sync(
        f"attention-bwd-{'deterministic' if deterministic else 'atomic'}",
        launch,
    )
    assert bool(torch.isfinite(dq).all().item())
    assert bool(torch.isfinite(dkv).all().item())

    if msa_case.structured:
        assert_zero(dq, atol=0.0, name="structured dQ")
        assert_zero(dkv, atol=0.0, name="structured dKV")
        return

    assert dq_ref is not None and dkv_ref is not None
    torch.testing.assert_close(dq.float(), dq_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(dkv.float(), dkv_ref, atol=2e-2, rtol=2e-2)

    if deterministic and msa_case.item_id % 16 == 0:
        expected_dq = dq.clone()
        expected_dkv = dkv.clone()
        actual_dq, actual_dkv = launch_and_sync(
            "attention-bwd-deterministic-repeat",
            launch,
        )
        torch.testing.assert_close(actual_dq, expected_dq, rtol=0.0, atol=0.0)
        torch.testing.assert_close(actual_dkv, expected_dkv, rtol=0.0, atol=0.0)


@torch.inference_mode()
@pytest.mark.parametrize(
    "deterministic", [False, True], ids=["atomic", "deterministic"]
)
def test_atten_bwd_single_sequence(
    cuda_device: torch.device,
    deterministic: bool,
) -> None:
    """Cover CP=1 and the 512-query empty-tile dQ race on both paths."""

    q_len = 512
    generator = cuda_generator(cuda_device, 20260829)
    q = random_bf16(
        (q_len, Q_HEADS, HEAD_DIM),
        device=cuda_device,
        generator=generator,
    )
    kv = random_bf16(
        (q_len, 1, HEAD_DIM),
        device=cuda_device,
        generator=generator,
    )
    cu = torch.tensor((0, q_len), dtype=torch.int32, device=cuda_device)
    visible_blocks = (
        torch.div(
            torch.arange(q_len, dtype=torch.int32, device=cuda_device),
            BLOCK_SIZE,
            rounding_mode="floor",
        )
        + 1
    )
    slots = torch.arange(128, dtype=torch.int32, device=cuda_device)
    topk = torch.where(slots[None, :] < visible_blocks[:, None], slots[None, :], -1)[
        None
    ].contiguous()
    topk_length = visible_blocks[None].clone()
    topk_length[:, -128:] = 0
    out, lse = launch_and_sync(
        "attention-fwd-single-sequence",
        lambda: attention.forward(
            q,
            kv,
            topk,
            cu_seqlens_q=cu,
            cu_seqlens_kv=cu,
            topk_length=topk_length,
            return_lse=True,
        ),
    )
    dout = random_bf16(
        out.shape,
        device=cuda_device,
        generator=generator,
        scale=0.1,
    )

    def launch():
        return attention.backward(
            q,
            kv,
            dout,
            out,
            lse,
            topk,
            cu_seqlens_q=cu,
            cu_seqlens_kv=cu,
            topk_length=topk_length,
            max_seqlen_kv=q_len,
            deterministic=deterministic,
        )

    expected = launch_and_sync("attention-bwd-single-sequence", launch)
    assert_zero(expected[0][-128:], atol=0.0, name="empty-topK dQ")
    if not deterministic:
        return
    actual = launch_and_sync("attention-bwd-single-sequence-repeat", launch)
    for actual_tensor, expected_tensor in zip(actual, expected):
        torch.testing.assert_close(
            actual_tensor,
            expected_tensor,
            rtol=0.0,
            atol=0.0,
        )


@pytest.mark.parametrize("kv_len", [64, 529])
def test_atten_bwd_deterministic_single_sequence(
    cuda_device: torch.device,
    kv_len: int,
) -> None:
    """Check unsorted TopK across writer groups, full gradients, and repeats."""

    q_len = 64
    generator = cuda_generator(cuda_device, 20260829)
    q = random_bf16(
        (q_len, Q_HEADS, HEAD_DIM),
        device=cuda_device,
        generator=generator,
    )
    kv = random_bf16(
        (kv_len, 1, HEAD_DIM),
        device=cuda_device,
        generator=generator,
    )
    cu = torch.tensor((0, q_len), dtype=torch.int32, device=cuda_device)
    cu_kv = torch.tensor((0, kv_len), dtype=torch.int32, device=cuda_device)
    topk = torch.full(
        (1, q_len, 128),
        -1,
        dtype=torch.int32,
        device=cuda_device,
    )
    topk_length = torch.div(
        torch.arange(1, q_len + 1, dtype=torch.int32, device=cuda_device)
        + kv_len
        - q_len
        + 15,
        16,
        rounding_mode="floor",
    )[None, :]
    for query in range(q_len):
        local_block = (kv_len - q_len + query) // BLOCK_SIZE
        topk[0, query, :local_block] = torch.randperm(
            local_block, generator=generator, device=cuda_device, dtype=torch.int32
        )
        topk[0, query, local_block] = local_block
    out, lse = launch_and_sync(
        "attention-fwd-single-sequence",
        lambda: attention.forward(
            q,
            kv,
            topk,
            cu_seqlens_q=cu,
            cu_seqlens_kv=cu_kv,
            topk_length=topk_length,
            return_lse=True,
        ),
    )
    dout = random_bf16(
        out.shape,
        device=cuda_device,
        generator=generator,
        scale=0.1,
    )
    # Every causal block is selected, in an unordered traversal. A dense
    # autograd oracle is independent of the sparse writer-rank implementation.
    q_ref = q.float().requires_grad_()
    kv_ref = kv.float().requires_grad_()
    scores = torch.einsum("qhd,kd->hqk", q_ref, kv_ref[:, 0]) / math.sqrt(HEAD_DIM)
    causal = torch.arange(kv_len, device=cuda_device)[None, :] <= (
        kv_len - q_len + torch.arange(q_len, device=cuda_device)[:, None]
    )
    probabilities = scores.masked_fill(~causal[None], -torch.inf).softmax(dim=-1)
    reference = torch.einsum(
        "hqk,kd->qhd", probabilities, kv_ref[:, 0, HEAD_DIM - HEAD_DIM_V :]
    )
    reference.backward(dout.float())

    def launch():
        return attention.backward(
            q,
            kv,
            dout,
            out,
            lse,
            topk,
            cu_seqlens_q=cu,
            cu_seqlens_kv=cu_kv,
            topk_length=topk_length,
            max_seqlen_kv=kv_len,
            deterministic=True,
        )

    expected = launch_and_sync("attention-bwd-single-sequence", launch)
    for actual_tensor, reference_tensor in zip(expected, (q_ref.grad, kv_ref.grad)):
        assert bool(torch.isfinite(actual_tensor).all().item())
        torch.testing.assert_close(
            actual_tensor.float(), reference_tensor, rtol=2e-2, atol=2e-2
        )
    actual = launch_and_sync("attention-bwd-single-sequence-repeat", launch)
    for actual_tensor, expected_tensor in zip(actual, expected):
        torch.testing.assert_close(
            actual_tensor,
            expected_tensor,
            rtol=0.0,
            atol=0.0,
        )



def test_fp8_probability_backward_matches_native_forward_ste() -> None:
    """Cover masked-first ordering and a lazy-max rebase after step zero."""

    forward_kernel = SparseAttentionForwardSm100Fp8(head_dim=HEAD_DIM)
    assert forward_kernel.rebase_log2_margin == FP8_P_REBASE_LOG2_MARGIN
    assert forward_kernel.p_log2_bias == FP8_P_LOG2_BIAS

    torch.manual_seed(20260827)
    q_len = 4
    kv_len = 512
    q_offset = kv_len - q_len
    softmax_scale = HEAD_DIM**-0.5
    q_source = (
        torch.randn(q_len, Q_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        * 0.03125
        + 1.0
    )
    kv_source = (
        torch.randn(kv_len, 1, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        * 0.03125
    )
    for source_step, offset in enumerate((0.0, 0.1, 0.2, -0.3)):
        kv_source[source_step * 128 : (source_step + 1) * 128].add_(offset)
    q_fp8 = q_source.to(torch.float8_e4m3fn)
    kv_fp8 = kv_source.to(torch.float8_e4m3fn)
    q = q_fp8.to(torch.bfloat16).requires_grad_(True)
    kv = kv_fp8.to(torch.bfloat16).requires_grad_(True)
    cu_q = torch.tensor((0, q_len), dtype=torch.int32, device="cuda")
    cu_kv = torch.tensor((0, kv_len), dtype=torch.int32, device="cuda")
    topk = torch.full(
        (1, q_len, 128),
        -1,
        dtype=torch.int32,
        device="cuda",
    )
    topk_length = torch.full(
        (1, q_len),
        32,
        dtype=torch.int32,
        device="cuda",
    )
    topk[:, :, :32] = torch.arange(32, dtype=torch.int32, device="cuda")

    out, lse = launch_and_sync(
        "attention-fwd-fp8-for-bwd",
        lambda: attention.forward(
            q_fp8,
            kv_fp8,
            topk,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            topk_length=topk_length,
            softmax_scale=softmax_scale,
            return_lse=True,
        ),
    )
    out_ref, lse_ref = _fp8_probability_ste_reference(
        q,
        kv,
        topk,
        topk_length,
        q_offset=q_offset,
        softmax_scale=softmax_scale,
    )
    torch.testing.assert_close(lse, lse_ref, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out.float(), out_ref, atol=3e-2, rtol=3e-2)

    dout = torch.randn_like(out)
    dq_ref, dkv_ref = torch.autograd.grad(out_ref, (q, kv), dout.float())
    dq, dkv = launch_and_sync(
        "attention-bwd-fp8-probability",
        lambda: attention.backward(
            q.detach(),
            kv.detach(),
            dout,
            out,
            lse,
            topk,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            topk_length=topk_length,
            softmax_scale=softmax_scale,
            max_seqlen_kv=kv_len,
            sparse_attn_p_mode="fp8",
            q_fp8=q_fp8,
            kv_fp8=kv_fp8,
        ),
    )
    assert bool(torch.isfinite(dq).all().item())
    assert bool(torch.isfinite(dkv).all().item())
    assert cosine_similarity(dq, dq_ref) > 0.99
    assert cosine_similarity(dkv, dkv_ref) > 0.99


def _sparse_bf16_backward_reference(q, kv, dout, topk, lengths, *, q_offset):
    """Independent dense FP32 reference with a mask built from active slots."""
    rows = q.shape[0]
    keys = torch.arange(kv.shape[0], device=q.device)
    slots = torch.arange(topk.shape[-1], device=q.device)
    selected = (
        (topk[0, :, :, None] == keys[None, None, :] // BLOCK_SIZE)
        & (slots[None, :, None] < lengths[0, :, None, None])
    ).any(dim=1)
    selected &= keys[None, :] <= q_offset + torch.arange(rows, device=q.device)[:, None]
    scores = torch.einsum("qhd,kd->qhk", q.float(), kv[:, 0].float()) * HEAD_DIM**-0.5
    scores.masked_fill_(~selected[:, None, :], -torch.inf)
    lse = torch.logsumexp(scores, dim=-1)
    probability = torch.exp(scores - lse[:, :, None])
    probability = torch.where(selected[:, None, :], probability, 0.0)
    values = kv[:, 0, HEAD_DIM - HEAD_DIM_V :].float()
    out = torch.einsum("qhk,kd->qhd", probability, values).to(torch.bfloat16)
    dp = torch.einsum("qhd,kd->qhk", dout.float(), values)
    dpsum = (out.float() * dout.float()).sum(dim=-1)
    ds = probability * (dp - dpsum[:, :, None])
    dq = torch.einsum("qhk,kd->qhd", ds, kv[:, 0].float()) * HEAD_DIM**-0.5
    dkv = torch.einsum("qhk,qhd->kd", ds, q.float()) * HEAD_DIM**-0.5
    dkv[:, HEAD_DIM - HEAD_DIM_V :] += torch.einsum(
        "qhk,qhd->kd", probability, dout.float()
    )
    return out, lse, dq, dkv[:, None]


@pytest.mark.parametrize(
    "deterministic", [False, True], ids=["atomic", "deterministic"]
)
@pytest.mark.parametrize("probability_mode", ["", "fp8"], ids=["bf16", "fp8-p"])
@pytest.mark.parametrize("pattern", ["none", "all", "alternating", "boundaries"])
@pytest.mark.parametrize("shared_kv", [False, True], ids=["varlen", "fragments"])
@pytest.mark.parametrize("repeats", [1, 24], ids=["15q", "360q"])
def test_atten_bwd_empty_topk(
    cuda_device: torch.device,
    deterministic: bool,
    probability_mode: str,
    pattern: str,
    shared_kv: bool,
    repeats: int,
) -> None:
    """Empty queries cannot read dO or contribute to shared-prefix KV gradients.

    The three-sequence group is repeated ``repeats`` times; 360 queries exceed one CTA
    per SM, so a persistent CTA walks several queries with empty ones in between.
    """
    group_q, group_kv = (3, 5, 7), (35, 32, 35)
    group_roots = (0, 0, 2) if shared_kv else (0, 1, 2)
    q_bounds = tuple(itertools.accumulate((0,) + group_q * repeats))
    kv_bounds = tuple(itertools.accumulate((0,) + group_kv * repeats))
    roots = tuple(
        len(group_q) * group + root for group in range(repeats) for root in group_roots
    )
    total_q, total_kv = q_bounds[-1], kv_bounds[-1]
    generator = cuda_generator(cuda_device, 20260829)
    q = random_bf16(
        (total_q, Q_HEADS, HEAD_DIM), device=cuda_device, generator=generator
    )
    kv = random_bf16((total_kv, 1, HEAD_DIM), device=cuda_device, generator=generator)
    dout = random_bf16(
        (total_q, Q_HEADS, HEAD_DIM_V),
        device=cuda_device,
        generator=generator,
        scale=0.1,
    )
    q_fp8 = q.to(torch.float8_e4m3fn) if probability_mode else None
    kv_fp8 = kv.to(torch.float8_e4m3fn) if probability_mode else None
    if probability_mode:
        q, kv = q_fp8.to(torch.bfloat16), kv_fp8.to(torch.bfloat16)
    cu_q = torch.tensor(q_bounds, dtype=torch.int32, device=cuda_device)
    cu_kv = torch.tensor(kv_bounds, dtype=torch.int32, device=cuda_device)
    fragments = (
        torch.tensor(roots, dtype=torch.int32, device=cuda_device)
        if shared_kv
        else None
    )
    topk = torch.full((1, total_q, 128), -1, dtype=torch.int32, device=cuda_device)
    lengths = torch.empty((1, total_q), dtype=torch.int32, device=cuda_device)
    for batch, root in enumerate(roots):
        begin, end = q_bounds[batch : batch + 2]
        kv_len = kv_bounds[batch + 1] - kv_bounds[root]
        for row in range(begin, end):
            local_block = (kv_len - (end - begin) + row - begin) // BLOCK_SIZE
            # Deliberately discrete, unsorted nonlocal blocks; local stays last.
            blocks = list(range(local_block - 1, -1, -2)) + [local_block]
            topk[0, row, : len(blocks)] = torch.tensor(
                blocks, dtype=torch.int32, device=cuda_device
            )
            lengths[0, row] = len(blocks)
    empty = torch.zeros(total_q, dtype=torch.bool, device=cuda_device)
    if pattern == "all":
        empty[:] = True
    elif pattern == "alternating":
        empty[::2] = True
    elif pattern == "boundaries":
        group_rows = sum(group_q)
        empty[
            [
                group * group_rows + row
                for group in range(repeats)
                for row in (0, 2, 3, 7, 8, 14)
            ]
        ] = True
    lengths[:, empty] = 0
    reference_out = []
    reference_lse = []
    reference_dq = []
    reference_dkv = torch.zeros_like(kv, dtype=torch.float32)
    for batch, root in enumerate(roots):
        begin, end = q_bounds[batch : batch + 2]
        k_begin, k_end = kv_bounds[root], kv_bounds[batch + 1]
        q_part = q[begin:end].detach().requires_grad_(bool(probability_mode))
        kv_part = kv[k_begin:k_end].detach().requires_grad_(bool(probability_mode))
        if probability_mode:
            out_part, lse_part = _fp8_probability_ste_reference(
                q_part,
                kv_part,
                topk[:, begin:end],
                lengths[:, begin:end],
                q_offset=k_end - k_begin - (end - begin),
                softmax_scale=HEAD_DIM**-0.5,
            )
            dq_part, dkv_part = torch.autograd.grad(
                out_part, (q_part, kv_part), dout[begin:end].float()
            )
            out_part = out_part.to(torch.bfloat16)
        else:
            out_part, lse_part, dq_part, dkv_part = _sparse_bf16_backward_reference(
                q_part,
                kv_part,
                dout[begin:end],
                topk[:, begin:end],
                lengths[:, begin:end],
                q_offset=k_end - k_begin - (end - begin),
            )
        reference_out.append(out_part.detach())
        reference_lse.append(lse_part.detach())
        reference_dq.append(dq_part.detach().float())
        reference_dkv[k_begin:k_end] += dkv_part.detach().float()
    out = torch.cat(reference_out).contiguous()
    lse = torch.cat(reference_lse).contiguous()
    dq_ref = torch.cat(reference_dq)

    def launch(grad=dout, output=out):
        return attention.backward(
            q,
            kv,
            grad,
            output,
            lse,
            topk,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            fragment_indices=fragments,
            topk_length=lengths,
            max_seqlen_kv=max(
                kv_bounds[i + 1] - kv_bounds[root] for i, root in enumerate(roots)
            ),
            deterministic=deterministic,
            sparse_attn_p_mode=probability_mode,
            q_fp8=q_fp8,
            kv_fp8=kv_fp8,
        )

    dq, dkv = launch_and_sync("attention-bwd-empty-topk", launch)
    for result in (dq, dkv):
        assert bool(torch.isfinite(result).all().item())
    if bool(empty.any().item()):
        assert_zero(dq[empty], atol=0.0, name="empty-topK dQ")
    if pattern == "all":
        assert_zero(dkv, atol=0.0, name="all-empty dKV")
    if probability_mode:
        assert cosine_similarity(dq, dq_ref) > 0.99
        assert cosine_similarity(dkv, reference_dkv) > 0.99
    else:
        torch.testing.assert_close(dq.float(), dq_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(dkv.float(), reference_dkv, atol=2e-2, rtol=2e-2)
    masked_dout = dout.clone()
    masked_dout[empty] = 0
    dq_masked, dkv_masked = launch_and_sync(
        "attention-bwd-empty-topk-masked", lambda: launch(masked_dout)
    )
    torch.testing.assert_close(dq, dq_masked, rtol=0, atol=0)
    torch.testing.assert_close(
        dkv,
        dkv_masked,
        rtol=0 if deterministic else 2e-2,
        atol=0 if deterministic else 2e-2,
    )
    if deterministic:
        repeated = launch_and_sync("attention-bwd-empty-topk-repeat", launch)
        for actual, expected in zip(repeated, (dq, dkv)):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # Diagnostic poison: 0 * NaN would reveal an unguarded preprocess read/use.
    poisoned_dout, poisoned_out = dout.clone(), out.clone()
    poisoned_dout[empty], poisoned_out[empty] = float("nan"), float("nan")
    dq_poisoned, dkv_poisoned = launch_and_sync(
        "attention-bwd-empty-topk-poison", lambda: launch(poisoned_dout, poisoned_out)
    )
    torch.testing.assert_close(dq, dq_poisoned, rtol=0, atol=0)
    torch.testing.assert_close(
        dkv,
        dkv_poisoned,
        rtol=0 if deterministic else 2e-2,
        atol=0 if deterministic else 2e-2,
    )


@torch.inference_mode()
def test_empty_topk_preprocess_statistics(cuda_device: torch.device) -> None:
    """Empty rows initialize packed statistics without propagating poisoned O/dO."""
    generator = cuda_generator(cuda_device, 20260830)
    out = random_bf16(
        (17, Q_HEADS, HEAD_DIM_V), device=cuda_device, generator=generator
    )
    dout = random_bf16(out.shape, device=cuda_device, generator=generator, scale=0.1)
    lse = torch.randn((17, Q_HEADS), device=cuda_device, generator=generator)
    lengths = torch.ones((1, 17), dtype=torch.int32, device=cuda_device)
    lengths[:, ::2] = 0
    empty = lengths[0] == 0
    expected_dpsum = (out.float() * dout.float()).sum(dim=-1)
    expected_lse = lse * math.log2(math.e)
    expected_dpsum[empty], expected_lse[empty] = 0, 0
    out[empty], dout[empty], lse[empty] = float("nan"), float("nan"), float("nan")
    cu = torch.tensor((0, 1, 6, 17), dtype=torch.int32, device=cuda_device)
    dpsum = torch.full((1, 17 * Q_HEADS), float("nan"), device=cuda_device)
    lse_log2 = torch.full_like(dpsum, float("nan"))
    compiled = attention_interface._compile_bwd_preprocess(
        out=out, backend=attention_interface._BWD_BACKENDS[Q_HEADS]
    )
    launch_and_sync(
        "empty-topk-preprocess-statistics",
        lambda: compiled(out, dout, dpsum, lse, lse_log2, lengths, cu),
    )
    torch.testing.assert_close(
        dpsum.view(17, Q_HEADS), expected_dpsum, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(
        lse_log2.view(17, Q_HEADS), expected_lse, atol=1e-6, rtol=1e-6
    )
    assert_zero(dpsum.view(17, Q_HEADS)[empty], atol=0, name="empty dPsum")
    assert_zero(lse_log2.view(17, Q_HEADS)[empty], atol=0, name="empty LSElog2")


@torch.inference_mode()
def test_empty_topk_fp8_statistics(cuda_device: torch.device) -> None:
    """No source-step statistics exist for an all-empty probability-QAT input."""
    generator = cuda_generator(cuda_device, 20260831)
    q_fp8 = random_bf16(
        (3, Q_HEADS, HEAD_DIM), device=cuda_device, generator=generator
    ).to(torch.float8_e4m3fn)
    kv = random_bf16((19, 1, HEAD_DIM), device=cuda_device, generator=generator)
    kv_fp8 = kv.to(torch.float8_e4m3fn)
    dout = torch.full(
        (3, Q_HEADS, HEAD_DIM_V), float("nan"), dtype=torch.bfloat16, device=cuda_device
    )
    lse = torch.full((3, Q_HEADS), -torch.inf, device=cuda_device)
    topk = torch.full((1, 3, 128), -1, dtype=torch.int32, device=cuda_device)
    lengths = torch.zeros((1, 3), dtype=torch.int32, device=cuda_device)
    cu_q = torch.tensor((0, 1, 3), dtype=torch.int32, device=cuda_device)
    cu_kv = torch.tensor((0, 7, 19), dtype=torch.int32, device=cuda_device)
    plan = fp8_probability.prepare(
        q_fp8=q_fp8,
        kv_fp8=kv_fp8,
        kv=kv,
        dout=dout,
        topk_indices=topk,
        sparse_block_size=BLOCK_SIZE,
        fragment_indices=None,
    )
    plan.dpsum.fill_(float("nan"))
    launch_and_sync(
        "empty-topk-fp8-statistics",
        lambda: plan.run(
            q_fp8=q_fp8,
            kv_fp8=kv_fp8,
            kv=kv,
            dout=dout,
            lse=lse,
            topk_indices=topk,
            topk_length=lengths,
            softmax_scale=HEAD_DIM**-0.5,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_kv,
            fragment_indices=None,
            nvtx_prefix="empty-topk-statistics",
        ),
    )
    assert_zero(plan.dpsum[:, : 3 * Q_HEADS], atol=0, name="empty logical-D")
    assert bool(torch.isnan(plan.dpsum[:, 3 * Q_HEADS :]).all().item())
    assert_zero(plan.lse_log2, atol=0, name="empty FP8 LSElog2")


@torch.inference_mode()
@pytest.mark.parametrize("probability_mode", ["", "fp8"], ids=["bf16", "fp8-p"])
@pytest.mark.parametrize(
    "deterministic", [False, True], ids=["atomic", "deterministic"]
)
def test_empty_topk_compile_cache(
    cuda_device: torch.device, probability_mode: str, deterministic: bool
) -> None:
    """Empty/nonempty transitions and runtime extents reuse compiled artifacts."""
    generator = cuda_generator(cuda_device, 20260832)
    caches = (
        attention_interface._BWD_ATTENTION_COMPILE_CACHE,
        attention_interface._BWD_PRE_COMPILE_CACHE,
        attention_interface._BWD_WRITE_ORDER_COMPILE_CACHE,
        fp8_probability._DPSUM_COMPILE_CACHE,
        fp8_probability._LSE_PREPROCESS_COMPILE_CACHE,
        fp8_probability._P_STATS_COMPILE_CACHE,
    )
    expected = None
    for q_bounds, kv_bounds, empty_rows in (
        ((0, 1, 3), (0, 19, 54), ()),
        ((0, 1, 3), (0, 19, 54), (0, 1, 2)),
        ((0, 2, 5), (0, 33, 84), (0, 2, 4)),
        ((0, 3, 5), (0, 47, 114), (1, 3)),
    ):
        total_q, total_kv = q_bounds[-1], kv_bounds[-1]
        q = random_bf16(
            (total_q, Q_HEADS, HEAD_DIM), device=cuda_device, generator=generator
        )
        kv = random_bf16(
            (total_kv, 1, HEAD_DIM), device=cuda_device, generator=generator
        )
        q_fp8 = q.to(torch.float8_e4m3fn) if probability_mode else None
        kv_fp8 = kv.to(torch.float8_e4m3fn) if probability_mode else None
        if probability_mode:
            q, kv = q_fp8.to(torch.bfloat16), kv_fp8.to(torch.bfloat16)
        topk = torch.full((1, total_q, 128), -1, dtype=torch.int32, device=cuda_device)
        lengths = torch.ones((1, total_q), dtype=torch.int32, device=cuda_device)
        for batch, (begin, end) in enumerate(zip(q_bounds[:-1], q_bounds[1:])):
            offset = kv_bounds[batch + 1] - kv_bounds[batch] - (end - begin)
            topk[0, begin:end, 0] = (
                torch.arange(end - begin, device=cuda_device) + offset
            ) // BLOCK_SIZE
        if empty_rows:
            lengths[:, list(empty_rows)] = 0
        cu_q = torch.tensor(q_bounds, dtype=torch.int32, device=cuda_device)
        cu_kv = torch.tensor(kv_bounds, dtype=torch.int32, device=cuda_device)
        out, lse = launch_and_sync(
            "empty-topk-cache-forward",
            lambda: attention.forward(
                q_fp8 if probability_mode else q,
                kv_fp8 if probability_mode else kv,
                topk,
                cu_seqlens_q=cu_q,
                cu_seqlens_kv=cu_kv,
                topk_length=lengths,
                return_lse=True,
            ),
        )
        dout = random_bf16(
            out.shape, device=cuda_device, generator=generator, scale=0.1
        )
        dq, dkv = launch_and_sync(
            "empty-topk-cache-backward",
            lambda: attention.backward(
                q,
                kv,
                dout,
                out,
                lse,
                topk,
                cu_seqlens_q=cu_q,
                cu_seqlens_kv=cu_kv,
                topk_length=lengths,
                deterministic=deterministic,
                sparse_attn_p_mode=probability_mode,
                q_fp8=q_fp8,
                kv_fp8=kv_fp8,
            ),
        )
        assert bool(torch.isfinite(dq).all().item())
        assert bool(torch.isfinite(dkv).all().item())
        if empty_rows:
            assert_zero(dq[list(empty_rows)], atol=0, name="cache-transition empty dQ")
        actual = [{key: id(value) for key, value in cache.items()} for cache in caches]
        if expected is None:
            expected = actual
        else:
            assert actual == expected
