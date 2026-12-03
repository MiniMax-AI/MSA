"""Full real-case correctness suite for sparse attention forward."""

from __future__ import annotations

import pytest
import torch

from msa_v2 import attention
from tests.training.msa_v2.cute.cases import MsaTestCase
from tests.training.msa_v2.cute.testing import (
    BLOCK_SIZE,
    HEAD_DIM,
    HEAD_DIM_V,
    Q_HEADS,
    TOPK_CAPACITY,
    assert_zero,
    attention_full_reference,
    case_seed,
    cuda_generator,
    launch_and_sync,
    materialize_metadata,
    random_bf16,
    selected_token_counts,
    visible_token_counts,
)

pytestmark = [pytest.mark.gpu, pytest.mark.acceptance]


def _make_clc_determinism_metadata(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the CP=2 rank-0 metadata that exposed the CLC forward race."""

    cu_seqlens_q = torch.tensor(
        (0, 512, 1536, 2560, 3584, 4096),
        dtype=torch.int32,
        device=device,
    )
    cu_seqlens_kv = torch.tensor(
        (0, 512, 2560, 4608, 6656, 8192),
        dtype=torch.int32,
        device=device,
    )
    fragment_indices = torch.zeros(5, dtype=torch.int32, device=device)
    topk = torch.full(
        (1, 4096, TOPK_CAPACITY),
        -1,
        dtype=torch.int32,
        device=device,
    )
    topk_length = torch.empty((1, 4096), dtype=torch.int32, device=device)
    slots = torch.arange(TOPK_CAPACITY, dtype=torch.int32, device=device)

    for fragment_id in range(fragment_indices.numel()):
        q_begin = int(cu_seqlens_q[fragment_id].item())
        q_end = int(cu_seqlens_q[fragment_id + 1].item())
        local_end = int(cu_seqlens_kv[fragment_id + 1].item())
        local_begin = local_end - (q_end - q_begin)
        visible_tokens = torch.arange(
            local_begin + 1,
            local_end + 1,
            dtype=torch.int32,
            device=device,
        )
        visible_blocks = torch.div(
            visible_tokens + BLOCK_SIZE - 1,
            BLOCK_SIZE,
            rounding_mode="floor",
        )
        full_length = visible_blocks.clamp(max=TOPK_CAPACITY)
        indices = visible_blocks[:, None] - full_length[:, None] + slots[None, :]
        topk[0, q_begin:q_end] = torch.where(
            slots[None, :] < full_length[:, None],
            indices,
            torch.full_like(indices, -1),
        )
        # Two PV steps and one online-rescale correction trigger the ownership path.
        topk_length[0, q_begin:q_end] = full_length.clamp(max=16)

    return cu_seqlens_q, cu_seqlens_kv, fragment_indices, topk, topk_length


@torch.inference_mode()
def test_atten_fwd_real_cases(msa_case: MsaTestCase, cuda_device: torch.device) -> None:
    case = msa_case.rank_case
    generator = cuda_generator(cuda_device, case_seed(msa_case, 11))
    cu_q, cu_kv, fragments, topk, topk_length = materialize_metadata(case, cuda_device)
    if msa_case.structured:
        q = torch.zeros(
            case.total_q,
            Q_HEADS,
            HEAD_DIM,
            dtype=torch.bfloat16,
            device=cuda_device,
        )
        kv = torch.zeros(
            case.total_kv,
            1,
            HEAD_DIM,
            dtype=torch.bfloat16,
            device=cuda_device,
        )
    else:
        q = random_bf16(
            (case.total_q, Q_HEADS, HEAD_DIM),
            device=cuda_device,
            generator=generator,
        )
        kv = random_bf16(
            (case.total_kv, 1, HEAD_DIM),
            device=cuda_device,
            generator=generator,
        )
        out_ref, lse_ref, nonlocal_lse_ref = attention_full_reference(
            q, kv, case, topk, topk_length, return_nonlocal_lse=True
        )

    out, lse = launch_and_sync(
        "attention-fwd",
        lambda: attention.forward(
            q,
            kv,
            topk,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            fragment_indices=fragments,
            topk_length=topk_length,
            return_lse=True,
        ),
    )
    assert bool(torch.isfinite(out).all().item())
    assert bool(torch.isfinite(lse).all().item())

    nonlocal_out, nonlocal_full_lse, nonlocal_lse = launch_and_sync(
        "attention-fwd-nonlocal-lse",
        lambda: attention.forward(
            q,
            kv,
            topk,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            fragment_indices=fragments,
            topk_length=topk_length,
            return_lse=True,
            ignore_local_block=True,
        ),
    )
    assert torch.equal(nonlocal_out, out)
    assert torch.equal(nonlocal_full_lse, lse)
    assert not bool(torch.isnan(nonlocal_lse).any().item())
    assert not bool((nonlocal_lse == torch.inf).any().item())

    if msa_case.structured:
        assert_zero(out, atol=0.0, name="structured attention output")
        expected_lse = selected_token_counts(case, cuda_device).float().log()
        torch.testing.assert_close(
            lse,
            expected_lse[:, None].expand(-1, Q_HEADS),
            atol=2e-4,
            rtol=2e-4,
        )
        visible = visible_token_counts(case, cuda_device)
        local_counts = torch.remainder(visible - 1, BLOCK_SIZE) + 1
        expected_nonlocal_lse = (
            (selected_token_counts(case, cuda_device) - local_counts).float().log()
        )
        torch.testing.assert_close(
            nonlocal_lse,
            expected_nonlocal_lse[:, None].expand(-1, Q_HEADS),
            atol=2e-4,
            rtol=2e-4,
        )
        return

    torch.testing.assert_close(out.float(), out_ref, atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(lse, lse_ref, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(
        nonlocal_lse,
        nonlocal_lse_ref,
        atol=2e-4,
        rtol=2e-4,
    )


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float8_e4m3fn))
@pytest.mark.parametrize("seqlen", (1, 7, 8, 9, 15, 16, 17, 127, 128, 129, 256))
@torch.inference_mode()
def test_atten_fwd_clc_metadata_boundaries(
    dtype: torch.dtype,
    seqlen: int,
    cuda_device: torch.device,
) -> None:
    q = torch.zeros(
        (seqlen, Q_HEADS, HEAD_DIM),
        dtype=dtype,
        device=cuda_device,
    )
    kv = torch.zeros(
        (seqlen, 1, HEAD_DIM),
        dtype=dtype,
        device=cuda_device,
    )
    cu_seqlens = torch.tensor((0, seqlen), dtype=torch.int32, device=cuda_device)
    fragment_indices = torch.zeros(1, dtype=torch.int32, device=cuda_device)
    slots = torch.arange(128, dtype=torch.int32, device=cuda_device)
    visible_blocks = torch.div(
        torch.arange(1, seqlen + 1, dtype=torch.int32, device=cuda_device) + 15,
        16,
        rounding_mode="floor",
    )
    topk_length = visible_blocks.clamp(max=128)[None, :]
    indices = visible_blocks[:, None] - topk_length[0, :, None] + slots[None, :]
    topk = torch.where(
        slots[None, :] < topk_length[0, :, None],
        indices,
        torch.full_like(indices, -1),
    )[None, :, :]

    out, lse, nonlocal_lse = launch_and_sync(
        "attention-fwd-clc-boundary",
        lambda: attention.forward(
            q,
            kv,
            topk,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_kv=cu_seqlens,
            fragment_indices=fragment_indices,
            topk_length=topk_length,
            return_lse=True,
            ignore_local_block=True,
        ),
    )

    assert_zero(out, atol=0.0, name="CLC boundary attention output")
    visible = torch.arange(1, seqlen + 1, dtype=torch.float32, device=cuda_device)
    torch.testing.assert_close(
        lse,
        visible.log()[:, None].expand(-1, Q_HEADS),
        atol=2e-4,
        rtol=2e-4,
    )
    nonlocal_counts = torch.div(visible - 1, BLOCK_SIZE, rounding_mode="floor")
    torch.testing.assert_close(
        nonlocal_lse,
        (nonlocal_counts * BLOCK_SIZE).log()[:, None].expand(-1, Q_HEADS),
        atol=2e-4,
        rtol=2e-4,
    )


@torch.inference_mode()
@pytest.mark.parametrize("scale_multiplier", (0.5, 1.0, 2.0))
@pytest.mark.parametrize(
    ("dtype", "amplitudes", "tolerance"),
    (
        (torch.bfloat16, (0.0, 12.0, 40.0), 2e-4),
        (torch.float8_e4m3fn, (0.0, 12.0, 40.0), 1e-3),
    ),
    ids=("bf16", "fp8"),
)
def test_atten_fwd_nonlocal_lse_edge_cases(
    cuda_device: torch.device,
    scale_multiplier: float,
    dtype: torch.dtype,
    amplitudes: tuple[float, float, float],
    tolerance: float,
) -> None:
    """Nonlocal LSE stays accurate even when the local block dominates softmax."""
    # Up to 65 selected blocks: nine steps cover both softmax groups and
    # current blocks in a rotated step zero or a full final step.
    seqlen = 129 * BLOCK_SIZE + 3
    generator = cuda_generator(cuda_device, 20261001)
    q = random_bf16(
        (seqlen, Q_HEADS, HEAD_DIM), device=cuda_device, generator=generator
    )
    kv = random_bf16((seqlen, 1, HEAD_DIM), device=cuda_device, generator=generator)
    topk = torch.full((1, seqlen, TOPK_CAPACITY), -1, dtype=torch.int32)
    lengths = torch.empty((1, seqlen), dtype=torch.int32)
    selected_mask = torch.zeros((seqlen, seqlen), dtype=torch.bool)
    keys = torch.arange(seqlen)
    for position in range(seqlen):
        current = position // BLOCK_SIZE
        # Skip some blocks and permute the rest, keeping local last.
        selected = list(range(0, current, 2))
        selected = selected[1::2] + selected[::2] + [current]
        topk[0, position, : len(selected)] = torch.tensor(selected)
        lengths[0, position] = len(selected)
        selected_mask[position] = torch.isin(keys // BLOCK_SIZE, torch.tensor(selected))
        # Each block has its own QK coordinate, outside the V dimensions.
        # Moderate/extreme amplitudes cover P reuse and underflow avoidance.
        amplitude = amplitudes[current % 3]
        q[position, :, current] = amplitude
        kv[position, :, current] = amplitude
    q, kv = q.to(dtype), kv.to(dtype)
    nonlocal_mask = selected_mask & (
        keys[None, :] // BLOCK_SIZE < keys[:, None] // BLOCK_SIZE
    )
    scores = torch.einsum("qhd,kd->qhk", q.float(), kv[:, 0].float())
    softmax_scale = HEAD_DIM**-0.5 * scale_multiplier
    expected = torch.logsumexp(
        (scores * softmax_scale).masked_fill(
            ~nonlocal_mask.to(cuda_device)[:, None, :], -torch.inf
        ),
        dim=-1,
    )
    cu = torch.tensor((0, seqlen), dtype=torch.int32, device=cuda_device)
    topk, lengths = topk.to(cuda_device), lengths.to(cuda_device)
    out, lse, nonlocal_lse = launch_and_sync(
        "attention-fwd-nonlocal-edge",
        lambda: attention.forward(
            q,
            kv,
            topk,
            cu_seqlens_q=cu,
            cu_seqlens_kv=cu,
            topk_length=lengths,
            return_lse=True,
            ignore_local_block=True,
            softmax_scale=softmax_scale,
        ),
    )
    torch.testing.assert_close(
        nonlocal_lse, expected, atol=tolerance, rtol=tolerance
    )
    if dtype == torch.float8_e4m3fn:
        # Rows whose other keys trail the dominant current block move their
        # nonlocal P reference; out and lse then match the disabled launch up
        # to one rounding step of their storage types.
        out_disabled, lse_disabled = launch_and_sync(
            "attention-fwd-nonlocal-edge-disabled",
            lambda: attention.forward(
                q,
                kv,
                topk,
                cu_seqlens_q=cu,
                cu_seqlens_kv=cu,
                topk_length=lengths,
                return_lse=True,
                softmax_scale=softmax_scale,
            ),
        )
        torch.testing.assert_close(out, out_disabled, atol=0.0, rtol=2**-7)
        torch.testing.assert_close(lse, lse_disabled, atol=0.0, rtol=1e-6)


@torch.inference_mode()
@pytest.mark.parametrize("ignore_local_block", (False, True))
def test_atten_fwd_clc_is_bitwise_deterministic(
    cuda_device: torch.device,
    ignore_local_block: bool,
) -> None:
    generator = cuda_generator(cuda_device, 20260830)
    q = random_bf16(
        (4096, Q_HEADS, HEAD_DIM),
        device=cuda_device,
        generator=generator,
        scale=1.0,
    )
    kv = random_bf16(
        (8192, 1, HEAD_DIM),
        device=cuda_device,
        generator=generator,
        scale=1.0,
    )
    cu_q, cu_kv, fragments, topk, topk_length = _make_clc_determinism_metadata(
        cuda_device
    )

    def launch():
        return attention.forward(
            q,
            kv,
            topk,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            fragment_indices=fragments,
            topk_length=topk_length,
            return_lse=True,
            ignore_local_block=ignore_local_block,
        )

    expected = launch_and_sync(
        "attention-fwd-clc-determinism",
        launch,
    )
    assert expected[0].shape == (4096, Q_HEADS, HEAD_DIM_V)
    assert expected[1].shape == (4096, Q_HEADS)
    for replay in range(1, 21):
        actual = launch_and_sync(
            "attention-fwd-clc-determinism",
            launch,
        )
        for name, value, reference in zip(
            ("output", "LSE", "nonlocal LSE"), actual, expected
        ):
            assert torch.equal(value, reference), f"{name} changed on replay {replay}"
