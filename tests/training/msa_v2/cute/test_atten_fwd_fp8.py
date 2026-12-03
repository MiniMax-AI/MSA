"""Full real-case correctness suite for FP8 sparse attention forward."""

from __future__ import annotations

from typing import NamedTuple, Sequence

import pytest
import torch

from datas.training.cases import MSA_V2_SPEC, CpFragment, CpRankCase, TokenRange
from msa_v2 import attention
from tests.training.msa_v2.cute.cases import MsaTestCase
from tests.training.msa_v2.cute.testing import (
    BLOCK_SIZE,
    HEAD_DIM,
    Q_HEADS,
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

# The FP8 kernel quantizes P to E4M3 before PV by contract, so the FP32
# reference (which keeps P in FP32) is matched with the measured production
# envelope instead of an elementwise assert_close: at least 99% of elements
# within 0.03125 absolute error and no element above 0.25.
FP8_ATOL = 0.03125
FP8_MATCHED_RATIO = 0.99
FP8_MAX_ERROR = 0.25

# Single-sequence (q_len, kv_len) prefill shapes: batch == 1 without a
# fragment map compiles the kernel with the scheduler's direct tile map.
SINGLE_SEQUENCE_LENGTHS: tuple[tuple[int, int], ...] = (
    (333, 4096),
    (1024, 1024),
    (2048, 40960),
    (333, 4099),
    (777, 6001),
)

# Multi-sequence (q_len, kv_len) smoke sets keyed by batch size, launched
# without a fragment map, i.e. the compiled artifact (batch-search tile map)
# every inference batch>1 call uses. Each set mixes histories with
# kv_len % 16 != 0 (partial local block), a very short sequence (kv_len < 16,
# so its only block is a partial local block), a prefix-free sequence
# (q_len == kv_len, whose leading rows have topk_len < 128 with
# topk_len % 8 != 0 and therefore a partial final top-k step), a 16-aligned
# sequence, and single-row extremes. Total Q stays under 4K rows per case.
MULTISEQ_LENGTHS: dict[int, tuple[tuple[int, int], ...]] = {
    2: ((2039, 40967), (3, 3)),
    5: ((333, 4099), (1, 1), (777, 6001), (129, 129), (1024, 4096)),
    18: (
        (129, 40963),
        (5, 5),
        (200, 200),
        (64, 4096),
        (33, 1039),
        (7, 9),
        (256, 2048),
        (1, 1),
        (100, 4131),
        (250, 250),
        (17, 17),
        (300, 12345),
        (128, 128),
        (16, 16),
        (255, 511),
        (450, 20481),
        (60, 61),
        (1023, 1023),
    ),
}


def _assert_fp8_envelope(out: torch.Tensor, out_ref: torch.Tensor) -> None:
    error = (out.float() - out_ref).abs()
    matched = (error <= FP8_ATOL).float().mean().item()
    assert matched >= FP8_MATCHED_RATIO, f"matched ratio {matched:.6f}"
    assert error.max().item() <= FP8_MAX_ERROR, f"max error {error.max().item():.6f}"


@torch.inference_mode()
def test_atten_fwd_fp8_real_cases(
    msa_case: MsaTestCase, cuda_device: torch.device
) -> None:
    case = msa_case.rank_case
    generator = cuda_generator(cuda_device, case_seed(msa_case, 13))
    cu_q, cu_kv, fragments, topk, topk_length = materialize_metadata(case, cuda_device)
    if msa_case.structured:
        q = torch.zeros(
            case.total_q,
            Q_HEADS,
            HEAD_DIM,
            dtype=torch.float8_e4m3fn,
            device=cuda_device,
        )
        kv = torch.zeros(
            case.total_kv,
            1,
            HEAD_DIM,
            dtype=torch.float8_e4m3fn,
            device=cuda_device,
        )
    else:
        q = random_bf16(
            (case.total_q, Q_HEADS, HEAD_DIM),
            device=cuda_device,
            generator=generator,
        ).to(torch.float8_e4m3fn)
        kv = random_bf16(
            (case.total_kv, 1, HEAD_DIM),
            device=cuda_device,
            generator=generator,
        ).to(torch.float8_e4m3fn)
        # The reference consumes the exact same E4M3 values upcast to BF16,
        # so input quantization cancels and the comparison covers only the
        # kernel's accumulation order, P quantization, and BF16 output.
        out_ref, lse_ref, nonlocal_lse_ref = attention_full_reference(
            q.to(torch.bfloat16), kv.to(torch.bfloat16), case, topk, topk_length, return_nonlocal_lse=True
        )

    out, lse = launch_and_sync(
        "attention-fwd-fp8",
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
    assert out.dtype == torch.bfloat16
    assert bool(torch.isfinite(out).all().item())
    assert bool(torch.isfinite(lse).all().item())

    # ignore_local_block accumulates the nonlocal LSE in the same launch: on
    # these inputs out and lse must stay bitwise identical to the default one.
    nonlocal_out, nonlocal_full_lse, nonlocal_lse = launch_and_sync(
        "attention-fwd-fp8-nonlocal-lse",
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
        assert_zero(out, atol=0.0, name="structured FP8 attention output")
        visible = visible_token_counts(case, cuda_device)
        local_counts = torch.remainder(visible - 1, BLOCK_SIZE) + 1
        expected_nonlocal_lse = (
            (selected_token_counts(case, cuda_device) - local_counts).float().log()
        )
        torch.testing.assert_close(
            nonlocal_lse,
            expected_nonlocal_lse[:, None].expand(-1, Q_HEADS),
            atol=1e-3,
            rtol=1e-3,
        )
        return

    _assert_fp8_envelope(out, out_ref)
    # LSE depends only on QK scores and the FP32 softmax state (P quantization
    # does not enter it), so it matches the reference nearly as tightly as the
    # BF16 path.
    torch.testing.assert_close(lse, lse_ref, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(
        nonlocal_lse, nonlocal_lse_ref, atol=1e-3, rtol=1e-3
    )

    # The LSE-free artifact is the default compiled artifact; validate it
    # against the same reference envelope.
    out_nolse = launch_and_sync(
        "attention-fwd-fp8-nolse",
        lambda: attention.forward(
            q,
            kv,
            topk,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            fragment_indices=fragments,
            topk_length=topk_length,
        ),
    )
    _assert_fp8_envelope(out_nolse, out_ref)


def _rank_case(scenario: str, lengths: Sequence[tuple[int, int]]) -> CpRankCase:
    """One rank of single-fragment prefill documents packed back to back.

    Sequence i is document i: its q rows are the last q_len tokens of a
    kv_len-token history and its KV occupies [cu_kv[i], cu_kv[i + 1]) of the
    flat buffer. The fragment map is therefore the identity, and launching
    without it (fragment_indices=None) describes exactly the same problem.
    """
    fragments: list[CpFragment] = []
    q_source_ranges: list[TokenRange] = []
    kv_source_ranges: list[TokenRange] = []
    cu_seqlens_q = [0]
    cu_seqlens_kv = [0]
    causal_elements = 0
    document_begin = 0
    for document_id, (q_len, kv_len) in enumerate(lengths):
        assert 1 <= q_len <= kv_len, (q_len, kv_len)
        local_begin = kv_len - q_len
        fragments.append(
            CpFragment(
                document_id=document_id,
                local_begin=local_begin,
                local_end=kv_len,
                global_begin=document_begin + local_begin,
            )
        )
        q_source_ranges.append(
            TokenRange(document_begin + local_begin, document_begin + kv_len)
        )
        kv_source_ranges.append(TokenRange(document_begin, document_begin + kv_len))
        cu_seqlens_q.append(cu_seqlens_q[-1] + q_len)
        cu_seqlens_kv.append(cu_seqlens_kv[-1] + kv_len)
        causal_elements += (local_begin + 1 + kv_len) * q_len // 2
        document_begin += kv_len
    return CpRankCase(
        scenario=scenario,
        case_id=0,
        rank=0,
        cp_size=1,
        sparse_spec=MSA_V2_SPEC,
        chunk_ids=(0,),
        fragments=tuple(fragments),
        cu_seqlens_q=tuple(cu_seqlens_q),
        cu_seqlens_kv=tuple(cu_seqlens_kv),
        fragment_indices=tuple(range(len(fragments))),
        q_source_ranges=tuple(q_source_ranges),
        kv_source_ranges=tuple(kv_source_ranges),
        causal_elements=causal_elements,
    )


def _single_sequence_case(q_len: int, kv_len: int) -> CpRankCase:
    """Single-sequence prefill case: q covers the last q_len tokens of kv."""
    return _rank_case("single_sequence", ((q_len, kv_len),))


def _single_sequence_seed(q_len: int, kv_len: int) -> int:
    return 10007 * q_len + kv_len


def _multiseq_case(batch: int) -> CpRankCase:
    """Batch>1 prefill case whose documents own disjoint flat-KV ranges."""
    return _rank_case("multiseq", MULTISEQ_LENGTHS[batch])


def _multiseq_seed(batch: int) -> int:
    return 30011 * batch


def _shuffle_history(
    topk: torch.Tensor, topk_length: torch.Tensor, seed: int
) -> torch.Tensor:
    """Permute each row's history slots; the local block and padding stay put."""
    generator = torch.Generator(device=topk.device)
    generator.manual_seed(seed)
    slots = torch.arange(topk.shape[-1], device=topk.device)
    keys = torch.rand(topk.shape, generator=generator, device=topk.device)
    pinned = slots >= (topk_length.unsqueeze(-1) - 1)
    keys = torch.where(pinned, slots.to(keys.dtype) + 2.0, keys)
    return torch.gather(topk, -1, keys.argsort(dim=-1))


class _PrefillInputs(NamedTuple):
    cu_q: torch.Tensor
    cu_kv: torch.Tensor
    fragments: torch.Tensor
    topk: torch.Tensor
    topk_length: torch.Tensor
    q: torch.Tensor
    kv: torch.Tensor


def _fp8_prefill_inputs(
    case: CpRankCase, seed: int, device: torch.device
) -> _PrefillInputs:
    """Materialize metadata and random E4M3 q/kv for a synthetic rank case."""
    generator = cuda_generator(device, seed)
    cu_q, cu_kv, fragments, topk, topk_length = materialize_metadata(case, device)
    # Production rows are unordered history with the local block last (the
    # only ordering the kernels may rely on); the generator emits an ascending
    # window, so permute the history slots.
    topk = _shuffle_history(topk, topk_length, seed=seed)
    q = random_bf16(
        (case.total_q, Q_HEADS, HEAD_DIM),
        device=device,
        generator=generator,
    ).to(torch.float8_e4m3fn)
    kv = random_bf16(
        (case.total_kv, 1, HEAD_DIM),
        device=device,
        generator=generator,
    ).to(torch.float8_e4m3fn)
    return _PrefillInputs(cu_q, cu_kv, fragments, topk, topk_length, q, kv)


@pytest.mark.parametrize(("q_len", "kv_len"), SINGLE_SEQUENCE_LENGTHS)
@torch.inference_mode()
def test_atten_fwd_fp8_single_sequence(
    q_len: int, kv_len: int, cuda_device: torch.device
) -> None:
    """Cover the single-sequence launch (batch == 1, no fragment map)."""
    case = _single_sequence_case(q_len, kv_len)
    cu_q, cu_kv, _fragments, topk, topk_length, q, kv = _fp8_prefill_inputs(
        case, _single_sequence_seed(q_len, kv_len), cuda_device
    )
    out_ref, lse_ref, nonlocal_lse_ref = attention_full_reference(
        q.to(torch.bfloat16), kv.to(torch.bfloat16), case, topk, topk_length, return_nonlocal_lse=True
    )

    out, lse = launch_and_sync(
        "attention-fwd-fp8-single-sequence",
        lambda: attention.forward(
            q,
            kv,
            topk,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            topk_length=topk_length,
            return_lse=True,
        ),
    )
    assert out.dtype == torch.bfloat16
    _assert_fp8_envelope(out, out_ref)
    torch.testing.assert_close(lse, lse_ref, atol=1e-3, rtol=1e-3)

    nonlocal_out, nonlocal_full_lse, nonlocal_lse = launch_and_sync(
        "attention-fwd-fp8-single-sequence-nonlocal-lse",
        lambda: attention.forward(
            q,
            kv,
            topk,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            topk_length=topk_length,
            return_lse=True,
            ignore_local_block=True,
        ),
    )
    assert torch.equal(nonlocal_out, out)
    assert torch.equal(nonlocal_full_lse, lse)
    torch.testing.assert_close(
        nonlocal_lse, nonlocal_lse_ref, atol=1e-3, rtol=1e-3
    )
    with pytest.raises(ValueError, match="requires return_lse=True"):
        attention.forward(
            q,
            kv,
            topk,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            topk_length=topk_length,
            ignore_local_block=True,
        )

    out_nolse = launch_and_sync(
        "attention-fwd-fp8-single-sequence-nolse",
        lambda: attention.forward(
            q,
            kv,
            topk,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            topk_length=topk_length,
        ),
    )
    _assert_fp8_envelope(out_nolse, out_ref)

    # The same kernel compiled with the batch-search tile map (forced through
    # an identity fragment map) must agree bitwise with the direct-map
    # artifact.
    out_batch_search = launch_and_sync(
        "attention-fwd-fp8-batch-search",
        lambda: attention.forward(
            q,
            kv,
            topk,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            fragment_indices=torch.zeros(1, dtype=torch.int32, device=cuda_device),
            topk_length=topk_length,
        ),
    )
    assert torch.equal(out_batch_search, out_nolse), (
        "batch-search tile map diverged from the direct tile map"
    )

    # softmax_scale is a runtime scalar: doubling Q (exact in E4M3 at these
    # magnitudes) and halving the scale must reproduce the output bitwise.
    q_doubled = (q.float() * 2).to(torch.float8_e4m3fn)
    out_scaled = launch_and_sync(
        "attention-fwd-fp8-single-sequence-scale",
        lambda: attention.forward(
            q_doubled,
            kv,
            topk,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            topk_length=topk_length,
            softmax_scale=0.5 * HEAD_DIM**-0.5,
        ),
    )
    assert torch.equal(out_scaled, out_nolse), "softmax_scale not honored"

    # The kernel reads top-k rows with 128-bit loads, so the interface must
    # reject a contiguous but misaligned top-k tensor.
    padded = torch.empty(topk.numel() + 4, dtype=torch.int32, device=cuda_device)
    misaligned = padded[1 : 1 + topk.numel()].view(topk.shape)
    misaligned.copy_(topk)
    assert misaligned.is_contiguous() and misaligned.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="16-byte"):
        attention.forward(
            q,
            kv,
            misaligned,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            topk_length=topk_length,
        )


PADDED_Q_CASES: tuple[tuple[str, tuple[tuple[int, int], ...], int], ...] = (
    # (id, per-sequence (q_len, kv_len), padding rows past cu_seqlens_q[-1]).
    # 64 + 200 rows launch more CTAs than valid rows, so some CTAs own no tile.
    ("single", ((333, 4099),), 91),
    ("single-short", ((64, 2048),), 200),
    ("bs3", ((40, 1024), (24, 2048), (16, 512)), 200),
)


@pytest.mark.parametrize(
    ("lengths", "pad"),
    [(lengths, pad) for _, lengths, pad in PADDED_Q_CASES],
    ids=[case_id for case_id, _, _ in PADDED_Q_CASES],
)
@torch.inference_mode()
def test_atten_fwd_fp8_padded_q_buffer(
    lengths: tuple[tuple[int, int], ...], pad: int, cuda_device: torch.device
) -> None:
    """Rows past cu_seqlens_q[-1] are padding: no warp role may schedule them."""
    batch = len(lengths)
    case = _rank_case("padded", lengths)
    cu_q, cu_kv, _fragments, topk, topk_length, q, kv = _fp8_prefill_inputs(
        case, _multiseq_seed(batch) + pad, cuda_device
    )
    q_len = case.total_q
    q_pad = torch.cat([q, q[:1].expand(pad, -1, -1)])
    topk_pad = torch.cat([topk, torch.full_like(topk[:, :1].expand(-1, pad, -1), -1)], dim=1)
    topk_length_pad = torch.cat(
        [topk_length, torch.zeros_like(topk_length[:, :1].expand(-1, pad))], dim=1
    )
    # Both static tile maps for a single sequence (the batch search is forced
    # through an identity fragment map); batch > 1 always uses the batch search.
    variants = [("batch-search", None)]
    if batch == 1:
        variants.append(
            ("direct", torch.zeros(1, dtype=torch.int32, device=cuda_device))
        )
    for label, fragments in variants:
        fragments_ref = None if label == "batch-search" else fragments
        out_ref = launch_and_sync(
            f"attention-fwd-fp8-padded-q-{label}-reference",
            lambda: attention.forward(
                q,
                kv,
                topk,
                cu_seqlens_q=cu_q,
                cu_seqlens_kv=cu_kv,
                fragment_indices=fragments_ref,
                topk_length=topk_length,
            ),
        )
        out = launch_and_sync(
            f"attention-fwd-fp8-padded-q-{label}",
            lambda: attention.forward(
                q_pad,
                kv,
                topk_pad,
                cu_seqlens_q=cu_q,
                cu_seqlens_kv=cu_kv,
                fragment_indices=fragments_ref,
                topk_length=topk_length_pad,
            ),
        )
        assert out.shape[0] == q_len + pad
        assert torch.equal(out[:q_len], out_ref), f"{label}: padded launch diverged"


@pytest.mark.parametrize(
    "batch", sorted(MULTISEQ_LENGTHS), ids=lambda batch: f"bs{batch}"
)
@torch.inference_mode()
def test_atten_fwd_fp8_multiseq(batch: int, cuda_device: torch.device) -> None:
    """Cover batch > 1 launches without a fragment map (batch-search map)."""
    case = _multiseq_case(batch)
    cu_q, cu_kv, fragments, topk, topk_length, q, kv = _fp8_prefill_inputs(
        case, _multiseq_seed(batch), cuda_device
    )
    assert torch.equal(
        fragments, torch.arange(batch, dtype=torch.int32, device=cuda_device)
    )
    out_ref, lse_ref, nonlocal_lse_ref = attention_full_reference(
        q.to(torch.bfloat16), kv.to(torch.bfloat16), case, topk, topk_length, return_nonlocal_lse=True
    )

    def forward(
        name: str, topk_length: torch.Tensor = topk_length, **kwargs
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        return launch_and_sync(
            name,
            lambda: attention.forward(
                q,
                kv,
                topk,
                cu_seqlens_q=cu_q,
                cu_seqlens_kv=cu_kv,
                topk_length=topk_length,
                **kwargs,
            ),
        )

    out, lse = forward("attention-fwd-fp8-multiseq", return_lse=True)
    assert out.dtype == torch.bfloat16
    assert bool(torch.isfinite(out).all().item())
    assert bool(torch.isfinite(lse).all().item())
    _assert_fp8_envelope(out, out_ref)
    torch.testing.assert_close(lse, lse_ref, atol=1e-3, rtol=1e-3)

    # The LSE-free artifact is the default compiled artifact.
    out_nolse = forward("attention-fwd-fp8-multiseq-nolse")
    _assert_fp8_envelope(out_nolse, out_ref)

    # Document i owns KV range [cu_kv[i], cu_kv[i + 1]), so the identity
    # fragment map describes the same problem through the fragment-map
    # artifact; both compiled artifacts must agree bitwise.
    out_mapped, lse_mapped = forward(
        "attention-fwd-fp8-multiseq-fragments",
        fragment_indices=fragments,
        return_lse=True,
    )
    assert torch.equal(out_mapped, out), "fragment-map artifact diverged"
    assert torch.equal(lse_mapped, lse), "fragment-map artifact LSE diverged"

    # The forward path is deterministic: a repeat launch must reproduce
    # both outputs bitwise.
    out_again, lse_again = forward("attention-fwd-fp8-multiseq", return_lse=True)
    assert torch.equal(out_again, out), "repeat launch changed out"
    assert torch.equal(lse_again, lse), "repeat launch changed lse"

    # Empty sequences before, between, and after documents must not change
    # row ownership when a CLC assignment skips across sequence boundaries.
    empty_cu_q = cu_q.repeat_interleave(2)
    empty_cu_kv = cu_kv.repeat_interleave(2)
    empty_out, empty_lse = launch_and_sync(
        "attention-fwd-fp8-clc-empty-sequences",
        lambda: attention.forward(
            q,
            kv,
            topk,
            cu_seqlens_q=empty_cu_q,
            cu_seqlens_kv=empty_cu_kv,
            topk_length=topk_length,
            return_lse=True,
        ),
    )
    assert torch.equal(empty_out, out)
    assert torch.equal(empty_lse, lse)

    # ignore_local_block must leave out/lse bitwise unchanged on both tile
    # maps, and its nonlocal LSE is deterministic across them.
    nonlocal_lse = None
    for label, fragment_indices in (("batch-search", None), ("fragments", fragments)):
        out_nl, lse_nl, nonlocal_lse_nl = forward(
            f"attention-fwd-fp8-multiseq-nonlocal-{label}",
            fragment_indices=fragment_indices,
            return_lse=True,
            ignore_local_block=True,
        )
        assert torch.equal(out_nl, out), f"{label}: nonlocal launch changed out"
        assert torch.equal(lse_nl, lse), f"{label}: nonlocal launch changed lse"
        if nonlocal_lse is None:
            nonlocal_lse = nonlocal_lse_nl
        else:
            assert torch.equal(nonlocal_lse_nl, nonlocal_lse), label
    assert not bool(torch.isnan(nonlocal_lse).any().item())
    torch.testing.assert_close(nonlocal_lse, nonlocal_lse_ref, atol=1e-3, rtol=1e-3)

    # Dropping the trailing local slot leaves a history block last: those rows
    # have no local block, so their nonlocal LSE is their full LSE.
    dropped = topk_length > 1
    _, lse_dropped, nonlocal_lse_dropped = forward(
        "attention-fwd-fp8-multiseq-nonlocal-no-local-block",
        topk_length=torch.where(dropped, topk_length - 1, topk_length),
        return_lse=True,
        ignore_local_block=True,
    )
    rows = dropped[0]
    assert torch.equal(nonlocal_lse_dropped[rows], lse_dropped[rows])
    assert torch.equal(nonlocal_lse_dropped[~rows], nonlocal_lse[~rows])


@torch.inference_mode()
def test_atten_fwd_fp8_clc_replay_and_compile_reuse(
    cuda_device: torch.device,
) -> None:
    """Dynamic work assignment must survive replay and changing varlen metadata."""
    from msa_v2.attention import interface

    cache_entries = None
    for index, lengths in enumerate(
        (
            ((4097, 8195), (3, 7), (257, 4099)),
            ((17, 3001), (2053, 4097)),
            ((1537, 7001), (9, 17), (2049, 8193), (1, 1)),
        )
    ):
        case = _rank_case("clc_replay", lengths)
        cu_q, cu_kv, fragments, topk, topk_length, q, kv = _fp8_prefill_inputs(
            case, 7919 + index, cuda_device
        )

        def call():
            return attention.forward(
                q,
                kv,
                topk,
                cu_seqlens_q=cu_q,
                cu_seqlens_kv=cu_kv,
                fragment_indices=fragments,
                topk_length=topk_length,
                return_lse=True,
                ignore_local_block=True,
            )

        expected = attention_full_reference(
            q.to(torch.bfloat16),
            kv.to(torch.bfloat16),
            case,
            topk,
            topk_length,
            return_nonlocal_lse=True,
        )
        result = launch_and_sync("attention-fwd-fp8-clc-warmup", call)
        _assert_fp8_envelope(result[0], expected[0])
        torch.testing.assert_close(result[1], expected[1], atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(result[2], expected[2], atol=1e-3, rtol=1e-3)
        if cache_entries is None:
            cache_entries = dict(interface._FP8_FWD_COMPILE_CACHE)
        else:
            assert interface._FP8_FWD_COMPILE_CACHE.keys() == cache_entries.keys()
            assert all(
                interface._FP8_FWD_COMPILE_CACHE[key] is compiled
                for key, compiled in cache_entries.items()
            )

        streams = [torch.cuda.Stream(device=cuda_device) for _ in range(2)]
        graphs = [torch.cuda.CUDAGraph() for _ in streams]
        graph_outputs = []
        for stream, graph in zip(streams, graphs):
            stream.wait_stream(torch.cuda.current_stream(cuda_device))
            with torch.cuda.graph(graph, stream=stream):
                graph_outputs.append(call())

        def replay_concurrently():
            for _ in range(3):
                for stream, graph in zip(streams, graphs):
                    with torch.cuda.stream(stream):
                        graph.replay()

        launch_and_sync("attention-fwd-fp8-clc-concurrent-replay", replay_concurrently)
        for outputs in graph_outputs:
            for actual, reference in zip(outputs, result):
                assert torch.equal(actual, reference)
        for left, right in zip(*graph_outputs):
            assert left.data_ptr() != right.data_ptr()
