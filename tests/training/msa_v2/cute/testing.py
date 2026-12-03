"""Independent FP32 reference helpers for the MSA v2 CuTe test suites."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Callable, Iterator, TypeVar

import torch

from datas.training.cases import CpRankCase, make_torch_metadata, make_torch_topk
from tests.cuda_timing import compile_seconds
from tests.cuda_timing import run_deadline as _deadline
from tests.training.msa_v2.cute.cases import MsaTestCase

HEAD_DIM = 256
HEAD_DIM_V = 192
INDEX_DIM = 128
Q_HEADS = 128
INDEX_HEADS = 16
BLOCK_SIZE = 16
TOPK_CAPACITY = 128
LOG2_E = math.log2(math.e)
logger = logging.getLogger(__name__)
T = TypeVar("T")


@dataclass(frozen=True)
class SparseQChunk:
    """One Q chunk with its sequence metadata."""

    q_begin: int
    q_end: int
    k_base: int
    local_q_begin: int
    kv_length: int


def case_seed(item: MsaTestCase, salt: int) -> int:
    case = item.rank_case
    return 1_000_003 * item.item_id + 10_007 * case.case_id + 101 * case.rank + salt


def cuda_generator(device: torch.device, seed: int) -> torch.Generator:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return generator


def random_bf16(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    generator: torch.Generator,
    scale: float = 0.2,
) -> torch.Tensor:
    tensor = torch.empty(shape, dtype=torch.bfloat16, device=device)
    tensor.normal_(generator=generator)
    return tensor.mul_(scale)


def launch_and_sync(name: str, call: Callable[[], T]) -> T:
    """Time every run, including the first, while JIT is measured separately."""
    compilation_start = compile_seconds()
    with _deadline(30):
        torch.cuda.synchronize()
        start = time.monotonic()
        result = call()
        torch.cuda.synchronize()
    elapsed = time.monotonic() - start - (compile_seconds() - compilation_start)
    logger.info("%s ran in %.3fms", name, elapsed * 1000)
    return result


def materialize_metadata(
    case: CpRankCase, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cu_q, cu_kv, fragments = materialize_sequence_metadata(case, device)
    topk, topk_length = make_torch_topk(case, device=device)
    return cu_q, cu_kv, fragments, topk, topk_length


def materialize_sequence_metadata(
    case: CpRankCase, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    metadata = make_torch_metadata(case, device=device)
    return (
        metadata["cu_seqlens_q"],
        metadata["cu_seqlens_kv"],
        metadata["fragment_indices"],
    )


def visible_token_counts(case: CpRankCase, device: torch.device) -> torch.Tensor:
    counts = torch.empty(case.total_q, dtype=torch.int32, device=device)
    for fragment_id, fragment in enumerate(case.fragments):
        begin = case.cu_seqlens_q[fragment_id]
        end = case.cu_seqlens_q[fragment_id + 1]
        counts[begin:end] = torch.arange(
            fragment.local_begin + 1,
            fragment.local_end + 1,
            dtype=torch.int32,
            device=device,
        )
    return counts


def selected_token_counts(case: CpRankCase, device: torch.device) -> torch.Tensor:
    visible = visible_token_counts(case, device)
    blocks = torch.div(visible + BLOCK_SIZE - 1, BLOCK_SIZE, rounding_mode="floor")
    selected = blocks.clamp(max=TOPK_CAPACITY)
    padding = torch.remainder(-visible, BLOCK_SIZE)
    return selected * BLOCK_SIZE - padding


def iter_sparse_q_chunks(
    case: CpRankCase, *, chunk_size: int = 128
) -> Iterator[SparseQChunk]:
    """Yield bounded-memory chunks without changing sparse TopK semantics."""

    for fragment_id, fragment in enumerate(case.fragments):
        fragment_q_begin = case.cu_seqlens_q[fragment_id]
        fragment_q_end = case.cu_seqlens_q[fragment_id + 1]
        group_begin = case.fragment_indices[fragment_id]
        k_base = case.cu_seqlens_kv[group_begin]
        for q_begin in range(fragment_q_begin, fragment_q_end, chunk_size):
            q_end = min(q_begin + chunk_size, fragment_q_end)
            local_q_begin = fragment.local_begin + q_begin - fragment_q_begin
            yield SparseQChunk(
                q_begin=q_begin,
                q_end=q_end,
                k_base=k_base,
                local_q_begin=local_q_begin,
                kv_length=case.cu_seqlens_kv[fragment_id + 1] - k_base,
            )


def _selected_keys(
    chunk: SparseQChunk,
    topk: torch.Tensor,
    topk_length: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand the supplied block IDs into safe gather indices and a token mask."""

    rows = chunk.q_end - chunk.q_begin
    block_ids = topk[0, chunk.q_begin : chunk.q_end].long()
    lengths = topk_length[0, chunk.q_begin : chunk.q_end].long()
    slots = torch.arange(TOPK_CAPACITY, device=topk.device)
    offsets = torch.arange(BLOCK_SIZE, device=topk.device)
    tokens = block_ids.clamp(min=0)[:, :, None] * BLOCK_SIZE + offsets
    visible = chunk.local_q_begin + torch.arange(rows, device=topk.device) + 1
    valid = (slots[None, :, None] < lengths[:, None, None]) & (
        tokens < chunk.kv_length
    )
    valid &= (slots[None, :, None] != lengths[:, None, None] - 1) | (
        tokens < visible[:, None, None]
    )
    keys = chunk.k_base + tokens.clamp(max=chunk.kv_length - 1)
    return keys.reshape(rows, -1), valid.reshape(rows, -1)


def attention_full_reference(
    q: torch.Tensor,
    kv: torch.Tensor,
    case: CpRankCase,
    topk: torch.Tensor,
    topk_length: torch.Tensor,
    *,
    return_nonlocal_lse: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Compute every sparse-attention output and LSE with FP32 arithmetic."""

    out = torch.empty(
        (case.total_q, Q_HEADS, HEAD_DIM_V),
        dtype=torch.float32,
        device=q.device,
    )
    lse = torch.empty((case.total_q, Q_HEADS), dtype=torch.float32, device=q.device)
    nonlocal_lse = torch.empty_like(lse) if return_nonlocal_lse else None
    scale = HEAD_DIM**-0.5
    for chunk in iter_sparse_q_chunks(case):
        keys, mask = _selected_keys(chunk, topk, topk_length)
        q_rows = q[chunk.q_begin : chunk.q_end].float()
        k_rows = kv[:, 0][keys].float()
        scores = torch.bmm(q_rows, k_rows.transpose(1, 2))
        scores.mul_(scale).masked_fill_(~mask[:, None, :], -torch.inf)
        lse[chunk.q_begin : chunk.q_end] = torch.logsumexp(scores, dim=-1)
        probability = torch.softmax(scores, dim=-1)
        out[chunk.q_begin : chunk.q_end] = torch.bmm(
            probability, k_rows[:, :, HEAD_DIM - HEAD_DIM_V :]
        )
        if nonlocal_lse is not None:
            slots = torch.arange(mask.shape[1], device=q.device) // BLOCK_SIZE
            local = slots[None, :] == topk_length[0, chunk.q_begin:chunk.q_end, None] - 1
            nonlocal_lse[chunk.q_begin : chunk.q_end] = torch.logsumexp(
                scores.masked_fill(local[:, None, :], -torch.inf), dim=-1
            )
    if nonlocal_lse is not None:
        return out, lse, nonlocal_lse
    return out, lse


def attention_bwd_full_reference(
    q: torch.Tensor,
    kv: torch.Tensor,
    dout: torch.Tensor,
    case: CpRankCase,
    topk: torch.Tensor,
    topk_length: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute BF16 O plus every FP32 dQ/dKV value for sparse backward."""

    out = torch.empty(
        (case.total_q, Q_HEADS, HEAD_DIM_V),
        dtype=torch.bfloat16,
        device=q.device,
    )
    lse = torch.empty((case.total_q, Q_HEADS), dtype=torch.float32, device=q.device)
    dq = torch.empty_like(q, dtype=torch.float32)
    dkv = torch.zeros_like(kv, dtype=torch.float32)
    scale = HEAD_DIM**-0.5
    for chunk in iter_sparse_q_chunks(case):
        keys, mask = _selected_keys(chunk, topk, topk_length)
        q_rows = q[chunk.q_begin : chunk.q_end].float()
        k_rows = kv[:, 0][keys].float()
        scores = torch.bmm(q_rows, k_rows.transpose(1, 2))
        scores.mul_(scale).masked_fill_(~mask[:, None, :], -torch.inf)
        lse[chunk.q_begin : chunk.q_end] = torch.logsumexp(scores, dim=-1)
        probability = torch.softmax(scores, dim=-1)
        out_fp32 = torch.bmm(
            probability, k_rows[:, :, HEAD_DIM - HEAD_DIM_V :]
        )
        out_rows = out_fp32.to(torch.bfloat16)
        out[chunk.q_begin : chunk.q_end] = out_rows
        dout_rows = dout[chunk.q_begin : chunk.q_end].float()
        dpsum = (out_rows.float() * dout_rows).sum(dim=-1)
        dp = torch.bmm(
            dout_rows, k_rows[:, :, HEAD_DIM - HEAD_DIM_V :].transpose(1, 2)
        )
        ds = dp.sub_(dpsum[:, :, None]).mul_(probability)
        dq[chunk.q_begin : chunk.q_end] = torch.bmm(ds, k_rows).mul_(scale)
        contribution = torch.bmm(ds.transpose(1, 2), q_rows).mul_(scale)
        contribution[:, :, HEAD_DIM - HEAD_DIM_V :] += torch.bmm(
            probability.transpose(1, 2), dout_rows,
        )
        dkv[:, 0].index_add_(
            0, keys.reshape(-1), contribution.reshape(-1, HEAD_DIM)
        )
    return out, lse, dq, dkv


def kl_full_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    qi: torch.Tensor,
    ki: torch.Tensor,
    case: CpRankCase,
    topk: torch.Tensor,
    topk_length: torch.Tensor,
    *,
    ignore_local_block: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute every KL normalizer and dQI/dKI value using FP32 arithmetic.

    ``ignore_local_block`` drops each query's current 16-token block from the
    KL set; rows left empty get ``-inf`` normalizers and zero gradients.
    """

    lse = torch.empty((case.total_q, Q_HEADS), dtype=torch.float32, device=q.device)
    lsei = torch.empty(
        (case.total_q, INDEX_HEADS), dtype=torch.float32, device=q.device
    )
    dqi = torch.empty_like(qi, dtype=torch.float32)
    dki = torch.zeros_like(ki, dtype=torch.float32)
    grad_scale = INDEX_DIM**-0.5 / case.total_q
    for chunk in iter_sparse_q_chunks(case):
        rows = chunk.q_end - chunk.q_begin
        keys, mask = _selected_keys(chunk, topk, topk_length)
        if ignore_local_block:
            slots = torch.arange(mask.shape[1], device=q.device) // BLOCK_SIZE
            mask &= slots[None, :] != topk_length[0, chunk.q_begin:chunk.q_end, None] - 1
        q_rows = q[chunk.q_begin : chunk.q_end].float()
        qi_rows = qi[chunk.q_begin : chunk.q_end].float()
        k_rows = k[:, 0][keys].float()
        ki_rows = ki[:, 0][keys].float()
        teacher_scores = torch.bmm(q_rows, k_rows.transpose(1, 2))
        teacher_scores.mul_(HEAD_DIM**-0.5).masked_fill_(~mask[:, None, :], -torch.inf)
        student_scores = torch.bmm(qi_rows, ki_rows.transpose(1, 2))
        student_scores.mul_(INDEX_DIM**-0.5).masked_fill_(~mask[:, None, :], -torch.inf)
        teacher_lse = torch.logsumexp(teacher_scores, dim=-1)
        student_lse = torch.logsumexp(student_scores, dim=-1)
        lse[chunk.q_begin : chunk.q_end] = teacher_lse
        lsei[chunk.q_begin : chunk.q_end] = student_lse
        # Empty rows have -inf normalizers; their probabilities are zero.
        teacher_probability = torch.exp(
            teacher_scores - teacher_lse[:, :, None]
        ).masked_fill_(~mask[:, None, :], 0.0)
        teacher_probability = teacher_probability.view(
            rows, INDEX_HEADS, Q_HEADS // INDEX_HEADS, -1
        ).mean(dim=2)
        student_probability = torch.exp(
            student_scores - student_lse[:, :, None]
        ).masked_fill_(~mask[:, None, :], 0.0)
        ds = (student_probability - teacher_probability).to(torch.bfloat16).float()
        dqi[chunk.q_begin : chunk.q_end] = torch.bmm(ds, ki_rows).mul_(grad_scale)
        contribution = torch.bmm(ds.transpose(1, 2), qi_rows).mul_(grad_scale)
        dki[:, 0].index_add_(
            0, keys.reshape(-1), contribution.reshape(-1, INDEX_DIM)
        )
    return lse, lsei, dqi, dki


def assert_zero(tensor: torch.Tensor, *, atol: float, name: str) -> None:
    maximum = float(tensor.abs().max().item())
    assert maximum <= atol, f"{name} max abs {maximum} exceeds {atol}"


def cosine_similarity(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual_flat = actual.float().flatten()
    expected_flat = expected.float().flatten()
    denominator = torch.linalg.vector_norm(actual_flat) * torch.linalg.vector_norm(
        expected_flat
    )
    if float(denominator.item()) == 0.0:
        return 1.0 if float(actual_flat.abs().max().item()) == 0.0 else 0.0
    return float(torch.dot(actual_flat, expected_flat).div_(denominator).item())


def assert_indexer_invariants(
    topk_idx: torch.Tensor,
    topk_length: torch.Tensor,
    topk_lse: torch.Tensor,
    idx_lse: torch.Tensor,
    visible: torch.Tensor,
) -> None:
    """Validate the complete public K2 output contract for every Q row."""

    indices = topk_idx[0]
    lengths = topk_length[0]
    visible_blocks = torch.div(
        visible + BLOCK_SIZE - 1, BLOCK_SIZE, rounding_mode="floor"
    )
    expected_lengths = visible_blocks.clamp(max=TOPK_CAPACITY)
    torch.testing.assert_close(lengths, expected_lengths)
    slots = torch.arange(TOPK_CAPACITY, device=indices.device)
    valid = slots[None, :] < lengths[:, None]
    assert bool(((indices >= 0) | ~valid).all().item())
    assert bool(((indices < visible_blocks[:, None]) | ~valid).all().item())
    assert bool(((indices == -1) | valid).all().item())
    local_blocks = visible_blocks - 1
    assert bool(((indices == local_blocks[:, None]) & valid).any(dim=1).all().item())
    ordered = torch.sort(
        torch.where(valid, indices, visible_blocks[:, None]), dim=1
    ).values
    duplicate = (ordered[:, 1:] == ordered[:, :-1]) & valid[:, 1:]
    assert not bool(duplicate.any().item())
    assert bool(torch.isfinite(idx_lse).all().item())
    assert bool(torch.isfinite(topk_lse).all().item())


def assert_indexer_full_reference(
    workspace: object,
    topk_idx: torch.Tensor,
    topk_length: torch.Tensor,
    topk_lse: torch.Tensor,
    idx_lse: torch.Tensor,
    qi: torch.Tensor,
    ki: torch.Tensor,
    case: CpRankCase,
    active_dimensions: torch.Tensor,
    *,
    structured: bool,
) -> None:
    """Validate every valid dense-causal K1 block and every K2 output."""

    score_element_budget = 256 * 1024 * 1024
    slots = torch.arange(TOPK_CAPACITY, device=qi.device)
    for fragment_id, fragment in enumerate(case.fragments):
        fragment_q_begin = case.cu_seqlens_q[fragment_id]
        fragment_q_end = case.cu_seqlens_q[fragment_id + 1]
        group_begin = case.fragment_indices[fragment_id]
        k_begin = case.cu_seqlens_kv[group_begin]
        max_chunk_rows = max(
            1,
            min(
                256,
                score_element_budget // (INDEX_HEADS * fragment.local_end),
            ),
        )
        for q_begin in range(fragment_q_begin, fragment_q_end, max_chunk_rows):
            q_end = min(q_begin + max_chunk_rows, fragment_q_end)
            rows = q_end - q_begin
            local_q_begin = fragment.local_begin + q_begin - fragment_q_begin
            visible = torch.arange(
                local_q_begin + 1,
                local_q_begin + 1 + rows,
                dtype=torch.int64,
                device=qi.device,
            )
            visible_max = local_q_begin + rows
            visible_blocks = torch.div(
                visible + BLOCK_SIZE - 1,
                BLOCK_SIZE,
                rounding_mode="floor",
            )
            num_blocks = (visible_max + BLOCK_SIZE - 1) // BLOCK_SIZE
            block_ids = torch.arange(num_blocks, device=qi.device)
            valid_blocks = block_ids[None, :] < visible_blocks[:, None]
            if structured:
                block_tokens = torch.clamp(
                    visible[:, None] - block_ids[None, :] * BLOCK_SIZE,
                    min=0,
                    max=BLOCK_SIZE,
                )
                block_lse_ref = (
                    block_tokens.float().log()[:, :, None].expand(-1, -1, INDEX_HEADS)
                    * LOG2_E
                )
                topk_score_ref = torch.zeros((rows, num_blocks), device=qi.device)
                idx_lse_ref = visible.float().log()[:, None].expand(-1, INDEX_HEADS)
            else:
                q_active = qi[q_begin:q_end, :, active_dimensions].float()
                k_active = ki[k_begin : k_begin + visible_max, 0][
                    :, active_dimensions
                ].float()
                scores = torch.mm(
                    q_active.reshape(-1, active_dimensions.numel()),
                    k_active.T,
                ).mul_(INDEX_DIM**-0.5)
                scores = scores.view(rows, INDEX_HEADS, visible_max)
                token_ids = torch.arange(visible_max, device=qi.device)
                scores.masked_fill_(
                    token_ids[None, None, :] >= visible[:, None, None],
                    -torch.inf,
                )
                idx_lse_ref = torch.logsumexp(scores, dim=-1)
                full_blocks, tail = divmod(visible_max, BLOCK_SIZE)
                block_parts = []
                max_parts = []
                if full_blocks:
                    blocked = scores[:, :, : full_blocks * BLOCK_SIZE].view(
                        rows, INDEX_HEADS, full_blocks, BLOCK_SIZE
                    )
                    block_parts.append(torch.logsumexp(blocked, dim=-1))
                    max_parts.append(blocked.amax(dim=-1))
                if tail:
                    block_parts.append(
                        torch.logsumexp(
                            scores[:, :, full_blocks * BLOCK_SIZE :], dim=-1
                        )[:, :, None]
                    )
                    max_parts.append(
                        scores[:, :, full_blocks * BLOCK_SIZE :].amax(dim=-1)[
                            :, :, None
                        ]
                    )
                block_lse_ref = torch.cat(block_parts, dim=-1).permute(0, 2, 1)
                block_lse_ref.mul_(LOG2_E)
                block_max_log2 = torch.cat(max_parts, dim=-1).permute(0, 2, 1)
                block_max_log2.mul_(LOG2_E)
                topk_score_ref = block_max_log2.amax(dim=-1)

            topk_score_ref.masked_fill_(~valid_blocks, -torch.inf)

            torch.testing.assert_close(
                idx_lse[q_begin:q_end],
                idx_lse_ref,
                atol=5e-3,
                rtol=5e-3,
            )
            stored_score_ref = topk_score_ref.to(workspace.topk_score.dtype)
            if workspace.topk_score.ndim == 1:
                row_offsets = workspace.schedule.score_row_offsets[q_begin:q_end]
                compact_slots = (
                    row_offsets[:, None]
                    + torch.arange(
                        num_blocks, device=row_offsets.device, dtype=torch.int64
                    )[None, :]
                )
                # Invalid candidates must never read the next compact row.
                visible_slots = compact_slots[valid_blocks]
                stored_scores = workspace.topk_score[visible_slots]
                stored_block_lse = workspace.block_lse_log2[visible_slots]
            else:
                stored_scores = workspace.topk_score[q_begin:q_end, :num_blocks][
                    valid_blocks
                ]
                stored_block_lse = workspace.block_lse_log2[q_begin:q_end, :num_blocks][
                    valid_blocks
                ]
            torch.testing.assert_close(
                stored_scores,
                stored_score_ref[valid_blocks],
                atol=2e-3,
                rtol=2e-3,
            )
            # K1 stores log2(sum_h Z_h) per block: one value merged over heads.
            merged_block_lse_ref = (
                torch.logsumexp(block_lse_ref / LOG2_E, dim=-1) * LOG2_E
            )
            torch.testing.assert_close(
                stored_block_lse,
                merged_block_lse_ref[valid_blocks],
                atol=5e-3,
                rtol=5e-3,
            )

            selected = topk_idx[0, q_begin:q_end].to(torch.int64)
            lengths = topk_length[0, q_begin:q_end]
            valid_selected = slots[None, :] < lengths[:, None]
            selected_safe = selected.clamp(min=0)
            selected_block_lse = torch.gather(
                block_lse_ref,
                1,
                selected_safe[:, :, None].expand(-1, -1, INDEX_HEADS),
            ).masked_fill(~valid_selected[:, :, None], -torch.inf)
            topk_lse_ref = torch.logsumexp(selected_block_lse / LOG2_E, dim=1)
            topk_lse_ref = (
                torch.logsumexp(topk_lse_ref, dim=-1, keepdim=True)
                - math.log(INDEX_HEADS)
            ).expand_as(topk_lse_ref)
            torch.testing.assert_close(
                topk_lse[q_begin:q_end],
                topk_lse_ref,
                atol=5e-3,
                rtol=5e-3,
            )

            large = visible_blocks > TOPK_CAPACITY
            if visible_max > TOPK_CAPACITY * BLOCK_SIZE:
                local_blocks = visible_blocks - 1
                eligible = stored_score_ref.float()
                eligible.scatter_(1, local_blocks[:, None], -torch.inf)
                threshold = torch.topk(eligible, TOPK_CAPACITY - 1, dim=1).values[:, -1]
                selected_scores = torch.gather(
                    stored_score_ref.float(), 1, selected_safe
                ).masked_fill(
                    ~valid_selected | (selected == local_blocks[:, None]),
                    torch.inf,
                )
                selected_min = selected_scores.amin(dim=1)
                assert bool(((selected_min >= threshold - 5e-3) | ~large).all().item())


__all__ = [
    "BLOCK_SIZE",
    "HEAD_DIM",
    "HEAD_DIM_V",
    "INDEX_DIM",
    "INDEX_HEADS",
    "LOG2_E",
    "Q_HEADS",
    "TOPK_CAPACITY",
    "SparseQChunk",
    "assert_indexer_full_reference",
    "assert_indexer_invariants",
    "assert_zero",
    "attention_bwd_full_reference",
    "attention_full_reference",
    "case_seed",
    "cosine_similarity",
    "cuda_generator",
    "iter_sparse_q_chunks",
    "kl_full_reference",
    "launch_and_sync",
    "materialize_metadata",
    "materialize_sequence_metadata",
    "random_bf16",
    "selected_token_counts",
    "visible_token_counts",
]
