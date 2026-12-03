"""Full real-case correctness suite for the Indexer K1/K2 pipeline."""

from __future__ import annotations

import math

import pytest
import torch

from tests.training.msa_v2.cute.compact_indexer import compact_keys

from msa_v2 import indexer
from msa_v2.indexer import interface as indexer_interface
from msa_v2.indexer.interface import (
    allocate_indexer_schedule,
    allocate_indexer_workspace,
    prepare_indexer_schedule,
)
from tests.training.msa_v2.cute.cases import MsaTestCase, full_manifest, smoke_manifest
from tests.training.msa_v2.cute.testing import (
    INDEX_DIM,
    INDEX_HEADS,
    assert_indexer_full_reference,
    assert_indexer_invariants,
    case_seed,
    cuda_generator,
    launch_and_sync,
    materialize_sequence_metadata,
    random_bf16,
    visible_token_counts,
)

pytestmark = [pytest.mark.gpu, pytest.mark.acceptance]


@pytest.fixture(scope="module")
def indexer_buffers(request: pytest.FixtureRequest, cuda_device: torch.device):
    case_id = request.config.getoption("--msa-case-id")
    if case_id is not None:
        manifest = (full_manifest()[case_id],)
    elif request.config.getoption("--msa-suite") == "smoke":
        manifest = smoke_manifest()
    else:
        manifest = full_manifest()
    max_seqlen_kv = max(item.rank_case.max_seqlen_kv for item in manifest)
    max_batch = max(len(item.rank_case.fragments) for item in manifest)
    workspaces = {
        use_fp16_score: allocate_indexer_workspace(
            total_q=manifest[0].rank_case.total_q,
            max_seqlen_k=max_seqlen_kv,
            device=cuda_device,
            init_blocks=0,
            local_blocks=1,
            use_fp16_score=use_fp16_score,
        )
        for use_fp16_score in (False, True)
    }
    schedules = {
        use_fp16_score: allocate_indexer_schedule(
            total_q=manifest[0].rank_case.total_q,
            batch=max_batch,
            device=cuda_device,
            use_fp16_score=use_fp16_score,
        )
        for use_fp16_score in (False, True)
    }
    yield workspaces, schedules, max_seqlen_kv
    for workspace in workspaces.values():
        workspace._binding = None
        workspace._cute_tensors = None
        workspace._runtime_args = None
    torch.cuda.empty_cache()


@torch.inference_mode()
@pytest.mark.parametrize(
    "deterministic",
    [False, True],
    ids=["atomic", "deterministic"],
)
@pytest.mark.parametrize(
    "use_fp16_score",
    [False, True],
    ids=["fp32-score", "fp16-score"],
)
@pytest.mark.parametrize("compressed", [False, True], ids=["token-ki", "compact-ki"])
def test_indexer_real_cases(
    msa_case: MsaTestCase,
    cuda_device: torch.device,
    indexer_buffers,
    deterministic: bool,
    use_fp16_score: bool,
    compressed: bool,
) -> None:
    case = msa_case.rank_case
    workspaces, schedules, workspace_max_kv = indexer_buffers
    workspace = workspaces[use_fp16_score]
    schedule_storage = schedules[use_fp16_score]
    generator = cuda_generator(cuda_device, case_seed(msa_case, 53))
    cu_q, cu_kv, fragments = materialize_sequence_metadata(case, cuda_device)
    qi = torch.zeros(
        (case.total_q, INDEX_HEADS, INDEX_DIM),
        dtype=torch.bfloat16,
        device=cuda_device,
    )
    ki = torch.zeros(
        (case.total_kv, 1, INDEX_DIM),
        dtype=torch.bfloat16,
        device=cuda_device,
    )
    active_count = (1, 2, 4, 8)[msa_case.item_id % 4]
    dim_begin = (msa_case.item_id * 13) % (INDEX_DIM - active_count + 1)
    active_dimensions = torch.arange(
        dim_begin,
        dim_begin + active_count,
        dtype=torch.int64,
        device=cuda_device,
    )
    if not msa_case.structured:
        qi[:, :, active_dimensions] = random_bf16(
            (case.total_q, INDEX_HEADS, active_count),
            device=cuda_device,
            generator=generator,
        )
        ki[:, :, active_dimensions] = random_bf16(
            (case.total_kv, 1, active_count),
            device=cuda_device,
            generator=generator,
        )
    if compressed:
        input_ki, cu_ki, ki = compact_keys(ki, cu_kv, fragments)
    else:
        input_ki, cu_ki = ki, None
    schedule = prepare_indexer_schedule(
        cu_q,
        cu_kv,
        total_q=case.total_q,
        cu_seqlens_ki=cu_ki,
        fragment_indices=fragments,
        schedule=schedule_storage,
        use_fp16_score=use_fp16_score,
    )

    def launch():
        return indexer.forward(
            qi,
            input_ki,
            cu_seqlens_ki=cu_ki,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            fragment_indices=fragments,
            schedule=schedule,
            max_seqlen_q=case.max_seqlen_q,
            max_seqlen_kv=workspace_max_kv,
            sm_scale=INDEX_DIM**-0.5,
            workspace=workspace,
            deterministic=deterministic,
            use_fp16_score=use_fp16_score,
        )

    topk_idx, topk_length, topk_lse, idx_lse = launch_and_sync(
        f"indexer-forward-{'deterministic' if deterministic else 'atomic'}"
        f"-{'fp16' if use_fp16_score else 'fp32'}",
        launch,
    )
    if deterministic and msa_case.item_id % 16 == 0:
        expected = tuple(
            tensor.clone()
            for tensor in (
                topk_idx,
                topk_length,
                topk_lse,
                idx_lse,
            )
        )
        actual = launch_and_sync("indexer-deterministic-repeat", launch)
        for actual_tensor, expected_tensor in zip(actual, expected):
            torch.testing.assert_close(
                actual_tensor,
                expected_tensor,
                rtol=0.0,
                atol=0.0,
            )
    visible = visible_token_counts(case, cuda_device)
    assert_indexer_invariants(topk_idx, topk_length, topk_lse, idx_lse, visible)

    assert_indexer_full_reference(
        workspace,
        topk_idx,
        topk_length,
        topk_lse,
        idx_lse,
        qi,
        ki,
        case,
        active_dimensions,
        structured=msa_case.structured,
    )

    workspace._binding = None
    workspace._cute_tensors = None
    workspace._runtime_args = None


@torch.inference_mode()
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("score_value", [0.0, -float("inf"), float("nan")])
def test_topk_select_fp16_packed_tie_and_index_boundary(
    cuda_device: torch.device,
    deterministic: bool,
    score_value: float,
) -> None:
    total_q = 1
    max_seqlen_kv = 1 << 20
    score = torch.full(
        (total_q, max_seqlen_kv // 16),
        score_value,
        dtype=torch.float16,
        device=cuda_device,
    )
    cu_q = torch.tensor([0, 1], dtype=torch.int32, device=cuda_device)
    cu_kv = torch.tensor(
        [0, max_seqlen_kv],
        dtype=torch.int32,
        device=cuda_device,
    )
    schedule = prepare_indexer_schedule(
        cu_q,
        cu_kv,
        total_q=total_q,
        use_fp16_score=True,
    )
    workspace = indexer.allocate_topk_select_workspace(
        total_q=total_q,
        device=cuda_device,
    )

    def launch():
        return indexer.topk_select(
            score,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            max_seqlen_q=1,
            max_seqlen_kv=max_seqlen_kv,
            schedule=schedule,
            workspace=workspace,
            deterministic=deterministic,
        )

    topk_idx, topk_length = launch_and_sync("topk-select-fp16-packed-boundary", launch)

    assert topk_idx.dtype == torch.int32
    assert topk_length.item() == 128
    assert topk_idx[0, 0, -1].item() == 65535
    expected = torch.arange(127, dtype=torch.int32, device=cuda_device)
    actual = torch.sort(topk_idx[0, 0, :-1]).values
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

    if deterministic:
        previous = topk_idx.clone()
        for _ in range(3):
            repeated, _ = launch_and_sync("topk-select-fp16-tie-repeat", launch)
            assert torch.equal(repeated, previous)
        assert torch.equal(topk_idx[0, 0, :-1], expected)


@torch.inference_mode()
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("kv_blocks", [128, 256, 1536, 1792, 16384, 65536])
def test_topk_select_fp16_packed_score_low_tie_break(
    cuda_device: torch.device,
    deterministic: bool,
    kv_blocks: int,
) -> None:
    score_bits = torch.full(
        (kv_blocks,),
        0x3C00,
        dtype=torch.int16,
        device=cuda_device,
    )
    score_bits[:64] = 0x3C1F
    score_bits[64:144] = 0x3C10
    score = score_bits.view(torch.float16).unsqueeze(0)
    cu_q = torch.tensor([0, 1], dtype=torch.int32, device=cuda_device)
    cu_kv = torch.tensor(
        [0, kv_blocks * 16],
        dtype=torch.int32,
        device=cuda_device,
    )

    def launch():
        return indexer.topk_select(
            score,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_kv,
            max_seqlen_q=1,
            max_seqlen_kv=kv_blocks * 16,
            deterministic=deterministic,
        )

    topk_idx, topk_length = launch_and_sync(
        "topk-select-fp16-packed-score-low-tie", launch
    )

    assert topk_length.item() == 128
    assert topk_idx[0, 0, -1].item() == kv_blocks - 1
    expected = torch.arange(127, dtype=torch.int32, device=cuda_device)
    actual = torch.sort(topk_idx[0, 0, :-1]).values
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

    if deterministic:
        previous = topk_idx.clone()
        for _ in range(3):
            repeated, _ = launch_and_sync("topk-select-fp16-score-repeat", launch)
            assert torch.equal(repeated, previous)
        assert torch.equal(topk_idx[0, 0, :-1], expected)


@torch.inference_mode()
def test_topk_select_compile_cache_reuses_runtime_shapes(
    cuda_device: torch.device,
) -> None:
    generator = torch.Generator(device=cuda_device).manual_seed(20260415)
    score_a = torch.randn(
        (3, 32),
        dtype=torch.float16,
        device=cuda_device,
        generator=generator,
    )
    cu_q_a = torch.tensor([0, 3], dtype=torch.int32, device=cuda_device)
    cu_kv_a = torch.tensor([0, 512], dtype=torch.int32, device=cuda_device)
    launch_and_sync(
        "topk-select-cache-shape-a",
        lambda: indexer.topk_select(
            score_a,
            cu_seqlens_q=cu_q_a,
            cu_seqlens_kv=cu_kv_a,
            max_seqlen_q=3,
            max_seqlen_kv=512,
        ),
    )
    keys_after_a = set(indexer_interface._compile_cache)

    score_b = torch.randn(
        (5, 64),
        dtype=torch.float16,
        device=cuda_device,
        generator=generator,
    )
    cu_q_b = torch.tensor([0, 1, 5], dtype=torch.int32, device=cuda_device)
    cu_kv_b = torch.tensor([0, 256, 1024], dtype=torch.int32, device=cuda_device)
    launch_and_sync(
        "topk-select-cache-shape-b",
        lambda: indexer.topk_select(
            score_b,
            cu_seqlens_q=cu_q_b,
            cu_seqlens_kv=cu_kv_b,
            max_seqlen_q=4,
            max_seqlen_kv=768,
        ),
    )

    assert set(indexer_interface._compile_cache) == keys_after_a


@torch.inference_mode()
@pytest.mark.parametrize("use_fp16_score", [False, True])
@pytest.mark.parametrize("k_lengths", [(512, 1024), (4097, 8195)])
def test_indexer_odd_init_blocks(
    cuda_device: torch.device, use_fp16_score: bool, k_lengths: tuple[int, int]
) -> None:
    """An unpaired initial block exercises vector-load heads during real selection."""
    generator = cuda_generator(cuda_device, 6161)
    q_lengths = (64, 128)
    qi = random_bf16((sum(q_lengths), 16, 128), device=cuda_device, generator=generator)
    ki = random_bf16((sum(k_lengths), 1, 128), device=cuda_device, generator=generator)
    cu_q = torch.tensor([0, 64, 192], dtype=torch.int32, device=cuda_device)
    cu_k = torch.tensor(
        [0, k_lengths[0], sum(k_lengths)], dtype=torch.int32, device=cuda_device
    )

    compact, cu_ki, ki = compact_keys(ki, cu_k)

    def launch():
        return indexer_interface.indexer_gemm_topk(
            qi,
            compact,
            cu_q,
            cu_k,
            cu_seqlens_ki=cu_ki,
            max_seqlen_q=128,
            max_seqlen_k=max(k_lengths),
            sm_scale=128**-0.5,
            init_blocks=1,
            local_blocks=2,
            deterministic=True,
            use_fp16_score=use_fp16_score,
        )

    actual = launch_and_sync("indexer-odd-init-block", launch)
    repeated = launch_and_sync("indexer-odd-init-block-repeat", launch)
    for output, reference in zip(repeated, actual):
        torch.testing.assert_close(output, reference, rtol=0, atol=0)
    indices, lengths, topk_lse, idx_lse = actual
    q_start = k_start = 0
    for q_len, k_len in zip(q_lengths, k_lengths):
        visible = torch.arange(q_len, device=cuda_device) + k_len - q_len + 1
        scores = (
            torch.einsum(
                "qhd,kd->qhk",
                qi[q_start : q_start + q_len].float(),
                ki[k_start : k_start + k_len, 0].float(),
            )
            * 128**-0.5
        )
        scores.masked_fill_(
            torch.arange(k_len, device=cuda_device)[None, None, :]
            >= visible[:, None, None],
            float("-inf"),
        )
        per_head_lse = scores.logsumexp(-1)
        torch.testing.assert_close(
            idx_lse[q_start : q_start + q_len], per_head_lse, rtol=1e-5, atol=1e-5
        )
        visible_blocks = (visible + 15) // 16
        expected_lengths = visible_blocks.clamp(max=128)
        torch.testing.assert_close(
            lengths[0, q_start : q_start + q_len], expected_lengths.int()
        )
        selected = indices[0, q_start : q_start + q_len].long()
        valid_slots = (
            torch.arange(128, device=cuda_device)[None, :] < expected_lengths[:, None]
        )
        safe = selected.clamp(min=0)
        assert bool(
            (
                (selected >= 0) & (selected < visible_blocks[:, None]) | ~valid_slots
            ).all()
        )
        assert bool((selected.masked_select(~valid_slots) == -1).all())
        num_blocks = (k_len + 15) // 16
        membership = torch.zeros(
            (q_len, num_blocks), dtype=torch.int32, device=cuda_device
        )
        membership.scatter_add_(1, safe, valid_slots.int())
        assert bool((membership <= 1).all())
        assert bool((membership[:, 0] == 1).all())  # Forced initial block.
        for offset in (1, 2):
            local = selected.gather(1, (expected_lengths - offset)[:, None]).squeeze(1)
            torch.testing.assert_close(local, visible_blocks - offset)
        token_selected = (
            membership[:, torch.arange(k_len, device=cuda_device) // 16] > 0
        )
        selected_lse = scores.masked_fill(
            ~token_selected[:, None, :], -torch.inf
        ).logsumexp(-1)
        shared_lse = (
            torch.logsumexp(selected_lse, dim=1, keepdim=True) - math.log(INDEX_HEADS)
        ).expand_as(per_head_lse)
        torch.testing.assert_close(
            topk_lse[q_start : q_start + q_len], shared_lse, rtol=1e-5, atol=1e-5
        )
        if num_blocks > 128:
            padded = torch.nn.functional.pad(
                scores, (0, num_blocks * 16 - k_len), value=-torch.inf
            )
            block_scores = (
                padded.reshape(q_len, INDEX_HEADS, num_blocks, 16)
                .amax(dim=-1)
                .amax(dim=1)
            )
            # Match the existing score-storage contract and the repository's
            # independent selection-reference tolerance, including FP16 rounding.
            dtype = torch.float16 if use_fp16_score else torch.float32
            block_scores = (block_scores * math.log2(math.e)).to(dtype).float()
            columns = torch.arange(num_blocks, device=cuda_device)[None, :]
            eligible = block_scores.masked_fill(
                (columns == 0) | (columns >= visible_blocks[:, None] - 2), -torch.inf
            )
            threshold = eligible.topk(125, dim=1).values[:, -1]
            dynamic = (
                valid_slots & (selected > 0) & (selected < visible_blocks[:, None] - 2)
            )
            selected_min = (
                block_scores.gather(1, safe)
                .masked_fill(~dynamic, torch.inf)
                .amin(dim=1)
            )
            assert bool(
                ((selected_min >= threshold - 5e-3) | (visible_blocks <= 128)).all()
            )
        else:
            expected_membership = (
                torch.arange(num_blocks, device=cuda_device)[None, :]
                < visible_blocks[:, None]
            )
            torch.testing.assert_close(membership.bool(), expected_membership)
        q_start += q_len
        k_start += k_len


@torch.inference_mode()
@pytest.mark.parametrize("use_fp16_score", [False, True])
@pytest.mark.parametrize("shared_k", [False, True])
@pytest.mark.parametrize("long_k", [False, True])
def test_compression_lse_excludes_current_block(
    cuda_device, use_fp16_score, shared_k, long_k
):
    """Only shared selected LSE changes; indices, lengths and full LSE stay intact."""
    generator = torch.Generator(device=cuda_device).manual_seed(7821)
    q_lengths = [17, 19] if not shared_k else [17, 16]
    k_lengths = [17, 67] if not shared_k else [33, 16]
    if long_k:
        k_lengths[0] = 65537
    cu_q = torch.tensor(
        [0, q_lengths[0], sum(q_lengths)], device=cuda_device, dtype=torch.int32
    )
    cu_k = torch.tensor(
        [0, k_lengths[0], sum(k_lengths)], device=cuda_device, dtype=torch.int32
    )
    fragments = (
        torch.tensor([0, 0], device=cuda_device, dtype=torch.int32)
        if shared_k
        else None
    )
    qi = torch.randn(
        sum(q_lengths),
        16,
        128,
        generator=generator,
        device=cuda_device,
        dtype=torch.bfloat16,
    )
    ki = torch.randn(
        sum(k_lengths),
        1,
        128,
        generator=generator,
        device=cuda_device,
        dtype=torch.bfloat16,
    )
    compact, cu_ki, ki = compact_keys(ki, cu_k, fragments)
    schedule = indexer_interface.prepare_indexer_schedule(
        cu_q,
        cu_k,
        total_q=sum(q_lengths),
        fragment_indices=fragments,
        use_fp16_score=use_fp16_score,
        cu_seqlens_ki=cu_ki,
    )
    workspace = allocate_indexer_workspace(
        total_q=sum(q_lengths),
        max_seqlen_k=sum(k_lengths),
        device=cuda_device,
        init_blocks=0,
        local_blocks=1,
        deterministic=True,
        use_fp16_score=use_fp16_score,
    )

    def run(mask):
        # The mask changes K1 codegen; exclude each configuration's first compile.
        result = launch_and_sync(
            f"compression-lse-{use_fp16_score}-{shared_k}-{mask}",
            lambda: indexer_interface.indexer_gemm_topk(
                qi,
                compact,
                cu_q,
                cu_k,
                fragment_indices=fragments,
                max_seqlen_q=max(q_lengths),
                max_seqlen_k=sum(k_lengths),
                sm_scale=128**-0.5,
                init_blocks=0,
                local_blocks=1,
                deterministic=True,
                use_fp16_score=use_fp16_score,
                ignore_local_block=mask,
                cu_seqlens_ki=cu_ki,
                schedule=schedule,
                workspace=workspace,
            ),
        )
        return tuple(value.clone() for value in result)

    unmasked = run(False)
    masked = run(True)
    repeated = run(True)
    restored = run(False)
    for a, b in zip(masked, repeated):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for a, b in zip(unmasked, restored):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    for slot in (0, 1, 3):
        torch.testing.assert_close(masked[slot], unmasked[slot], rtol=0, atol=0)
    expected = torch.full_like(masked[2], -torch.inf)
    q_base = 0
    k_base = 0
    for doc, q_len in enumerate(q_lengths):
        k_begin = 0 if shared_k else k_base
        k_end = k_base + k_lengths[doc]
        k_len = k_end - k_begin
        logits = (
            torch.einsum(
                "qhd,kd->qhk",
                qi[q_base : q_base + q_len].double(),
                ki[k_begin:k_end, 0].double(),
            )
            * 128**-0.5
        )
        for row in range(q_len):
            current_block = (k_len - q_len + row) // 16
            block_ids = masked[0][0, q_base + row, : masked[1][0, q_base + row].item()]
            keys = torch.arange(k_len, device=cuda_device)
            selected = torch.isin(keys // 16, block_ids) & (keys // 16 < current_block)
            if selected.any():
                per_head_lse = torch.logsumexp(logits[row, :, selected], dim=-1)
                expected[q_base + row] = (
                    torch.logsumexp(per_head_lse, dim=0) - math.log(INDEX_HEADS)
                ).float()
        q_base += q_len
        k_base = k_end
    torch.testing.assert_close(masked[2], expected, atol=3e-5, rtol=2e-6)
    if not shared_k and use_fp16_score:
        if long_k:
            # Check the device live count, not the preallocated merge capacity.
            assert schedule.c4_task_info[-6].item() > 0

        def graph_call():
            return indexer.forward(
                qi,
                compact,
                cu_seqlens_q=cu_q,
                cu_seqlens_kv=cu_k,
                max_seqlen_q=32,
                max_seqlen_kv=sum(k_lengths),
                sm_scale=128**-0.5,
                fragment_indices=fragments,
                schedule=schedule,
                workspace=workspace,
                deterministic=True,
                use_fp16_score=use_fp16_score,
                ignore_local_block=True,
                cu_seqlens_ki=cu_ki,
            )

        graph_call()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = graph_call()
        qi.mul_(0.75)
        compact.mul_(0.5)
        fresh = run(True)
        graph.replay()
        torch.cuda.synchronize()
        for actual, ref in zip(captured, fresh):
            torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        del graph, captured

        # Same metadata pointers with a different document boundary must rebind
        # the prepared task records and must not grow the compilation cache.
        cache_keys = set(indexer_interface._compile_cache)
        generation = schedule.generation
        cu_q[1] = cu_q[1] - 1
        schedule = indexer_interface.prepare_indexer_schedule(
            cu_q,
            cu_k,
            total_q=sum(q_lengths),
            fragment_indices=fragments,
            schedule=schedule,
            use_fp16_score=use_fp16_score,
            cu_seqlens_ki=cu_ki,
        )
        assert schedule.generation > generation
        rebound = tuple(x.clone() for x in graph_call())
        independent_workspace = indexer.forward(
            qi,
            compact,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_k,
            max_seqlen_q=32,
            max_seqlen_kv=sum(k_lengths),
            sm_scale=128**-0.5,
            fragment_indices=fragments,
            schedule=schedule,
            deterministic=True,
            use_fp16_score=use_fp16_score,
            ignore_local_block=True,
            cu_seqlens_ki=cu_ki,
        )
        torch.cuda.synchronize()
        for a, b in zip(rebound, independent_workspace):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        assert set(indexer_interface._compile_cache) == cache_keys


@torch.inference_mode()
@pytest.mark.parametrize("use_fp16_score", [False, True])
def test_compact_physical_offsets_and_validation(cuda_device, use_fp16_score):
    """Physical padding must not change logical block IDs or LSE statistics."""
    gen = cuda_generator(cuda_device, 23091)
    qi = random_bf16((19, 16, 128), device=cuda_device, generator=gen)
    keys = random_bf16((84, 1, 128), device=cuda_device, generator=gen)
    cu_q = torch.tensor([0, 2, 19], dtype=torch.int32, device=cuda_device)
    cu_k = torch.tensor([0, 17, 84], dtype=torch.int32, device=cuda_device)
    compact, cu_ki, _ = compact_keys(keys, cu_k)
    workspace = allocate_indexer_workspace(
        total_q=19,
        max_seqlen_k=67,
        device=cuda_device,
        init_blocks=0,
        local_blocks=1,
        use_fp16_score=use_fp16_score,
    )

    def call(values, offsets, schedule=None):
        return indexer.forward(
            qi,
            values,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_k,
            cu_seqlens_ki=offsets,
            max_seqlen_q=17,
            max_seqlen_kv=67,
            sm_scale=128**-0.5,
            deterministic=True,
            workspace=workspace,
            schedule=schedule,
            use_fp16_score=use_fp16_score,
        )

    expected = tuple(
        x.clone()
        for x in launch_and_sync("compact-offsets", lambda: call(compact, cu_ki))
    )
    cache_keys = set(indexer_interface._compile_cache)
    padded = torch.cat((compact[:5], torch.full_like(compact[:2], 100), compact[5:]))
    offsets = torch.tensor([0, 7, 24], dtype=torch.int32, device=cuda_device)
    actual = launch_and_sync("compact-padded-offsets", lambda: call(padded, offsets))
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert set(indexer_interface._compile_cache) == cache_keys
    # Device-content errors run in isolated subprocesses in test_indexer_schedule.
    with pytest.raises(ValueError, match="same device/shape"):
        call(compact, cu_ki.long())


@torch.inference_mode()
@pytest.mark.parametrize("use_fp16_score", [False, True])
@pytest.mark.parametrize("compressed", [False, True], ids=["token-ki", "compact-ki"])
def test_compact_score_empty_rows_and_graph(cuda_device, use_fp16_score, compressed):
    """Both layouts cover causal empties, shared prefixes and partial blocks."""
    gen = cuda_generator(cuda_device, 30172)
    cu_q = torch.tensor([0, 19, 22, 57], dtype=torch.int32, device=cuda_device)
    cu_k = torch.tensor([0, 17, 17, 546], dtype=torch.int32, device=cuda_device)
    roots = torch.tensor([0, 0, 2], dtype=torch.int32, device=cuda_device)
    qi = random_bf16((57, 16, 128), device=cuda_device, generator=gen)
    keys = random_bf16((546, 1, 128), device=cuda_device, generator=gen)
    compact, cu_ki, expanded = compact_keys(keys, cu_k, roots)
    schedule = prepare_indexer_schedule(
        cu_q,
        cu_k,
        cu_seqlens_ki=cu_ki if compressed else None,
        total_q=57,
        fragment_indices=roots,
        use_fp16_score=use_fp16_score,
    )
    workspace = allocate_indexer_workspace(
        total_q=57,
        max_seqlen_k=529,
        device=cuda_device,
        init_blocks=0,
        local_blocks=1,
        use_fp16_score=use_fp16_score,
    )
    assert workspace.topk_score.numel() == 0
    assert workspace.block_lse_log2.numel() == 0

    def launch():
        return indexer.forward(
            qi,
            compact if compressed else expanded,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_k,
            cu_seqlens_ki=cu_ki if compressed else None,
            fragment_indices=roots,
            schedule=schedule,
            max_seqlen_q=35,
            max_seqlen_kv=529,
            sm_scale=128**-0.5,
            workspace=workspace,
            deterministic=True,
            use_fp16_score=use_fp16_score,
        )

    actual = launch_and_sync("compact-score-varlen", launch)
    expected = tuple(x.clone() for x in actual)
    indices, lengths, topk_lse, idx_lse = actual
    offsets = schedule.score_row_offsets.cpu().tolist() if compressed else None
    visible = []
    reference_lse = []
    for b, (lo, hi) in enumerate(((0, 19), (19, 22), (22, 57))):
        k_start, k_end = ((0, 17), (0, 17), (17, 546))[b]
        k_count = k_end - k_start
        for local, q in enumerate(range(lo, hi)):
            count = max(k_count - (hi - lo) + local + 1, 0)
            blocks = len(range(0, count, 16))
            visible.append(blocks)
            scores = qi[q].float() @ expanded[k_start : k_start + count, 0].float().T
            reference_lse.append(torch.logsumexp(scores * 128**-0.5, dim=-1))
            if compressed:
                assert offsets[q + 1] - offsets[q] == (blocks + 31) // 32 * 32
            assert sorted(indices[0, q, :blocks].cpu().tolist()) == list(range(blocks))
            if blocks:
                assert indices[0, q, blocks - 1].item() == blocks - 1
    reference_lse = torch.stack(reference_lse)
    torch.testing.assert_close(
        lengths[0], torch.tensor(visible, dtype=torch.int32, device=cuda_device)
    )
    torch.testing.assert_close(idx_lse, reference_lse, atol=5e-3, rtol=5e-3)
    selected_lse = (torch.logsumexp(reference_lse, dim=-1) - math.log(16))[
        :, None
    ].expand(-1, 16)
    torch.testing.assert_close(topk_lse, selected_lse, atol=5e-3, rtol=5e-3)
    if compressed:
        assert workspace.topk_score.numel() >= offsets[-1]
        assert workspace.block_lse_log2.numel() == workspace.topk_score.numel()
        assert schedule.score_row_offsets.dtype == torch.int64
        assert workspace.topk_score.ndim == 1
    else:
        assert workspace.topk_score.shape == (57, 64)
        assert workspace.block_lse_log2.shape == (57, 64)
    pointers = (workspace.topk_score.data_ptr(), workspace.block_lse_log2.data_ptr())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch()
    graph.replay()
    torch.cuda.synchronize()
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=0, rtol=0)
    assert pointers == (
        workspace.topk_score.data_ptr(),
        workspace.block_lse_log2.data_ptr(),
    )


@torch.inference_mode()
def test_dense_gemm_preserves_range_beyond_topk(cuda_device):
    """Dense GEMM retains its range even when block IDs exceed TopK's limit."""
    tokens = 1048577
    centers = (tokens + 3) // 4
    gen = cuda_generator(cuda_device, 30173)
    qi = random_bf16((1, 16, 128), device=cuda_device, generator=gen)
    ki = random_bf16((centers, 1, 128), device=cuda_device, generator=gen)
    cu_q = torch.tensor([0, 1], dtype=torch.int32, device=cuda_device)
    cu_k = torch.tensor([0, tokens], dtype=torch.int32, device=cuda_device)
    cu_ki = torch.tensor([0, centers], dtype=torch.int32, device=cuda_device)
    score, block_lse, idx_lse = launch_and_sync(
        "dense-gemm-large-range",
        lambda: indexer_interface.indexer_gemm(
            qi,
            ki,
            cu_q,
            cu_k,
            cu_seqlens_ki=cu_ki,
            max_seqlen_k=tokens,
            sm_scale=128**-0.5,
        ),
    )
    assert score.shape == (1, 65568)
    assert block_lse.shape == (1, 65568)
    logits = (qi[0].float() @ ki[:, 0].float().T) * 128**-0.5
    full = logits[:, :-1].reshape(16, 65536, 4)
    score_ref = torch.cat((full.amax(dim=-1).amax(dim=0), logits[:, -1:].amax(dim=0)))
    # One value per block, merged over the 16 index heads.
    block_ref = torch.logsumexp(
        torch.cat((torch.logsumexp(full, dim=-1) + math.log(4), logits[:, -1:]), dim=1),
        dim=0,
    )
    lse_ref = torch.logsumexp(
        torch.cat((logits[:, :-1] + math.log(4), logits[:, -1:]), dim=1), dim=-1
    )[None, :]
    torch.testing.assert_close(
        score[0, :65537], score_ref * math.log2(math.e), atol=2e-3, rtol=2e-3
    )
    torch.testing.assert_close(
        block_lse[0, :65537], block_ref * math.log2(math.e), atol=5e-3, rtol=5e-3
    )
    torch.testing.assert_close(idx_lse, lse_ref, atol=5e-3, rtol=5e-3)


@pytest.mark.parametrize("use_fp16_score", [False, True])
@pytest.mark.parametrize("compressed", [False, True], ids=["token-ki", "compact-ki"])
@torch.inference_mode()
def test_public_dense_gemm_and_topk_aot_reload(
    cuda_device, use_fp16_score, compressed, monkeypatch, tmp_path
):
    """Both public dense entry points must bind the full exported launcher ABI."""
    import cutlass.cute as cute
    from msa_v2._common import aot_cache
    from tests.training.msa_v2.cute.test_topk import _check

    monkeypatch.setattr(aot_cache, "_AOT_CACHE_DIR", str(tmp_path / "dense-aot"))
    monkeypatch.setattr(aot_cache, "_AOT_DISABLE", False)

    def drop_public_kernels():
        for key in list(indexer_interface._compile_cache):
            if key[0] in ("sm100_pro_indexer_k1", "sm100_pro_indexer_k2_v2"):
                del indexer_interface._compile_cache[key]

    drop_public_kernels()
    q_len, k_len = 19, 4097
    centers = (k_len + 3) // 4
    gen = cuda_generator(cuda_device, 30271)
    qi = random_bf16((q_len, 16, 128), device=cuda_device, generator=gen)
    ki = random_bf16(
        (centers if compressed else k_len, 1, 128), device=cuda_device, generator=gen
    )
    cu_q = torch.tensor([0, q_len], dtype=torch.int32, device=cuda_device)
    cu_k = torch.tensor([0, k_len], dtype=torch.int32, device=cuda_device)
    cu_ki = torch.tensor([0, centers], dtype=torch.int32, device=cuda_device)

    schedule = prepare_indexer_schedule(
        cu_q,
        cu_k,
        total_q=q_len,
        cu_seqlens_ki=cu_ki if compressed else None,
        use_fp16_score=use_fp16_score,
    )

    def invoke():
        score, blocks, lse = indexer_interface.indexer_gemm(
            qi,
            ki,
            cu_q,
            cu_k,
            cu_seqlens_ki=cu_ki if compressed else None,
            schedule=schedule,
            max_seqlen_k=k_len,
            sm_scale=128**-0.5,
            use_fp16_score=use_fp16_score,
        )
        ids, lengths = indexer.topk_select(
            score,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_k,
            max_seqlen_q=q_len,
            max_seqlen_kv=k_len,
            deterministic=True,
        )
        return score, blocks, lse, ids, lengths

    first = launch_and_sync("public-dense-aot-compile", invoke)
    drop_public_kernels()

    def reject_compile(*args, **kwargs):
        raise AssertionError("public dense AOT reload attempted fresh JIT compilation")

    with monkeypatch.context() as reload_patch:
        reload_patch.setattr(cute, "compile", reject_compile)
        second = launch_and_sync("public-dense-aot-reload", invoke)

    for row in range(q_len):
        valid = (k_len - q_len + row + 16) // 16
        torch.testing.assert_close(second[0][row, :valid], first[0][row, :valid])
        torch.testing.assert_close(
            second[1][row, :valid], first[1][row, :valid], atol=5e-3, rtol=5e-3
        )
    torch.testing.assert_close(second[2], first[2], atol=5e-3, rtol=5e-3)
    _check(second[0], second[3], second[4], [q_len], [k_len])


@pytest.mark.parametrize("use_fp16_score", [False, True])
@pytest.mark.parametrize("shared_prefix", [False, True])
@pytest.mark.parametrize("ignore_local_block", [False, True])
@torch.inference_mode()
def test_optional_ki_layout_workspace_rebind(
    cuda_device, use_fp16_score, shared_prefix, ignore_local_block
):
    """An explicit cu_seqlens_ki selects compact input, not different semantics."""
    gen = cuda_generator(cuda_device, 30272)
    cu_q = torch.tensor([0, 19, 42], dtype=torch.int32, device=cuda_device)
    cu_k = torch.tensor([0, 67, 149], dtype=torch.int32, device=cuda_device)
    roots = (
        torch.tensor([0, 0], dtype=torch.int32, device=cuda_device)
        if shared_prefix
        else None
    )
    qi = random_bf16((42, 16, 128), device=cuda_device, generator=gen)
    keys = random_bf16((149, 1, 128), device=cuda_device, generator=gen)
    compact, cu_ki, expanded = compact_keys(keys, cu_k, roots)
    workspace = allocate_indexer_workspace(
        total_q=42,
        max_seqlen_k=149,
        device=cuda_device,
        init_blocks=0,
        local_blocks=1,
        use_fp16_score=use_fp16_score,
    )
    common = dict(
        cu_seqlens_q=cu_q,
        cu_seqlens_kv=cu_k,
        fragment_indices=roots,
        max_seqlen_q=23,
        max_seqlen_kv=149,
        sm_scale=128**-0.5,
        workspace=workspace,
        deterministic=True,
        use_fp16_score=use_fp16_score,
        ignore_local_block=ignore_local_block,
    )
    snapshots = []
    for compressed in (False, True, False):
        kwargs = dict(cu_seqlens_ki=cu_ki) if compressed else {}
        ki = compact if compressed else expanded
        keys_before_launch = set(indexer_interface._compile_cache)
        outputs = launch_and_sync(
            "optional-ki-layout", lambda: indexer.forward(qi, ki, **common, **kwargs)
        )
        snapshots.append(tuple(x.clone() for x in outputs))
        if len(snapshots) == 3:
            assert set(indexer_interface._compile_cache) == keys_before_launch
        schedule = workspace.schedule
        assert schedule.compression_centers == (4 if compressed else 0)
        assert workspace.topk_score.ndim == (1 if compressed else 2)
        if not compressed:
            assert workspace.topk_score.shape == (42, 32)
        cache_keys = set(indexer_interface._compile_cache)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            indexer.forward(qi, ki, **common, **kwargs)
        for _ in range(2):
            graph.replay()
        torch.cuda.synchronize()
        for actual, expected in zip(outputs, snapshots[-1]):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert set(indexer_interface._compile_cache) == cache_keys
        del graph

        # Wrong-mode schedules must fail before any kernel reads KI.
        wrong_kwargs = {} if compressed else dict(cu_seqlens_ki=cu_ki)
        wrong_ki = expanded if compressed else compact
        with pytest.raises(ValueError, match="same.*(compression_centers|KI layout)"):
            indexer.forward(qi, wrong_ki, schedule=schedule, **common, **wrong_kwargs)
        with pytest.raises(ValueError, match="same.*KI layout"):
            indexer_interface.indexer_gemm(
                qi,
                wrong_ki,
                cu_q,
                cu_k,
                fragment_indices=roots,
                schedule=schedule,
                max_seqlen_k=149,
                sm_scale=128**-0.5,
                use_fp16_score=use_fp16_score,
                **wrong_kwargs,
            )
    for result in snapshots[1:]:
        for actual, expected in zip(result[:2], snapshots[0][:2]):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for actual, expected in zip(result[2:], snapshots[0][2:]):
            torch.testing.assert_close(actual, expected, rtol=5e-3, atol=5e-3)
    for actual, expected in zip(snapshots[2], snapshots[0]):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
