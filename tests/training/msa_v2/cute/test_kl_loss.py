"""Full real-case correctness suite for sparse KL backward."""

from __future__ import annotations

import math

import pytest
import torch

from msa_v2 import kl
from tests.training.msa_v2.cute.cases import MsaTestCase
from tests.training.msa_v2.cute.testing import (
    BLOCK_SIZE,
    HEAD_DIM,
    INDEX_DIM,
    INDEX_HEADS,
    Q_HEADS,
    assert_zero,
    case_seed,
    cosine_similarity,
    cuda_generator,
    kl_full_reference,
    launch_and_sync,
    materialize_metadata,
    random_bf16,
    selected_token_counts,
    visible_token_counts,
)

pytestmark = [pytest.mark.gpu, pytest.mark.acceptance]


@torch.inference_mode()
def test_kl_benchmark_topk_contract() -> None:
    from benchmarks.training.msa_v2.cases import benchmark_manifest
    from datas.training.cases import make_torch_topk

    case = benchmark_manifest()[16].rank_case
    topk, lengths = make_torch_topk(case, device="cpu")
    unordered_queries = 0
    for fragment_id, fragment in enumerate(case.fragments):
        q_begin = case.cu_seqlens_q[fragment_id]
        q_end = case.cu_seqlens_q[fragment_id + 1]
        for q_global in range(q_begin, q_end):
            visible = fragment.local_begin + q_global - q_begin + 1
            local_block = (visible - 1) // 16
            expected_length = min(local_block + 1, 128)
            length = int(lengths[0, q_global])
            assert length == expected_length
            selected = topk[0, q_global, :length].tolist()
            history = selected[:-1]
            assert selected[-1] == local_block
            assert len(set(selected)) == length
            assert all(0 <= block < local_block for block in history)
            assert bool((topk[0, q_global, length:] == -1).all())
            unordered_queries += history != sorted(history)
    assert unordered_queries > 0


def _dki_postprocess_reference(fake_dki: torch.Tensor, scale: float) -> torch.Tensor:
    expected = torch.empty_like(fake_dki)
    scale_tensor = torch.tensor(scale, dtype=torch.float32, device=fake_dki.device)
    for vec_in_row in range(32):
        tile_16, rank = divmod(vec_in_row, 4)
        fake_dim = vec_in_row * 4
        real_dim_lo = tile_16 * 16 + rank * 2
        real_dim_hi = real_dim_lo + 8
        expected[:, 0, real_dim_lo : real_dim_lo + 2] = (
            fake_dki[:, 0, fake_dim : fake_dim + 2] * scale_tensor
        )
        expected[:, 0, real_dim_hi : real_dim_hi + 2] = (
            fake_dki[:, 0, fake_dim + 2 : fake_dim + 4] * scale_tensor
        )
    return expected


@pytest.mark.parametrize("scale", [1.0, -1.0, 0.0, -0.0, float("inf"), float("nan")])
@torch.inference_mode()
def test_dki_postprocess_scale_semantics(
    scale: float, cuda_device: torch.device
) -> None:
    from msa_v2.kl.interface import _compile_dki_postprocess

    total_k = 137
    fake_dki = torch.linspace(
        -2.0,
        2.0,
        total_k * INDEX_DIM,
        dtype=torch.float32,
        device=cuda_device,
    ).reshape(total_k, 1, INDEX_DIM)
    fake_dki[::3].zero_()
    expected = _dki_postprocess_reference(fake_dki, scale)
    actual = fake_dki.clone()
    compiled = _compile_dki_postprocess(cuda_device)
    launch_and_sync(
        "kl-dki-postprocess-scale",
        lambda: compiled(actual, scale),
    )
    torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0, equal_nan=True)
    if math.isfinite(scale):
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


@torch.inference_mode()
def test_kl_writer_rank_shared_fragments(cuda_device: torch.device) -> None:
    from msa_v2.kl.interface import (
        DKI_SEMAPHORE_COLUMNS,
        _compile_writer_rank,
    )

    cu_q_cpu = torch.tensor([0, 3, 38, 42], dtype=torch.int32)
    cu_k_cpu = torch.tensor([0, 40, 96, 120], dtype=torch.int32)
    fragments_cpu = torch.tensor([0, 0, 2], dtype=torch.int32)
    total_q = int(cu_q_cpu[-1])
    total_k = int(cu_k_cpu[-1])
    topk_cpu = torch.zeros((1, total_q, 128), dtype=torch.int32)
    topk_length_cpu = torch.zeros((1, total_q), dtype=torch.int32)
    expected = torch.full_like(topk_cpu, -777)
    next_rank: dict[int, int] = {}

    for batch_idx in range(len(fragments_cpu)):
        root_idx = int(fragments_cpu[batch_idx])
        q_start = int(cu_q_cpu[batch_idx])
        q_end = int(cu_q_cpu[batch_idx + 1])
        q_len = q_end - q_start
        k_start = int(cu_k_cpu[root_idx])
        k_len = int(cu_k_cpu[batch_idx + 1]) - k_start
        for q_local in range(q_len):
            global_q = q_start + q_local
            q_logical = k_len - q_len + q_local
            max_block = q_logical // 16
            selected = list(range(0, max_block + 1, 2))
            if max_block not in selected:
                selected.append(max_block)
            if (max_block + 1) * 16 < k_len:
                selected.append(max_block + 1)
            selected.sort()
            selected = selected[::2] + selected[1::2]
            topk_length_cpu[0, global_q] = len(selected)
            topk_cpu[0, global_q, : len(selected)] = torch.tensor(selected)
            for entry, block_idx in enumerate(selected):
                block_start = block_idx * 16
                if block_start <= q_logical:
                    physical_row = k_start + block_start
                    expected[0, global_q, entry] = next_rank.get(physical_row, 0)
                    next_rank[physical_row] = next_rank.get(physical_row, 0) + 1
                else:
                    expected[0, global_q, entry] = -1

    topk = topk_cpu.to(cuda_device)
    topk_length = topk_length_cpu.to(cuda_device)
    cu_q = cu_q_cpu.to(cuda_device)
    cu_k = cu_k_cpu.to(cuda_device)
    fragments = fragments_cpu.to(cuda_device)
    actual = torch.full_like(topk, -777)
    semaphore = torch.zeros(
        (total_k, DKI_SEMAPHORE_COLUMNS),
        dtype=torch.int32,
        device=cuda_device,
    )
    compiled = _compile_writer_rank(cuda_device, True)
    launch_and_sync(
        "kl-writer-rank",
        lambda: compiled(
            topk,
            topk_length,
            cu_q,
            cu_k,
            fragments,
            actual,
            semaphore,
        ),
    )
    assert bool(torch.count_nonzero(semaphore).item() == 0)
    for global_q in range(total_q):
        topk_len = int(topk_length_cpu[0, global_q])
        torch.testing.assert_close(
            actual[0, global_q, :topk_len].cpu(),
            expected[0, global_q, :topk_len],
            atol=0,
            rtol=0,
        )


@torch.inference_mode()
def test_kl_deterministic_cuda_graph(cuda_device: torch.device) -> None:
    generator = torch.Generator(device=cuda_device).manual_seed(20260828)
    total_q = 32
    total_k = 64
    q = random_bf16(
        (total_q, Q_HEADS, HEAD_DIM),
        device=cuda_device,
        generator=generator,
    )
    k = random_bf16(
        (total_k, 1, HEAD_DIM),
        device=cuda_device,
        generator=generator,
    )
    qi = random_bf16(
        (total_q, INDEX_HEADS, INDEX_DIM),
        device=cuda_device,
        generator=generator,
    )
    ki = random_bf16(
        (total_k, 1, INDEX_DIM),
        device=cuda_device,
        generator=generator,
    )
    lse = torch.zeros((total_q, Q_HEADS), device=cuda_device)
    lsei = torch.zeros((total_q, INDEX_HEADS), device=cuda_device)
    topk = torch.zeros((1, total_q, 128), dtype=torch.int32, device=cuda_device)
    topk_length = torch.empty((1, total_q), dtype=torch.int32, device=cuda_device)
    for global_q in range(total_q):
        max_block = (total_k - total_q + global_q) // 16
        topk_length[0, global_q] = max_block + 1
        topk[0, global_q, : max_block + 1] = torch.arange(
            max_block + 1,
            dtype=torch.int32,
            device=cuda_device,
        )
    cu_q = torch.tensor([0, total_q], dtype=torch.int32, device=cuda_device)
    cu_k = torch.tensor([0, total_k], dtype=torch.int32, device=cuda_device)

    def launch():
        return kl.backward(
            q,
            k,
            lse,
            qi,
            ki,
            lsei,
            topk,
            topk_length,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_k,
            deterministic=True,
            method="1-k",
        )

    launch_and_sync("kl-deterministic-graph-warmup", launch)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_dqi, captured_dki = launch()

    snapshots = []
    for _ in range(5):
        graph.replay()
        torch.cuda.synchronize(cuda_device)
        snapshots.append((captured_dqi.clone(), captured_dki.clone()))
    for dqi, dki in snapshots[1:]:
        assert torch.equal(snapshots[0][0].view(torch.int32), dqi.view(torch.int32))
        assert torch.equal(snapshots[0][1].view(torch.int32), dki.view(torch.int32))


@pytest.mark.parametrize(
    "ignore_local_block", [False, True], ids=["all_blocks", "nonlocal"]
)
@pytest.mark.parametrize(
    "method,deterministic",
    [("1-k", False), ("1-k", True), ("2-k", False)],
    ids=["1-k-atomic", "1-k-deterministic", "2-k"],
)
@torch.inference_mode()
def test_kl_loss_real_cases(
    msa_case: MsaTestCase,
    cuda_device: torch.device,
    deterministic: bool,
    method: str,
    ignore_local_block: bool,
) -> None:
    case = msa_case.rank_case
    generator = cuda_generator(cuda_device, case_seed(msa_case, 71))
    cu_q, cu_kv, fragments, topk, topk_length = materialize_metadata(case, cuda_device)
    if msa_case.structured:
        q = torch.zeros(
            (case.total_q, Q_HEADS, HEAD_DIM),
            dtype=torch.bfloat16,
            device=cuda_device,
        )
        k = torch.zeros(
            (case.total_kv, 1, HEAD_DIM),
            dtype=torch.bfloat16,
            device=cuda_device,
        )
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
        selected_counts = selected_token_counts(case, cuda_device)
        if ignore_local_block:
            # The current block holds the visible tokens past its start;
            # rows left with no nonlocal token get a -inf normalizer.
            visible = visible_token_counts(case, cuda_device)
            local_counts = visible - (visible - 1) // BLOCK_SIZE * BLOCK_SIZE
            selected_counts = selected_counts - local_counts
        lse = selected_counts.float().log()[:, None].expand(-1, Q_HEADS).clone()
        lsei = selected_counts.float().log()[:, None].expand(-1, INDEX_HEADS).clone()
        dqi_ref = None
        dki_ref = None
    else:
        q = random_bf16(
            (case.total_q, Q_HEADS, HEAD_DIM),
            device=cuda_device,
            generator=generator,
        )
        k = random_bf16(
            (case.total_kv, 1, HEAD_DIM),
            device=cuda_device,
            generator=generator,
        )
        qi = random_bf16(
            (case.total_q, INDEX_HEADS, INDEX_DIM),
            device=cuda_device,
            generator=generator,
        )
        ki = random_bf16(
            (case.total_kv, 1, INDEX_DIM),
            device=cuda_device,
            generator=generator,
        )
        lse, lsei, dqi_ref, dki_ref = kl_full_reference(
            q, k, qi, ki, case, topk, topk_length, ignore_local_block=ignore_local_block
        )

    def launch(lengths=topk_length, exclude_local=ignore_local_block):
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
            cu_seqlens_kv=cu_kv,
            fragment_indices=fragments,
            deterministic=deterministic,
            method=method,
            ignore_local_block=exclude_local,
        )

    dqi, dki = launch_and_sync(
        "kl-loss-bwd",
        launch,
    )
    assert bool(torch.isfinite(dqi).all().item())
    assert bool(torch.isfinite(dki).all().item())

    if deterministic and msa_case.item_id % 16 == 0:
        dqi_repeat, dki_repeat = launch_and_sync("kl-loss-bwd-repeat", launch)
        assert torch.equal(dqi.view(torch.int32), dqi_repeat.view(torch.int32))
        assert torch.equal(dki.view(torch.int32), dki_repeat.view(torch.int32))

    if deterministic and ignore_local_block:
        # Excluding the local block must equal shortening each row's valid
        # prefix by its last entry when that entry is the current block.
        current_block = (visible_token_counts(case, cuda_device) - 1) // BLOCK_SIZE
        rows = torch.arange(case.total_q, device=cuda_device)
        last_block = topk[0, rows, (topk_length[0] - 1).clamp(min=0)]
        drops_local = (topk_length[0] > 0) & (last_block == current_block)
        masked_length = (topk_length - drops_local.to(torch.int32)).contiguous()
        dqi_masked, dki_masked = launch_and_sync(
            "kl-loss-bwd-masked-length",
            lambda: launch(masked_length, False),
        )
        assert torch.equal(dqi.view(torch.int32), dqi_masked.view(torch.int32))
        assert torch.equal(dki.view(torch.int32), dki_masked.view(torch.int32))

    if msa_case.structured:
        assert_zero(dqi, atol=1e-7, name="structured dQI")
        assert_zero(dki, atol=1e-7, name="structured dKI")
        return

    assert dqi_ref is not None and dki_ref is not None
    assert cosine_similarity(dqi, dqi_ref) >= 0.99999
    assert cosine_similarity(dki, dki_ref) >= 0.99999
    torch.testing.assert_close(dqi, dqi_ref, atol=2e-5, rtol=2e-3)
    torch.testing.assert_close(dki, dki_ref, atol=2e-5, rtol=2e-3)
