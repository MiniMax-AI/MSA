"""Public TopK selection, changed-input replay and concurrent workspaces."""

import pytest
import torch

from msa_v2 import indexer
from msa_v2.indexer import interface as indexer_interface
from tests.training.msa_v2.cute.testing import launch_and_sync

pytestmark = [pytest.mark.gpu, pytest.mark.acceptance]


def _check(score, ids, lengths, q_lengths, k_lengths):
    ids, lengths = ids[0], lengths[0]
    offset = 0
    for q_len, k_len in zip(q_lengths, k_lengths):
        for local_q in range(q_len):
            row = offset + local_q
            blocks = max(0, (k_len - q_len + local_q + 16) // 16)
            count = min(blocks, 128)
            assert lengths[row].item() == count
            assert torch.all(ids[row, count:] == -1)
            chosen = ids[row, :count].long()
            assert chosen.unique().numel() == count
            if not count:
                continue
            assert chosen[-1].item() == blocks - 1
            assert torch.all((chosen >= 0) & (chosen < blocks))
            values = score[row, : blocks - 1].float()
            values = values.masked_fill(torch.isnan(values), -torch.inf)
            expected = values.argsort(descending=True, stable=True)[: count - 1]
            if score.dtype == torch.float16:
                assert torch.equal(chosen[:-1].sort().values, expected.sort().values)
            else:
                torch.testing.assert_close(
                    values[chosen[:-1]].sort().values,
                    values[expected].sort().values,
                    rtol=0,
                    atol=0,
                )
        offset += q_len


@pytest.mark.parametrize("half", [False, True])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("cols", [128, 2048, 4096, 8192, 16384, 32768, 65536])
@torch.inference_mode()
def test_topk_varlen_graph_and_streams(cuda_device, half, deterministic, cols):
    q_lengths = [3, 7, 13]
    k_lengths = [48, 16 * 127 - 3, 16 * cols - 7]
    cu_q = torch.tensor([0, 3, 10, 23], dtype=torch.int32, device=cuda_device)
    cu_k = torch.tensor(
        [0, 48, 48 + k_lengths[1], sum(k_lengths)],
        dtype=torch.int32,
        device=cuda_device,
    )
    dtype = torch.float16 if half else torch.float32
    generator = torch.Generator(device=cuda_device).manual_seed(20261103)
    scores = [
        torch.randn((23, cols), dtype=dtype, device=cuda_device, generator=generator)
        for _ in range(2)
    ]
    schedules = [
        indexer.prepare_indexer_schedule(cu_q, cu_k, total_q=23, use_fp16_score=half)
        for _ in scores
    ]
    workspaces = [
        indexer.allocate_topk_select_workspace(total_q=23, device=cuda_device)
        for _ in scores
    ]
    streams = [torch.cuda.Stream() for _ in scores]
    graphs, outputs = [], []
    for i in range(2):

        def invoke():
            return indexer.topk_select(
                scores[i],
                cu_seqlens_q=cu_q,
                cu_seqlens_kv=cu_k,
                max_seqlen_q=13,
                max_seqlen_kv=max(k_lengths),
                schedule=schedules[i],
                workspace=workspaces[i],
                deterministic=deterministic,
            )

        streams[i].wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(streams[i]):
            launch_and_sync("topk-varlen-warmup", invoke)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=streams[i]):
                output = invoke()
            graphs.append(graph)
            outputs.append(output)
    # Mutate values without changing storage or schedule. Both requests execute
    # on independent streams and own all writable output storage.
    for i in range(2):
        with torch.cuda.stream(streams[i]):
            scores[i].neg_()
            scores[i][:, ::7] = float("nan")
            scores[i][:, 1::7] = float("inf")
            scores[i][:, 2::7] = -0.0
            graphs[i].replay()
    for stream in streams:
        stream.synchronize()
    assert outputs[0][0].data_ptr() != outputs[1][0].data_ptr()
    for score, output in zip(scores, outputs):
        _check(score, *output, q_lengths, k_lengths)
    if deterministic:
        previous = [x[0].clone() for x in outputs]
        for graph in graphs:
            graph.replay()
        torch.cuda.synchronize()
        for output, before in zip(outputs, previous):
            assert torch.equal(output[0], before)


@pytest.mark.parametrize("half", [False, True])
@torch.inference_mode()
def test_topk_capacity_class_reuses_compilation(cuda_device, half):
    """Different runtime widths, batches and ragged lengths share one class."""
    previous_keys = None
    for cols, q_lengths, k_lengths in (
        (17024, [3], [17024 * 16]),
        (20000, [1, 4], [256, 20000 * 16]),
    ):
        score = torch.randn(
            (sum(q_lengths), cols),
            device=cuda_device,
            dtype=torch.float16 if half else torch.float32,
        )
        cu_q = (
            torch.tensor([0] + q_lengths, dtype=torch.int32, device=cuda_device)
            .cumsum(0)
            .int()
        )
        cu_k = (
            torch.tensor([0] + k_lengths, dtype=torch.int32, device=cuda_device)
            .cumsum(0)
            .int()
        )
        output = launch_and_sync(
            "topk-capacity-cache",
            lambda: indexer.topk_select(
                score,
                cu_seqlens_q=cu_q,
                cu_seqlens_kv=cu_k,
                max_seqlen_q=max(q_lengths),
                max_seqlen_kv=max(k_lengths),
            ),
        )
        _check(score, *output, q_lengths, k_lengths)
        keys = set(indexer_interface._compile_cache)
        if previous_keys is not None:
            assert keys == previous_keys
        previous_keys = keys


@pytest.mark.parametrize(
    "half,cols", [(True, 32768), (True, 65536), (False, 8192), (False, 32768)]
)
@pytest.mark.parametrize("pattern", ["prefix_high", "prefix_low", "ties"])
@torch.inference_mode()
def test_topk_nonrepresentative_prefix(cuda_device, half, cols, pattern):
    """A misleading sampled prefix must still produce the exact selection."""
    q_lengths = [3, 17, 236]
    k_lengths = [48, 16 * 8192 - 3, 16 * cols - 7]
    cu_q = torch.tensor([0, 3, 20, 256], dtype=torch.int32, device=cuda_device)
    cu_k = torch.tensor(
        [0, k_lengths[0], sum(k_lengths[:2]), sum(k_lengths)],
        dtype=torch.int32,
        device=cuda_device,
    )
    dtype = torch.float16 if half else torch.float32
    generator = torch.Generator(device=cuda_device).manual_seed(20261105)
    score = torch.randn(
        (256, cols), dtype=dtype, device=cuda_device, generator=generator
    )
    if pattern == "prefix_high":
        score[:, :4096] += 16
    elif pattern == "prefix_low":
        score[:, :4096] -= 16
    else:
        score.fill_(1)
        score[:, ::13] = float("nan")
        score[:, 4096::257] = float("inf")
    output = launch_and_sync(
        "topk-nonrepresentative-prefix",
        lambda: indexer.topk_select(
            score,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_k,
            max_seqlen_q=max(q_lengths),
            max_seqlen_kv=max(k_lengths),
        ),
    )
    _check(score, *output, q_lengths, k_lengths)


@pytest.mark.parametrize("half", [False, True])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("cols", [512, 4096, 17056, 65536])
@pytest.mark.parametrize(
    "pattern", ["equal", "unsampled_high", "staging_overflow", "sampled_high", "narrow"]
)
@torch.inference_mode()
def test_topk_gvr_recovery(cuda_device, half, deterministic, cols, pattern):
    """Bad brackets, overflow and tiny ranges preserve exact padded-row selection."""
    dtype = torch.float16 if half else torch.float32
    row = torch.linspace(-1, 1, cols, device=cuda_device).to(dtype)
    score = torch.stack((row, row.roll(113), row.flip(0)))
    blocks = cols - 5
    if pattern == "equal":
        score.fill_(1)
    elif pattern in ("unsampled_high", "staging_overflow", "sampled_high"):
        # Exercise an oversized crossing, a staged set that needs a rescan,
        # and a misleading sample floor that admits fewer than TopK values.
        samples = 256 if half else 512
        sampled = torch.arange(samples, device=cuda_device) * (blocks - 1) // samples
        if pattern == "unsampled_high":
            score[:, sampled] -= 16
        elif pattern == "staging_overflow":
            score[:, sampled] = 0
            score[:, sampled[-1]] = 1
        else:
            score[:, sampled] = torch.linspace(10, 11, samples, device=cuda_device).to(
                dtype
            )
    else:
        score *= 2**-20 if half else 2**-130
    # Public rows have a padded stride; padding must never become a candidate.
    score[:, blocks:] = float("inf")
    cu_q = torch.tensor([0, 1, 3], dtype=torch.int32, device=cuda_device)
    cu_k = torch.tensor(
        [0, blocks * 16, blocks * 32 - 7], dtype=torch.int32, device=cuda_device
    )
    output = launch_and_sync(
        "topk-gvr-recovery",
        lambda: indexer.topk_select(
            score,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_k,
            max_seqlen_q=2,
            max_seqlen_kv=blocks * 16,
            deterministic=deterministic,
        ),
    )
    _check(score, *output, [1, 2], [blocks * 16, blocks * 16 - 7])
