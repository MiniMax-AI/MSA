"""Full-output references for the batch-one Func indexer."""

import logging
import importlib
import math
import time

import pytest
import torch

from msa_v2 import indexer_tree


logger = logging.getLogger(__name__)


# Keep every behavior family in smoke; full retains all Cartesian combinations.
SMOKE_CASES = {
    "test_tree_forward": (
        ("q_len", "k_len", "branch", "explicit", "fp16", "deterministic"),
        {
            (33, 512, False, False, False, False),
            (65, 2304, True, True, True, True),
            (1, 2304, False, True, False, True),
            (33, 512, True, False, True, False),
        },
    ),
    "test_tree_rebase_ties_and_cache": (
        ("q_len", "branch", "fp16", "windows"),
        {(1, False, False, False), (33, True, True, True)},
    ),
    "test_tree_sink_and_local_window": (
        ("branch", "fp16", "deterministic"),
        {(False, False, False), (True, True, True)},
    ),
    "test_tree_ignore_local_block_with_empty_nonlocal": (
        ("branch", "fp16"),
        {(False, False), (True, True)},
    ),
    "test_tree_attention_and_kl_integration": (
        ("deterministic", "branch", "ignore_local_block"),
        {(False, False, False), (True, True, True)},
    ),
    "test_tree_nonzero_rebase_and_leading_empty": (
        ("q_len", "k_len", "deterministic", "fp16"),
        {(1, 2304, True, False), (17, 2816, False, True), (17, 2816, True, True)},
    ),
    "test_tree_odd_tile_count_and_empty_prefix": (
        ("q_len", "fp16"),
        {(2305, False), (4096, True)},
    ),
    "test_tree_lse_matches_causal": (
        ("q_len", "k_len", "use_fp16_score", "deterministic"),
        {(1, 1, False, False), (33, 512, True, True), (17, 2304, False, True)},
    ),
    "test_tree_asymmetric_workspace_scales_with_sum_of_visible_blocks": (
        ("branch", "fp16"),
        {(False, False), (True, True)},
    ),
}

@pytest.fixture(autouse=True)
def guard_compiled_runs(monkeypatch):
    from tests.training.msa_v2.cute.testing import _deadline

    originals = {}
    for name in (
        "msa_v2.indexer_tree.interface",
        "msa_v2.indexer_tree.plan",
    ):
        module = importlib.import_module(name)
        original = module._call_compiled
        originals[name] = original

        def guarded(compiled, *args, _original=original, _name=name):
            torch.cuda.synchronize()
            start = time.perf_counter()
            with _deadline(30):
                result = _original(compiled, *args)
                torch.cuda.synchronize()
            logger.info("%s ran in %.3fms", _name, (time.perf_counter() - start) * 1000)
            return result

        monkeypatch.setattr(module, "_call_compiled", guarded)
    return originals


def make_func(q_len, k_len, *, branch=False, explicit=False):
    positions = torch.arange(q_len, dtype=torch.int32, device="cuda") + k_len - q_len
    if explicit:
        positions -= 128
    func = torch.full(
        (1, 1, 3 if branch else 1, q_len + 256), k_len, dtype=torch.int32, device="cuda"
    )
    if branch:
        func[0, 0, 0, :q_len] = 128
        func[0, 0, 1, :q_len] = 256
        func[0, 0, 2, :q_len] = positions + 1
    else:
        func[0, 0, 0, :q_len] = positions + 1
    return func, positions


def reference(
    qi,
    ki,
    func,
    positions,
    use_fp16_score,
    sm_scale,
    selected_indices=None,
    *,
    init_blocks=0,
    local_blocks=1,
    ignore_local_block=False,
):
    q_len, k_len = qi.shape[0], ki.shape[0]
    keys = torch.arange(k_len, device=qi.device)
    visible = keys[None, :] < func[0, 0, 0, :q_len, None]
    for j in range(1, func.shape[2], 2):
        visible |= (keys[None, :] >= func[0, 0, j, :q_len, None]) & (
            keys[None, :] < func[0, 0, j + 1, :q_len, None]
        )
    logits = torch.einsum("qhd,kd->qhk", qi.float(), ki[:, 0].float()) * sm_scale
    logits.masked_fill_(~visible[:, None, :], -torch.inf)
    index_lse = logits.logsumexp(-1)
    nblocks = (k_len + 15) // 16
    padded = torch.nn.functional.pad(
        logits, (0, nblocks * 16 - k_len), value=-torch.inf
    )
    maxima = padded.view(q_len, 16, nblocks, 16).amax(-1)
    scores = (maxima * math.log2(math.e)).amax(1)
    if use_fp16_score:
        scores = scores.half().float()
    block_visible = (
        torch.nn.functional.pad(visible, (0, nblocks * 16 - k_len))
        .view(q_len, nblocks, 16)
        .any(-1)
    )
    ids = torch.full((1, q_len, 128), -1, dtype=torch.int32, device=qi.device)
    counts = torch.empty((1, q_len), dtype=torch.int32, device=qi.device)
    selected_mask = torch.zeros((q_len, nblocks), dtype=torch.bool, device=qi.device)
    for q in range(q_len):
        visible_ids = block_visible[q].nonzero().flatten()
        local_begin = max(0, visible_ids.numel() - local_blocks)
        init_end = min(init_blocks, local_begin)
        sink = visible_ids[:init_end]
        window = visible_ids[local_begin:]
        eligible = visible_ids[init_end:local_begin]
        need = min(128, visible_ids.numel()) - sink.numel() - window.numel()
        order = torch.argsort(scores[q, eligible], descending=True, stable=True)
        candidates = eligible[order[:need]]
        picked = torch.cat((sink, candidates, window))
        ids[0, q, : picked.numel()] = picked.int()
        counts[0, q] = picked.numel()
        if selected_indices is not None:
            picked = selected_indices[0, q, : picked.numel()].long()
            torch.testing.assert_close(picked[:init_end], sink, atol=0, rtol=0)
            torch.testing.assert_close(
                picked[-window.numel() :], window, atol=0, rtol=0
            )
            dynamic = picked[init_end : picked.numel() - window.numel()]
            assert torch.isin(dynamic, eligible).all()
            if candidates.numel():
                threshold = scores[q, candidates].min()
                assert torch.all(scores[q, dynamic] >= threshold - 5e-3)
        selected_mask[q, picked] = True
    if ignore_local_block:
        # Use physical token coordinates, independent of compact candidate slots
        # and output rebasing. Exclude only the current block, not the window.
        selected_mask[torch.arange(q_len, device=qi.device), positions.long() // 16] = (
            False
        )
    selected_tokens = selected_mask.repeat_interleave(16, -1)[:, :k_len] & visible
    selected_lse = logits.masked_fill(
        ~selected_tokens[:, None, :], -torch.inf
    ).logsumexp(-1)
    selected_lse = (selected_lse.logsumexp(-1, keepdim=True) - math.log(16)).expand_as(
        selected_lse
    )
    return ids, counts, selected_lse, index_lse


def timed_forward(*args, **kwargs):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = indexer_tree.forward(*args, **kwargs)
    torch.cuda.synchronize()
    logger.info(
        "Tree forward including first-call compile: %.3f s", time.perf_counter() - start
    )
    return result


def assert_plan_metadata(plan, func, positions):
    """Independent token-mask oracle; compare every metadata element on CUDA."""
    q_len, k_len = plan.q_len, plan.k_len
    keys = torch.arange(k_len, device=func.device)
    visible = keys[None, :] < func[0, 0, 0, :q_len, None]
    for interval in range(1, func.shape[2], 2):
        visible |= (keys[None, :] >= func[0, 0, interval, :q_len, None]) & (
            keys[None, :] < func[0, 0, interval + 1, :q_len, None]
        )
    # Compact-KI plans schedule 512-token tiles (128 centers, 32 blocks).
    k_tile = 512 if plan.compressed_ki else 128
    tile_blocks = k_tile // 16
    num_tiles = (k_len + k_tile - 1) // k_tile
    padded = torch.nn.functional.pad(visible, (0, num_tiles * k_tile - k_len))
    blocks = padded.view(q_len, num_tiles, tile_blocks, 16).any(-1)
    weights = 1 << torch.arange(tile_blocks, device=func.device, dtype=torch.int64)
    masks = (blocks * weights).sum(-1)
    masks = ((masks + (1 << 31)) % (1 << 32) - (1 << 31)).int()
    torch.testing.assert_close(plan.block_masks, masks, atol=0, rtol=0)
    torch.testing.assert_close(
        plan.visible_counts, visible.sum(-1).int(), atol=0, rtol=0
    )
    counts = blocks.sum((1, 2)).int()
    torch.testing.assert_close(plan.candidate_counts, counts, atol=0, rtol=0)
    expected_strides = ((counts.to(torch.int64) + 31) // 32) * 32
    expected_offsets = torch.zeros(q_len + 1, dtype=torch.int64, device=func.device)
    expected_offsets[1:] = expected_strides.cumsum(0)
    assert plan.score_row_offsets.dtype == torch.int64
    assert plan.score_row_offsets.data_ptr() % 16 == 0
    torch.testing.assert_close(
        plan.score_row_offsets, expected_offsets, atol=0, rtol=0
    )
    assert plan.score_capacity == int(expected_offsets[-1])
    torch.testing.assert_close(plan.local_block_positions[0], positions, atol=0, rtol=0)
    if plan.candidate_indices is not None:
        expected = torch.full_like(plan.candidate_indices, -1)
        for q in range(q_len):
            ids = blocks[q].flatten().nonzero().flatten().int()
            expected[q, : ids.numel()] = ids
        torch.testing.assert_close(plan.candidate_indices, expected, atol=0, rtol=0)
        tile_counts = blocks.sum(-1).int()
        expected_bases = (tile_counts.cumsum(-1) - tile_counts).int()
        torch.testing.assert_close(plan.slot_bases, expected_bases, atol=0, rtol=0)
    else:
        assert plan.slot_bases is None
    tile_visible = padded.view(q_len, num_tiles, k_tile)
    expected_indices = torch.zeros_like(plan.tile_indices)
    expected_counts = torch.zeros_like(plan.tile_counts)
    for cluster in range(plan.tile_indices.shape[0]):
        tile = tile_visible[cluster * 16 : min((cluster + 1) * 16, q_len)]
        full = tile.all(-1).all(0)
        partial = tile.any(-1).any(0) & ~full
        full_ids, partial_ids = full.nonzero().flatten(), partial.nonzero().flatten()
        ids = torch.cat((full_ids, partial_ids)).int()
        expected_indices[cluster, : ids.numel()] = ids
        expected_counts[cluster, 0] = full_ids.numel()
        expected_counts[cluster, 1] = ids.numel()
    torch.testing.assert_close(plan.tile_indices, expected_indices, atol=0, rtol=0)
    torch.testing.assert_close(plan.tile_counts, expected_counts, atol=0, rtol=0)
    torch.testing.assert_close(
        plan.cu_q, torch.tensor([0, q_len], device=func.device, dtype=torch.int32)
    )
    torch.testing.assert_close(
        plan.cu_k, torch.tensor([0, k_len], device=func.device, dtype=torch.int32)
    )
    assert torch.count_nonzero(plan.task_batches) == 0
    torch.testing.assert_close(
        plan.task_queries,
        torch.arange(plan.tile_indices.shape[0], device=func.device, dtype=torch.int32)
        * 16,
    )


@pytest.mark.parametrize(
    "q_len,k_len,branch,explicit",
    [
        (33, 512, False, False),
        (65, 2304, False, False),
        (1, 2304, False, True),
        # V2-specific disconnected-union coverage remains independent of v1 cases.
        (33, 512, True, False),
        (33, 512, True, True),
        (65, 2304, True, False),
        (65, 2304, True, True),
        (17, 4096, True, False),
        (17, 4096, True, True),
    ],
)
@pytest.mark.parametrize("fp16", [False, True])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("compressed_ki", [False, True], ids=["token-ki", "compact-ki"])
def test_tree_forward(q_len, k_len, branch, explicit, fp16, deterministic, compressed_ki):
    torch.manual_seed(31)
    func, positions = make_func(q_len, k_len, branch=branch, explicit=explicit)
    if not branch and explicit:
        # Match v1's non-suffix causal endpoint exactly in token coordinates.
        positions.fill_(2047)
        func[0, 0, 0, :q_len] = positions + 1
    plan = indexer_tree.compile_plan(
        func,
        q_len,
        k_len,
        positions if explicit else None,
        compressed_ki=compressed_ki,
    )
    assert_plan_metadata(plan, func, positions)
    qi = torch.randn(q_len, 16, 128, dtype=torch.bfloat16, device="cuda")
    ki = torch.randn(k_len, 1, 128, dtype=torch.bfloat16, device="cuda")
    ki_input = ki
    if compressed_ki:
        # Center c stands for tokens [4c, 4c + 4); the reference sees the copies.
        ki_input = ki[::4].contiguous()
        ki = ki_input.repeat_interleave(4, dim=0)[:k_len].contiguous()
    workspace = indexer_tree.allocate_workspace(plan, use_fp16_score=fp16)
    actual = timed_forward(
        qi,
        ki_input,
        plan,
        workspace=workspace,
        deterministic=deterministic,
        use_fp16_score=fp16,
    )
    expected = reference(
        qi,
        ki,
        func,
        positions,
        fp16,
        128**-0.5,
        selected_indices=actual[0],
    )
    torch.testing.assert_close(actual[1], expected[1], atol=0, rtol=0)
    # Check every selected score against the independent reference threshold.
    for query in range(q_len):
        length = int(actual[1][0, query])
        ids = actual[0][0, query, :length]
        assert ids.unique().numel() == length
        assert int(ids[-1]) == int(positions[query]) // 16
        assert torch.all(actual[0][0, query, length:] == -1)
        if not fp16:
            torch.testing.assert_close(
                ids.sort().values,
                expected[0][0, query, :length].sort().values,
                atol=0,
                rtol=0,
            )
    for value, target in zip(actual[2:], expected[2:]):
        assert torch.isfinite(value).all()
        torch.testing.assert_close(value, target, atol=2e-3, rtol=2e-3)
    if deterministic:
        saved = tuple(t.clone() for t in actual)
        for _ in range(3):
            result = timed_forward(
                qi,
                ki_input,
                plan,
                workspace=workspace,
                deterministic=True,
                use_fp16_score=fp16,
            )
            for value, target in zip(result, saved):
                torch.testing.assert_close(value, target, atol=0, rtol=0)


@pytest.mark.parametrize("fp16", [False, True])
@pytest.mark.parametrize("q_len,branch", [(1, False), (33, True)])
@pytest.mark.parametrize("windows", [False, True])
def test_tree_rebase_ties_and_cache(q_len, branch, fp16, windows):
    torch.manual_seed(17)
    k_len = 2304
    func, positions = make_func(q_len, k_len, branch=branch)
    plan = indexer_tree.compile_plan(func, q_len, k_len, compressed_ki=False)
    qi = torch.zeros(q_len, 16, 128, dtype=torch.bfloat16, device="cuda")
    ki = torch.randn(k_len, 1, 128, dtype=torch.bfloat16, device="cuda")
    # Exact zero scores avoid rounding differences between full/masked tiles.
    bases = torch.zeros(q_len, dtype=torch.int32, device="cuda")
    options = (
        dict(init_blocks=1, local_blocks=9, ignore_local_block=True) if windows else {}
    )
    result = timed_forward(
        qi,
        ki,
        plan,
        block_bases=bases,
        deterministic=True,
        use_fp16_score=fp16,
        **options,
    )
    target = reference(qi, ki, func, positions, fp16, 128**-0.5, **options)
    torch.testing.assert_close(
        result[0].sort(dim=-1).values, target[0].sort(dim=-1).values, atol=0, rtol=0
    )
    assert torch.equal(result[0][0, :, -1], positions // 16)
    from msa_v2.indexer_tree.interface import _COMPILE_CACHE

    keys_before = set(_COMPILE_CACHE)
    # Change metadata values and all runtime extents without changing codegen.
    other_func, other_positions = make_func(17, 4096, branch=branch)
    other_plan = indexer_tree.compile_plan(other_func, 17, 4096, compressed_ki=False)
    other = timed_forward(
        torch.zeros(17, 16, 128, device="cuda", dtype=torch.bfloat16),
        torch.randn(4096, 1, 128, device="cuda", dtype=torch.bfloat16),
        other_plan,
        block_bases=torch.zeros(17, dtype=torch.int32, device="cuda"),
        deterministic=True,
        use_fp16_score=fp16,
        **options,
    )
    assert set(_COMPILE_CACHE) == keys_before
    assert torch.all(other[0][0, :, -1] == other_positions // 16)


@pytest.mark.parametrize("branch", [False, True])
@pytest.mark.parametrize("fp16", [False, True])
@pytest.mark.parametrize("deterministic", [False, True])
def test_tree_sink_and_local_window(branch, fp16, deterministic):
    q_len, k_len = 1, 3072
    # The sibling gap intersects the final nine physical blocks, so the window
    # must follow visible block IDs rather than physical ones.
    positions = torch.tensor([2687], dtype=torch.int32, device="cuda")
    func = torch.full(
        (1, 1, 3 if branch else 1, q_len + 256), k_len, dtype=torch.int32, device="cuda"
    )
    if branch:
        func[0, 0, 0, 0] = 2560
        func[0, 0, 1, 0] = 2624
        func[0, 0, 2, 0] = positions[0] + 1
        visible_ids = torch.cat((torch.arange(160), torch.arange(164, 168))).cuda()
    else:
        func[0, 0, 0, 0] = positions[0] + 1
        visible_ids = torch.arange(168, device="cuda")
    plan = indexer_tree.compile_plan(func, q_len, k_len, positions, compressed_ki=False)
    qi = torch.zeros(q_len, 16, 128, dtype=torch.bfloat16, device="cuda")
    qi[:, :, 0] = 1
    ki = torch.zeros(k_len, 1, 128, dtype=torch.bfloat16, device="cuda")
    # Sink and window blocks score lowest, so only forced selection picks them.
    scores = torch.arange(k_len // 16, device="cuda", dtype=torch.float32) / 1024
    scores[torch.cat((visible_ids[:1], visible_ids[-9:]))] = -0.01
    ki[:, 0, 0] = scores.repeat_interleave(16)
    # One workspace across option changes catches stale compiled variants.
    workspace = indexer_tree.allocate_workspace(plan, use_fp16_score=fp16)
    for init_blocks, local_blocks in ((0, 1), (1, 1), (0, 9), (1, 9), (119, 9)):
        for ignore_local_block in (False, True):
            options = dict(
                init_blocks=init_blocks,
                local_blocks=local_blocks,
                ignore_local_block=ignore_local_block,
            )
            actual = timed_forward(
                qi,
                ki,
                plan,
                workspace=workspace,
                sm_scale=1.0,
                deterministic=deterministic,
                use_fp16_score=fp16,
                **options,
            )
            expected = reference(qi, ki, func, positions, fp16, 1.0, **options)
            torch.testing.assert_close(actual[1], expected[1], atol=0, rtol=0)
            torch.testing.assert_close(
                actual[0].sort(-1).values, expected[0].sort(-1).values, atol=0, rtol=0
            )
            for value, target in zip(actual[2:], expected[2:]):
                torch.testing.assert_close(value, target, atol=5e-4, rtol=5e-4)
            picked = actual[0][0, 0].long()
            assert torch.equal(picked[:init_blocks], visible_ids[:init_blocks])
            assert torch.equal(picked[-local_blocks:], visible_ids[-local_blocks:])
            if deterministic:
                saved = tuple(value.clone() for value in actual)
                repeated = timed_forward(
                    qi,
                    ki,
                    plan,
                    workspace=workspace,
                    sm_scale=1.0,
                    deterministic=deterministic,
                    use_fp16_score=fp16,
                    **options,
                )
                for value, target in zip(repeated, saved):
                    torch.testing.assert_close(value, target, atol=0, rtol=0)


@pytest.mark.parametrize("branch", [False, True])
@pytest.mark.parametrize("fp16", [False, True])
def test_tree_ignore_local_block_with_empty_nonlocal(branch, fp16):
    # Early queries see only their own block, so excluding it leaves no mass.
    torch.manual_seed(37)
    q_len, k_len = 17, 512
    start = 128 if branch else 0
    positions = torch.arange(q_len, device="cuda", dtype=torch.int32) + start
    func = torch.zeros(
        (1, 1, 3 if branch else 1, q_len + 256), device="cuda", dtype=torch.int32
    )
    if branch:
        func[0, 0, 1, :q_len] = start
    func[0, 0, -1, :q_len] = positions + 1
    plan = indexer_tree.compile_plan(func, q_len, k_len, positions, compressed_ki=False)
    qi = torch.randn(q_len, 16, 128, device="cuda", dtype=torch.bfloat16)
    ki = torch.randn(k_len, 1, 128, device="cuda", dtype=torch.bfloat16)
    bases = torch.full((q_len,), start // 16, device="cuda", dtype=torch.int32)
    actual = timed_forward(
        qi,
        ki,
        plan,
        block_bases=bases,
        use_fp16_score=fp16,
        ignore_local_block=True,
    )
    absolute_ids = torch.where(actual[0] >= 0, actual[0] + bases[None, :, None], -1)
    expected = reference(
        qi,
        ki,
        func,
        positions,
        fp16,
        128**-0.5,
        selected_indices=absolute_ids,
        ignore_local_block=True,
    )
    torch.testing.assert_close(actual[1], expected[1], atol=0, rtol=0)
    for value, target in zip(actual[2:], expected[2:]):
        torch.testing.assert_close(value, target, atol=2e-3, rtol=2e-3)
    assert torch.isneginf(actual[2][:16]).all()
    assert torch.isfinite(actual[2][16:]).all()


@pytest.mark.parametrize(
    "kind",
    [
        "range",
        "order",
        "alignment",
        "local",
        "negative",
        "position_range",
        "position_dtype",
        "func_dtype",
        "func_shape",
        "func_cpu",
        "func_stride",
        "even_intervals",
        "future",
        "endpoint_alignment",
        "unsorted",
    ],
)
def test_tree_plan_rejects_invalid_func(kind):
    func, positions = make_func(33, 512, branch=True)
    if kind == "range":
        func[0, 0, 0, 0] = 513
    elif kind == "order":
        func[0, 0, 1, 0] = 500
    elif kind == "alignment":
        func[0, 0, 1, 0] = 257
    elif kind == "local":
        func[0, 0, 2, 0] = 256
    elif kind == "negative":
        func[0, 0, 0, 0] = -1
    elif kind == "position_range":
        positions[0] = 512
    elif kind == "position_dtype":
        positions = positions.long()
    elif kind == "func_dtype":
        func = func.long()
    elif kind == "func_shape":
        func = func[0]
    elif kind == "func_cpu":
        func = func.cpu()
    elif kind == "func_stride":
        func = func[..., ::2]
    elif kind == "even_intervals":
        func = func[:, :, :2].contiguous()
    elif kind == "future":
        func[0, 0, 2, 0] = 512
    elif kind == "endpoint_alignment":
        func[0, 0, 0, 0] = 127
    elif kind == "unsorted":
        func = torch.cat((func, func[:, :, 1:3]), dim=2)
        func[0, 0, 2, :33] = 384
        func[0, 0, 3, :33] = 128
    with pytest.raises(TypeError if kind == "func_dtype" else ValueError):
        indexer_tree.compile_plan(func, 33, 512, positions)


@pytest.mark.parametrize("n_func", [1, 3])
def test_tree_plan_rejects_invalid_intervals(n_func):
    # Match v1's invalid rows, endpoints, and allocation extent exactly.
    q_len, k_len = 65, 512
    func = torch.full(
        (1, 1, n_func, q_len + 256), k_len, dtype=torch.int32, device="cuda"
    )
    if n_func == 1:
        func[0, 0, 0, 7] = k_len + 1
    else:
        func[0, 0, 0, :q_len] = 128
        func[0, 0, 1, :q_len] = 256
        func[0, 0, 2, :q_len] = 384
        func[0, 0, 2, 11] = 255
    with pytest.raises(ValueError):
        indexer_tree.compile_plan(func, q_len, k_len)


def test_tree_rejects_invalid_forward_metadata():
    q_len, k_len = 17, 257
    func, _ = make_func(q_len, k_len)
    plan = indexer_tree.compile_plan(func, q_len, k_len, compressed_ki=False)
    qi = torch.randn(q_len, 16, 128, device="cuda", dtype=torch.bfloat16)
    ki = torch.randn(k_len, 1, 128, device="cuda", dtype=torch.bfloat16)
    for options in ({"deterministic": 1}, {"use_fp16_score": 1}):
        with pytest.raises(TypeError, match="bool"):
            timed_forward(qi, ki, plan, **options)
    for options in (
        {"init_blocks": -1},
        {"local_blocks": 0},
        {"init_blocks": 120, "local_blocks": 9},
    ):
        with pytest.raises(ValueError, match="init_blocks"):
            timed_forward(qi, ki, plan, **options)
    workspace = indexer_tree.allocate_workspace(plan, use_fp16_score=False)
    with pytest.raises(TypeError, match="dtype"):
        timed_forward(qi, ki, plan, workspace=workspace, use_fp16_score=True)
    bad_workspace = indexer_tree.IndexerWorkspace(
        plan,
        torch.empty((q_len, 32), dtype=torch.float32, device="cuda"),
        workspace.block_lse,
        workspace.index_lse,
        workspace.topk_indices,
        workspace.topk_lengths,
        workspace.topk_lse,
    )
    with pytest.raises(ValueError, match="score"):
        timed_forward(qi, ki, plan, workspace=bad_workspace)
    for bases, error in (
        (torch.zeros(q_len, dtype=torch.int64, device="cuda"), TypeError),
        (torch.zeros(q_len, dtype=torch.int32), ValueError),
        (torch.zeros(q_len + 1, dtype=torch.int32, device="cuda"), ValueError),
        (torch.zeros(q_len * 2, dtype=torch.int32, device="cuda")[::2], ValueError),
    ):
        with pytest.raises(error, match="block_bases"):
            timed_forward(qi, ki, plan, block_bases=bases)
    # A compact-KI plan takes one center per four tokens, not token KI.
    with pytest.raises(TypeError, match="compressed_ki"):
        indexer_tree.compile_plan(func, q_len, k_len, compressed_ki=1)
    compact_plan = indexer_tree.compile_plan(func, q_len, k_len)
    assert compact_plan.compressed_ki is True
    with pytest.raises(ValueError, match="ki must be contiguous with shape"):
        timed_forward(qi, ki, compact_plan)
    with pytest.raises(ValueError, match="ki must be contiguous with shape"):
        timed_forward(qi, ki[: (k_len + 3) // 4], plan)


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("branch", [False, True])
@pytest.mark.parametrize("ignore_local_block", [False, True])
def test_tree_attention_and_kl_integration(deterministic, branch, ignore_local_block):
    from msa_v2 import attention, kl
    from tests.training.msa_v2.cute.testing import cosine_similarity, launch_and_sync

    torch.manual_seed(41)
    q_len, k_len = 17, 2304
    func, positions = make_func(q_len, k_len, branch=branch)
    plan = indexer_tree.compile_plan(func, q_len, k_len, compressed_ki=False)
    qi = torch.randn(q_len, 16, 128, dtype=torch.bfloat16, device="cuda")
    # Compressed index K is constant within each 4-token centroid window.
    ki = (
        torch.randn(k_len // 4, 1, 1, 128, dtype=torch.bfloat16, device="cuda")
        .expand(-1, 4, -1, -1)
        .reshape(k_len, 1, 128)
        .contiguous()
    )
    ids, lengths, selected_lse, _ = timed_forward(
        qi,
        ki,
        plan,
        deterministic=deterministic,
        ignore_local_block=ignore_local_block,
    )
    q = torch.randn(q_len, 128, 256, dtype=torch.bfloat16, device="cuda")
    kv = torch.randn(k_len, 1, 256, dtype=torch.bfloat16, device="cuda")
    attention_result = launch_and_sync(
        "tree-attention-forward",
        lambda: attention.forward(
            q,
            kv,
            ids,
            cu_seqlens_q=plan.cu_q,
            cu_seqlens_kv=plan.cu_k,
            topk_length=lengths,
            return_lse=True,
            ignore_local_block=ignore_local_block,
        ),
    )
    out, lse = attention_result[:2]
    kl_lse = attention_result[2] if ignore_local_block else lse
    if ignore_local_block:
        # Excluding the local block only affects the KL LSE, not attention.
        baseline = launch_and_sync(
            "tree-attention-full-baseline",
            lambda: attention.forward(
                q,
                kv,
                ids,
                cu_seqlens_q=plan.cu_q,
                cu_seqlens_kv=plan.cu_k,
                topk_length=lengths,
                return_lse=True,
            ),
        )
        for actual, expected in zip((out, lse), baseline):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    selected_blocks = torch.zeros(
        (q_len, (k_len + 15) // 16), dtype=torch.bool, device="cuda"
    )
    for row in range(q_len):
        selected_blocks[row, ids[0, row, : int(lengths[0, row])].long()] = True
    tokens = torch.arange(k_len, device="cuda")
    selected = selected_blocks.repeat_interleave(16, -1)[:, :k_len]
    selected &= tokens[None, :] <= positions[:, None]
    visible = tokens[None, :] < func[0, 0, 0, :q_len, None]
    for interval in range(1, func.shape[2], 2):
        visible |= (tokens[None, :] >= func[0, 0, interval, :q_len, None]) & (
            tokens[None, :] < func[0, 0, interval + 1, :q_len, None]
        )
    assert torch.all(~selected | visible)
    qf, kvf = q.float().requires_grad_(), kv.float().requires_grad_()
    scores = torch.einsum("qhd,kd->qhk", qf, kvf[:, 0]) / 16
    scores = scores.masked_fill(~selected[:, None, :], -torch.inf)
    teacher_lse = scores.logsumexp(-1)
    probability = scores.softmax(-1)
    out_ref = torch.einsum("qhk,kd->qhd", probability, kvf[:, 0, 64:])
    torch.testing.assert_close(lse, teacher_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out.float(), out_ref, atol=2e-2, rtol=2e-2)
    dout = torch.randn_like(out)
    dq_ref, dkv_ref = torch.autograd.grad(out_ref, (qf, kvf), dout.float())
    dq, dkv = launch_and_sync(
        f"tree-attention-backward-{'deterministic' if deterministic else 'atomic'}",
        lambda: attention.backward(
            q,
            kv,
            dout,
            out,
            lse,
            ids,
            cu_seqlens_q=plan.cu_q,
            cu_seqlens_kv=plan.cu_k,
            topk_length=lengths,
            deterministic=deterministic,
        ),
    )
    torch.testing.assert_close(dq.float(), dq_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(dkv.float(), dkv_ref, atol=2e-2, rtol=2e-2)
    kl_selected = selected.clone()
    if ignore_local_block:
        kl_selected &= tokens[None, :] // 16 != positions[:, None] // 16
    kl_scores = scores.detach().masked_fill(~kl_selected[:, None, :], -torch.inf)
    torch.testing.assert_close(kl_lse, kl_scores.logsumexp(-1), atol=1e-3, rtol=1e-3)
    teacher_probability = kl_scores.softmax(-1)
    student_scores = torch.einsum(
        "qhd,kd->qhk", qi.float(), ki[:, 0].float()
    ) / math.sqrt(128)
    student_selected_lse = student_scores.masked_fill(
        ~kl_selected[:, None, :], -torch.inf
    ).logsumexp(-1)
    student_selected_lse = (
        student_selected_lse.logsumexp(-1, keepdim=True) - math.log(16)
    ).expand_as(student_selected_lse)
    torch.testing.assert_close(selected_lse, student_selected_lse, atol=2e-3, rtol=2e-3)
    student_p = torch.exp(student_scores - student_selected_lse[:, :, None])
    teacher_p = teacher_probability.view(q_len, 16, 8, k_len).mean(2)
    ds = (
        (student_p - teacher_p)
        .masked_fill(~kl_selected[:, None, :], 0)
        .bfloat16()
        .float()
    )
    scale = 128**-0.5 / q_len
    dqi_ref = torch.einsum("qhk,kd->qhd", ds, ki[:, 0].float()) * scale
    dki_ref = torch.einsum("qhk,qhd->kd", ds, qi.float())[:, None, :] * scale

    def call():
        return kl.backward(
            q,
            kv,
            kl_lse,
            qi,
            ki,
            selected_lse,
            ids,
            lengths,
            cu_seqlens_q=plan.cu_q,
            cu_seqlens_kv=plan.cu_k,
            deterministic=deterministic,
            method="1-k" if deterministic else "2-k",
            ignore_local_block=ignore_local_block,
        )

    kl_launch_name = (
        f"tree-kl-backward-{'deterministic' if deterministic else 'atomic'}"
    )
    dqi, dki = launch_and_sync(kl_launch_name, call)
    for actual, expected in ((dqi, dqi_ref), (dki, dki_ref)):
        assert torch.isfinite(actual).all()
        assert cosine_similarity(actual, expected) >= 0.99999
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-3)
    if deterministic:
        repeated = launch_and_sync(kl_launch_name, call)
        for actual, expected in zip(repeated, (dqi, dki)):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("fp16", [False, True])
@pytest.mark.parametrize(
    "q_len,k_len,deterministic", [(1, 2304, True), (17, 2816, False), (17, 2816, True)]
)
def test_tree_nonzero_rebase_and_leading_empty(q_len, k_len, deterministic, fp16):
    # Preserve v1 token intervals; only convert the output base to 16-token units.
    torch.manual_seed(43)
    positions = torch.arange(q_len, device="cuda", dtype=torch.int32) + k_len - q_len
    if q_len == 1:
        positions.fill_(2047)
    token_bases = (4 + torch.arange(q_len, device="cuda", dtype=torch.int32) % 2) * 128
    bases = token_bases // 16
    func = torch.zeros((1, 1, 3, q_len + 256), device="cuda", dtype=torch.int32)
    func[0, 0, 1, :q_len] = token_bases
    func[0, 0, 2, :q_len] = positions + 1
    plan = indexer_tree.compile_plan(func, q_len, k_len, positions, compressed_ki=False)
    qi = torch.randn(q_len, 16, 128, device="cuda", dtype=torch.bfloat16)
    ki = torch.randn(k_len, 1, 128, device="cuda", dtype=torch.bfloat16)
    absolute = timed_forward(
        qi, ki, plan, deterministic=deterministic, use_fp16_score=fp16
    )
    workspace = indexer_tree.allocate_workspace(plan, use_fp16_score=fp16)
    rebased = timed_forward(
        qi,
        ki,
        plan,
        block_bases=bases,
        workspace=workspace,
        deterministic=deterministic,
        use_fp16_score=fp16,
    )
    expected = torch.where(absolute[0] >= 0, absolute[0] - bases[None, :, None], -1)
    # Like v1, compare sets for the unordered non-deterministic TopK output.
    if deterministic:
        torch.testing.assert_close(rebased[0], expected, atol=0, rtol=0)
    else:
        torch.testing.assert_close(
            rebased[0].sort(-1).values, expected.sort(-1).values, atol=0, rtol=0
        )
    for row in range(q_len):
        length = int(rebased[1][0, row])
        assert rebased[0][0, row, length - 1] == positions[row] // 16 - bases[row]
    assert rebased[0].data_ptr() == workspace.topk_indices.data_ptr()
    torch.testing.assert_close(rebased[1], absolute[1], atol=0, rtol=0)
    # The fused LSE reduces selected mass in sOutput slot order. Unordered TopK
    # changes FP32 addition order, so only deterministic mode is bitwise stable.
    tolerance = 0 if deterministic else 2e-3
    for actual, target in zip(rebased[2:], absolute[2:]):
        torch.testing.assert_close(actual, target, atol=tolerance, rtol=tolerance)
    target = reference(
        qi,
        ki,
        func,
        positions,
        fp16,
        128**-0.5,
        selected_indices=absolute[0],
    )
    for outputs in (absolute, rebased):
        for actual, expected_lse in zip(outputs[2:], target[2:]):
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(actual, expected_lse, atol=2e-3, rtol=2e-3)
    from msa_v2.indexer_tree.interface import _COMPILE_CACHE

    compile_keys = set(_COMPILE_CACHE)
    # V1 shifts the base by one 128-token block without changing the topology.
    alternate_bases = bases - 128 // 16
    alternate = timed_forward(
        qi,
        ki,
        plan,
        block_bases=alternate_bases,
        workspace=workspace,
        deterministic=deterministic,
        use_fp16_score=fp16,
    )
    assert set(_COMPILE_CACHE) == compile_keys
    expected = torch.where(
        absolute[0] >= 0, absolute[0] - alternate_bases[None, :, None], -1
    )
    if deterministic:
        torch.testing.assert_close(alternate[0], expected, atol=0, rtol=0)
    else:
        torch.testing.assert_close(
            alternate[0].sort(-1).values, expected.sort(-1).values, atol=0, rtol=0
        )


@pytest.mark.parametrize("fp16", [False, True])
@pytest.mark.parametrize("q_len", [2305, 4096])
def test_tree_odd_tile_count_and_empty_prefix(q_len, fp16):
    torch.manual_seed(43)
    k_len = q_len
    func = torch.zeros((1, 1, 3, q_len + 256), device="cuda", dtype=torch.int32)
    positions = torch.arange(q_len, device="cuda", dtype=torch.int32)
    func[0, 0, 2, :q_len] = positions + 1
    plan = indexer_tree.compile_plan(func, q_len, k_len, compressed_ki=False)
    qi = torch.randn(q_len, 16, 128, device="cuda", dtype=torch.bfloat16)
    ki = torch.randn(k_len, 1, 128, device="cuda", dtype=torch.bfloat16)
    actual = timed_forward(qi, ki, plan, use_fp16_score=fp16)
    expected = reference(
        qi,
        ki,
        func,
        positions,
        fp16,
        128**-0.5,
        selected_indices=actual[0],
    )
    torch.testing.assert_close(actual[1], expected[1], atol=0, rtol=0)
    for value, target in zip(actual[2:], expected[2:]):
        assert torch.isfinite(value).all()
        torch.testing.assert_close(value, target, atol=2e-3, rtol=2e-3)

    if q_len == 4096:
        prefix_func, _ = make_func(q_len, k_len)
        prefix_plan = indexer_tree.compile_plan(prefix_func, q_len, k_len, compressed_ki=False)
        prefix = timed_forward(qi, ki, prefix_plan, use_fp16_score=fp16)
        prefix_reference = reference(
            qi,
            ki,
            prefix_func,
            positions,
            fp16,
            128**-0.5,
            selected_indices=prefix[0],
        )
        torch.testing.assert_close(prefix[1], actual[1], atol=0, rtol=0)
        for value, target in zip(prefix[2:], prefix_reference[2:]):
            assert torch.isfinite(value).all()
            torch.testing.assert_close(value, target, atol=2e-3, rtol=2e-3)
        torch.testing.assert_close(prefix[3], actual[3], atol=2e-3, rtol=2e-3)


def test_tree_workspace_stream_graph_and_lifetime(monkeypatch, guard_compiled_runs):
    import gc
    import weakref

    from tests.training.msa_v2.cute.testing import _deadline

    interface = importlib.import_module("msa_v2.indexer_tree.interface")
    # Synchronize at the test boundary so the two streams really overlap.
    monkeypatch.setattr(
        interface,
        "_call_compiled",
        guard_compiled_runs["msa_v2.indexer_tree.interface"],
    )
    torch.manual_seed(53)
    func, positions = make_func(33, 512, branch=True)
    plan = indexer_tree.compile_plan(func, 33, 512, compressed_ki=False)
    qi = torch.randn(33, 16, 128, device="cuda", dtype=torch.bfloat16)
    ki = torch.randn(512, 1, 128, device="cuda", dtype=torch.bfloat16)
    other_qi = qi.neg()
    left = indexer_tree.allocate_workspace(plan)
    right = indexer_tree.allocate_workspace(plan)
    assert left.score.data_ptr() != right.score.data_ptr()
    left_args, right_args = (
        (qi, ki, plan),
        (other_qi, ki, plan),
    )
    expected_left = tuple(t.clone() for t in timed_forward(*left_args, workspace=left))
    expected_right = tuple(
        t.clone() for t in timed_forward(*right_args, workspace=right)
    )
    streams = (torch.cuda.Stream(), torch.cuda.Stream())
    torch.cuda.synchronize()
    with _deadline(30):
        for stream, args, workspace in zip(
            streams, (left_args, right_args), (left, right)
        ):
            with torch.cuda.stream(stream):
                for _ in range(5):
                    indexer_tree.forward(*args, workspace=workspace)
        torch.cuda.synchronize()
    for workspace, expected in ((left, expected_left), (right, expected_right)):
        for actual, target in zip(
            (
                workspace.topk_indices,
                workspace.topk_lengths,
                workspace.topk_lse,
                workspace.index_lse,
            ),
            expected,
        ):
            torch.testing.assert_close(actual, target, atol=0, rtol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=streams[0]):
        indexer_tree.forward(*left_args, workspace=left)
    with _deadline(30):
        graph.replay()
        torch.cuda.synchronize()
    torch.testing.assert_close(left.index_lse, expected_left[3], atol=0, rtol=0)
    del graph
    score_ref = weakref.ref(left.score)
    before = torch.cuda.memory_allocated()
    expected_release = left.score.numel() * left.score.element_size()
    del left
    gc.collect()
    torch.cuda.synchronize()
    assert score_ref() is None
    assert torch.cuda.memory_allocated() <= before - expected_release


@pytest.mark.parametrize("fp16", [False, True])
def test_tree_branched_workspace_scales_with_visible_blocks(fp16):
    """Branched workspaces follow the longest tree path, not the packed K length."""
    torch.manual_seed(71)
    q_len, k_len = 64, 262144
    branch_begin = k_len - 4096
    positions = torch.arange(q_len, device="cuda", dtype=torch.int32) + k_len - q_len
    func = torch.full((1, 1, 3, q_len + 256), k_len, device="cuda", dtype=torch.int32)
    func[0, 0, 0, :q_len] = 1024
    func[0, 0, 1, :q_len] = branch_begin
    func[0, 0, 2, :q_len] = positions + 1
    plan = indexer_tree.compile_plan(func, q_len, k_len, compressed_ki=False)
    assert_plan_metadata(plan, func, positions)
    max_blocks = int(plan.candidate_counts.max())
    stride = (max_blocks + 31) // 32 * 32
    workspace = indexer_tree.allocate_workspace(plan, use_fp16_score=fp16)
    assert workspace.score.shape == (plan.score_capacity,)
    assert workspace.block_lse.shape == (plan.score_capacity,)
    assert plan.score_capacity <= q_len * stride
    dense_stride = ((k_len + 15) // 16 + 31) // 32 * 32
    assert stride * 32 < dense_stride

    qi = torch.randn(q_len, 16, 128, device="cuda", dtype=torch.bfloat16)
    ki = torch.randn(k_len, 1, 128, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    actual = timed_forward(qi, ki, plan, use_fp16_score=fp16)
    torch.cuda.synchronize()
    workspace_bytes = sum(
        t.numel() * t.element_size()
        for t in (
            workspace.score,
            workspace.block_lse,
            workspace.index_lse,
            workspace.topk_indices,
            workspace.topk_lengths,
            workspace.topk_lse,
        )
    )
    assert torch.cuda.max_memory_allocated() - before <= workspace_bytes + (1 << 20)
    expected = reference(
        qi,
        ki,
        func,
        positions,
        fp16,
        128**-0.5,
        selected_indices=actual[0],
    )
    torch.testing.assert_close(actual[1], expected[1], atol=0, rtol=0)
    for value, target in zip(actual[2:], expected[2:]):
        assert torch.isfinite(value).all()
        torch.testing.assert_close(value, target, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("branch", [False, True])
@pytest.mark.parametrize("fp16", [False, True])
def test_tree_asymmetric_workspace_scales_with_sum_of_visible_blocks(branch, fp16):
    """Load-balanced CP head+tail query chunks pack row workspaces without rectangular padding."""
    from msa_v2.indexer_tree.interface import _COMPILE_CACHE

    torch.manual_seed(79)
    q_len, k_len = 128, 262144
    half = q_len // 2
    positions = torch.cat(
        (
            torch.arange(half, device="cuda", dtype=torch.int32),
            torch.arange(half, device="cuda", dtype=torch.int32) + (k_len - half),
        )
    )
    func = torch.full(
        (1, 1, 3 if branch else 1, q_len + 256), k_len, device="cuda", dtype=torch.int32
    )
    if branch:
        sink = torch.minimum(
            torch.full((q_len,), 32, device="cuda", dtype=torch.int32), positions + 1
        )
        func[0, 0, 0, :q_len] = sink
        func[0, 0, 1, :q_len] = sink
        func[0, 0, 2, :q_len] = positions + 1
    else:
        func[0, 0, 0, :q_len] = positions + 1

    plan = indexer_tree.compile_plan(func, q_len, k_len, positions, compressed_ki=False)
    assert_plan_metadata(plan, func, positions)
    max_stride = (int(plan.candidate_counts.max()) + 31) // 32 * 32
    rectangular_capacity = q_len * max_stride
    assert plan.score_capacity <= rectangular_capacity * 55 // 100

    workspace = indexer_tree.allocate_workspace(plan, use_fp16_score=fp16)
    assert workspace.score.shape == (plan.score_capacity,)
    assert workspace.block_lse.shape == (plan.score_capacity,)

    qi = torch.randn(q_len, 16, 128, device="cuda", dtype=torch.bfloat16)
    ki = torch.randn(k_len, 1, 128, device="cuda", dtype=torch.bfloat16)
    # Warm compile cache first so peak memory reflects runtime allocation only.
    warm_func, _ = make_func(17, 512, branch=branch)
    warm_plan = indexer_tree.compile_plan(warm_func, 17, 512, compressed_ki=False)
    timed_forward(
        qi[:17].contiguous(),
        ki[:512].contiguous(),
        warm_plan,
        use_fp16_score=fp16,
    )
    keys_before = set(_COMPILE_CACHE)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    actual = timed_forward(qi, ki, plan, use_fp16_score=fp16)
    torch.cuda.synchronize()
    assert set(_COMPILE_CACHE) == keys_before
    workspace_bytes = sum(
        t.numel() * t.element_size()
        for t in (
            workspace.score,
            workspace.block_lse,
            workspace.index_lse,
            workspace.topk_indices,
            workspace.topk_lengths,
            workspace.topk_lse,
        )
    )
    assert torch.cuda.max_memory_allocated() - before <= workspace_bytes + (1 << 20)
    expected = reference(
        qi,
        ki,
        func,
        positions,
        fp16,
        128**-0.5,
        selected_indices=actual[0],
    )
    torch.testing.assert_close(actual[1], expected[1], atol=0, rtol=0)
    for value, target in zip(actual[2:], expected[2:]):
        assert torch.isfinite(value).all()
        torch.testing.assert_close(value, target, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("q_len,k_len", [(1, 1), (33, 512), (17, 2304)])
@pytest.mark.parametrize("use_fp16_score", [False, True])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("compressed_ki", [False, True], ids=["token-ki", "compact-ki"])
def test_tree_lse_matches_causal(
    q_len, k_len, use_fp16_score, deterministic, compressed_ki, monkeypatch
):
    from msa_v2 import indexer
    from tests.training.msa_v2.cute.compact_indexer import compact_keys

    # Compare the tree path with the equivalent causal visibility pattern.
    normal_interface = importlib.import_module("msa_v2.indexer.interface")
    tree_interface = importlib.import_module("msa_v2.indexer_tree.interface")
    monkeypatch.setattr(
        normal_interface, "_call_compiled", tree_interface._call_compiled
    )
    torch.manual_seed(67)
    func, positions = make_func(q_len, k_len)
    if compressed_ki:
        plan = indexer_tree.compile_plan(func, q_len, k_len)
    else:
        plan = indexer_tree.compile_plan(func, q_len, k_len, compressed_ki=False)
    qi = torch.randn(q_len, 16, 128, device="cuda", dtype=torch.bfloat16)
    ki = torch.randn(k_len, 1, 128, device="cuda", dtype=torch.bfloat16)
    options = dict(deterministic=deterministic, use_fp16_score=use_fp16_score)
    compact, cu_ki, ki = compact_keys(ki, plan.cu_k)
    actual = timed_forward(qi, compact if compressed_ki else ki, plan, **options)
    causal = indexer.forward(
        qi,
        compact,
        cu_seqlens_ki=cu_ki,
        cu_seqlens_q=plan.cu_q,
        cu_seqlens_kv=plan.cu_k,
        max_seqlen_q=q_len,
        max_seqlen_kv=k_len,
        sm_scale=128**-0.5,
        **options,
    )
    torch.testing.assert_close(actual[1], causal[1], atol=0, rtol=0)
    # Tied scores can select different valid blocks; use each output's own set.
    for outputs in (actual, causal):
        expected = reference(
            qi,
            ki,
            func,
            positions,
            use_fp16_score,
            128**-0.5,
            selected_indices=outputs[0],
        )
        for value, target in zip(outputs[2:], expected[2:]):
            assert torch.isfinite(value).all()
            torch.testing.assert_close(value, target, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(actual[3], causal[3], atol=2e-3, rtol=2e-3)


def test_tree_union_counts_overlap_and_long_query():
    torch.manual_seed(61)
    q_len, k_len = 33, 512
    positions = torch.arange(q_len, device="cuda", dtype=torch.int32) + k_len - q_len
    func = torch.zeros((1, 1, 5, q_len + 256), device="cuda", dtype=torch.int32)
    func[0, 0, 0, :q_len] = 256
    func[0, 0, 1, :q_len] = 128
    func[0, 0, 2, :q_len] = 384
    func[0, 0, 3, :q_len] = 320
    func[0, 0, 4, :q_len] = positions + 1
    plan = indexer_tree.compile_plan(func, q_len, k_len, compressed_ki=False)
    torch.testing.assert_close(plan.visible_counts, positions + 1, atol=0, rtol=0)
    assert_plan_metadata(plan, func, positions)
    qi = torch.randn(q_len, 16, 128, device="cuda", dtype=torch.bfloat16)
    ki = torch.randn(k_len, 1, 128, device="cuda", dtype=torch.bfloat16)
    actual = timed_forward(qi, ki, plan)
    expected = reference(
        qi,
        ki,
        func,
        positions,
        False,
        128**-0.5,
        selected_indices=actual[0],
    )
    for value, target in zip(actual[2:], expected[2:]):
        torch.testing.assert_close(value, target, atol=2e-3, rtol=2e-3)
    long_func, long_positions = make_func(16385, 16385)
    long_plan = indexer_tree.compile_plan(long_func, 16385, 16385)
    torch.testing.assert_close(
        long_plan.visible_counts, long_positions + 1, atol=0, rtol=0
    )
    long_func[0, 0, 0, -257] = 16386
    with pytest.raises(ValueError):
        indexer_tree.compile_plan(long_func, 16385, 16385)

    # General-tree queries must not be limited by CUDA's grid-Y extent.
    large_q = 65537
    large_func = torch.zeros((1, 1, 3, large_q + 256), device="cuda", dtype=torch.int32)
    large_func[0, 0, 1, :large_q] = 16
    large_func[0, 0, 2, :large_q] = 32
    large_positions = torch.full((large_q,), 31, device="cuda", dtype=torch.int32)
    large_plan = indexer_tree.compile_plan(
        large_func, large_q, large_q, large_positions, compressed_ki=False
    )
    large_qi = torch.randn(large_q, 16, 128, device="cuda", dtype=torch.bfloat16)
    large_ki = torch.randn(large_q, 1, 128, device="cuda", dtype=torch.bfloat16)
    large_result = timed_forward(large_qi, large_ki, large_plan)
    index_lse = (
        torch.einsum("qhd,kd->qhk", large_qi.float(), large_ki[16:32, 0].float())
        * 128**-0.5
    ).logsumexp(-1)
    selected_lse = (index_lse.logsumexp(-1, keepdim=True) - math.log(16)).expand_as(
        index_lse
    )
    assert torch.all(large_result[0][:, :, 0] == 1)
    assert torch.all(large_result[0][:, :, 1:] == -1)
    assert torch.all(large_result[1] == 1)
    for lse, expected_lse in zip(large_result[2:], (selected_lse, index_lse)):
        assert torch.isfinite(lse).all()
        torch.testing.assert_close(lse, expected_lse, atol=2e-3, rtol=2e-3)


def test_tree_plan_cache_bounds_and_concurrency(monkeypatch, guard_compiled_runs):
    from concurrent.futures import ThreadPoolExecutor
    import weakref
    from tests.training.msa_v2.cute.testing import _deadline

    module = importlib.import_module("msa_v2.indexer_tree.plan")
    calls = []
    original = module.compile_or_load

    def record(key, *args, **kwargs):
        calls.append(key)
        return original(key, *args, **kwargs)

    monkeypatch.setattr(module, "compile_or_load", record)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    saved = []
    # Warm all genuine static signatures, then vary every runtime extent/Func value.
    for explicit in (False, True):
        for branch in (False, True):
            func, positions = make_func(33, 512, branch=branch)
            indexer_tree.compile_plan(func, 33, 512, positions if explicit else None)
    calls.clear()
    original_call = guard_compiled_runs["msa_v2.indexer_tree.plan"]
    events = []

    def asynchronous_run(compiled, *args):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        original_call(compiled, *args)
        end.record()
        events.append((start, end))

    monkeypatch.setattr(module, "_call_compiled", asynchronous_run)
    for q_len, k_len, n_func in (
        (1, 1, 1),
        (33, 512, 3),
        (17, 2304, 5),
        (65, 4096, 7),
        (1, 1048576, 3),
    ):

        def build(explicit):
            stream = streams[explicit]
            with torch.cuda.stream(stream):
                positions = (
                    torch.arange(q_len, device="cuda", dtype=torch.int32)
                    + k_len
                    - q_len
                )
                func = torch.zeros(
                    (1, 1, n_func, q_len + 256), device="cuda", dtype=torch.int32
                )
                if n_func == 1:
                    func[0, 0, 0, :q_len] = positions + 1
                else:
                    func[0, 0, 0, :q_len] = 128
                    for j in range(1, n_func, 2):
                        func[0, 0, j, :q_len] = 16 * (j + 1)
                        func[0, 0, j + 1, :q_len] = (
                            positions + 1 if j == n_func - 2 else 256
                        )
                plan = indexer_tree.compile_plan(
                    func, q_len, k_len, positions if explicit else None
                )
                return plan, func, positions

        with _deadline(30), ThreadPoolExecutor(max_workers=2) as executor:
            saved.extend(executor.map(build, (0, 1)))
            for stream in streams:
                stream.synchronize()
    for start, end in events:
        logger.info("Concurrent plan kernel ran in %.3fms", start.elapsed_time(end))
    assert not calls
    for plan, func, positions in saved:
        assert_plan_metadata(plan, func, positions)
    assert len({plan.block_masks.data_ptr() for plan, _, _ in saved}) == len(saved)
    mask_refs = [weakref.ref(plan.block_masks) for plan, _, _ in saved]
    saved.clear()
    del plan
    assert all(ref() is None for ref in mask_refs)
