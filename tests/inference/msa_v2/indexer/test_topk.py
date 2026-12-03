"""Exact-selection gate of the shared TP1 indexer TopK stage on SM100/SM103.

TopK is launched directly on synthetic score surfaces ``[rows, stride]`` laid out
as the score GEMM writes them (slots at or beyond a row's visible blocks hold
-1.0e30, FP16 -inf), in both launch forms: flat rows with a
``row_visible_blocks`` table (``select_rows``) and requests bounded by
``cu_seqlens`` (``__call__``). Every case checks ``topk_idx`` / ``topk_length``
against the exact top-128 of the surface itself (lowest-block-id tie-break,
forced frontier, ascending valid prefix, -1 padding; rows of at most 128
visible blocks take every block), then that a second launch is bitwise
identical. Half of the cases store NaN in every non-competing slot (the
frontier and beyond), which the selection must never read.

Coverage per bitmap tier (4096..65536 blocks), score dtype and TopK
configuration (the Q8KV4 forward's few-row / staged-row selectors, or the
radix / staged / warp selectors of the Q4KV4 forward): launch row counts on
both sides of every SM-count-derived dispatch cutoff (1 row up to 64K rows),
score-row strides across the tier's few-row rungs, visible-block counts from 1
to the full stride (including 127/128/129), bottom-right causal rows of mixed
requests with odd and unit query lengths, and Gaussian, heavily tied
(clustered, signed zeros, FP16 infinities) and constant rows. Every tier
below the largest also selects FP32 rows of at most its own visible blocks on
score-row strides above it.

With forced blocks (``init_blocks`` / ``local_blocks``), the surface holds the
sentinel at each row's forced blocks, as the score GEMM stores it, and the
selection is the forced blocks plus the exact top of the others (one block or
none when the forced blocks fill 127 or all 128 slots).

The bs=1 Q8KV4 runner, which launches TopK through ``cu_seqlens``, is also
run on odd query lengths and rows with fewer than 128 visible blocks: its
scores must match the oracle and the selection must be exact on them.
"""

from __future__ import annotations

import functools
import logging
import time

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda
import pytest
import torch

from inference.msa_v2.indexer.common.topk import InferenceIndexerTopkSm100
from inference.msa_v2.indexer._runtime import as_dynamic_tensor, stream_context
from tests.inference.msa_v2.indexer.q8kv4.test_indexer import (
    _expected_selection as _expected_selection_padded,
)
from tests.inference.msa_v2.unified.indexer_oracle import expected_selection, forced_blocks

pytestmark = pytest.mark.gpu

logger = logging.getLogger(__name__)

BLOCK_SIZE = 16
TOPK = 128
TIERS = (4096, 8192, 16384, 32768, 65536)
# Score-row strides (blocks) of each tier: its own range of public strides,
# chosen across the few-row selector's key-count rungs.
TIER_STRIDES = {
    4096: (32, 96, 256, 288, 1024, 1056, 1536, 2048, 2560, 3072, 3584, 4096),
    8192: (4128, 5632, 5664, 6144, 6176, 7168, 8192),
    16384: (8224, 9216, 10240, 10272, 12288, 16384),
    32768: (16416, 24576, 32768),
    65536: (32800, 49152, 65536),
}
# Score elements per case at most (keeps one case's surface and its oracle
# sort within a few GiB).
MAX_CASE_ELEMENTS = 1 << 28
INVALID_FP32 = -1.0e30


def _device() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) not in {(10, 0), (10, 3)}:
        pytest.skip("TopK requires SM100 or SM103")
    return device


def _sm_count(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _make_selector(config: str, tier: int, forced=(0, 1)):
    threads = 256 if tier <= 8192 else 512
    init_blocks, local_blocks = forced
    if config == "staged":
        # The Q8KV4 forward's TopK.
        return InferenceIndexerTopkSm100(
            use_pdl=True,
            max_kv_blocks=tier,
            threads_per_cta=threads,
            stage_row_in_smem=True,
            few_row_selector=True,
            few_row_bulk_rows=True,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
        )
    # The radix / staged / warp TopK (the Q4KV4 forward adds wide-row and
    # word-prefilter options).
    return InferenceIndexerTopkSm100(
        use_pdl=True,
        max_kv_blocks=tier,
        threads_per_cta=threads,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
    )


class _RowTableLaunch:
    """``select_rows`` of one TopK configuration as a compiled launch."""

    def __init__(self, selector):
        self.selector = selector

    @cute.jit
    def __call__(
        self,
        mTopkScore: cute.Tensor,
        mRowVisibleBlocks: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        num_rows: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.selector.select_rows(
            mTopkScore, mRowVisibleBlocks, mTopkIdx, mTopkLength, num_rows, stream
        )


class _CuSeqlensLaunch:
    """The ``cu_seqlens`` form of one TopK configuration as a compiled launch."""

    def __init__(self, selector):
        self.selector = selector

    @cute.jit
    def __call__(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        batch: cutlass.Int32,
        max_seqlen_q: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.selector(
            mTopkScore,
            mCuSeqlensQ,
            mCuSeqlensK,
            mTopkIdx,
            mTopkLength,
            batch,
            max_seqlen_q,
            stream,
        )


@functools.lru_cache(maxsize=None)
def _compiled(form: str, config: str, tier: int, score_dtype: torch.dtype, forced=(0, 1)):
    """Compile one TopK launch form (compile artifacts only are cached)."""

    selector = _make_selector(config, tier, forced)
    device = torch.device("cuda", torch.cuda.current_device())
    stride = TIER_STRIDES[tier][-1]
    score = torch.zeros((2, stride), dtype=score_dtype, device=device)
    idx = torch.zeros((2, TOPK), dtype=torch.int32, device=device)
    length = torch.zeros((2,), dtype=torch.int32, device=device)
    meta = torch.ones((2,), dtype=torch.int32, device=device)
    fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    t0 = time.time()
    if form == "rows":
        compiled = cute.compile(
            _RowTableLaunch(selector),
            as_dynamic_tensor(score),
            as_dynamic_tensor(meta),
            as_dynamic_tensor(idx),
            as_dynamic_tensor(length),
            cutlass.Int32(2),
            fake_stream,
            options="--enable-tvm-ffi",
        )
    else:
        compiled = cute.compile(
            _CuSeqlensLaunch(selector),
            as_dynamic_tensor(score),
            as_dynamic_tensor(meta),
            as_dynamic_tensor(meta),
            as_dynamic_tensor(idx),
            as_dynamic_tensor(length),
            cutlass.Int32(1),
            cutlass.Int32(2),
            fake_stream,
            options="--enable-tvm-ffi",
        )
    logger.info(
        "Compiled TopK %s/%s/%d/%s in %.3fs",
        form,
        config,
        tier,
        score_dtype,
        time.time() - t0,
    )
    return compiled


def _launch(compiled, args, device):
    cute_args = [
        as_dynamic_tensor(a) if isinstance(a, torch.Tensor) else a for a in args
    ]
    torch.cuda.synchronize(device)
    t0 = time.time()
    with stream_context(device):
        compiled(*cute_args)
    torch.cuda.synchronize(device)
    logger.info("Ran TopK in %.3fms", (time.time() - t0) * 1e3)


def _expected_selection(score: torch.Tensor, visible: torch.Tensor, forced=(0, 1)):
    """Exact TopK of the stored surface (the indexer selection contract)."""

    if tuple(forced) != (0, 1):
        idx, length = expected_selection(score.float(), visible, init_blocks=forced[0], local_blocks=forced[1])
        return idx[0], length[0]
    rows, stride = score.shape
    if stride < TOPK:
        # The oracle ranks at least TopK - 1 slots; slots past every row's
        # visible blocks never compete.
        pad = torch.full(
            (rows, TOPK - stride), -torch.inf, dtype=score.dtype, device=score.device
        )
        score = torch.cat([score, pad], dim=1)
    return _expected_selection_padded(score.float(), visible.long())


def _surface(rows, stride, visible, score_dtype, distribution, gen, poison=False, forced=(0, 1)):
    """Scores shaped as the score GEMM writes them: ``distribution`` values
    below each row's visible blocks, the invalid fill (-1.0e30, FP16 -inf) at
    and beyond them and at the ``forced`` (init, local) blocks.

    ``poison`` stores NaN in every slot that never competes instead: the
    frontier ``visible - 1`` and every slot at or beyond ``visible`` (stale
    centers can leave NaN scores there; the selection must not read them).
    """

    device = visible.device
    shape = (rows, stride)
    if distribution == "gaussian":
        values = torch.randn(shape, generator=gen, device=device)
    elif distribution == "clustered":
        # Nine levels and random signs: wide exact ties, signed zeros.
        values = torch.randint(-4, 5, shape, generator=gen, device=device).float()
        values = values.mul_(0.25)
        flip = torch.rand(shape, generator=gen, device=device) < 0.5
        values = torch.where(flip, -values, values)
        if score_dtype == torch.float16:
            # FP16 rounding overflow may store infinities in valid slots.
            spot = torch.rand(shape, generator=gen, device=device)
            values = values.masked_fill(spot < 0.002, torch.inf)
            values = values.masked_fill(spot > 0.998, -torch.inf)
    elif distribution == "constant":
        values = torch.full(shape, 0.75, device=device)
    elif distribution == "low_bits":
        # Equal coarse radix digits leave a nonzero strictly-greater count
        # to publish in the final five-bit threshold pass.
        values = 1.0 + (
            torch.arange(stride, device=device).remainder(32).float()
            * torch.finfo(score_dtype).eps
        )
        values = values.expand(rows, stride)
    else:
        raise ValueError(distribution)
    blocks = torch.arange(stride, device=device)
    values = values.to(score_dtype)
    fill = INVALID_FP32 if score_dtype == torch.float32 else -torch.inf
    if tuple(forced) != (0, 1):
        # The score GEMM saturates FP16 scores when blocks are forced: only the
        # sentinel is infinite.
        if score_dtype == torch.float16:
            values = values.clamp(-65504.0, 65504.0)
        values = values.masked_fill(
            forced_blocks(visible, stride, init_blocks=forced[0], local_blocks=forced[1]), fill
        )
    if poison:
        return values.masked_fill(
            blocks[None, :] >= visible[:, None] - 1, torch.nan
        ).contiguous()
    return values.masked_fill(blocks[None, :] >= visible[:, None], fill).contiguous()


def _random_visible(rows, stride, gen, device):
    """Visible blocks in [1, stride] with the selection boundaries enriched."""

    visible = torch.randint(1, stride + 1, (rows,), generator=gen, device=device)
    edges = torch.tensor(
        [1, 2, 31, 127, 128, 129, 130, 255, stride - 1, stride], device=device
    ).clamp(1, stride)
    pick = torch.randint(0, edges.numel(), (rows,), generator=gen, device=device)
    use_edge = torch.rand((rows,), generator=gen, device=device) < 0.3
    return torch.where(use_edge, edges[pick], visible).to(torch.int32)


def _causal_requests(rows, stride, gen):
    """Mixed requests of ``rows`` total query rows and their row table.

    Query lengths mix 1, odd, MTP-sized and long chunks; each request's KV
    length covers its queries (bottom-right causal) and fits the stride.
    """

    seed = torch.randint(0, 2**31, (1,), generator=gen, device=gen.device)
    cpu = torch.Generator().manual_seed(int(seed))
    max_tokens = stride * BLOCK_SIZE
    q_lens, kv_lens = [], []
    left = rows
    while left > 0:
        kind = int(torch.randint(0, 4, (1,), generator=cpu))
        if kind == 0:
            q = 1
        elif kind == 1:
            q = int(torch.randint(1, 17, (1,), generator=cpu))
        elif kind == 2:
            q = 2 * int(torch.randint(0, 64, (1,), generator=cpu)) + 1
        else:
            q = int(torch.randint(1, max(2, rows // 2 + 1), (1,), generator=cpu))
        q = min(q, left, max_tokens)
        kv = int(torch.randint(q, max_tokens + 1, (1,), generator=cpu))
        q_lens.append(q)
        kv_lens.append(kv)
        left -= q
    visible = []
    for q, kv in zip(q_lens, kv_lens):
        pos = torch.arange(kv - q, kv)
        visible.append(pos // BLOCK_SIZE + 1)
    return q_lens, kv_lens, torch.cat(visible).to(torch.int32)


def _check(compiled, form, score, visible, device, cu_seqlens=None, forced=(0, 1)):
    rows = score.shape[0]
    idx = torch.full((rows, TOPK), -2, dtype=torch.int32, device=device)
    length = torch.full((rows,), -2, dtype=torch.int32, device=device)
    if form == "rows":
        args = (score, visible, idx, length, rows)
    else:
        cu_q, cu_k, batch, max_q = cu_seqlens
        args = (score, cu_q, cu_k, idx, length, batch, max_q)
    args = tuple(cutlass.Int32(a) if isinstance(a, int) else a for a in args)
    _launch(compiled, args, device)
    exp_idx, exp_len = _expected_selection(score, visible, forced)
    assert torch.equal(length, exp_len)
    bad = (idx != exp_idx).any(dim=1).nonzero()
    assert bad.numel() == 0, (
        f"{bad.numel()} rows differ, first row {int(bad[0])} "
        f"visible {int(visible[bad[0]])}"
    )
    first = (idx.clone(), length.clone())
    _launch(compiled, args, device)
    assert torch.equal(idx, first[0]) and torch.equal(length, first[1])


def _row_rungs(sm_count: int) -> list[int]:
    """Launch row counts on both sides of each dispatch cutoff."""

    return sorted(
        {
            1,
            2,
            7,
            8,
            9,
            sm_count // 2,
            sm_count,
            sm_count + 1,
            2 * sm_count + 3,
            3 * sm_count,
            4 * sm_count + 1,
            6 * sm_count,
            8 * sm_count - 1,
            8 * sm_count + 5,
            12 * sm_count,
            40 * sm_count - 3,
            40 * sm_count + 7,
        }
    )


@pytest.mark.parametrize(
    "score_dtype", [torch.float32, torch.float16], ids=["fp32", "fp16"]
)
@pytest.mark.parametrize("tier", TIERS)
@pytest.mark.parametrize("config", ["staged", "radix"])
def test_indexer_topk_row_table(config, tier, score_dtype):
    """Flat rows with a visible-block table: every dispatch route of a tier."""

    device = _device()
    compiled = _compiled("rows", config, tier, score_dtype)
    gen = torch.Generator(device=device).manual_seed(tier + len(config))
    strides = TIER_STRIDES[tier]
    distributions = ("gaussian", "clustered", "gaussian", "constant")
    case = 0
    for rows in _row_rungs(_sm_count(device)):
        for stride in strides:
            if rows * stride > MAX_CASE_ELEMENTS:
                continue
            distribution = distributions[case % len(distributions)]
            if case % 3 == 2:
                _, _, visible = _causal_requests(rows, stride, gen)
                visible = visible.to(device)
            else:
                visible = _random_visible(rows, stride, gen, device)
            score = _surface(
                rows, stride, visible, score_dtype, distribution, gen, case % 2 == 1
            )
            _check(compiled, "rows", score, visible, device)
            case += 1
    if tier == TIERS[0]:
        # 64K flat rows of short and medium strides.
        for stride in (32, 256, 1024):
            rows = 65536
            visible = _random_visible(rows, stride, gen, device)
            score = _surface(rows, stride, visible, score_dtype, "clustered", gen, True)
            _check(compiled, "rows", score, visible, device)
    if config == "radix" and tier == TIERS[-1]:
        # Exercise the final threshold's shared-state read/write ordering
        # with many tied bins, including a change to the Found count.
        visible = torch.full((64,), 2048, dtype=torch.int32, device=device)
        score = _surface(64, 2048, visible, score_dtype, "low_bits", gen, True)
        _check(compiled, "rows", score, visible, device)


# Score-row stride of the 1M-token capacity (blocks).
CAPACITY_STRIDE = 65536


@pytest.mark.parametrize("tier", TIERS[:-1])
@pytest.mark.parametrize("config", ["staged", "radix"])
def test_indexer_topk_stride_above_tier(config, tier):
    """A tier below the score-row stride: rows of at most ``tier`` visible
    blocks on the capacity stride and, past the bulk cutoff, on twice the tier
    (the 32768-block tier: on the longest stride that keeps the case within
    ``MAX_CASE_ELEMENTS``)."""

    device = _device()
    compiled = _compiled("rows", config, tier, torch.float32)
    gen = torch.Generator(device=device).manual_seed(tier + 11)
    sm_count = _sm_count(device)
    launches = [
        (rows, CAPACITY_STRIDE)
        for rows in (
            1,
            8,
            sm_count,
            sm_count + 1,
            3 * sm_count + 1,
            4 * sm_count + 1,
            8 * sm_count + 5,
            12 * sm_count,
        )
    ]
    bulk_rows = 40 * sm_count + 7
    launches.append((bulk_rows, min(2 * tier, MAX_CASE_ELEMENTS // bulk_rows // 32 * 32)))
    for case, (rows, stride) in enumerate(launches):
        # Every launch runs: none is dropped for its size.
        assert tier < stride and rows * stride <= MAX_CASE_ELEMENTS
        visible = _random_visible(rows, tier, gen, device)
        distribution = ("gaussian", "clustered")[case % 2]
        score = _surface(
            rows, stride, visible, torch.float32, distribution, gen, case % 2 == 1
        )
        _check(compiled, "rows", score, visible, device)


_FORCED_CASES = [
    (config, tier, dtype, (1, 9))
    for config in ("staged", "radix")
    for tier in TIERS
    for dtype in (torch.float32, torch.float16)
] + [
    ("staged", 4096, torch.float32, (3, 1)),
    ("staged", 16384, torch.float32, (2, 40)),
    ("radix", 65536, torch.float32, (2, 40)),
    ("radix", 4096, torch.float16, (0, 9)),
]


@pytest.mark.parametrize(
    "config,tier,score_dtype,forced",
    _FORCED_CASES,
    ids=[f"{c}-{t}-{'fp32' if d == torch.float32 else 'fp16'}-i{f[0]}l{f[1]}" for c, t, d, f in _FORCED_CASES],
)
def test_indexer_topk_forced_blocks(config, tier, score_dtype, forced):
    """Forced init / local blocks (sentinel scores) on every dispatch route of a tier."""

    device = _device()
    compiled = _compiled("rows", config, tier, score_dtype, forced)
    gen = torch.Generator(device=device).manual_seed(tier + 3 * forced[1] + forced[0])
    strides = TIER_STRIDES[tier]
    distributions = ("gaussian", "clustered", "gaussian", "constant")
    case = 0
    for rows in _row_rungs(_sm_count(device)):
        for stride in strides[:: max(1, len(strides) // 4)]:
            if rows * stride > MAX_CASE_ELEMENTS // 2:
                continue
            distribution = distributions[case % len(distributions)]
            if case % 3 == 2:
                _, _, visible = _causal_requests(rows, stride, gen)
                visible = visible.to(device)
            else:
                visible = _random_visible(rows, stride, gen, device)
            score = _surface(
                rows, stride, visible, score_dtype, distribution, gen, case % 2 == 1, forced
            )
            _check(compiled, "rows", score, visible, device, forced=forced)
            case += 1


# Forced blocks that leave one ranked slot or none (init_blocks + local_blocks of
# 127 or 128), on the routes of the warp-per-row, staged, few-row and radix
# selectors.
_FEW_RANKED_CASES = [
    ("staged", 4096, torch.float32, (64, 64)),
    ("staged", 4096, torch.float32, (64, 63)),
    ("radix", 65536, torch.float32, (64, 64)),
    ("radix", 65536, torch.float32, (1, 126)),
    ("radix", 16384, torch.float16, (0, 128)),
]


@pytest.mark.parametrize(
    "config,tier,score_dtype,forced",
    _FEW_RANKED_CASES,
    ids=[f"{c}-{t}-{'fp32' if d == torch.float32 else 'fp16'}-i{f[0]}l{f[1]}" for c, t, d, f in _FEW_RANKED_CASES],
)
def test_indexer_topk_forced_blocks_fill_selection(config, tier, score_dtype, forced):
    """Forced blocks filling 127 or all 128 slots: rows rank one block or none
    (half of them just over 128 visible blocks, where most lanes of a row's
    warp see only forced blocks), from one row to past the warp-path cutoff."""

    device = _device()
    compiled = _compiled("rows", config, tier, score_dtype, forced)
    gen = torch.Generator(device=device).manual_seed(tier + 5 * forced[1] + forced[0])
    sm_count = _sm_count(device)
    stride = min(TIER_STRIDES[tier][-1], 32800)
    for case, rows in enumerate((1, 8, 2 * sm_count + 3, 16 * sm_count + 1, 40 * sm_count + 7)):
        if rows * stride > MAX_CASE_ELEMENTS // 2:
            continue
        near = torch.randint(129, 161, (rows,), generator=gen, device=device).to(torch.int32)
        visible = _random_visible(rows, stride, gen, device)
        visible = torch.where(torch.rand((rows,), generator=gen, device=device) < 0.5, near, visible)
        distribution = ("gaussian", "constant")[case % 2]
        score = _surface(rows, stride, visible, score_dtype, distribution, gen, case % 2 == 1, forced)
        _check(compiled, "rows", score, visible, device, forced=forced)


@pytest.mark.parametrize(
    "config,tier,score_dtype",
    [
        ("staged", 4096, torch.float32),
        ("radix", 8192, torch.float16),
        ("staged", 16384, torch.float32),
    ],
    ids=["staged-4096-fp32", "radix-8192-fp16", "staged-16384-fp32"],
)
def test_indexer_topk_cu_seqlens(config, tier, score_dtype):
    """Requests bounded by ``cu_seqlens``: odd, unit and long query lengths."""

    device = _device()
    compiled = _compiled("cu_seqlens", config, tier, score_dtype)
    gen = torch.Generator(device=device).manual_seed(tier + 7)
    strides = TIER_STRIDES[tier]
    for case, rows in enumerate((1, 3, 37, 301, 2049)):
        stride = strides[(3 * case) % len(strides)]
        q_lens, kv_lens, visible = _causal_requests(rows, stride, gen)
        visible = visible.to(device)
        cu_q = torch.tensor([0, *q_lens], dtype=torch.int32).cumsum(0)
        cu_k = torch.tensor([0, *kv_lens], dtype=torch.int32).cumsum(0)
        score = _surface(
            rows, stride, visible, score_dtype, "clustered", gen, case % 2 == 0
        )
        _check(
            compiled,
            "cu_seqlens",
            score,
            visible,
            device,
            (
                cu_q.to(torch.int32).to(device),
                cu_k.to(torch.int32).to(device),
                len(q_lens),
                max(q_lens),
            ),
        )


# bs=1 runner shapes outside the former even-q / 128-visible-block domain.
RUNNER_SHAPES = (
    (1, 17),
    (1, 2047),
    (3, 4096),
    (5, 2100),
    (7, 300),
    (15, 16),
    (9, 33000),
    (127, 4096),
)


def _q8kv4_runner(q_len, kv_len, device, gen):
    from inference.msa_v2.indexer.q8kv4 import InferenceIndexerRunner
    from tests.inference.msa_v2.indexer.q8kv4.test_indexer import (
        _build_q8kv4_inputs,
        _reference_topk_score,
    )

    q, k_packed, k_scale, q_ref, k_ref = _build_q8kv4_inputs(
        "clustered", q_len, kv_len, device, gen
    )
    runner = InferenceIndexerRunner(q_len, kv_len, device)
    idx, length = runner.run(q, k_packed, k_scale)
    _, reference = _reference_topk_score(q_ref, k_ref, q_len, kv_len, 128**-0.5)
    return runner, runner.workspace.topk_score, idx[0], length[0], reference


def test_indexer_runner_short_and_odd_rows():
    """bs=1 Q8KV4 runner on odd q_len and rows with fewer than 128 visible
    blocks: scores match the oracle and the selection is exact on them."""

    device = _device()
    gen = torch.Generator(device=device).manual_seed(5)
    for q_len, kv_len in RUNNER_SHAPES:
        blocks = (kv_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        runner, score, idx, length, reference = _q8kv4_runner(
            q_len, kv_len, device, gen
        )
        torch.cuda.synchronize(device)
        valid = torch.isfinite(reference)
        error = (score[:, :blocks] - reference).abs()
        assert bool((error[valid] <= 1e-4 + 1e-4 * reference[valid].abs()).all())
        visible = (kv_len - q_len + torch.arange(q_len, device=device)) // 16 + 1
        exp_idx, exp_len = _expected_selection(score[:, :blocks], visible)
        assert torch.equal(length, exp_len)
        assert torch.equal(idx, exp_idx)
        runner.close()
