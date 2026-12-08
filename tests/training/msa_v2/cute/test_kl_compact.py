"""Compact KI KL: FP32 window reduction, physical padding and shared centers."""

import pytest
import torch

from msa_v2 import kl
from msa_v2.kl import interface as api
from tests.training.msa_v2.cute.testing import launch_and_sync, cosine_similarity


def compact_case(
    device,
    shared=False,
    local_only=False,
    scale_factor=1.0,
    loss_coeff=1.0,
    ignore_local=False,
):
    torch.manual_seed(716)
    qlens = [1] if local_only else [3, 5]
    klens = [3] if local_only else ([32, 21] if shared else [19, 33])
    cq, ck = [0], [0]
    for qn, kn in zip(qlens, klens):
        cq.append(cq[-1] + qn)
        ck.append(ck[-1] + kn)
    # Root-contiguous shared windows; independent fragments have physical padding.
    cki = [0, 4] if local_only else ([0, 8, 16] if shared else [0, 8, 20])
    roots = [0] * len(qlens) if shared else list(range(len(qlens)))
    nq, nk, nc = cq[-1], ck[-1], cki[-1]
    q = torch.randn(nq, 128, 256, dtype=torch.bfloat16, device=device)
    k = torch.randn(nk, 1, 256, dtype=torch.bfloat16, device=device)
    qi = torch.randn(nq, 16, 128, dtype=torch.bfloat16, device=device)
    ki = torch.randn(nc, 1, 128, dtype=torch.bfloat16, device=device)
    topk = torch.full((1, nq, 128), -777, dtype=torch.int32, device=device)
    lengths = torch.zeros((1, nq), dtype=torch.int32, device=device)
    lse = torch.empty(nq, 128, device=device)
    lsei = torch.empty(nq, 16, device=device)
    dqi, dki = (
        torch.zeros_like(qi, dtype=torch.float32),
        torch.zeros_like(ki, dtype=torch.float32),
    )
    st, si = 256**-0.5 * scale_factor, 128**-0.5 / scale_factor
    for b, qn in enumerate(qlens):
        kb, ke, cb = ck[roots[b]], ck[b + 1], cki[roots[b]]
        for row in range(cq[b], cq[b + 1]):
            visible = ke - kb - qn + row - cq[b] + 1
            local = (visible - 1) // 16
            blocks = list(reversed(range(local))) + [local]
            topk[0, row, : len(blocks)] = torch.tensor(
                blocks, dtype=torch.int32, device=device
            )
            lengths[0, row] = len(blocks)
            end = local * 16 if ignore_local else visible
            if end == 0:
                lse[row].fill_(-torch.inf)
                lsei[row].fill_(-torch.inf)
                continue
            centers = torch.arange(end, device=device) // 4 + cb
            expanded = ki[centers, 0].float()
            teacher = q[row].float() @ k[kb : kb + end, 0].float().T * st
            student = qi[row].float() @ expanded.T * si
            lse[row] = teacher.logsumexp(-1)
            lsei[row] = student.logsumexp(-1)
            delta = student.softmax(-1) - teacher.softmax(-1).reshape(16, 8, end).mean(
                1
            )
            dqi[row] = delta @ expanded * (si * loss_coeff / nq)
            # Accumulate full-FP32 per-token deltas onto each 4-token center.
            token_grad = delta.T @ qi[row].float() * (si * loss_coeff / nq)
            dki[:, 0].index_add_(0, centers, token_grad)
    args = (q, k, lse, qi, ki, lsei, topk, lengths)
    kwargs = dict(
        cu_seqlens_q=torch.tensor(cq, dtype=torch.int32, device=device),
        cu_seqlens_kv=torch.tensor(ck, dtype=torch.int32, device=device),
        cu_seqlens_ki=torch.tensor(cki, dtype=torch.int32, device=device),
        fragment_indices=torch.tensor(roots, dtype=torch.int32, device=device)
        if shared
        else None,
        sm_scale=st,
        sm_scale_i=si,
        loss_coeff=loss_coeff,
        ignore_local_block=ignore_local,
    )
    return args, kwargs, (dqi, dki)


@pytest.mark.parametrize(
    "method,deterministic",
    [("2-k", False), ("1-k", False), ("1-k", True), ("2-k", True)],
)
@pytest.mark.parametrize(
    "shared,local_only", [(False, False), (True, False), (False, True)]
)
@pytest.mark.parametrize("ignore_local", [False, True])
@pytest.mark.parametrize("scale_factor,loss_coeff", [(1.0, 1.0), (0.7, -0.3)])
@torch.inference_mode()
def test_compact_kl_contract(
    cuda_device,
    shared,
    local_only,
    ignore_local,
    scale_factor,
    loss_coeff,
    method,
    deterministic,
):
    args, kwargs, expected = compact_case(
        cuda_device, shared, local_only, scale_factor, loss_coeff, ignore_local
    )
    kwargs.update(method=method, deterministic=deterministic)
    actual = launch_and_sync("compact-kl", lambda: kl.backward(*args, **kwargs))
    for got, ref in zip(actual, expected):
        assert got.shape == ref.shape and got.dtype == torch.float32
        assert torch.isfinite(got).all()
        torch.testing.assert_close(got, ref, atol=2e-5, rtol=2e-3)
        if local_only and not ignore_local:
            # A single center covers every visible token, so softmax probabilities are
            # invariant to qi/ki and the exact gradient is identically zero (up to ~1e-7).
            assert got.abs().max().item() < 1e-6
        elif torch.count_nonzero(ref):
            assert cosine_similarity(got, ref) >= 0.99999
    if deterministic:
        for _ in range(10):
            repeat = launch_and_sync(
                "compact-kl-repeat", lambda: kl.backward(*args, **kwargs)
            )
            for first, again in zip(actual, repeat):
                assert torch.equal(first.view(torch.int32), again.view(torch.int32))


@pytest.mark.parametrize(
    "method,deterministic", [("2-k", False), ("1-k", True), ("2-k", True)]
)
@torch.inference_mode()
def test_compact_kl_graph_and_cache(cuda_device, method, deterministic):
    args, kwargs, expected = compact_case(cuda_device, shared=True, ignore_local=True)
    kwargs.update(method=method, deterministic=deterministic)
    launch_and_sync("compact-kl-prime", lambda: kl.backward(*args, **kwargs))
    if method == "1-k":
        from msa_v2.kl.compact_fused import _COMPACT_COMPILE_CACHE as cache
    else:
        from msa_v2.kl.compact_two_stage import _COMPACT_COMPILE_CACHE as cache
    assert cache, "The selected compact KL implementation must populate its cache"
    keys = set(cache)
    other_args, other_kwargs, _ = compact_case(
        cuda_device, shared=True, local_only=True, ignore_local=True
    )
    other_kwargs.update(method=method, deterministic=deterministic)
    launch_and_sync(
        "compact-kl-cache", lambda: kl.backward(*other_args, **other_kwargs)
    )
    assert set(cache) == keys
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch_and_sync("compact-kl-stream", lambda: kl.backward(*args, **kwargs))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = kl.backward(*args, **kwargs)
    saved = args[-1].clone()
    args[-1].zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert all(torch.count_nonzero(t) == 0 for t in actual)
    args[-1].copy_(saved)
    graph.replay()
    torch.cuda.synchronize()
    for got, ref in zip(actual, expected):
        torch.testing.assert_close(got, ref, atol=2e-5, rtol=2e-3)


@torch.inference_mode()
def test_compact_kl_metadata_validation(cuda_device):
    args, kwargs, _ = compact_case(cuda_device)
    for bad in (kwargs["cu_seqlens_ki"].long(), kwargs["cu_seqlens_ki"][:-1]):
        with pytest.raises((ValueError, TypeError), match="cu_seqlens_ki"):
            kl.backward(*args, **dict(kwargs, cu_seqlens_ki=bad))


@pytest.mark.parametrize("half", [False, True])
@pytest.mark.parametrize("ignore_local", [False, True])
@pytest.mark.parametrize("shared", [False, True])
@torch.inference_mode()
def test_compact_indexer_kl_integration(cuda_device, half, ignore_local, shared):
    from msa_v2 import indexer

    args, kwargs, _ = compact_case(
        cuda_device, shared=shared, ignore_local=ignore_local
    )
    q, k, lse, qi, ki, _, _, _ = args
    cq = kwargs["cu_seqlens_q"].tolist()
    ck = kwargs["cu_seqlens_kv"].tolist()
    cki = kwargs["cu_seqlens_ki"].tolist()
    roots = [0, 0] if shared else [0, 1]
    maxk = max(ck[b + 1] - ck[root] for b, root in enumerate(roots))
    selected = launch_and_sync(
        "compact-indexer-for-kl",
        lambda: indexer.forward(
            qi,
            ki,
            cu_seqlens_q=kwargs["cu_seqlens_q"],
            cu_seqlens_kv=kwargs["cu_seqlens_kv"],
            cu_seqlens_ki=kwargs["cu_seqlens_ki"],
            fragment_indices=kwargs["fragment_indices"],
            max_seqlen_q=5,
            max_seqlen_kv=maxk,
            sm_scale=kwargs["sm_scale_i"],
            use_fp16_score=half,
            ignore_local_block=ignore_local,
            deterministic=True,
        ),
    )
    ids, lengths, lsei, _ = selected
    expected = [
        torch.zeros_like(qi, dtype=torch.float32),
        torch.zeros_like(ki, dtype=torch.float32),
    ]
    for b, root in enumerate(roots):
        for row in range(cq[b], cq[b + 1]):
            visible = ck[b + 1] - ck[root] - (cq[b + 1] - cq[b]) + row - cq[b] + 1
            blocks = ids[0, row, : int(lengths[0, row])].long()
            if ignore_local:
                blocks = blocks[blocks != (visible - 1) // 16]
            tokens = (
                blocks[:, None] * 16 + torch.arange(16, device=cuda_device)
            ).flatten()
            tokens = tokens[tokens < visible]
            if not tokens.numel():
                continue
            centers = cki[root] + tokens // 4
            teacher = (
                q[row].float() @ k[ck[root] + tokens, 0].float().T * kwargs["sm_scale"]
            )
            student = qi[row].float() @ ki[centers, 0].float().T * kwargs["sm_scale_i"]
            tp = torch.exp(teacher - lse[row, :, None]).reshape(16, 8, -1).mean(1)
            sp = torch.exp(student - lsei[row, :, None])
            delta = sp - tp
            scale = kwargs["sm_scale_i"] / q.shape[0]
            expected[0][row] = delta @ ki[centers, 0].float() * scale
            expected[1][:, 0].index_add_(0, centers, delta.T @ qi[row].float() * scale)
    actual = launch_and_sync(
        "compact-indexer-kl",
        lambda: kl.backward(
            q,
            k,
            lse,
            qi,
            ki,
            lsei,
            ids,
            lengths,
            **kwargs,
        ),
    )
    for got, ref in zip(actual, expected):
        torch.testing.assert_close(got, ref, atol=2e-5, rtol=2e-3)
        assert cosine_similarity(got, ref) >= 0.99999


@pytest.mark.parametrize(
    "method,deterministic", [("2-k", False), ("1-k", True), ("2-k", True)]
)
@torch.inference_mode()
def test_compact_kl_full_grid_concurrent_graphs(cuda_device, method, deterministic):
    # Each graph fills the persistent grid. Small-query concurrency alone cannot
    # exercise the residency requirement of the in-kernel CSR grid barriers.
    nq = torch.cuda.get_device_properties(cuda_device).multi_processor_count * 2
    nk = nq + 32
    nc = (nk + 3) // 4 + 4
    cases = []
    for seed in (871, 872):
        torch.manual_seed(seed)
        q = torch.randn(nq, 128, 256, device=cuda_device, dtype=torch.bfloat16)
        k = torch.randn(nk, 1, 256, device=cuda_device, dtype=torch.bfloat16)
        qi = torch.randn(nq, 16, 128, device=cuda_device, dtype=torch.bfloat16)
        ki = torch.randn(nc, 1, 128, device=cuda_device, dtype=torch.bfloat16)
        tk = torch.full((1, nq, 128), -777, device=cuda_device, dtype=torch.int32)
        tk[0, :, 0] = 0
        tk[0, :, 1] = (32 + torch.arange(nq, device=cuda_device)) // 16
        length = torch.full((1, nq), 2, device=cuda_device, dtype=torch.int32)
        centers = torch.arange(16, device=cuda_device) // 4
        teacher = q.float() @ k[:16, 0].float().T * (256**-0.5)
        student = qi.float() @ ki[centers, 0].float().T * (128**-0.5)
        lse, lsei = teacher.logsumexp(-1), student.logsumexp(-1)
        delta = student.softmax(-1) - teacher.softmax(-1).reshape(nq, 16, 8, 16).mean(2)
        scale = 128**-0.5 / nq
        want_q = delta @ ki[centers, 0].float() * scale
        want_k = torch.zeros_like(ki, dtype=torch.float32)
        token_grad = torch.einsum("nht,nhd->td", delta, qi.float()) * scale
        want_k[:, 0].index_add_(0, centers, token_grad)
        # TopK metadata may be contiguous without vector alignment: only scalar
        # INT32 loads are required by this interface.
        shifted = torch.empty(tk.numel() + 1, device=cuda_device, dtype=torch.int32)[
            1:
        ].view_as(tk)
        shifted.copy_(tk)
        args = (q, k, lse, qi, ki, lsei, shifted, length)
        kw = dict(
            cu_seqlens_q=torch.tensor([0, nq], device=cuda_device, dtype=torch.int32),
            cu_seqlens_kv=torch.tensor([0, nk], device=cuda_device, dtype=torch.int32),
            cu_seqlens_ki=torch.tensor([0, nc], device=cuda_device, dtype=torch.int32),
            ignore_local_block=True,
            method=method,
            deterministic=deterministic,
        )
        cases.append((args, kw, (want_q, want_k)))
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    graphs = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
    outputs = []
    for stream, graph, (args, kw, _) in zip(streams, graphs, cases):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            launch_and_sync("compact-full-grid-prime", lambda: kl.backward(*args, **kw))
        with torch.cuda.graph(graph, stream=stream):
            outputs.append(kl.backward(*args, **kw))

    def replay_both():
        for _ in range(10):
            for stream, graph in zip(streams, graphs):
                with torch.cuda.stream(stream):
                    graph.replay()

    launch_and_sync("compact-full-grid-concurrent-replay", replay_both)
    for got_pair, (_, _, wanted) in zip(outputs, cases):
        for got, want in zip(got_pair, wanted):
            torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-3)


@pytest.mark.parametrize("query_count", [1, 31, 32, 4096, 32768, 1000000])
@pytest.mark.parametrize("center_count", [1, 131071, 1048577, 16777216])
def test_deterministic_workspace_bound(query_count, center_count):
    from msa_v2.kl.compact_fused import workspace_layout
    from msa_v2.kl.compact_two_stage import workspace_plan

    chunk, groups, words = workspace_layout(query_count, center_count)
    allocations = (
        chunk * 32,
        chunk * 128 * 4 * 128 * 4,
        groups * words * 4,
        chunk * 1024 * 4,  # Per-query hash table; live with metadata/partials/bits.
    )
    rounded = sum((size + 511) // 512 * 512 for size in allocations)
    assert 1 <= chunk <= query_count and groups > 0
    assert rounded < 2_000_000_000
    for sm_count in (132, 148, 152):
        for tokens in (16, 1048576, 16777216):
            tile, rows, used = workspace_plan(
                query_count, center_count, sm_count, tokens
            )
            assert 1 <= tile <= query_count and 1 <= rows <= center_count
            assert used + 14 * 511 < 2_000_000_000


@pytest.mark.parametrize("boundary", ["query_chunk", "center_band"])
@torch.inference_mode()
def test_compact_kl_deterministic_workspace_boundaries(cuda_device, boundary):
    """Exercise real chunk boundaries, without changing the workspace budget."""
    if boundary == "center_band":
        from msa_v2.kl.compact_two_stage import CSR_BAND_ROWS

        args, kwargs, expected = compact_case(cuda_device)
        base = CSR_BAND_ROWS - 2
        nc = base + 12
        expanded_ki = torch.empty(
            (nc, 1, 128), dtype=torch.bfloat16, device=cuda_device
        )
        expanded_ki[:8].copy_(args[4][:8])
        expanded_ki[base:].copy_(args[4][8:])
        expected_ki = torch.zeros_like(expanded_ki, dtype=torch.float32)
        expected_ki[:8].copy_(expected[1][:8])
        expected_ki[base:].copy_(expected[1][8:])
        args = (*args[:4], expanded_ki, *args[5:])
        kwargs["cu_seqlens_ki"] = torch.tensor(
            [0, base, nc], device=cuda_device, dtype=torch.int32
        )
        expected = (expected[0], expected_ki)
    else:
        nq, period = 32768, 8
        nk = nq + 32
        nc = (nk + 3) // 4
        torch.manual_seed(624)
        q0 = torch.randn(period, 128, 256, device=cuda_device, dtype=torch.bfloat16)
        qi0 = torch.randn(period, 16, 128, device=cuda_device, dtype=torch.bfloat16)
        k = torch.randn(nk, 1, 256, device=cuda_device, dtype=torch.bfloat16)
        ki = torch.randn(nc, 1, 128, device=cuda_device, dtype=torch.bfloat16)
        centers = torch.arange(16, device=cuda_device) // 4
        teacher = q0.float() @ k[:16, 0].float().T * (256**-0.5)
        student = qi0.float() @ ki[centers, 0].float().T * (128**-0.5)
        delta = student.softmax(-1) - teacher.softmax(-1).reshape(
            period, 16, 8, 16
        ).mean(2)
        expected_q = (delta @ ki[centers, 0].float() * (128**-0.5 / nq)).repeat(
            nq // period, 1, 1
        )
        expected_k = torch.zeros_like(ki, dtype=torch.float32)
        token_grad = torch.einsum("nht,nhd->td", delta, qi0.float()) * (
            128**-0.5 / period
        )
        expected_k[:, 0].index_add_(0, centers, token_grad)
        topk = torch.full((1, nq, 128), -777, dtype=torch.int32, device=cuda_device)
        topk[0, :, 0] = 0
        topk[0, :, 1] = (32 + torch.arange(nq, device=cuda_device)) // 16
        lengths = torch.full((1, nq), 2, dtype=torch.int32, device=cuda_device)
        args = (
            q0.repeat(nq // period, 1, 1),
            k,
            teacher.logsumexp(-1).repeat(nq // period, 1),
            qi0.repeat(nq // period, 1, 1),
            ki,
            student.logsumexp(-1).repeat(nq // period, 1),
            topk,
            lengths,
        )
        kwargs = dict(
            cu_seqlens_q=torch.tensor([0, nq], dtype=torch.int32, device=cuda_device),
            cu_seqlens_kv=torch.tensor([0, nk], dtype=torch.int32, device=cuda_device),
            cu_seqlens_ki=torch.tensor([0, nc], dtype=torch.int32, device=cuda_device),
            ignore_local_block=True,
        )
        expected = (expected_q, expected_k)

    from msa_v2.kl.compact_two_stage import workspace_plan

    tile, rows, _ = workspace_plan(
        args[0].shape[0],
        args[4].shape[0],
        torch.cuda.get_device_properties(cuda_device).multi_processor_count,
        args[1].shape[0],
    )
    assert (
        (tile < args[0].shape[0])
        if boundary == "query_chunk"
        else (rows < args[4].shape[0])
    )
    out = tuple(torch.empty_like(t) for t in expected)
    cu_q = kwargs.pop("cu_seqlens_q")
    cu_k = kwargs.pop("cu_seqlens_kv")

    def call():
        return api.sparse_kl_bwd_cute_out(
            *args, cu_q, cu_k, *out, method="2-k", deterministic=True, **kwargs
        )

    launch_and_sync("compact-deterministic-boundary-prime", call)
    for got, want in zip(out, expected):
        torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-3)
    first = tuple(t.clone() for t in out)
    for _ in range(10):
        before = torch.cuda.memory_allocated(cuda_device)
        torch.cuda.reset_peak_memory_stats(cuda_device)
        launch_and_sync("compact-deterministic-boundary-repeat", call)
        assert torch.cuda.max_memory_allocated(cuda_device) - before <= 1_000_000_000
        for got, want in zip(out, first):
            assert torch.equal(got.view(torch.int32), want.view(torch.int32))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    for _ in range(10):
        launch_and_sync("compact-deterministic-boundary-replay", graph.replay)
        for got, want in zip(out, first):
            assert torch.equal(got.view(torch.int32), want.view(torch.int32))


@pytest.mark.parametrize(
    "method,deterministic",
    [("2-k", False), ("2-k", True), ("1-k", False), ("1-k", True)],
)
@torch.inference_mode()
def test_compact_kl_preserves_cancelling_window_deltas(
    cuda_device, method, deterministic
):
    """Opposing token deltas inside a 4-token center must sum in FP32 before BF16 hi/lo split."""
    torch.manual_seed(2026)
    nq, nk, nc = 1, 16, 4
    sm_scale = 256**-0.5
    sm_scale_i = 128**-0.5

    # Construct orthogonal BF16 qi and ki so student scores are identically 0 (sp = 1/16 = 0.0625),
    # while both qi and ki have O(1) norms to carry non-trivial dQI and dKI gradients.
    qi = torch.zeros(nq, 16, 128, dtype=torch.bfloat16, device=cuda_device)
    ki = torch.zeros(nc, 1, 128, dtype=torch.bfloat16, device=cuda_device)
    qi[:, :, :64] = torch.randn(nq, 16, 64, dtype=torch.bfloat16, device=cuda_device)
    ki[:, :, 64:] = torch.randn(nc, 1, 64, dtype=torch.bfloat16, device=cuda_device)

    # Construct BF16 q and k across two columns so each 4-token window has a spiky token 0
    # (|delta| ~ 0.14) and three low tokens whose 4-token sum cancels to +/- (2e-4 .. 4e-4).
    q = torch.zeros(nq, 128, 256, dtype=torch.bfloat16, device=cuda_device)
    k = torch.zeros(nk, 1, 256, dtype=torch.bfloat16, device=cuda_device)
    q[0, :, 0] = 16.0
    q[0, :, 1] = 16.0
    k[[0, 4, 8, 12], 0, 0] = 2.5
    k[[0, 4, 8, 12], 0, 1] = torch.tensor(
        [0.001, -0.001, 0.002, -0.002], dtype=torch.bfloat16, device=cuda_device
    )

    centers = torch.arange(nk, device=cuda_device) // 4
    # Use FP64 matmul for the reference logits so CUDA TF32 does not truncate 40.0 + 0.016.
    teacher = (q[0].double() @ k[:, 0].double().T * sm_scale).float()
    student = (qi[0].double() @ ki[centers, 0].double().T * sm_scale_i).float()
    lse = teacher.logsumexp(-1, keepdim=False).unsqueeze(0)
    lsei = student.logsumexp(-1, keepdim=False).unsqueeze(0)

    delta_fp32 = student.softmax(-1) - teacher.softmax(-1).reshape(16, 8, nk).mean(1)
    # Sanity-check that individual token deltas are O(0.14) while their 4-token center sums
    # cancel down to O(2e-4), where pre-reduction BF16 rounding suffers >30% error.
    center_sums = delta_fp32.reshape(16, 4, 4).sum(-1)
    assert delta_fp32.abs().max().item() > 0.10
    assert 5e-5 < center_sums.abs().max().item() < 5e-4

    ref_dqi = (delta_fp32.double() @ ki[centers, 0].double() * sm_scale_i).float().unsqueeze(0)
    ref_dki = torch.zeros_like(ki, dtype=torch.float32)
    ref_dki[:, 0].index_add_(
        0, centers, (delta_fp32.double().T @ qi[0].double() * sm_scale_i).float()
    )

    topk = torch.full((1, nq, 128), -1, dtype=torch.int32, device=cuda_device)
    topk[0, 0, 0] = 0
    lengths = torch.ones((1, nq), dtype=torch.int32, device=cuda_device)
    cu_q = torch.tensor([0, nq], dtype=torch.int32, device=cuda_device)
    cu_k = torch.tensor([0, nk], dtype=torch.int32, device=cuda_device)
    cu_ki = torch.tensor([0, nc], dtype=torch.int32, device=cuda_device)

    got_dqi, got_dki = launch_and_sync(
        "compact-kl-cancelling-window",
        lambda: kl.backward(
            q,
            k,
            lse,
            qi,
            ki,
            lsei,
            topk,
            lengths,
            cu_seqlens_q=cu_q,
            cu_seqlens_kv=cu_k,
            cu_seqlens_ki=cu_ki,
            sm_scale=sm_scale,
            sm_scale_i=sm_scale_i,
            ignore_local_block=False,
            method=method,
            deterministic=deterministic,
        ),
    )
    torch.testing.assert_close(got_dqi, ref_dqi, atol=2e-6, rtol=2e-3)
    torch.testing.assert_close(got_dki, ref_dki, atol=2e-6, rtol=2e-3)
    assert cosine_similarity(got_dqi, ref_dqi) >= 0.99999
    assert cosine_similarity(got_dki, ref_dki) >= 0.99999
