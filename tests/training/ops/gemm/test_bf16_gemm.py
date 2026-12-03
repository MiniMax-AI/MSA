"""BF16 dgrad and wgrad: full-output accuracy against float64 references on the training-step shapes and irregular
shapes, with and without die-striped placement."""

from __future__ import annotations

import pytest
import torch

from ops.common import locality
from ops.gemm import DieAwareGemm
from tests.training.ops.gemm.reference import (
    BF16,
    FP32,
    assert_bf16_close,
    assert_fp32_close,
    matmul_ref,
    rand_bf16,
)

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("bounded_test")]

# (T, N_out, K_in): the linear layers of a decoder layer at 12288 tokens and two expert row counts
WORKLOAD = [(12288, 33024, 7168), (12288, 7168, 24576), (12288, 10240, 7168), (12288, 7168, 5120),
            (12288, 2048, 7168), (12288, 128, 7168), (6912, 10240, 7168), (7296, 7168, 5120)]
SMOKE_WORKLOAD = [(12288, 7168, 5120), (12288, 128, 7168)]
# tiny T, T around a tile, K (N_out) tails, N (K_in) multiples of 8 that are not multiples of 64, long-K tails
IRREGULAR = [(1, 8, 8), (63, 72, 136), (64, 128, 8), (65, 1000, 520), (255, 8, 1032), (256, 4096, 136),
             (257, 1000, 2056), (1000, 1, 8), (3000, 1000, 2056), (300, 9000, 264), (4096, 16384, 512)]
SMOKE_IRREGULAR = [(1, 8, 8), (257, 1000, 2056)]


@pytest.fixture(scope="module")
def gemm(cuda_device):
    return DieAwareGemm(cuda_device)


def _shapes(ops_suite, full, smoke):
    return full if ops_suite == "full" else smoke


def _check_dgrad(gemm, timed_run, W, dY, label):
    T, k_in = dY.shape[0], W.shape[1]
    out = torch.full((T, k_in), float("nan"), dtype=BF16, device=W.device)  # every element must be written
    timed_run(f"dgrad {label}", lambda: gemm.dgrad(W, dY, out))
    ref, mag = matmul_ref(dY, W)
    assert_bf16_close(out, ref, mag, f"dgrad {label}")


def _check_wgrad(gemm, timed_run, x, dY, label, accumulate):
    n_out, k_in = dY.shape[1], x.shape[1]
    gen = torch.Generator(device=x.device)
    gen.manual_seed(7)
    main0 = torch.randn(n_out, k_in, device=x.device, generator=gen) if accumulate else None
    main = main0.clone() if accumulate else torch.full((n_out, k_in), float("nan"), dtype=FP32, device=x.device)
    timed_run(f"wgrad {label}", lambda: gemm.wgrad(x, dY, main, accumulate=accumulate))
    ref, mag = matmul_ref(dY.t(), x)
    if accumulate:
        ref += main0.double()
        mag += main0.double().abs()
    assert_fp32_close(main, ref, mag, f"wgrad {label}")


def test_dgrad_wgrad_workload_shapes(gemm, cuda_device, ops_suite, timed_run) -> None:
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(1)
    for T, n_out, k_in in _shapes(ops_suite, WORKLOAD, SMOKE_WORKLOAD):
        W, dY, x = rand_bf16(gen, n_out, k_in, 0.05, cuda_device), rand_bf16(gen, T, n_out, 0.5, cuda_device), \
            rand_bf16(gen, T, k_in, 1.0, cuda_device)
        _check_dgrad(gemm, timed_run, W, dY, f"{T}x{n_out}x{k_in}")
        _check_wgrad(gemm, timed_run, x, dY, f"{T}x{n_out}x{k_in}", accumulate=True)


@pytest.mark.parametrize("accumulate", [True, False])
def test_dgrad_wgrad_irregular_shapes(gemm, cuda_device, ops_suite, timed_run, accumulate) -> None:
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(2)
    for T, n_out, k_in in _shapes(ops_suite, IRREGULAR, SMOKE_IRREGULAR):
        scale = 10.0 ** ((T + n_out) % 5 - 2)  # magnitudes from 1e-2 to 1e2
        W, dY, x = rand_bf16(gen, n_out, k_in, scale, cuda_device), rand_bf16(gen, T, n_out, 1.0, cuda_device), \
            rand_bf16(gen, T, k_in, scale, cuda_device)
        if accumulate:
            _check_dgrad(gemm, timed_run, W, dY, f"{T}x{n_out}x{k_in}")
        _check_wgrad(gemm, timed_run, x, dY, f"{T}x{n_out}x{k_in}", accumulate=accumulate)


def test_accuracy_check_detects_one_missing_k_tile(gemm, cuda_device) -> None:
    """The full-output check is tight enough to reject a result that misses one 64-term k-tile of a long sum."""
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(6)
    W, dY = rand_bf16(gen, 7168, 512, 0.05, cuda_device), rand_bf16(gen, 1024, 7168, 0.5, cuda_device)
    out = gemm.dgrad(W, dY, torch.empty(1024, 512, dtype=BF16, device=cuda_device))
    ref, mag = matmul_ref(dY, W)
    assert_bf16_close(out, ref, mag, "dgrad 1024x7168x512")
    tile = slice(4096, 4160)
    partial, _ = matmul_ref(dY[:, tile], W[tile])
    with pytest.raises(AssertionError):
        assert_bf16_close(out, ref - partial, mag, "dgrad without one k-tile")


def test_strided_rows_and_row_slices(gemm, cuda_device, timed_run) -> None:
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(3)
    big_dy = rand_bf16(gen, 2000, 1032, 0.5, cuda_device)
    big_w = rand_bf16(gen, 1000, 2048, 0.05, cuda_device)
    big_x = rand_bf16(gen, 2000, 2056, 1.0, cuda_device)
    dY, W, x = big_dy[100:1700, 8:1008], big_w[:, 16:536], big_x[100:1700, 8:528]
    _check_dgrad(gemm, timed_run, W, dY, "strided")
    _check_wgrad(gemm, timed_run, x, dY, "strided", accumulate=True)


def test_zero_tokens_and_zero_inputs(gemm, cuda_device, timed_run) -> None:
    W = torch.randn(256, 512, device=cuda_device).to(BF16)
    dY = torch.empty(0, 256, dtype=BF16, device=cuda_device)
    x = torch.empty(0, 512, dtype=BF16, device=cuda_device)
    out = torch.empty(0, 512, dtype=BF16, device=cuda_device)
    assert gemm.dgrad(W, dY, out) is out
    main = torch.ones(256, 512, device=cuda_device)
    gemm.wgrad(x, dY, main)
    assert bool((main == 1).all())
    gemm.wgrad(x, dY, main, accumulate=False)
    assert bool((main == 0).all())
    dY = torch.zeros(777, 256, dtype=BF16, device=cuda_device)
    out = torch.full((777, 512), 3.0, dtype=BF16, device=cuda_device)
    timed_run("dgrad zeros", lambda: gemm.dgrad(W, dY, out))
    assert bool((out == 0).all())


def test_non_finite_inputs_propagate(gemm, cuda_device, timed_run) -> None:
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(4)
    W = rand_bf16(gen, 512, 1024, 0.05, cuda_device)
    dY = rand_bf16(gen, 600, 512, 0.5, cuda_device)
    dY[5, 7] = float("nan")
    dY[300, 9] = float("inf")
    out = torch.zeros(600, 1024, dtype=BF16, device=cuda_device)
    timed_run("dgrad non-finite", lambda: gemm.dgrad(W, dY, out))
    expected = dY.float() @ W.float()
    got = out.float()
    assert bool((torch.isnan(got) == torch.isnan(expected)).all())
    assert bool((torch.isinf(got) == torch.isinf(expected)).all())
    inf = torch.isinf(expected)
    assert bool(inf[300].any()) and bool((torch.sign(got[inf]) == torch.sign(expected[inf])).all())
    assert bool(torch.isfinite(got[0]).all()) and bool(torch.isnan(got[5]).all())


def test_die_striped_placement(gemm, domain_device, ops_suite, timed_run) -> None:
    """Operands in die-striped memory (the plans then divide the tiles between the dies), and the same operands
    through an object with an all-zero SM table (no domain preference): same contract."""
    no_domains = DieAwareGemm(domain_device, sm_table=torch.zeros(256, dtype=torch.int32, device=domain_device))
    pool = locality.DieStripedPool(domain_device)
    gen = torch.Generator(device=domain_device)
    gen.manual_seed(5)
    shapes = [(12288, 10240, 7168), (3000, 1000, 2056), (500, 72, 8)] if ops_suite == "full" else [(3000, 1000, 2056)]
    for T, n_out, k_in in shapes:
        with pool:
            W = rand_bf16(gen, n_out, k_in, 0.05, domain_device)
            dY = rand_bf16(gen, T, n_out, 0.5, domain_device)
            x = rand_bf16(gen, T, k_in, 1.0, domain_device)
        assert locality.stripe_info(dY) is not None
        for g, variant in ((gemm, "striped"), (no_domains, "striped without domains")):
            _check_dgrad(g, timed_run, W, dY, f"{variant} {T}x{n_out}x{k_in}")
            _check_wgrad(g, timed_run, x, dY, f"{variant} {T}x{n_out}x{k_in}", accumulate=True)


def test_cpp_planner_matches_python_planner(cuda_device, monkeypatch) -> None:
    """The C++ BF16 planner produces the exact same plan array, kernel items and K-split scratch size as the Python
    reference planner across placements, SM splits and wgrad ownership rules."""
    import random
    import numpy as np
    from ops.gemm import jit
    from ops.gemm.gemm_sm100 import KIND_DGRAD, KIND_WGRAD, META_CLUSTER_LAUNCH_CONTROL, Bf16GemmPlanner, anchor_order

    ext = jit.load_extension(cuda_device)
    planner = Bf16GemmPlanner(ext, cuda_device, torch.zeros(256, dtype=torch.int32, device=cuda_device), 0, 8)
    placements: dict[int, locality.StripeInfo] = {}
    monkeypatch.setattr(locality, "stripe_info", lambda t: placements.get(t.data_ptr()))
    bf = torch.empty(1 << 26, dtype=BF16, device=cuda_device)
    f32 = torch.empty(1 << 25, dtype=FP32, device=cuda_device)
    rng = random.Random(1234)

    def make_anchor(buf, rows, cols, elem_bytes, used):
        stride = cols if rng.random() < 0.75 else cols + 8 * rng.randint(1, 16)
        max_off = buf.numel() - ((rows - 1) * stride + cols)
        off = rng.randrange(0, max(1, max_off), 8) if max_off > 0 else 0
        while off in used:
            off += 8
        used.add(off)
        t = torch.as_strided(buf, (rows, cols), (stride, 1), off)
        if rng.random() < 0.85:
            stripe = rng.choice((10 << 20, 8 << 20, 2 << 20))
            base = t.data_ptr() - rng.randrange(0, 4 * stripe, 16)
            start = rng.randint(0, 1)
            placements[t.data_ptr()] = locality.StripeInfo(base, stripe, start)
            vec = [1, t.data_ptr(), rows, stride * elem_bytes, base, stripe, start]
        else:
            vec = [0, t.data_ptr(), rows, stride * elem_bytes, 0, 0, 0]
        return t, vec

    for _ in range(250):
        placements.clear()
        kind = rng.choice((KIND_DGRAD, KIND_WGRAD))
        T = rng.choice([rng.randint(1, 600), rng.randint(600, 16384), 1024, 1536, 2048, 4096, 5461, 8192, 12288, 16384])
        n_out = rng.choice([rng.randint(1, 200) * 8, 1536, 2048, 3072, 5120, 7168, 10240, 24576])
        k_in = rng.choice([rng.randint(1, 200) * 8, 512, 1536, 2048, 5120, 7168])
        if T * max(n_out, k_in) > (1 << 25) or n_out * k_in > (1 << 24):
            continue
        n1 = rng.choice([0, 70, 74])
        planner.n1 = n1
        ownership = rng.choice([0, 1, 2]) if kind == KIND_WGRAD else 0
        deterministic = rng.choice([False, True]) if kind == KIND_WGRAD else False
        planner.wgrad_ownership = ownership
        planner.deterministic = deterministic
        used: set[int] = set()
        if kind == KIND_DGRAD:
            A, va = make_anchor(bf, T, n_out, 2, used)
            C, vc = make_anchor(bf, T, k_in, 2, used)
            anchors = anchor_order([("A", A), ("C", C)])
            M, N, K, cpp_anchors, cpp_c, c_anchor = T, k_in, n_out, [va, vc], [], None
        else:
            A, va = make_anchor(bf, T, n_out, 2, used)
            B, vb = make_anchor(bf, T, k_in, 2, used)
            MG, vm = make_anchor(f32, n_out, k_in, 4, used)
            anchors = anchor_order([("A", A), ("B", B)])
            M, N, K, cpp_anchors, cpp_c, c_anchor = n_out, k_in, T, [va, vb], vm, MG
        meta = planner._plan(
            kind, M, N, K, anchors, c_anchor=c_anchor, wgrad_ownership=ownership, deterministic=deterministic
        )
        items = planner.kernel_items(meta, kind)
        scr = planner.scratch_ints(meta, kind, M, N)
        meta[META_CLUSTER_LAUNCH_CONTROL] = 1
        cm, used_n, citems, cscr, _ = ext.bf16_plan(
            kind, M, N, K, cpp_anchors, cpp_c, planner.n_sms, n1, planner.maxc, planner.l2_bytes, ownership,
            deterministic,
        )
        assert np.array_equal(cm.numpy(), meta) and citems == items and cscr == scr and 32 <= used_n <= 4096


@pytest.mark.parametrize(
    "m_tiles,k,pitch_bytes,offset,start_domain,expected_owner",
    [
        pytest.param(4064, 16, 32, 0, 0, "mowner", id="last-m-list-entry"),
        pytest.param(4065, 16, 32, 0, 0, "ksplit", id="m-list-overflow"),
        pytest.param(2, 8, 4 << 20, 0, 0, "ksplit", id="padding-only-on-die-1"),
        pytest.param(2, 8, 4 << 20, 0, 1, "ksplit", id="padding-only-on-die-0"),
        pytest.param(2, 8, 4 << 20, (2 << 20) - 16, 1, "mowner", id="active-row-crosses-stripe"),
    ],
)
def test_wgrad_auto_plan_boundaries(cuda_device, monkeypatch, m_tiles, k, pitch_bytes, offset, start_domain,
                                    expected_owner) -> None:
    from ops.gemm import gemm_sm100 as impl
    from ops.gemm import jit

    ext = jit.load_extension(cuda_device)
    planner = impl.Bf16GemmPlanner(ext, cuda_device, torch.zeros(256, dtype=torch.int32, device=cuda_device), 74, 8)
    planner.n_sms, planner.maxc, planner.l2_bytes = 148, 74, 126 << 20
    m, n, stripe = 256 * m_tiles, 8, 2 << 20
    # The planner only needs shape, stride and placement. A meta tensor avoids allocating the padding.
    output = torch.empty_strided((m, n), (pitch_bytes // 4, 1), device="meta", dtype=FP32)
    address = output.data_ptr()
    placement = locality.StripeInfo(address - offset, stripe, start_domain)
    monkeypatch.setattr(locality, "stripe_info", lambda t: placement if t is output else None)
    kind = impl.KIND_WGRAD
    meta = planner._plan(kind, m, n, k, [], c_anchor=output, wgrad_ownership=impl.WGRAD_AUTO)
    meta[impl.META_CLUSTER_LAUNCH_CONTROL] = 1
    native, used, items, scratch, owner = ext.bf16_plan(
        kind, m, n, k, [], [1, address, m, pitch_bytes, placement.base, stripe, start_domain],
        planner.n_sms, planner.n1, planner.maxc, planner.l2_bytes, impl.WGRAD_AUTO, False,
    )
    assert owner == impl.WGRAD_OWNERSHIP[expected_owner]
    assert meta[impl.META_IDENTITY_M] == int(expected_owner == "ksplit")
    assert used == impl.META_LISTS + (m_tiles if expected_owner == "mowner" else 0)
    assert native.tolist() == meta.tolist()
    assert items == planner.kernel_items(meta, kind)
    assert scratch == planner.scratch_ints(meta, kind, m, n)


@pytest.mark.parametrize("ownership", ["ksplit", "mowner", "auto"])
def test_wgrad_ownership_and_wgrad_many(cuda_device, monkeypatch, timed_run, ownership) -> None:
    """wgrad and wgrad_many (single stream and 4 concurrent side streams with distinct workspaces) across all
    wgrad_ownership rules under two-die placement."""
    stripe = 2 << 20
    monkeypatch.setattr(
        locality,
        "stripe_info",
        lambda t: locality.StripeInfo(t.data_ptr() & ~((2 * stripe) - 1), stripe, 0)
        if isinstance(t, torch.Tensor) and t.is_cuda and t.numel() > 0
        else None,
    )
    n_sms = torch.cuda.get_device_properties(cuda_device).multi_processor_count
    table = torch.tensor([i % 2 if i < n_sms else 0 for i in range(256)], dtype=torch.int32, device=cuda_device)
    g = DieAwareGemm(cuda_device, sm_table=table, wgrad_ownership=ownership)
    side = [DieAwareGemm(cuda_device, sm_table=table, wgrad_ownership=ownership) for _ in range(4)]
    streams = [torch.cuda.Stream(cuda_device) for _ in range(4)]
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(17)
    for T, n_out, k_in in ((600, 2048, 1536), (3000, 1024, 2048)):
        x, dY = rand_bf16(gen, T, k_in, 1.0, cuda_device), rand_bf16(gen, T, n_out, 0.5, cuda_device)
        _check_wgrad(g, timed_run, x, dY, f"{ownership} {T}x{n_out}x{k_in}", accumulate=True)
        _check_wgrad(g, timed_run, x, dY, f"{ownership} {T}x{n_out}x{k_in} acc=False", accumulate=False)
    assert len(g._bf16.plans._plans) == 0  # served by inline C++ plans

    rows = [1500, 0, 2048, 777, 1024]
    xs = [rand_bf16(gen, r, 1536, 1.0, cuda_device) for r in rows]
    dys = [rand_bf16(gen, r, 2048, 0.5, cuda_device) for r in rows]
    mains0 = [torch.randn(2048, 1536, device=cuda_device, generator=gen) for _ in rows]
    for accumulate in (True, False):
        mains = [m.clone() if accumulate else torch.full_like(m, float("nan")) for m in mains0]
        call_streams = [streams[i % 4] for i in range(len(rows))]
        wss = [side[i % 4]._bf16.ws_for(streams[i % 4]) for i in range(len(rows))]
        fork = torch.cuda.Event()
        fork.record()
        for s in streams:
            s.wait_event(fork)
        g.wgrad_many(xs, dys, mains, accumulate=accumulate, streams=call_streams, workspaces=wss)
        for s in streams:
            torch.cuda.current_stream(cuda_device).wait_stream(s)
        for e, r in enumerate(rows):
            if r:
                ref, mag = matmul_ref(dys[e].t(), xs[e])
            else:
                ref = mag = torch.zeros(2048, 1536, dtype=torch.float64, device=cuda_device)
            if accumulate:
                ref = ref + mains0[e].double()
                mag = mag + mains0[e].double().abs()
            assert_fp32_close(mains[e], ref, mag, f"wgrad_many {ownership} acc={accumulate} expert {e}")


def test_large_plan_falls_back_to_device_plan(cuda_device, monkeypatch, timed_run) -> None:
    """A plan with more than INLINE_META_INTS (1024) entries falls back cleanly to the cached device plan in both
    wgrad and wgrad_many."""
    stripe = 2 << 20
    monkeypatch.setattr(
        locality,
        "stripe_info",
        lambda t: locality.StripeInfo(t.data_ptr() & ~((2 * stripe) - 1), stripe, 0)
        if isinstance(t, torch.Tensor) and t.is_cuda and t.numel() > 0
        else None,
    )
    g = DieAwareGemm(cuda_device)
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(19)
    T, n_out, k_in = 65536, 256, 512  # 1024 k-tiles + 32 header entries = 1056 > 1024
    x, dY = rand_bf16(gen, T, k_in, 1.0, cuda_device), rand_bf16(gen, T, n_out, 0.5, cuda_device)
    _check_wgrad(g, timed_run, x, dY, "fallback wgrad", accumulate=False)
    assert len(g._bf16.plans._plans) == 1
    main = torch.full((n_out, k_in), float("nan"), dtype=FP32, device=cuda_device)
    timed_run("fallback wgrad_many", lambda: g.wgrad_many([x], [dY], [main], accumulate=False))
    ref, mag = matmul_ref(dY.t(), x)
    assert_fp32_close(main, ref, mag, "fallback wgrad_many")


@pytest.mark.parametrize("ownership", ["ksplit", "mowner", "auto"])
def test_deterministic_wgrad_and_wgrad_many_are_bitwise_repeatable(
    cuda_device, monkeypatch, timed_run, ownership
) -> None:
    """With deterministic=True, wgrad and multi-stream wgrad_many (inline C++ plans and large device-plan fallbacks,
    accumulate=True and False, regular and irregular shapes, concurrent GPU contention) are bitwise repeatable."""
    stripe = 2 << 20
    monkeypatch.setattr(
        locality,
        "stripe_info",
        lambda t: locality.StripeInfo(t.data_ptr() & ~((2 * stripe) - 1), stripe, 0)
        if isinstance(t, torch.Tensor) and t.is_cuda and t.numel() > 0
        else None,
    )
    n_sms = torch.cuda.get_device_properties(cuda_device).multi_processor_count
    table = torch.tensor([i % 2 if i < n_sms else 0 for i in range(256)], dtype=torch.int32, device=cuda_device)
    g = DieAwareGemm(cuda_device, sm_table=table, wgrad_ownership=ownership, deterministic=True)
    side = [DieAwareGemm(cuda_device, sm_table=table, wgrad_ownership=ownership, deterministic=True) for _ in range(4)]
    streams = [torch.cuda.Stream(cuda_device) for _ in range(4)]
    noise_stream = torch.cuda.Stream(cuda_device)
    noise_mat = torch.randn(2048, 2048, dtype=BF16, device=cuda_device)
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(77)

    # Shapes covering: remapped full units + long K, short-list ksplit, odd M/N/K tails, and >1024-entry fallback.
    shapes = ((4096, 2048, 1536), (600, 1000, 520), (257, 72, 136), (65536, 256, 512))
    for T, n_out, k_in in shapes:
        x = rand_bf16(gen, T, k_in, 1.0, cuda_device)
        dY = rand_bf16(gen, T, n_out, 0.5, cuda_device)
        main0 = torch.randn(n_out, k_in, device=cuda_device, generator=gen)
        ref, mag = matmul_ref(dY.t(), x)
        for accumulate in (False, True):
            runs = []
            for rep in range(3):
                main = main0.clone() if accumulate else torch.full((n_out, k_in), float("nan"), dtype=FP32,
                                                                   device=cuda_device)
                if rep == 1:
                    with torch.cuda.stream(noise_stream):
                        _ = noise_mat @ noise_mat
                timed_run(
                    f"det wgrad {ownership} {T}x{n_out}x{k_in} acc={accumulate} rep={rep}",
                    lambda m=main: g.wgrad(x, dY, m, accumulate=accumulate),
                )
                exp_ref = ref + main0.double() if accumulate else ref
                exp_mag = mag + main0.double().abs() if accumulate else mag
                assert_fp32_close(main, exp_ref, exp_mag, f"det wgrad {ownership} {T}x{n_out}x{k_in}")
                runs.append(main.view(torch.int32).clone())
            assert torch.equal(runs[0], runs[1]) and torch.equal(runs[0], runs[2])

    # Multi-stream wgrad_many bitwise repeatability + CUDA Graph capture on current stream.
    rows = [4096, 0, 2048, 777, 3000]
    xs = [rand_bf16(gen, r, 1536, 1.0, cuda_device) for r in rows]
    dys = [rand_bf16(gen, r, 2048, 0.5, cuda_device) for r in rows]
    mains0 = [torch.randn(2048, 1536, device=cuda_device, generator=gen) for _ in rows]
    for accumulate in (False, True):
        batches = []
        for rep in range(3):
            mains = [m.clone() if accumulate else torch.full_like(m, float("nan")) for m in mains0]
            call_streams = [streams[i % 4] for i in range(len(rows))]
            wss = [side[i % 4]._bf16.ws_for(streams[i % 4]) for i in range(len(rows))]
            fork = torch.cuda.Event()
            fork.record()
            for s in streams:
                s.wait_event(fork)
            if rep == 1:
                with torch.cuda.stream(noise_stream):
                    _ = noise_mat @ noise_mat
            g.wgrad_many(xs, dys, mains, accumulate=accumulate, streams=call_streams, workspaces=wss)
            for s in streams:
                torch.cuda.current_stream(cuda_device).wait_stream(s)
            batches.append([m.view(torch.int32).clone() for m in mains])
        for e, r in enumerate(rows):
            ref, mag = matmul_ref(dys[e].t(), xs[e]) if r else (
                torch.zeros(2048, 1536, dtype=torch.float64, device=cuda_device),
                torch.zeros(2048, 1536, dtype=torch.float64, device=cuda_device),
            )
            if accumulate:
                ref = ref + mains0[e].double()
                mag = mag + mains0[e].double().abs()
            assert_fp32_close(batches[0][e].view(FP32), ref, mag, f"det wgrad_many {ownership} e={e}")
            assert torch.equal(batches[0][e], batches[1][e]) and torch.equal(batches[0][e], batches[2][e])
    noise_stream.synchronize()

    # CUDA Graph capture & replay with deterministic=True.
    gx, gdy = xs[0], dys[0]
    gmain = torch.zeros(2048, 1536, dtype=FP32, device=cuda_device)
    g.wgrad(gx, gdy, gmain, accumulate=False)
    eager_bits = gmain.view(torch.int32).clone()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g.wgrad(gx, gdy, gmain, accumulate=False)
    gmain.fill_(float("nan"))
    graph.replay()
    assert torch.equal(gmain.view(torch.int32), eager_bits)

    # Placement/address invariance (checkpoint-resume equivalence) + torch.use_deterministic_algorithms(True).
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    prev_fill = torch.utils.deterministic.fill_uninitialized_memory
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.utils.deterministic.fill_uninitialized_memory = True
        # Shape with dgrad K >= DKN_MIN_KTILES*64=8192 and 0 < r <= pairs//4 to exercise DKN gating, plus wgrad.
        T_p, n_out_p, k_in_p = 768, 8192, 1536
        xp = rand_bf16(gen, T_p, k_in_p, 1.0, cuda_device)
        dyp = rand_bf16(gen, T_p, n_out_p, 0.5, cuda_device)
        wp = rand_bf16(gen, n_out_p, k_in_p, 0.5, cuda_device)
        dx_bits, dw_bits = [], []
        for placement_mode in ("stripe0", "stripe_shifted", "unplaced"):
            if placement_mode == "stripe0":
                fn = lambda t: locality.StripeInfo(t.data_ptr() & ~((2 * stripe) - 1), stripe, 0)
            elif placement_mode == "stripe_shifted":
                fn = lambda t: locality.StripeInfo((t.data_ptr() - stripe // 3) & ~((2 * stripe) - 1), stripe, 1)
            else:
                fn = lambda _t: None
            monkeypatch.setattr(
                locality,
                "stripe_info",
                lambda t, f=fn: f(t) if isinstance(t, torch.Tensor) and t.is_cuda and t.numel() > 0 else None,
            )
            gp = DieAwareGemm(cuda_device, sm_table=table, wgrad_ownership=ownership, deterministic=True)
            dx_out = torch.empty(T_p, k_in_p, dtype=BF16, device=cuda_device)
            gp.dgrad(wp, dyp, dx_out)
            dw_out = torch.empty(n_out_p, k_in_p, dtype=FP32, device=cuda_device)
            gp.wgrad(xp, dyp, dw_out, accumulate=False)
            dx_bits.append(dx_out.view(torch.int16).clone())
            dw_bits.append(dw_out.view(torch.int32).clone())
        assert torch.equal(dx_bits[0], dx_bits[1]) and torch.equal(dx_bits[0], dx_bits[2])
        assert torch.equal(dw_bits[0], dw_bits[1]) and torch.equal(dw_bits[0], dw_bits[2])
    finally:
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
        torch.utils.deterministic.fill_uninitialized_memory = prev_fill


@pytest.mark.parametrize("ownership", ["ksplit", "mowner", "auto"])
def test_wgrad_half_unit_tails_and_capacity_fallback(
    domain_device, ops_suite, timed_run, ownership
) -> None:
    """256x256 double-buffered wgrad across die-striped workload shapes, irregular M/N/K tails, uneven SM splits,
    wave-remainder K-piece splits (2/3/4) and the >65534-item fallback to 256x512 units."""
    from ops.gemm.gemm_sm100 import KIND_WGRAD, META_HALF_UNIT, WGRAD_OWNERSHIP

    pool = locality.DieStripedPool(domain_device, stripe_bytes=2 << 20)
    n_sms = torch.cuda.get_device_properties(domain_device).multi_processor_count
    # Uneven SM split (70 SMs on die 1 when >= 140 SMs) exercises asymmetric balanced-mowner and wave-remainder tails.
    n1 = min(70, n_sms // 2)
    uneven_table = torch.tensor([1 if i < n1 else 0 for i in range(256)], dtype=torch.int32, device=domain_device)
    g_nat = DieAwareGemm(domain_device, wgrad_ownership=ownership)
    g_uneven = DieAwareGemm(domain_device, sm_table=uneven_table, wgrad_ownership=ownership)
    gen = torch.Generator(device=domain_device)
    gen.manual_seed(91)

    full_shapes = [
        (2560, 10240, 7168),  # medium-T workload (balanced 20+20 M tiles on 74+74, asymmetric on 70+78)
        (2560, 7168, 5120),   # medium-T fc2 (K-piece wave-remainder tail)
        (4096, 2048, 7168),   # N-grouped raster (ngrp > 0) with EvictFirst reduce-add
        (2048, 2048, 264),    # N tail just above 256 (1 full 256-tile + 8-column partial tile)
        (65, 1000, 520),      # short K (< 2 K-piece threshold), non-tile M and N
        (300, 9000, 264),     # large M (> 28 waves on 256-tiles) with narrow K and N tail
    ]
    smoke_shapes = [(2560, 7168, 5120), (2048, 2048, 264), (65, 1000, 520)]
    for T, n_out, k_in in _shapes(ops_suite, full_shapes, smoke_shapes):
        with pool:
            dY = rand_bf16(gen, T, n_out, 0.5, domain_device)
            x = rand_bf16(gen, T, k_in, 1.0, domain_device)
            main0 = torch.randn(n_out, k_in, device=domain_device, generator=gen)
        ref, mag = matmul_ref(dY.t(), x)
        for g_obj, tag in ((g_nat, "nat"), (g_uneven, "uneven")):
            for acc in (False, True):
                with pool:
                    main = main0.clone() if acc else torch.full((n_out, k_in), float("nan"), dtype=FP32,
                                                                device=domain_device)
                timed_run(
                    f"half-unit {ownership} {tag} {T}x{n_out}x{k_in} acc={acc}",
                    lambda g=g_obj, m=main, a=acc: g.wgrad(x, dY, m, accumulate=a),
                )
                exp_ref = ref + main0.double() if acc else ref
                exp_mag = mag + main0.double().abs() if acc else mag
                assert_fp32_close(main, exp_ref, exp_mag, f"half-unit {ownership} {tag} {T}x{n_out}x{k_in} acc={acc}")

    # Capacity fallback: when 256x256 units exceed 65534 items, the planner falls back cleanly to 256x512 units
    # (META_HALF_UNIT == 0).
    if ownership == "ksplit":
        T_fb, n_out_fb, k_in_fb = 512, 15360, 147456  # 2 dies * 60 * 576 = 69120 > 65534 (512-unit: 34560 + tail)
    else:
        T_fb, n_out_fb, k_in_fb = 256, 30720, 147456  # 120 * 576 = 69120 > 65534 (512-unit: 34560)
    with pool:
        dY_fb = rand_bf16(gen, T_fb, n_out_fb, 0.25, domain_device)
        x_fb = rand_bf16(gen, T_fb, k_in_fb, 0.25, domain_device)
        mg_fb = torch.full((n_out_fb, k_in_fb), float("nan"), dtype=FP32, device=domain_device)
    anchors_fb = [("A", dY_fb), ("B", x_fb)]
    meta_fb = g_nat._bf16._plan(
        KIND_WGRAD, n_out_fb, k_in_fb, T_fb, anchors_fb, c_anchor=mg_fb, wgrad_ownership=WGRAD_OWNERSHIP[ownership]
    )
    assert int(meta_fb[META_HALF_UNIT]) == 0
    if ops_suite == "full" and ownership != "ksplit":
        # Run one full-matrix GPU accuracy check on the 256x512 fallback path (~18 GB fp32 main_grad).
        if ownership == "auto":
            timed_run("fallback-512 wgrad", lambda: g_nat.wgrad(x_fb, dY_fb, mg_fb, accumulate=False))
            ref_fb, mag_fb = matmul_ref(dY_fb.t(), x_fb)
            assert_fp32_close(mg_fb, ref_fb, mag_fb, f"fallback-512 {ownership}")
    pool.close()


def test_wgrad_shape_regimes_dispatch_and_accuracy(domain_device, ops_suite, timed_run) -> None:
    """Multi-regime wgrad dispatch (short-K M-group cap, narrow-N L2-resident B raster, long-K 256x512 ksplit vs
    small-wave 256x256 ksplit, ultra-long-K 256x512 mowner and huge-activation ksplit crossover): C++/Python planner
    parity and full-output accuracy."""
    import numpy as np
    from ops.gemm import jit
    from ops.gemm.gemm_sm100 import (
        KIND_WGRAD,
        META_A_EVICT_FIRST,
        META_B_EVICT_FIRST,
        META_B_EVICT_LAST,
        META_CLUSTER_LAUNCH_CONTROL,
        META_HALF_UNIT,
        META_IDENTITY_K,
        META_M_GROUP,
        META_N_GROUP,
        META_WGRAD_EVICT_FIRST,
        WGRAD_AUTO,
        anchor_order,
    )

    pool = locality.DieStripedPool(domain_device, stripe_bytes=2 << 20)
    ext = jit.load_extension(domain_device)
    g = DieAwareGemm(domain_device, wgrad_ownership="auto")
    planner = g._bf16
    gen = torch.Generator(device=domain_device)
    gen.manual_seed(2026)

    def vec_of(t: torch.Tensor) -> list[int]:
        info = locality.stripe_info(t)
        if info is None:
            return [0, t.data_ptr(), t.shape[0], t.stride(0) * t.element_size(), 0, 0, 0]
        return [
            1,
            t.data_ptr(),
            t.shape[0],
            t.stride(0) * t.element_size(),
            int(info.base),
            int(info.stripe_bytes),
            int(info.start_domain),
        ]

    # (T, N_out, K_in, expected_id_k, expected_half_unit, check_fn)
    cases = [
        # Short-K mowner: 256x256 units with M-group capped at 12 and B kept in L2
        (1024, 10240, 7168, 1, 1, lambda m: int(m[META_M_GROUP]) == 12 and int(m[META_B_EVICT_FIRST]) == 0),
        # Long-K narrow-N mowner: N-grouped raster keeps narrow B L2-resident and marks streaming A EvictFirst
        (8192, 24576, 1536, 0, 0, lambda m: int(m[META_N_GROUP]) > 0 and int(m[META_B_EVICT_LAST]) == 1 and int(m[META_A_EVICT_FIRST]) == 1),
        # Long-K ksplit with N > 512: switches back to 256x512 full units with normal C L2 policy
        (12288, 7168, 5120, 0, 0, lambda m: int(m[META_B_EVICT_FIRST]) == 1 and int(m[META_WGRAD_EVICT_FIRST]) == 0),
        # Long-K narrow-N (N <= 512, nc == 1) ksplit: retains 256x256 units across both dies
        (12288, 32768, 512, 0, 1, lambda _m: True),
        # Long-K M < N ksplit: avoids pinning the larger B matrix via ngrp
        (16384, 2112, 7168, 0, 0, lambda m: int(m[META_N_GROUP]) == 0),
    ]
    if ops_suite == "full":
        cases.extend([
            # Ultra-long-K large-wave mowner: switches to 256x512 full units
            (16384, 7168, 24576, 1, 0, lambda _m: True),
            # Ultra-long-K huge-activation (> 8x L2): auto crosses over to die-local 256x512 ksplit
            (16384, 33024, 7168, 0, 0, lambda m: int(m[META_WGRAD_EVICT_FIRST]) == 0),
        ])

    for T, n_out, k_in, exp_idk, exp_hu, pred in cases:
        with pool:
            dY = rand_bf16(gen, T, n_out, 0.5, domain_device)
            x = rand_bf16(gen, T, k_in, 0.5, domain_device)
            mg = torch.randn(n_out, k_in, device=domain_device, generator=gen) * 0.25
        mg0 = mg.clone()
        anchors = anchor_order([("A", dY), ("B", x)])
        meta = planner._plan(KIND_WGRAD, n_out, k_in, T, anchors, c_anchor=mg, wgrad_ownership=WGRAD_AUTO)
        meta_clc = meta.copy()
        meta_clc[META_CLUSTER_LAUNCH_CONTROL] = 1
        cm, _, citems, cscr, _ = ext.bf16_plan(
            KIND_WGRAD,
            n_out,
            k_in,
            T,
            [vec_of(dY), vec_of(x)],
            vec_of(mg),
            planner.n_sms,
            planner.n1,
            planner.maxc,
            planner.l2_bytes,
            WGRAD_AUTO,
            False,
        )
        assert np.array_equal(cm.numpy(), meta_clc), f"C++/Py mismatch on ({T},{n_out},{k_in})"
        assert citems == planner.kernel_items(meta_clc, KIND_WGRAD)
        assert cscr == planner.scratch_ints(meta_clc, KIND_WGRAD, n_out, k_in)
        assert int(meta[META_IDENTITY_K]) == exp_idk, f"id_k {meta[META_IDENTITY_K]} != {exp_idk} for ({T},{n_out},{k_in})"
        assert int(meta[META_HALF_UNIT]) == exp_hu, f"hu {meta[META_HALF_UNIT]} != {exp_hu} for ({T},{n_out},{k_in})"
        assert pred(meta), f"regime predicate failed for ({T},{n_out},{k_in}): {meta[:32]}"

        timed_run(f"regime {T}x{n_out}x{k_in}", lambda m=mg, xv=x, dyv=dY: g.wgrad(xv, dyv, m, accumulate=True))
        ref, mag = matmul_ref(dY.t(), x)
        assert_fp32_close(mg, ref + mg0.double(), mag + mg0.double().abs(), f"regime {T}x{n_out}x{k_in}")
        del dY, x, mg, mg0
        torch.cuda.empty_cache()
    pool.close()
