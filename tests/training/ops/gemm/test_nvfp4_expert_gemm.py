"""NVFP4 routed-expert GEMMs: the grouped forward product and the expert dgrad, full-output accuracy against fp32
GEMMs of the exact dequantized operands (forward) and of Transformer Engine's BF16 weight dequantization (dgrad)."""

from __future__ import annotations

import pytest
import torch

from ops.common import locality
from ops.gemm import DieAwareGroupedGemm, Nvfp4Tensor
from tests.training.ops.gemm.reference import (
    BF16,
    assert_bf16_close,
    matmul_ref,
    nvfp4_alpha,
    nvfp4_tensor,
    nvfp4_values,
    nvfp4_weight_bf16,
    rand_bf16,
)

pytestmark = [pytest.mark.gpu, pytest.mark.usefixtures("bounded_test")]

ROUTED = [8128, 7296, 9152, 6912, 8256, 8448]  # rows per expert of one rank at 12288 tokens, top-k routing
# forward (name, N, K, rows per expert)
FPROP_WORKLOAD = [("fc1", 10240, 7168, ROUTED), ("fc2", 7168, 5120, ROUTED)]
FPROP_IRREGULAR = [
    ("small_rows", 7168, 5120, [64, 128, 192, 320, 0, 448]),
    ("ragged", 1024, 2048, [96, 32, 4000, 256, 160, 64]),
    ("leading_empty", 512, 1024, [0, 300, 0, 77]),
    ("k768", 384, 768, [256, 512]),
    ("k1280", 640, 1280, [320, 128]),
    ("n256", 256, 2048, [1024, 192]),
    ("one_row", 264, 512, [1]),
    ("n8", 8, 256, [300, 7]),
    ("sixteen", 1024, 1024, [37 * i + 1 for i in range(16)]),
]
SMOKE_FPROP = ("small_rows", "ragged", "n8", "sixteen")
# dgrad (name, N_out, K_in, rows per expert, per-row amax, E4M3 maximum, one dY per expert)
DGRAD_WORKLOAD = [("fc1", 10240, 7168, ROUTED, False, 448, False), ("fc2", 7168, 5120, ROUTED, False, 448, True)]
DGRAD_IRREGULAR = [
    ("short", 1024, 2048, [1, 255, 257, 0, 64], False, 448, False),
    ("row_scaled", 2048, 3072, [700, 1300], True, 256, False),
    ("k_in_2560", 2048, 2560, [3000, 0, 1100], False, 448, False),
    ("k_in_1040", 512, 1040, [100, 200], False, 448, True),
    ("experts18", 1024, 2048, [300 + 37 * i for i in range(18)], False, 448, True),
    ("n_out_1000", 1000, 1024, [513, 77], False, 448, False),
]
SMOKE_DGRAD = ("short", "row_scaled", "k_in_2560", "experts18")


@pytest.fixture(scope="module")
def grouped(cuda_device):
    return DieAwareGroupedGemm(cuda_device)


def _fprop_operands(gen, device, N, K, rows, **kwargs):
    weights = [nvfp4_tensor(gen, N, K, device, **kwargs) for _ in rows]
    inputs = [nvfp4_tensor(gen, m, K, device, **kwargs) for m in rows]
    return weights, inputs


def check_fprop(grouped, timed_run, weights, inputs, label, out=None):
    rows = [x.data.shape[0] for x in inputs]
    N = weights[0].data.shape[0]
    device = weights[0].data.device
    if out is None:
        out = torch.full((sum(rows), N), float("nan"), dtype=BF16, device=device)
        timed_run(f"nvfp4 fprop {label}", lambda: grouped.nvfp4_expert_fprop(weights, inputs, out))
    o = 0
    for e, (w, x, m) in enumerate(zip(weights, inputs, rows)):
        if m:
            ref, mag = matmul_ref(nvfp4_values(x), nvfp4_values(w).t())
            assert_bf16_close(out[o : o + m], ref, mag, f"nvfp4 fprop {label} expert {e}",
                              alpha=nvfp4_alpha(w, x))
        o += m
    return out


def _dgrad_operands(gen, device, n_out, k_in, splits, row_scaled, e4m3_max, as_list):
    weights = [nvfp4_tensor(gen, n_out, k_in, device, row_scaled=row_scaled, e4m3_max=e4m3_max, amax_scale=1.0)
               for _ in splits]
    if as_list:
        dy = [rand_bf16(gen, m, n_out, 0.3, device) for m in splits]
    else:
        dy = rand_bf16(gen, sum(splits), n_out, 0.3, device)
    return weights, dy


def check_dgrad(grouped, timed_run, weights, dy, splits, label, grad_input=None, workspace=None):
    n_out, k_in = weights[0].data.shape[0], 2 * weights[0].data.shape[1]
    device = weights[0].data.device
    T = sum(splits)
    if grad_input is None:
        grad_input = torch.full((T, k_in), float("nan"), dtype=BF16, device=device)
        active = sum(1 for m in splits if m)
        workspace = torch.empty(min(16, active) * n_out * k_in, dtype=BF16, device=device)
        timed_run(f"nvfp4 dgrad {label}",
                  lambda: grouped.nvfp4_expert_dgrad(weights, dy, grad_input, splits, workspace))
    o = 0
    for e, (w, m) in enumerate(zip(weights, splits)):
        if m:
            dy_e = dy[e] if isinstance(dy, list) else dy[o : o + m]
            ref, mag = matmul_ref(dy_e, nvfp4_weight_bf16(w))
            assert_bf16_close(grad_input[o : o + m], ref, mag, f"nvfp4 dgrad {label} expert {e}")
        o += m
    return grad_input


@pytest.mark.parametrize("kind", ["workload", "irregular"])
def test_nvfp4_expert_fprop(grouped, cuda_device, ops_suite, timed_run, kind) -> None:
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(21)
    cases = FPROP_WORKLOAD if kind == "workload" else FPROP_IRREGULAR
    if ops_suite == "smoke":
        cases = [c for c in cases if c[0] in SMOKE_FPROP]
    for name, N, K, rows in cases:
        weights, inputs = _fprop_operands(gen, cuda_device, N, K, rows)
        check_fprop(grouped, timed_run, weights, inputs, name)


def test_nvfp4_fprop_padded_scales_and_dtypes(grouped, cuda_device, timed_run) -> None:
    """Scale tensors larger than [rows, K / 16] (16-byte rows), and the float4 / float8 dtypes of the same bytes."""
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(22)
    weights, inputs = _fprop_operands(gen, cuda_device, 1032, 1536, [700, 0, 129], pad_rows=3, pad_cols=16)
    out = check_fprop(grouped, timed_run, weights, inputs, "padded")
    fp4 = getattr(torch, "float4_e2m1fn_x2", None)

    def typed(t):
        data = t.data.view(fp4) if fp4 is not None else t.data
        return Nvfp4Tensor(data, t.scale.view(torch.float8_e4m3fn), t.amax)

    out2 = torch.empty_like(out)
    grouped.nvfp4_expert_fprop([typed(w) for w in weights], [typed(x) for x in inputs], out2)
    assert torch.equal(out2.view(torch.int16), out.view(torch.int16))


def test_nvfp4_fprop_all_experts_empty(grouped, cuda_device) -> None:
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(23)
    weights, inputs = _fprop_operands(gen, cuda_device, 256, 512, [0, 0])
    out = torch.empty(0, 256, dtype=BF16, device=cuda_device)
    assert grouped.nvfp4_expert_fprop(weights, inputs, out) is out


@pytest.mark.parametrize("kind", ["workload", "irregular"])
def test_nvfp4_expert_dgrad(grouped, cuda_device, ops_suite, timed_run, kind) -> None:
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(24)
    cases = DGRAD_WORKLOAD if kind == "workload" else DGRAD_IRREGULAR
    if ops_suite == "smoke":
        cases = [c for c in cases if c[0] in SMOKE_DGRAD]
    for name, n_out, k_in, splits, row_scaled, e4m3_max, as_list in cases:
        weights, dy = _dgrad_operands(gen, cuda_device, n_out, k_in, splits, row_scaled, e4m3_max, as_list)
        check_dgrad(grouped, timed_run, weights, dy, splits, name)


def _stored_weight(gen, n_out, k_in, device, *, row_scaled, e4m3_max, byte_offset, row_pad, scale_pad):
    """NVFP4 weight storage inside wider rows: packed rows start `byte_offset` bytes into rows of k_in / 2 + row_pad +
    byte_offset bytes (an odd offset or row length forces byte loads), scale rows padded by scale_pad bytes and two
    extra rows."""
    t = nvfp4_tensor(gen, n_out, k_in, device, row_scaled=row_scaled, e4m3_max=e4m3_max, amax_scale=1.0)
    kb, sc = k_in // 2, k_in // 16
    store = torch.randint(0, 256, (n_out, kb + row_pad + byte_offset), device=device, generator=gen,
                          dtype=torch.int32).to(torch.uint8)
    data = store[:, byte_offset : byte_offset + kb]
    data.copy_(t.data)
    scale_store = torch.randint(0x20, 0x40, (n_out + 2, sc + scale_pad), device=device, generator=gen,
                                dtype=torch.int32).to(torch.uint8)
    scale = scale_store[:, :sc]
    scale[:n_out].copy_(t.scale[:n_out, :sc])
    return Nvfp4Tensor(data, scale, t.amax, e4m3_max)


MIXED_WEIGHTS = [  # (per-row amax, E4M3 maximum, byte offset, row padding, scale padding)
    (True, 448, 1, 3, 5),
    (False, 256, 0, 0, 0),
    (True, 256, 2, 1, 16),
    (False, 448, 3, 4, 7),
]


def test_nvfp4_dgrad_strided_weights_and_mixed_experts(grouped, cuda_device, timed_run) -> None:
    """One launch group mixing per-row and per-tensor amax, E4M3 maxima 448 and 256, compact and strided weight
    storage (odd byte offsets: byte loads) and padded scale rows; single and per-expert dY."""
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(27)
    for n_out, k_in, splits in ((1024, 2048, [300, 0, 257, 64]), (512, 1040, [100, 200, 1, 77])):
        weights = [_stored_weight(gen, n_out, k_in, cuda_device, row_scaled=r, e4m3_max=m, byte_offset=o, row_pad=p,
                                  scale_pad=q) for r, m, o, p, q in MIXED_WEIGHTS]
        for as_list in (False, True):
            dy = ([rand_bf16(gen, m, n_out, 0.3, cuda_device) for m in splits] if as_list
                  else rand_bf16(gen, sum(splits), n_out, 0.3, cuda_device))
            check_dgrad(grouped, timed_run, weights, dy, splits, f"mixed {n_out}x{k_in} list={as_list}")


def test_nvfp4_dgrad_without_rows(grouped, cuda_device) -> None:
    gen = torch.Generator(device=cuda_device)
    gen.manual_seed(25)
    weights, dy = _dgrad_operands(gen, cuda_device, 256, 512, [0, 0, 0], False, 448, False)
    grad_input = torch.empty(0, 512, dtype=BF16, device=cuda_device)
    workspace = torch.empty(0, dtype=BF16, device=cuda_device)
    assert grouped.nvfp4_expert_dgrad(weights, dy, grad_input, [0, 0, 0], workspace) is grad_input


def test_die_striped_placement(grouped, domain_device, ops_suite, timed_run) -> None:
    """Forward operands in die-striped memory (every unit computed on the die of its weight rows); expert dgrad with
    the workspace and dX in die-striped memory (the die split by N) and dY in ordinary memory."""
    no_domains = DieAwareGroupedGemm(domain_device,
                                     sm_table=torch.zeros(256, dtype=torch.int32, device=domain_device))
    pool = locality.DieStripedPool(domain_device)
    gen = torch.Generator(device=domain_device)
    gen.manual_seed(26)
    fprop = [("fc2", 7168, 5120, ROUTED)] if ops_suite == "full" else []
    fprop.append(("ragged", 1024, 2048, [96, 32, 4000, 256, 160, 64]))
    for name, N, K, rows in fprop:
        with pool:
            weights, inputs = _fprop_operands(gen, domain_device, N, K, rows)
        assert locality.stripe_info(weights[0].data) is not None
        check_fprop(grouped, timed_run, weights, inputs, f"striped {name}")
        check_fprop(no_domains, timed_run, weights, inputs, f"striped without domains {name}")
    dgrad = [("fc1", 10240, 7168, ROUTED, False)] if ops_suite == "full" else []
    dgrad += [("die_split", 2048, 2048, [700, 0, 1300, 64], False), ("die_split_list", 1024, 3072, [513, 77], True),
              ("die_split_mixed", 1024, 2048, [300, 0, 257, 64], False)]
    for name, n_out, k_in, splits, as_list in dgrad:
        if name == "die_split_mixed":
            weights = [_stored_weight(gen, n_out, k_in, domain_device, row_scaled=r, e4m3_max=m, byte_offset=o,
                                      row_pad=p, scale_pad=q) for r, m, o, p, q in MIXED_WEIGHTS]
            dy = rand_bf16(gen, sum(splits), n_out, 0.3, domain_device)
        else:
            weights, dy = _dgrad_operands(gen, domain_device, n_out, k_in, splits, False, 448, as_list)
        active = sum(1 for m in splits if m)
        with pool:
            workspace = torch.empty(min(16, active) * n_out * k_in, dtype=BF16, device=domain_device)
            grad_input = torch.full((sum(splits), k_in), float("nan"), dtype=BF16, device=domain_device)
        assert locality.stripe_info(workspace) is not None
        for g, variant in ((grouped, "striped"), (no_domains, "striped without domains")):
            grad_input.fill_(float("nan"))
            timed_run(f"nvfp4 dgrad {variant} {name}",
                      lambda: g.nvfp4_expert_dgrad(weights, dy, grad_input, splits, workspace))
            check_dgrad(g, timed_run, weights, dy, splits, f"{variant} {name}", grad_input, workspace)
