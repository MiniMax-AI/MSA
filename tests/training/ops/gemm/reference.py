"""Independent references and input generators of the die-aware GEMM tests (never call the kernels under test)."""

from __future__ import annotations

import contextlib
import logging

import torch

from ops.gemm import Nvfp4Tensor

BF16, FP32, FP64 = torch.bfloat16, torch.float32, torch.float64
logger = logging.getLogger(__name__)
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def rand_bf16(gen: torch.Generator, rows: int, cols: int, scale: float, device) -> torch.Tensor:
    """Normal BF16 values; columns beyond a multiple of 8 live in a row of the next multiple of 8 (16-byte rows)."""
    padded = -(-cols // 8) * 8
    t = (torch.randn(rows, padded, device=device, generator=gen) * scale).to(BF16)
    return t if padded == cols else t[:, :cols]


def bf16_ulp(v: torch.Tensor) -> torch.Tensor:
    """One BF16 unit in the last place at the magnitude of v (8 significant bits), as float64."""
    a = v.abs().float().clamp_min(torch.finfo(FP32).tiny)
    return torch.exp2(torch.floor(torch.log2(a)) - 7.0).double()


# Tolerance on a sum of products, relative to sum |a| |b|: far above the rounding of fp32 accumulation in any order
# (about 2^-24 per term), far below the error of one missing or repeated 64-term k-tile on random data.
SUM_TOLERANCE = 2.0**-14


@contextlib.contextmanager
def _ieee_fp32_matmul():
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def matmul_ref(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(a @ b, |a| @ |b|) as float64 tensors, both computed by an fp32 GEMM of the exact operand values (BF16, or
    dequantized values that fp32 holds exactly, so every product is exact and only the fp32 summation rounds)."""
    a32, b32 = a.float(), b.float()
    with _ieee_fp32_matmul():
        ref = (a32 @ b32).double()
        mag = (a32.abs() @ b32.abs()).double()
    return ref, mag


def _report(err: torch.Tensor, bound: torch.Tensor, what: str) -> None:
    worst = float((err / bound).max()) if err.numel() else 0.0
    logger.info("%s: max |err| / bound = %.4f", what, worst)
    assert bool((err <= bound).all()), f"{what}: max |err| / bound = {worst:.3f}"


def assert_bf16_close(out: torch.Tensor, ref: torch.Tensor, mag: torch.Tensor, what: str, alpha: float = 1.0) -> None:
    """Full-output check of a BF16 result BF16(alpha * sum): within one BF16 ulp of alpha * ref plus SUM_TOLERANCE *
    |alpha| * sum |a| |b|; NaN / Inf never pass."""
    assert bool(torch.isfinite(out).all()), f"{what}: non-finite output"
    exact = ref * alpha
    bound = bf16_ulp(exact) + mag * (SUM_TOLERANCE * abs(alpha))
    _report((out.double() - exact).abs(), bound, what)


def assert_fp32_close(out: torch.Tensor, ref: torch.Tensor, mag: torch.Tensor, what: str) -> None:
    """Full-output check of an fp32 sum: within SUM_TOLERANCE * sum |a| |b| (plus fp32 rounding of the value) of ref;
    NaN / Inf never pass."""
    assert bool(torch.isfinite(out).all()), f"{what}: non-finite output"
    bound = mag * SUM_TOLERANCE + ref.abs() * 2.0**-22 + torch.finfo(FP32).tiny
    _report((out.double() - ref).abs(), bound, what)


# ---- MXFP8 -----------------------------------------------------------------------------------------------------
def mxfp8_operand(gen: torch.Generator, rows: int, k: int, device, pad_rows: int = 0, pad_cols: int = 0):
    """(E4M3 data uint8 [rows, k] without NaN codes, compact E8M0 scales uint8 [rows + pad_rows, k / 32 + pad_cols])."""
    v = torch.randint(0, 256, (rows, k), device=device, generator=gen, dtype=torch.int32)
    v = torch.where((v & 0x7F) == 0x7F, v ^ 0x01, v)
    scales = torch.randint(118, 136, (rows + pad_rows, k // 32 + pad_cols), device=device, generator=gen,
                           dtype=torch.int32)
    return v.to(torch.uint8), scales.to(torch.uint8)


def mxfp8_dequant(data: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Exact float64 values of an MXFP8 matrix: E4M3 element * 2^(E8M0 - 127) per 32 elements of a row."""
    rows, k = data.shape
    s = torch.exp2(scales[:rows, : k // 32].double() - 127.0).repeat_interleave(32, dim=1)
    return data.view(torch.float8_e4m3fn).double() * s


# ---- NVFP4 -----------------------------------------------------------------------------------------------------
def nvfp4_tensor(gen: torch.Generator, rows: int, k: int, device, *, row_scaled: bool = False, e4m3_max: int = 448,
                 pad_rows: int = 0, pad_cols: int = 0, amax_scale: float = 4.0) -> Nvfp4Tensor:
    """Random row-wise NVFP4 storage: packed codes [rows, k / 2], E4M3 scales [rows + pad_rows, k / 16 + pad_cols] in
    the positive normal range up to e4m3_max, fp32 amax (one value, or one per row)."""
    data = torch.randint(0, 256, (rows, k // 2), device=device, generator=gen, dtype=torch.int32).to(torch.uint8)
    hi = 0x7E if e4m3_max == 448 else 0x78  # 0x7E = 448, 0x78 = 256
    scales = torch.randint(0x20, hi + 1, (rows + pad_rows, k // 16 + pad_cols), device=device, generator=gen,
                           dtype=torch.int32)
    amax = torch.rand(rows if row_scaled else 1, device=device, generator=gen) * amax_scale + 0.25
    return Nvfp4Tensor(data, scales.to(torch.uint8), amax.float(), e4m3_max)


def e2m1_values(data: torch.Tensor) -> torch.Tensor:
    """float64 [rows, 2 * cols] values of packed E2M1 codes (low nibble = even column)."""
    table = torch.tensor(E2M1_VALUES, dtype=FP64, device=data.device)
    codes = torch.stack([data.long() & 15, data.long() >> 4], dim=-1).reshape(data.shape[0], -1)
    return table[codes]


def nvfp4_weight_bf16(t: Nvfp4Tensor) -> torch.Tensor:
    """Transformer Engine's NVFP4 -> BF16 dequantization of a weight: BF16_RN(E2M1 * ((E4M3 * amax) * (1 / (6 *
    e4m3_max)))), every multiplication rounded to fp32."""
    rows, k = t.data.shape[0], 2 * t.data.shape[1]
    e4m3 = t.scale[:rows, : k // 16].view(torch.float8_e4m3fn).float()
    amax = t.amax.reshape(-1, 1) if t.amax.numel() > 1 else t.amax.reshape(1, 1)
    factor = torch.tensor(1.0, device=t.data.device) / (6.0 * float(t.e4m3_max))
    s = ((e4m3 * amax) * factor).repeat_interleave(16, dim=1)
    return (e2m1_values(t.data).float() * s).to(BF16)


def nvfp4_values(t: Nvfp4Tensor) -> torch.Tensor:
    """Exact float64 values of an NVFP4 operand of the forward GEMM: E2M1 * E4M3 (the per-tensor amax enters alpha)."""
    rows, k = t.data.shape[0], 2 * t.data.shape[1]
    s = t.scale[:rows, : k // 16].view(torch.float8_e4m3fn).double().repeat_interleave(16, dim=1)
    return e2m1_values(t.data) * s


def nvfp4_alpha(w: Nvfp4Tensor, x: Nvfp4Tensor) -> float:
    """Output scale of the forward GEMM as Transformer Engine computes it: fl(fl(amax_w * amax_x) * fl(1 / 7225344))."""
    prod = (w.amax.float() * x.amax.float()).reshape(())
    return float((prod * torch.tensor(1.0 / 7225344.0, dtype=FP32, device=prod.device)).item())


# ---- in-place updates (same tensors, new contents) ---------------------------------------------------------------
def refresh_mxfp8(gen: torch.Generator, data: torch.Tensor, scales: torch.Tensor) -> None:
    """New E4M3 data (no NaN codes) and new E8M0 scales, written into the given tensors."""
    v = torch.randint(0, 256, data.shape, device=data.device, generator=gen, dtype=torch.int32)
    data.copy_(torch.where((v & 0x7F) == 0x7F, v ^ 0x01, v))
    scales.copy_(torch.randint(118, 136, scales.shape, device=scales.device, generator=gen, dtype=torch.int32))


def refresh_nvfp4(gen: torch.Generator, t: Nvfp4Tensor) -> None:
    """New packed codes, new E4M3 scales (up to t.e4m3_max) and a new amax, written into t's tensors."""
    hi = 0x7E if t.e4m3_max == 448 else 0x78
    t.data.copy_(torch.randint(0, 256, t.data.shape, device=t.data.device, generator=gen, dtype=torch.int32))
    t.scale.copy_(torch.randint(0x20, hi + 1, t.scale.shape, device=t.scale.device, generator=gen, dtype=torch.int32))
    t.amax.copy_(torch.rand(t.amax.shape, device=t.amax.device, generator=gen) * 4.0 + 0.25)
