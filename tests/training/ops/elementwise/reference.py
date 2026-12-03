"""Independent references for the elementwise tests (PyTorch expressions; they never call the kernels)."""

from __future__ import annotations

import struct

import torch

E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def same_bits_or_both_nan(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bitwise equal at every non-NaN position, NaN at the same positions (NaN payloads may differ)."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    nan_a, nan_b = torch.isnan(a.float()), torch.isnan(b.float())
    return torch.equal(nan_a, nan_b) and same_bits(a[~nan_a], b[~nan_b])


def fp32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", value))[0]


def nvfp4_dequant_reference(
    data: torch.Tensor,
    scales: torch.Tensor,
    amax: torch.Tensor,
    e4m3_max: int,
    row_scale: torch.Tensor | None,
) -> torch.Tensor:
    """Row-wise NVFP4 decode: bf16(e2m1 * ((fp32(scale) * amax) * fp32(1 / (6 * e4m3_max)))), then the optional FP32
    row rescale with one more BF16 rounding."""
    rows, half = data.shape
    codes = torch.stack([data & 0xF, data >> 4], dim=-1).reshape(rows, 2 * half).long()
    values = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=data.device)[codes]
    scale = scales.view(torch.float8_e4m3fn)[:rows].float()
    block_scale = (scale * amax.reshape(1, 1).float()) * fp32(1.0 / (6.0 * e4m3_max))
    out = (values * block_scale.repeat_interleave(16, dim=1)).to(torch.bfloat16)
    return out if row_scale is None else (out.float() * row_scale[:, None]).to(torch.bfloat16)


def random_nvfp4(generator: torch.Generator, rows: int, hidden: int, e4m3_max: int, padded_rows: int = 0):
    """(data, scales as uint8 [rows + padded_rows, H / 16], amax, row_scale)."""
    device = generator.device
    data = torch.randint(0, 256, (rows, hidden // 2), device=device, generator=generator, dtype=torch.int32)
    scales = torch.rand(rows + padded_rows, hidden // 16, device=device, generator=generator) * (e4m3_max - 1) + 1
    amax = torch.rand(1, device=device, generator=generator) * 8 + 0.125
    row_scale = torch.rand(rows, device=device, generator=generator) + 0.5
    return (
        data.to(torch.uint8),
        scales.to(torch.float8_e4m3fn).view(torch.uint8),
        amax.float(),
        row_scale.float(),
    )
