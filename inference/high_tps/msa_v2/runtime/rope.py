"""Rotary tables of the decode step: FP32 ``[rows, rope_dim]`` = ``[cos | sin]`` per position."""

from __future__ import annotations

import math

import torch


def plain_rope_table(rows: int, rope_dim: int, theta: float, device: torch.device) -> torch.Tensor:
    """The unscaled table: angle ``p * theta ** (-2 i / rope_dim)`` evaluated in FP64, stored in FP32."""

    half = rope_dim // 2
    inv_freq = theta ** (-torch.arange(0, half, device=device, dtype=torch.float64) * 2.0 / rope_dim)
    angles = torch.arange(rows, device=device, dtype=torch.float64)[:, None] * inv_freq
    return torch.cat([angles.cos(), angles.sin()], dim=1).to(torch.float32).contiguous()


def yarn_rope_table(rows: int, rope_dim: int, theta: float, yarn: tuple[float, float, float, float, float],
                    device: torch.device) -> torch.Tensor:
    """The yarn-scaled table, computed on the CPU in FP32 and moved to ``device``.

    ``yarn`` = (factor, original_max_position_embeddings, beta_fast, beta_slow, attention_factor). Frequencies below
    the ``beta_slow`` correction dimension keep the extrapolated value ``1 / theta ** (2 i / d)``, frequencies above
    the ``beta_fast`` one the interpolated value divided by ``factor``, with a linear ramp between; cos and sin are
    multiplied by ``attention_factor``.
    """

    factor, orig_max, beta_fast, beta_slow, attention_factor = yarn
    pos_freqs = theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float) / rope_dim)
    extra, inter = 1.0 / pos_freqs, 1.0 / (factor * pos_freqs)

    def correction_dim(rotations: float) -> float:
        return (rope_dim * math.log(orig_max / (rotations * 2 * math.pi))) / (2 * math.log(theta))

    low = max(math.floor(correction_dim(beta_fast)), 0)
    high = min(math.ceil(correction_dim(beta_slow)), rope_dim - 1)
    if low == high:
        high += 0.001
    ramp = torch.clamp((torch.arange(rope_dim // 2, dtype=torch.float) - low) / (high - low), 0, 1)
    mask = 1 - ramp
    inv_freq = inter * (1 - mask) + extra * mask
    freqs = torch.einsum("i,j -> ij", torch.arange(rows, dtype=torch.float32), inv_freq)
    return torch.cat((freqs.cos() * attention_factor, freqs.sin() * attention_factor), dim=-1).to(device).contiguous()


def rope_table(rows: int, rope_dim: int, theta: float, yarn: tuple[float, float, float, float, float] | None,
               device: torch.device) -> torch.Tensor:
    if yarn is None:
        return plain_rope_table(rows, rope_dim, theta, device)
    return yarn_rope_table(rows, rope_dim, theta, yarn, device)


__all__ = ["plain_rope_table", "rope_table", "yarn_rope_table"]
