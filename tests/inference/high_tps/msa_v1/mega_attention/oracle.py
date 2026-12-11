"""Independent torch references for the mega Attention OPs (FP64 accumulation)."""

import torch

HIDDEN = 6144
TOKENS = 8
HEAD_DIM = 128
E2M1_LEVELS = (0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6)


def ue8m0_round_up(value):
    """UE8M0 code of amax / 448 rounded up (mega_v0's frozen subnormal rule)."""
    value = value.float().contiguous()
    bits = value.view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    bump = (mantissa != 0).int()
    bump = torch.where((exponent == 0) & (mantissa <= 0x400000), 0, bump)
    code = (exponent + bump).clamp_max(254)
    return torch.where(value > 0, code, 0)


def pow2(code):
    """2^(code - 127) for UE8M0 codes (0 decodes to 2^-127)."""
    return torch.exp2(code.double() - 127.0)


def decode_weight(weight, sf, rows, k):
    """Dequantize an MXFP8 [rows, k] weight with 128x4-swizzled UE8M0 scales."""
    m = torch.arange(rows, device=weight.device)[:, None]
    group = torch.arange(k // 32, device=weight.device)[None, :]
    offset = ((m >> 7) * ((k // 128) * 512) + (group >> 2) * 512 + (m & 31) * 16 +
              ((m & 127) >> 5) * 4 + (group & 3))
    scale = pow2(sf[offset.reshape(-1)].reshape(rows, k // 32).long())
    return weight.double() * scale.repeat_interleave(32, dim=1)


def quantize_input(layer_input, gamma, eps):
    """Input RMSNorm (x * rms * (1 + g), BF16) then dynamic MXFP8, dequantized."""
    x = layer_input.float()
    rms = 1.0 / torch.sqrt((x * x).sum(-1, keepdim=True) / HIDDEN + eps)
    normed = (x * rms * (1.0 + gamma.float())).to(torch.bfloat16).float()
    groups = normed.view(TOKENS, HIDDEN // 32, 32)
    code = ue8m0_round_up(groups.abs().amax(-1) / 448.0)
    inverse = torch.where(code > 0, torch.exp2(127.0 - code.float()), 0.0)
    quant = (groups * inverse[..., None]).to(torch.float8_e4m3fn).double()
    return (quant * pow2(code)[..., None]).view(TOKENS, HIDDEN)


def normalized_input(layer_input, gamma, eps):
    """Input RMSNorm in FP32 and BF16 rounding, before quantization."""
    x = layer_input.float()
    rms = 1.0 / torch.sqrt((x * x).sum(-1, keepdim=True) / HIDDEN + eps)
    return (x * rms * (1.0 + gamma.float())).to(torch.bfloat16).double()


def rope(values, positions, cos_sin):
    table = cos_sin[positions.long()].double()
    cos, sin = table[:, None, :32], table[:, None, 32:]
    out = values.clone()
    x0, x1 = values[..., :32], values[..., 32:64]
    out[..., :32] = x0 * cos - x1 * sin
    out[..., 32:64] = x1 * cos + x0 * sin
    return out


def reference_projection(inputs, weights, eps_in, eps_head, activation=None):
    """Pre-quantization FP64 head outputs [8, 20, 128] (V without norm and RoPE).

    ``activation`` (dequantized MXFP8 [8, 6144]) defaults to the reference quantization of the
    input; pass an alternative to evaluate input-rounding flips.
    """
    if activation is None:
        activation = quantize_input(inputs["layer_input"], weights.input_norm, eps_in)
    weight = decode_weight(weights.projection, weights.projection_sf, 2560, HIDDEN)
    heads = (activation @ weight.T).view(TOKENS, 20, HEAD_DIM)
    gammas = [weights.q_norm] * 16 + [weights.k_norm, None, weights.qi_norm, weights.ki_norm]
    out = heads.clone()
    for head, gamma in enumerate(gammas):
        if gamma is None:
            continue
        x = heads[:, head]
        inv = 1.0 / torch.sqrt((x * x).mean(-1, keepdim=True) + eps_head)
        y = x * inv * (1.0 + gamma.double())
        out[:, head] = rope(y[:, None], inputs["positions"], inputs["cos_sin_cache"])[:, 0]
    return out


def bf16_spacing(value):
    """BF16 ulp around |value| (floor at the smallest normal)."""
    magnitude = value.abs().clamp_min(2.0 ** -126)
    return torch.exp2(torch.floor(torch.log2(magnitude)) - 7.0)


def e4m3_spacing(value):
    """Distance between adjacent E4M3 values around |value| (subnormal spacing 2^-9)."""
    magnitude = value.abs().clamp_min(2.0 ** -6)
    return torch.exp2(torch.floor(torch.log2(magnitude)) - 3.0)


def decode_nvfp4_rows(data, scale, global_scale):
    lut = torch.tensor(E2M1_LEVELS, device=data.device, dtype=torch.float64)
    codes = torch.stack((data & 15, data >> 4), dim=-1).reshape(data.shape[0], 128).long()
    scales = scale.view(torch.float8_e4m3fn).double().repeat_interleave(16, dim=-1)
    return lut[codes] * scales * global_scale


def assert_nvfp4_close(name, data, scale, reference, global_scale):
    """Scale bytes within one E4M3 step and values within one E2M1 step of the reference."""
    groups = reference.view(-1, 8, 16)
    ref_scale = groups.abs().amax(-1) / (6.0 * global_scale)
    actual_scale = scale.view(torch.float8_e4m3fn).double()
    assert torch.all((actual_scale - ref_scale).abs() <= e4m3_spacing(ref_scale) * 1.0001), (
        f"{name}: scale bytes differ from the reference by more than one E4M3 step")
    decoded = decode_nvfp4_rows(data, scale, global_scale).view(-1, 8, 16)
    unit = actual_scale[..., None] * global_scale
    level = (groups.abs() / unit.clamp_min(1e-30))
    step = torch.where(level < 2, 0.5, torch.where(level < 4, 1.0, 2.0))
    error = (decoded - groups).abs()
    bad = error > step * unit * 1.0001 + 1e-9
    assert not torch.any(bad), f"{name}: {int(bad.sum())} values off by more than one E2M1 step"


def reference_page_scores(qi_bytes, ki, ki_scale, table, kv_len):
    """FP32 page-max scores [8, pages] from the kernel's own QI and KI cache bytes."""
    pages = (kv_len + 127) // 128
    physical = table[:pages].long()
    packed = ki.view(-1, 128, 64)[physical]
    nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).view(pages, 128, 128).long()
    lut = torch.tensor(E2M1_LEVELS, device=ki.device, dtype=torch.float32)
    scales = ki_scale.view(-1, 128, 8)[physical].view(torch.float8_e4m3fn).float()
    # QMUL4: E4M3(RN, satfinite) of code * scale, as the kernel dequantizes KI.
    key = (lut[nibbles] * scales.repeat_interleave(16, -1)).clamp(-448, 448)
    key = key.to(torch.float8_e4m3fn).double()
    scores = qi_bytes.view(torch.float8_e4m3fn).double() @ key.reshape(-1, 128).T
    tokens = torch.arange(pages * 128, device=ki.device)
    queries = kv_len - TOKENS + torch.arange(TOKENS, device=ki.device)
    scores.masked_fill_(tokens[None, :] > queries[:, None], -torch.inf)
    return scores.view(TOKENS, pages, 128).amax(-1)


def reference_tail(activation, weights, layer_input, eps, all_gather):
    """OProj with decoded Wo scales, BF16 per rank, rank-ordered FP32 sum, residual, post norm."""
    weight = decode_weight(weights.output_projection, weights.output_projection_sf, HIDDEN, 2048)
    local = (activation.reshape(-1, 2048).double() @ weight.T).to(torch.bfloat16)
    parts = all_gather(local)
    total = torch.zeros_like(local, dtype=torch.float32)
    # Each rank's BF16 rounding may land one ulp of that partial away from the FP64
    # reference; under cancellation this is many ulps of the sum, so bound by the parts.
    slack = torch.zeros_like(local, dtype=torch.float32)
    for part in parts:  # rank order
        total = total + part.float()
        slack = slack + bf16_spacing(part.float()).float()
    residual = (total + layer_input.float()).to(torch.bfloat16)
    x = residual.float()
    inv = torch.rsqrt((x * x).sum(-1, keepdim=True) / HIDDEN + eps)
    gamma = 1.0 + weights.post_attention_norm.float()
    norm = (x * inv * gamma).to(torch.bfloat16)
    residual_bound = slack + bf16_spacing(x).float()
    norm_bound = residual_bound * inv * gamma.abs() + 2 * bf16_spacing(norm.float()).float()
    return residual, norm, residual_bound, norm_bound
