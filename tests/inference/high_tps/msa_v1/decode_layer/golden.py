"""FP32 golden and rounding-point emulation of one decode layer, per rank (TP4 Attention shard, TP8 MoE shard).

golden: the layer's math in FP32 (FP64 for the small attention core) on the same quantized weights and KV cache
bytes, without the kernels' rounding points: no BF16 / MXFP8 / E4M3 / NVFP4 rounding of activations, the cache
decoded exactly (E2M1 code x E4M3 scale x global scale), the call's new K / V rows unquantized, an exact softmax over
the selected pages, FP32 sums.

emulation: the same layer through the documented rounding points: BF16 input RMSNorm, dynamic MXFP8 activation
(UE8M0 round-up of amax / 448), FP32 projection, head norms and RoPE, E4M3 Q, NVFP4 new K / V / KI rows (E4M3 block
scale, E2M1 round-to-nearest-even), QMUL4 cache decode (E4M3 of code x scale), one split per selected page
(P = exp2(s c - m c + log2 448) stored as E4M3, l = sum of FP32 P, BF16 split output), splits merged in slot order,
MXFP8 output (power-of-two scale 2^(floor(log2 amax) - 8), E4M3 satfinite), BF16 output-projection partial per rank,
rank-ordered FP32 TP4 sum plus the residual rounded once to BF16, BF16 post-attention RMSNorm; the MoE through the
mega MoE contract (tests/.../mega_moe/reference.py rules for any token count).

Both use the pages the kernel selected (kv_block_indexes): the exact TopK is checked by the Attention suites, and
with at most 16 visible pages every page is selected.
"""

import math

import torch

from tests.inference.high_tps.msa_v1.attention.test_backends import (
    dequantize_cache,
    reconstruct_mxfp8,
    reference_nvfp4_storage,
)
from tests.inference.high_tps.msa_v1.mega_attention import oracle
from tests.inference.high_tps.msa_v1.mega_moe import reference as moe_ref

HIDDEN, HEADS, HEAD_DIM, PAGE, TOPK = 6144, 16, 128, 128, 16
EXPERTS, TOP, INTER = 128, 4, 384
LOG2_448 = 8.807354922057604  # log2(448)
LOG2_E = 1.4426950408889634
E2M1 = torch.tensor(oracle.E2M1_LEVELS, dtype=torch.float32)


def _rms(x, eps):
    """1 / sqrt(mean(x^2) + eps) per row: FP64 sum rounded once to FP32, IEEE sqrt and division."""
    total = (x.double() * x.double()).sum(-1, keepdim=True).float()
    return 1.0 / torch.sqrt(total / x.shape[-1] + eps)


def decode_nvfp4(data, scale, global_scale=1.0):
    """Exact values of NVFP4 rows: data uint8 [..., 64], scale E4M3 bytes [..., 8] -> FP32 [..., 128]."""
    codes = torch.stack((data & 15, data >> 4), dim=-1).reshape(*data.shape[:-1], 128).long()
    scales = scale.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return E2M1.to(data.device)[codes] * scales * global_scale


def e4m3(x):
    """E4M3 round-to-nearest, satfinite."""
    return x.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()


def mxfp8_output(values):
    """The attention output MXFP8 rule: per 32 values a power-of-two scale 2^(floor(log2 amax) - 8)."""
    groups = values.reshape(*values.shape[:-1], -1, 32)
    amax = groups.abs().amax(-1, keepdim=True)
    _, exponent = torch.frexp(amax)  # amax = m * 2^exponent with m in [0.5, 1)
    scale = torch.where(amax > 0, torch.ldexp(torch.ones_like(amax), exponent - 9), torch.zeros_like(amax))
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    return (e4m3(groups / safe) * scale).reshape(values.shape)


def projection(weights, layer_input, config, *, emulate):
    """The 20 projected heads [rows, 20, 128] of this rank (16 Q, K, V, QI, KI) before head norms and RoPE: the
    input RMSNorm (BF16, then dynamic MXFP8 when emulating) times the decoded MXFP8 projection weight."""
    x = layer_input.float()
    gamma = 1.0 + weights.input_norm.float()
    if emulate:
        normed = (x * _rms(x, config.input_norm_eps) * gamma).to(torch.bfloat16).float()
        groups = normed.view(normed.shape[0], HIDDEN // 32, 32)
        code = oracle.ue8m0_round_up(groups.abs().amax(-1) / 448.0)
        inverse = torch.where(code > 0, torch.exp2(127.0 - code.float()), torch.zeros_like(code.float()))
        activation = (e4m3(groups * inverse[..., None]) * oracle.pow2(code).float()[..., None]).view_as(normed)
    else:
        activation = x * _rms(x, config.input_norm_eps) * gamma
    weight = oracle.decode_weight(weights.projection, weights.projection_sf, 2560, HIDDEN).float()
    return (activation @ weight.T).view(-1, 20, HEAD_DIM)


def heads(weights, raw, positions, cos_sin, config):
    """Q [rows, 16, 128], K, V, QI, KI [rows, 128] in FP32: head RMSNorm (1 + gamma) and RoPE."""

    def norm(x, gamma):
        return x * _rms(x, config.head_norm_eps) * (1.0 + gamma.float())

    table = cos_sin[positions.long()].float()
    cos, sin = table[:, None, :32], table[:, None, 32:]

    def rope(x):
        squeeze = x.dim() == 2
        x = x[:, None] if squeeze else x
        out = x.clone()
        x0, x1 = x[..., :32], x[..., 32:64]
        out[..., :32] = x0 * cos - x1 * sin
        out[..., 32:64] = x1 * cos + x0 * sin
        return out[:, 0] if squeeze else out

    q = rope(norm(raw[:, :16], weights.q_norm))
    k = rope(norm(raw[:, 16], weights.k_norm))
    qi = rope(norm(raw[:, 18], weights.qi_norm))
    ki = rope(norm(raw[:, 19], weights.ki_norm))
    return q, k, raw[:, 17], qi, ki


def nvfp4_rows(values, global_scale):
    """NVFP4 storage of [rows, 128] values: (data [rows, 64], scale E4M3 bytes [rows, 8])."""
    data, scale = reference_nvfp4_storage(values, global_scale)
    return data, scale.view(torch.uint8)


def request_tokens(cache_component, scale_component, table, kv_len, new_values, *, qmul4, global_scale):
    """[kv_len, 128] values of one request's tokens: the cache pages for the history, `new_values` for the last
    eight positions (None: read them from the cache too)."""
    pages = (kv_len + PAGE - 1) // PAGE
    physical = table[:pages].long()
    data = cache_component.view(torch.uint8).reshape(-1, PAGE, 64)[physical].reshape(-1, 64)[:kv_len]
    scale = scale_component.view(torch.uint8).reshape(-1, PAGE, 8)[physical].reshape(-1, 8)[:kv_len]
    if qmul4:
        tokens = dequantize_cache(data, scale.view(torch.float8_e4m3fn))
    else:
        tokens = decode_nvfp4(data, scale, global_scale)
    if new_values is not None:
        tokens = tokens.clone()
        tokens[kv_len - 8:] = new_values
    return tokens


def attention_core(q, keys, values, selection, kv_len, config, *, emulate):
    """One request's attention [8, 16, 128] over the pages its rows selected.

    q: [8, 16, 128] (E4M3 values when emulating); keys / values: [kv_len, 128] token values (QMUL4 values without the
    global scales when emulating, exact values otherwise); selection: [8, 16] logical pages in slot order, -1 unused.
    """
    rows, device = q.shape[0], q.device
    slots = selection.long()
    tokens = slots.clamp_min(0)[..., None] * PAGE + torch.arange(PAGE, device=device)
    positions = kv_len - rows + torch.arange(rows, device=device)
    valid = (slots[..., None] >= 0) & (tokens <= positions[:, None, None])
    index = tokens.clamp_max(kv_len - 1)
    k, v = keys[index], values[index]  # [8 rows, 16 slots, 128 tokens, 128]
    if not emulate:
        logits = torch.einsum("rhd,rstd->rhst", q.double(), k.double()) * config.sm_scale
        logits = logits.masked_fill(~valid[:, None], -torch.inf)
        p = torch.softmax(logits.flatten(-2), dim=-1).view_as(logits)
        return torch.einsum("rhst,rstd->rhd", p, v.double()).float()
    # The kernels' FP32 product scale_q * k_global * sm_scale * log2(e), scale_q = 1.
    c = torch.tensor(1.0, dtype=torch.float32, device=device) * config.k_dequant_scale * config.sm_scale * LOG2_E
    s = torch.einsum("rhd,rstd->rhst", q, k).masked_fill(~valid[:, None], -torch.inf)
    m = s.amax(-1)  # [rows, heads, slots]
    live = torch.isfinite(m)
    m_safe = torch.where(live, m, torch.zeros_like(m))
    p = torch.exp2(s * c + (m_safe * -c + LOG2_448)[..., None])
    l = p.sum(-1)
    split = torch.einsum("rhst,rstd->rhsd", e4m3(p), v) * config.v_dequant_scale
    split = split.to(torch.bfloat16).float()
    top = torch.where(live, m, torch.full_like(m, -torch.inf)).amax(-1, keepdim=True)
    weight = torch.where(live, torch.exp2((m - top) * c), torch.zeros_like(m))
    numerator = torch.zeros_like(split[:, :, 0])
    denominator = torch.zeros_like(l[:, :, 0])
    for slot in range(selection.shape[1]):  # merged in slot order
        numerator = numerator + split[:, :, slot] * weight[:, :, slot, None]
        denominator = denominator + l[:, :, slot] * weight[:, :, slot]
    return numerator * (1.0 / denominator)[..., None]


def output_projection(weights, attention, *, emulate):
    """This rank's output-projection partial [rows, 6144] (BF16-rounded when emulating)."""
    weight = oracle.decode_weight(weights.output_projection, weights.output_projection_sf, HIDDEN, 2048).float()
    local = attention.reshape(-1, 2048) @ weight.T
    return local.to(torch.bfloat16).float() if emulate else local


def attention_tail(partials, layer_input, weights, config, *, emulate):
    """Rank-ordered TP4 sum plus the residual (BF16 once when emulating) and the post-attention RMSNorm."""
    total = torch.zeros_like(partials[0])
    for part in partials:  # TP rank order
        total = total + part
    residual = total + layer_input.float()
    if emulate:
        residual = residual.to(torch.bfloat16).float()
    norm = residual * _rms(residual, config.post_attention_norm_eps) * (1.0 + weights.post_attention_norm.float())
    if emulate:
        norm = norm.to(torch.bfloat16).float()
    return residual, norm


def moe_partial(weights, hidden, fc2_alpha, *, emulate):
    """This rank's TP8 MoE partial of every call token [tokens, 6144] and the route ids [tokens, 4].

    emulate: the mega MoE rounding points (MXFP8 shared input, NVFP4 routed input and intermediate, BF16 shared
    FC1 outputs and result, BF16 route outputs and weights, BF16 partial); otherwise FP32 throughout.
    """
    x = hidden.float()
    raw = torch.sigmoid(x @ weights.router_weight.T)
    ids = torch.argsort(raw + weights.router_correction_bias, dim=-1, descending=True, stable=True)[:, :TOP]
    selected = raw.gather(-1, ids)
    denominator = selected.sum(-1, keepdim=True)
    route_weights = selected / torch.where(denominator > 0, denominator, torch.ones_like(denominator))
    fc1 = moe_ref.mx_decode(weights.shared_fc1_weight.view(torch.uint8), weights.shared_fc1_weight_sf)
    fc2 = moe_ref.mx_decode(weights.shared_fc2_weight.view(torch.uint8), weights.shared_fc2_weight_sf)
    if emulate:
        routed_input = moe_ref.nv_decode(*moe_ref.nv_quant(x))
        dot = moe_ref.mx_decode(*moe_ref.mx_quant(x)) @ fc1.T
        mid = moe_ref.mx_decode(*moe_ref.mx_quant(moe_ref.shared_activation(dot[:, :INTER], dot[:, INTER:])))
        shared = moe_ref.bf16_round(mid @ fc2.T)
    else:
        routed_input = x
        dot = x @ fc1.T
        shared = moe_ref.activation(dot[:, :INTER], dot[:, INTER:]) @ fc2.T
    routed = torch.zeros_like(shared)
    flat = ids.flatten()
    token_ids = torch.arange(x.shape[0], device=x.device).repeat_interleave(TOP)
    for expert in sorted(set(flat.cpu().tolist())):
        routes = torch.nonzero(flat == expert, as_tuple=True)[0]
        w1 = moe_ref.nv_decode(weights.routed_fc1_weight[expert], weights.routed_fc1_weight_sf[expert])
        w2 = moe_ref.nv_decode(weights.routed_fc2_weight[expert], weights.routed_fc2_weight_sf[expert])
        dot = routed_input[token_ids[routes]] @ w1.T * weights.routed_fc1_alpha[expert]
        act = moe_ref.activation(dot[:, :INTER], dot[:, INTER:])
        route_weight = route_weights.flatten()[routes]
        if emulate:
            down = moe_ref.bf16_round(moe_ref.nv_decode(*moe_ref.nv_quant(act)) @ w2.T * fc2_alpha[expert])
            weighted = down * moe_ref.bf16_round(route_weight)[:, None]
        else:
            weighted = (act @ w2.T * fc2_alpha[expert]) * route_weight[:, None]
        routed.index_add_(0, token_ids[routes], weighted)
    partial = shared + routed
    return (partial.to(torch.bfloat16).float() if emulate else partial), ids


def moe_output(partials, residual, *, emulate):
    """Rank-ordered TP8 sum plus the residual (each rounded once to BF16 when emulating)."""
    total = torch.zeros_like(partials[0])
    for part in partials:  # rank order 0..7
        total = total + part
    if emulate:
        return (total.to(torch.bfloat16).float() + residual.float()).to(torch.bfloat16).float()
    return total + residual.float()


def kernel_attention_output(buffers, rows):
    """The kernel's MXFP8 attention output of the first `rows` rows, decoded [rows, 16, 128]."""
    return reconstruct_mxfp8(buffers.output[:rows], buffers.output_scale)


class Errors:
    """Squared errors of kernel / emulation against the golden and of kernel against emulation, per output."""

    def __init__(self):
        self.sums = {}

    def add(self, name, kernel, emulation, golden):
        k, e, g = kernel.double(), emulation.double(), golden.double()
        values = (((k - g) ** 2).sum().item(), ((e - g) ** 2).sum().item(), ((k - e) ** 2).sum().item(),
                  (g ** 2).sum().item(), bool(torch.isfinite(k).all()))
        old = self.sums.get(name, (0.0, 0.0, 0.0, 0.0, True))
        self.sums[name] = tuple(a + b for a, b in zip(old[:4], values[:4])) + (old[4] and values[4],)


def summarize(per_rank):
    """Relative L2 errors of every output over the ranks: kernel and emulation (design) against the golden, kernel
    against emulation, the ratios kernel / design and gap / design."""
    total = {}
    for sums in per_rank:
        for name, values in sums.items():
            old = total.get(name, (0.0, 0.0, 0.0, 0.0, True))
            total[name] = tuple(a + b for a, b in zip(old[:4], values[:4])) + (old[4] and values[4],)
    out = {}
    for name, (kernel, design, gap, reference, finite) in total.items():
        scale = math.sqrt(max(reference, 1e-300))
        k, e, d = math.sqrt(kernel) / scale, math.sqrt(design) / scale, math.sqrt(gap) / scale
        out[name] = dict(kernel=k, design=e, gap=d, ratio=k / max(e, 1e-300), gap_ratio=d / max(e, 1e-300),
                         finite=finite)
    return out
