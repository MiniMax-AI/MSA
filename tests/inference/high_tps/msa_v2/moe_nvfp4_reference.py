"""Torch reference of the MoE half of a sparse layer with NVFP4 routed experts on TP7 and TP16.

The routed experts follow the numerics the stack README states (``inference/high_tps/msa_v2/tp16/ia_moe_q8_stack/README.md``,
section "NVFP4 routed experts"; the single-token stack applies the same rules to its one row), evaluated with the FP32
operations named there (``RN`` = FP32 rounding; the reciprocals of the activation scales, ``RN(1 / s)`` and
``RN(1 / RN(SF * s))`` below and likewise for ``s2``, are ``min(RN(1 / v), FLT_MAX)`` and 0 for ``v = 0``):

* the MoE input row ``n`` (BF16) of every token is quantized once: ``s = RN(amax * RN(1 / 2688))`` (2688 = 6 x 448,
  the largest E2M1 value times the largest E4M3 value), block scales
  ``SF = E4M3(RN(RN(blk_amax * RN(1 / 6)) * RN(1 / s)))`` per 16 values (round to nearest even, saturating at 448),
  codes ``E2M1(RN(v * RN(1 / RN(SF * s))))`` (round to nearest, ties to the even code, saturating at +-6);
* gate and up are the exact dot products of the dequantized operands (FP32 accumulation, order free) times
  ``RN(s * g1)``; ``h = BF16(a)`` with ``a = g sigmoid(1.702 g) (u + 1)``, ``g = min(gate, 7)`` and
  ``u = clamp(up, -7, 7)`` in FP32, gate and up are not rounded;
* with the checkpoint FC2 input scale ``gs``, the down projection quantizes ``h`` with the static scale and multiplies
  its FP32 partial by ``RN(RN(1 / gs) * g2)``. With dynamic quantization it uses the scale ``s2`` from the rank's slice
  and multiplies by ``RN(s2 * g2)``. Rank partials are summed in FP32 and rounded to BF16 per (token, expert);
* the RMSNorm (eps 1e-6), the router, the top-4 selection (key ``p + bias``, ties to the smaller id), the routing
  weights ``RN(RN(p / S) * 2)``, the MXFP8 shared expert and the combine are those of ``moe_mxfp8_q8``.

``g1`` / ``g2`` are the plain FP32 reciprocals ``RN(1 / v)`` of the per-expert global scales of gate / up
(``gate_up_global``) and of down (``down_global``), which ``plan()`` requires to be positive and finite. Exact sums are
evaluated in FP64 and rounded to FP32, so the kernel differs from this reference only by its FP32 accumulation order and
the rounding decisions that order can move (BF16 roundings of ``h`` and of the outputs, E4M3 / E2M1 roundings
downstream of them).
"""

from __future__ import annotations

import torch
import torch.distributed as dist

HIDDEN = 7168
TOP_EXPERTS = 4
EPS = 1.0e-6
ROUTED_SCALE = 2.0
SWIGLU_ALPHA = 1.702
SWIGLU_LIMIT = 7.0
FLT_MAX = 3.4028234663852886e38
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)

_INV_RANGE = torch.tensor(1.0 / 2688.0, dtype=torch.float32).item()
_INV_SIX = torch.tensor(1.0 / 6.0, dtype=torch.float32).item()


def _f32(v: float, device) -> torch.Tensor:
    return torch.tensor(v, dtype=torch.float32, device=device)


def e2m1_decode(packed: torch.Tensor) -> torch.Tensor:
    """uint8 [..., K/2] (two codes per byte, low nibble = even index) -> FP32 [..., K]."""

    lut = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=packed.device)
    lo, hi = lut[(packed & 0xF).long()], lut[(packed >> 4).long()]
    return torch.stack((lo, hi), dim=-1).flatten(-2)


def e4m3_decode(byte: torch.Tensor) -> torch.Tensor:
    return byte.contiguous().view(torch.float8_e4m3fn).to(torch.float32)


def e4m3_rne_satfinite(v: torch.Tensor) -> torch.Tensor:
    """FP32 >= 0 -> E4M3 value (round to nearest even, saturating at 448)."""

    return v.clamp(max=448.0).to(torch.float8_e4m3fn).to(torch.float32)


def e2m1_rne_satfinite(v: torch.Tensor) -> torch.Tensor:
    """FP32 -> nearest E2M1 value, ties to the even code, saturating at +-6; the sign of zero results is kept."""

    a = v.abs()
    m = ((a > 0.25).int() + (a >= 0.75).int() + (a > 1.25).int() + (a >= 1.75).int() + (a > 2.5).int()
         + (a >= 3.5).int() + (a > 5.0).int())
    mag = torch.tensor(E2M1_VALUES[:8], dtype=torch.float32, device=v.device)[m.long()]
    return torch.where(torch.signbit(v), -mag, mag)


def nvfp4_quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP32 rows [R, K] -> (the dequantized values without the row scale, i.e. E2M1 code x E4M3 block scale, [R, K];
    the FP32 row scales s [R, 1])."""

    R, K = x.shape
    dev = x.device
    amax = x.abs().amax(-1, keepdim=True)
    s = amax * _f32(_INV_RANGE, dev)
    inv_s = torch.where(s > 0, (1.0 / s).clamp(max=FLT_MAX), torch.zeros_like(s))
    blocks = x.view(R, K // 16, 16)
    bmax = blocks.abs().amax(-1, keepdim=True)
    sf = torch.where(bmax > 0, e4m3_rne_satfinite((bmax * _f32(_INV_SIX, dev)) * inv_s.unsqueeze(-1)),
                     torch.zeros_like(bmax))
    den = sf * s.unsqueeze(-1)
    mul = torch.where(den > 0, (1.0 / den).clamp(max=FLT_MAX), torch.zeros_like(den))
    codes = e2m1_rne_satfinite(blocks * mul)
    return (codes * sf).view(R, K), s


LEGACY_FC2_INPUT_SCALE = 16.0  # the QAT value that replaces the 1.0 placeholder of older checkpoint converters


def fc2_input_global(w: dict) -> torch.Tensor:
    """FP32 [E] static FC2 input global scale ``gs`` of the plan tensors (``down_input_global``), 1.0 mapped to 16."""

    gs = w["down_input_global"].to(torch.float32)
    return torch.where(gs == 1.0, torch.full_like(gs, LEGACY_FC2_INPUT_SCALE), gs)


_RCP_APPROX = None


def rcp_approx_ftz(x: torch.Tensor) -> torch.Tensor:
    """``rcp.approx.ftz.f32`` of every element of an FP32 CUDA tensor, evaluated by the instruction itself (a jiterator
    kernel compiled once per process with NVRTC): the production NVFP4 recipe uses this approximate reciprocal, whose
    result is not the correctly rounded one for every input."""

    global _RCP_APPROX
    if _RCP_APPROX is None:
        from torch.cuda import jiterator

        _RCP_APPROX = jiterator._create_jit_fn(
            'template <typename T> T rcp_approx(T x) { float y; '
            'asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(float(x))); return T(y); }')
    if x.device.type != "cuda" or x.dtype != torch.float32:
        raise ValueError("rcp_approx_ftz takes an FP32 CUDA tensor")
    return _RCP_APPROX(x.contiguous())


def nvfp4_quantize_rows_static(x: torch.Tensor, gs: float) -> torch.Tensor:
    """FP32 rows [R, K] -> E2M1 code x E4M3 block scale [R, K] under the static global scale ``gs`` (no row scale),
    the production recipe (MegaMoE ``nvfp4_group_sf`` / FlashInfer) with ``rcp`` = ``rcp.approx.ftz.f32``:
    ``SF = E4M3(RN(gs * RN(bmax * rcp(6))))``, codes ``E2M1(RN(v * rcp(RN(SF * rcp(gs)))))`` (0 when ``SF = 0``); the
    dequantized value is ``code * SF / gs``."""

    R, K = x.shape
    dev = x.device
    g = _f32(gs, dev)
    rcp6 = rcp_approx_ftz(_f32(6.0, dev).reshape(1))
    rcp_g = rcp_approx_ftz(g.reshape(1))
    blocks = x.view(R, K // 16, 16)
    bmax = blocks.abs().amax(-1, keepdim=True)
    sf = e4m3_rne_satfinite(g * (bmax * rcp6))
    den = sf * rcp_g
    mul = torch.where(sf > 0, rcp_approx_ftz(den), torch.zeros_like(den))
    codes = e2m1_rne_satfinite(blocks * mul)
    return (codes * sf).view(R, K)


# SM103 rcp.approx.ftz(6), and rcp.approx.ftz(SF * rcp.approx.ftz(gs)) indexed by
# nonnegative finite E4M3 scale code. A zero block scale selects a zero multiplier.
_STATIC_INV_SIX = float.fromhex("0x1.555556p-3")
_STATIC_INV_BITS = {
    16.0: (
        0x7f800000, 0x46000000, 0x45800000, 0x452aaaab, 0x45000000, 0x44cccccd, 0x44aaaaab, 0x44924925,
        0x44800000, 0x44638e39, 0x444ccccd, 0x443a2e8c, 0x442aaaab, 0x441d89d9, 0x44124925, 0x44088889,
        0x44000000, 0x43e38e39, 0x43cccccd, 0x43ba2e8c, 0x43aaaaab, 0x439d89d9, 0x43924925, 0x43888889,
        0x43800000, 0x43638e39, 0x434ccccd, 0x433a2e8c, 0x432aaaab, 0x431d89d9, 0x43124925, 0x43088889,
        0x43000000, 0x42e38e39, 0x42cccccd, 0x42ba2e8c, 0x42aaaaab, 0x429d89d9, 0x42924925, 0x42888889,
        0x42800000, 0x42638e39, 0x424ccccd, 0x423a2e8c, 0x422aaaab, 0x421d89d9, 0x42124925, 0x42088889,
        0x42000000, 0x41e38e39, 0x41cccccd, 0x41ba2e8c, 0x41aaaaab, 0x419d89d9, 0x41924925, 0x41888889,
        0x41800000, 0x41638e39, 0x414ccccd, 0x413a2e8c, 0x412aaaab, 0x411d89d9, 0x41124925, 0x41088889,
        0x41000000, 0x40e38e39, 0x40cccccd, 0x40ba2e8c, 0x40aaaaab, 0x409d89d9, 0x40924925, 0x40888889,
        0x40800000, 0x40638e39, 0x404ccccd, 0x403a2e8c, 0x402aaaab, 0x401d89d9, 0x40124925, 0x40088889,
        0x40000000, 0x3fe38e39, 0x3fcccccd, 0x3fba2e8c, 0x3faaaaab, 0x3f9d89d9, 0x3f924925, 0x3f888889,
        0x3f800000, 0x3f638e39, 0x3f4ccccd, 0x3f3a2e8c, 0x3f2aaaab, 0x3f1d89d9, 0x3f124925, 0x3f088889,
        0x3f000000, 0x3ee38e39, 0x3ecccccd, 0x3eba2e8c, 0x3eaaaaab, 0x3e9d89d9, 0x3e924925, 0x3e888889,
        0x3e800000, 0x3e638e39, 0x3e4ccccd, 0x3e3a2e8c, 0x3e2aaaab, 0x3e1d89d9, 0x3e124925, 0x3e088889,
        0x3e000000, 0x3de38e39, 0x3dcccccd, 0x3dba2e8c, 0x3daaaaab, 0x3d9d89d9, 0x3d924925, 0x3d888889,
        0x3d800000, 0x3d638e39, 0x3d4ccccd, 0x3d3a2e8c, 0x3d2aaaab, 0x3d1d89d9, 0x3d124925,
    ),
    7.0: (
        0x7f800000, 0x45600000, 0x44e00000, 0x44955555, 0x44600000, 0x44333333, 0x44155555, 0x44000000,
        0x43e00000, 0x43c71c71, 0x43b33333, 0x43a2e8ba, 0x43955555, 0x4389d89d, 0x43800000, 0x436eeeee,
        0x43600000, 0x43471c71, 0x43333333, 0x4322e8ba, 0x43155555, 0x4309d89d, 0x43000000, 0x42eeeeee,
        0x42e00000, 0x42c71c71, 0x42b33333, 0x42a2e8ba, 0x42955555, 0x4289d89d, 0x42800000, 0x426eeeee,
        0x42600000, 0x42471c71, 0x42333333, 0x4222e8ba, 0x42155555, 0x4209d89d, 0x42000000, 0x41eeeeee,
        0x41e00000, 0x41c71c71, 0x41b33333, 0x41a2e8ba, 0x41955555, 0x4189d89d, 0x41800000, 0x416eeeee,
        0x41600000, 0x41471c71, 0x41333333, 0x4122e8ba, 0x41155555, 0x4109d89d, 0x41000000, 0x40eeeeee,
        0x40e00000, 0x40c71c71, 0x40b33333, 0x40a2e8ba, 0x40955555, 0x4089d89d, 0x40800000, 0x406eeeee,
        0x40600000, 0x40471c71, 0x40333333, 0x4022e8ba, 0x40155555, 0x4009d89d, 0x40000000, 0x3feeeeee,
        0x3fe00000, 0x3fc71c71, 0x3fb33333, 0x3fa2e8ba, 0x3f955555, 0x3f89d89d, 0x3f800000, 0x3f6eeeee,
        0x3f600000, 0x3f471c71, 0x3f333333, 0x3f22e8ba, 0x3f155555, 0x3f09d89d, 0x3f000000, 0x3eeeeeee,
        0x3ee00000, 0x3ec71c71, 0x3eb33333, 0x3ea2e8ba, 0x3e955555, 0x3e89d89d, 0x3e800000, 0x3e6eeeee,
        0x3e600000, 0x3e471c71, 0x3e333333, 0x3e22e8ba, 0x3e155555, 0x3e09d89d, 0x3e000000, 0x3deeeeee,
        0x3de00000, 0x3dc71c71, 0x3db33333, 0x3da2e8ba, 0x3d955555, 0x3d89d89d, 0x3d800000, 0x3d6eeeee,
        0x3d600000, 0x3d471c71, 0x3d333333, 0x3d22e8ba, 0x3d155555, 0x3d09d89d, 0x3d000000, 0x3ceeeeee,
        0x3ce00000, 0x3cc71c71, 0x3cb33333, 0x3ca2e8ba, 0x3c955555, 0x3c89d89d, 0x3c800000,
    ),
    24.0: (
        0x7f800000, 0x46400000, 0x45c00000, 0x45800000, 0x45400000, 0x45199999, 0x45000000, 0x44db6db6,
        0x44c00000, 0x44aaaaab, 0x44999999, 0x448ba2e9, 0x44800000, 0x446c4ec4, 0x445b6db6, 0x444ccccd,
        0x44400000, 0x442aaaab, 0x44199999, 0x440ba2e9, 0x44000000, 0x43ec4ec4, 0x43db6db6, 0x43cccccd,
        0x43c00000, 0x43aaaaab, 0x43999999, 0x438ba2e9, 0x43800000, 0x436c4ec4, 0x435b6db6, 0x434ccccd,
        0x43400000, 0x432aaaab, 0x43199999, 0x430ba2e9, 0x43000000, 0x42ec4ec4, 0x42db6db6, 0x42cccccd,
        0x42c00000, 0x42aaaaab, 0x42999999, 0x428ba2e9, 0x42800000, 0x426c4ec4, 0x425b6db6, 0x424ccccd,
        0x42400000, 0x422aaaab, 0x42199999, 0x420ba2e9, 0x42000000, 0x41ec4ec4, 0x41db6db6, 0x41cccccd,
        0x41c00000, 0x41aaaaab, 0x41999999, 0x418ba2e9, 0x41800000, 0x416c4ec4, 0x415b6db6, 0x414ccccd,
        0x41400000, 0x412aaaab, 0x41199999, 0x410ba2e9, 0x41000000, 0x40ec4ec4, 0x40db6db6, 0x40cccccd,
        0x40c00000, 0x40aaaaab, 0x40999999, 0x408ba2e9, 0x40800000, 0x406c4ec4, 0x405b6db6, 0x404ccccd,
        0x40400000, 0x402aaaab, 0x40199999, 0x400ba2e9, 0x40000000, 0x3fec4ec4, 0x3fdb6db6, 0x3fcccccd,
        0x3fc00000, 0x3faaaaab, 0x3f999999, 0x3f8ba2e9, 0x3f800000, 0x3f6c4ec4, 0x3f5b6db6, 0x3f4ccccd,
        0x3f400000, 0x3f2aaaab, 0x3f199999, 0x3f0ba2e9, 0x3f000000, 0x3eec4ec4, 0x3edb6db6, 0x3ecccccd,
        0x3ec00000, 0x3eaaaaab, 0x3e999999, 0x3e8ba2e9, 0x3e800000, 0x3e6c4ec4, 0x3e5b6db6, 0x3e4ccccd,
        0x3e400000, 0x3e2aaaab, 0x3e199999, 0x3e0ba2e9, 0x3e000000, 0x3dec4ec4, 0x3ddb6db6, 0x3dcccccd,
        0x3dc00000, 0x3daaaaab, 0x3d999999, 0x3d8ba2e9, 0x3d800000, 0x3d6c4ec4, 0x3d5b6db6,
    ),
}


def down_alpha(input_global: torch.Tensor, weight_global: torch.Tensor) -> torch.Tensor:
    return ((1 / input_global.float()) * (1 / weight_global.float())).float()


def static_nvfp4_encode(h: torch.Tensor, gs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode BF16 activation rows with the measured SM103 reciprocal table for their fixture scale."""

    rows, width = h.shape
    blocks = h.float().view(rows, -1, 16)
    scales = gs.reshape(-1, 1, 1).expand(rows, 1, 1)
    bmax = blocks.abs().amax(-1, keepdim=True)
    sf = ((bmax * _STATIC_INV_SIX) * scales).clamp(max=448).to(torch.float8_e4m3fn).view(torch.uint8)
    mul = torch.empty_like(bmax)
    for value in scales.unique().tolist():
        table = torch.tensor(_STATIC_INV_BITS[value], device=h.device, dtype=torch.int32).view(torch.float32)
        mask = scales[:, 0, 0] == value
        mul[mask] = table[sf[mask].long()]
    v = blocks * torch.where(sf == 0, 0.0, mul)
    a = v.abs()
    mag = ((a > 0.25).int() + (a >= 0.75).int() + (a > 1.25).int() + (a >= 1.75).int()
           + (a > 2.5).int() + (a >= 3.5).int() + (a > 5.0).int())
    code = (mag | (torch.signbit(v).int() << 3)).view(rows, width)
    return (code[:, ::2] | (code[:, 1::2] << 4)).byte(), sf.reshape(rows, -1)


def _dot_exact(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a [R, K] @ b [N, K]^T of exactly representable products, summed in FP64, rounded to FP32."""

    return (a.double() @ b.double().T).to(torch.float32)


def _swiglu_oai(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    g = gate.clamp(max=SWIGLU_LIMIT)
    u = up.clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
    return (g * torch.sigmoid(g * SWIGLU_ALPHA)) * (u + 1.0)


def _mx_deq(payload: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    v = payload.contiguous().view(torch.float8_e4m3fn).to(torch.float32)
    s = torch.exp2(scales.to(torch.float32) - 127.0)
    return (v.view(*v.shape[:-1], scales.shape[-1], 32) * s.unsqueeze(-1)).view(v.shape)


def _qmx(x: torch.Tensor) -> torch.Tensor:
    """MXFP8 quantize-dequantize along the last dim (groups of 32, smallest e with 448 * 2^e >= amax)."""

    shp = x.shape
    g = x.reshape(*shp[:-1], shp[-1] // 32, 32)
    a = g.abs().amax(-1, keepdim=True)
    live = a > 448.0 * 2.0 ** -127
    asafe = torch.where(live, a, torch.ones_like(a))
    e = torch.ceil(torch.log2(asafe / 448.0))
    e = torch.where(448.0 * torch.exp2(e - 1) >= asafe, e - 1, e)
    e = torch.where(448.0 * torch.exp2(e) < asafe, e + 1, e).clamp(-127, 127)
    y = (g * torch.exp2(-e)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).to(torch.float32) * torch.exp2(e)
    return torch.where(live, y, torch.zeros_like(y)).reshape(shp)


def _bf(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).to(torch.float32)


def route(n: torch.Tensor, router: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-4 selection (key p + bias, ties to the smaller id) and FP32 weights RN(RN(p / S) * 2)."""

    logits = n @ router.to(torch.float32).T
    p = torch.sigmoid(logits)
    key = p + bias.to(torch.float32)
    order = torch.sort(key, dim=-1, descending=True, stable=True).indices
    sel = order[:, :TOP_EXPERTS]
    ps = torch.gather(p, 1, sel)
    w = (ps / ps.sum(-1, keepdim=True)) * ROUTED_SCALE
    return sel, w


def moe_half_reference(attn_out: torch.Tensor, residual: torch.Tensor, w: dict,
                       rs: torch.Tensor | bool | None = None, *, fc2_static: bool | None = None):
    """This rank's call of the MoE half (collective: the cross-rank sums use ``torch.distributed`` all-reduce).

    TP7 can pass the measured reciprocal RMS in ``rs``. It uses the measured encoding table when the checkpoint
    scale is present and returns the elementwise ``addends`` used by its validator. TP16 selects its static CUDA
    encoder with ``fc2_static=True`` (also accepted as the fourth positional argument) and otherwise uses row scales.
    """

    if isinstance(rs, bool):
        fc2_static, rs = rs, None
    tp7 = fc2_static is None and dist.get_world_size() == 8
    rows = attn_out.shape[0]
    z = attn_out.to(torch.float32) + residual.to(torch.float32)
    residual_out = z.to(torch.bfloat16)
    if rs is None:
        rs = torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + EPS)
    n = _bf((z * rs) * (1.0 + w["norm_weight"].to(torch.float32)))
    sel, weights = route(n, w["router"], w["bias"])

    xa, s = nvfp4_quantize_rows(n)
    g1 = 1.0 / w["gate_up_global"].to(torch.float32)
    f = w["down_fp4"].shape[-1] * 2
    gs = w.get("down_input_global") if tp7 else None
    if fc2_static:
        gs = fc2_input_global(w)
    if gs is None:
        g2 = 1.0 / w["down_global"].to(torch.float32)
    else:
        alpha2 = down_alpha(gs, w["down_global"])
    part = torch.zeros(rows, TOP_EXPERTS, HIDDEN, dtype=torch.float32, device=n.device)
    for e in torch.unique(sel.reshape(-1)).tolist():
        tok, slot = (sel == e).nonzero(as_tuple=True)
        wgu = e2m1_decode(w["gate_up_fp4"][e]) * e4m3_decode(w["gate_up_fp4_scales"][e]).repeat_interleave(16, -1)
        acc = _dot_exact(xa[tok], wgu)
        sg = s[tok] * g1[e]
        gate, up = acc[:, :f] * sg, acc[:, f:] * sg
        h = _bf(_swiglu_oai(gate, up))
        if gs is None:
            ha, s2 = nvfp4_quantize_rows(h)
            multiplier = s2 * g2[e]
        elif fc2_static:
            ha = nvfp4_quantize_rows_static(h, gs[e].item())
            multiplier = alpha2[e]
        else:
            codes, sf = static_nvfp4_encode(h, gs[e])
            ha = e2m1_decode(codes) * e4m3_decode(sf).repeat_interleave(16, -1)
            multiplier = alpha2[e]
        wdn = e2m1_decode(w["down_fp4"][e]) * e4m3_decode(w["down_fp4_scales"][e]).repeat_interleave(16, -1)
        part[tok, slot] = _dot_exact(ha, wdn) * multiplier
    dist.all_reduce(part)
    y = _bf(part)

    xq = _qmx(n)
    gu_weight = _mx_deq(w["sh_gate_up"], w["sh_gate_up_scales"])
    exact_shared = tp7 and gs is not None
    gu = _bf(_dot_exact(xq, gu_weight) if exact_shared else xq @ gu_weight.T)
    a_s = _bf(_swiglu_oai(gu[:, :f], gu[:, f:]))
    sh_weight = _mx_deq(w["sh_down"], w["sh_down_scales"])
    sh = _dot_exact(_qmx(a_s), sh_weight) if exact_shared else _qmx(a_s) @ sh_weight.T
    dist.all_reduce(sh)
    v_s = _bf(sh)

    r = y[:, 0] * weights[:, 0:1]
    for k in range(1, TOP_EXPERTS):
        r = r + y[:, k] * weights[:, k:k + 1]
    routed = _bf(r)
    hidden = (routed + v_s).to(torch.bfloat16)
    output = (hidden.to(torch.float32) + residual_out.to(torch.float32)).to(torch.bfloat16)
    result = {"hidden_states": hidden, "residual_out": residual_out, "output": output, "route_ids": sel.to(torch.int32),
              "routed": routed, "shared": v_s}
    if tp7:
        result["addends"] = torch.maximum((y * weights[..., None]).abs().amax(1), torch.maximum(routed.abs(), v_s.abs()))
    return result


__all__ = ["e2m1_decode", "e2m1_rne_satfinite", "e4m3_decode", "fc2_input_global", "moe_half_reference",
           "nvfp4_quantize_rows", "nvfp4_quantize_rows_static", "route"]
