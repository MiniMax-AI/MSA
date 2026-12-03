"""Golden and two-level gates of the multi-request expert-major MoE layer (TP8, N = 8 B tokens).

Rank ``r`` of eight holds the intermediate rows ``[640 r, 640 r + 640)`` (``F_SLICE``) of every routed expert and of the
shared expert. The numerics of one call, evaluated here with exact sums in FP64 and rounded where the layer
rounds (``RN`` = FP32 round to nearest even):

* NORM: ``z = x + r`` (FP32), ``residual_out = BF16(z)``, ``rs`` = torch's reciprocal root of ``mean(z^2) + 1e-6``,
  ``n = BF16(RN(RN(z rs) (1 + gamma)))``; ``xq`` = MXFP8 of ``n`` (UE8M0 per 32: the smallest ``e`` with
  ``448 2^e >= amax``; E4M3 codes RN, saturating); ``xq4`` = NVFP4 of ``n`` (``s = RN(amax RN(1/2688))``, E4M3 block
  scale per 16 ``E4M3(RN(RN(bmax RN(1/6)) RN(1/s)))``, E2M1 codes ``E2M1(RN(v RN(1 / RN(SF s))))``).
* ROUTER / ROUTE: FP32 logits use the BF16-rounded checkpoint gate and BF16 input; sigmoid and bias precede
  top-4 by descending key, ties to the smaller expert id; weights ``RN(RN(p_k / S) 2)`` with
  ``S = ((p_0 + p_1) + p_2) + p_3`` in selection order.
* NVFP4 routed experts: ``gate = RN(RN(acc) RN(s_t g1))`` (``acc`` the exact dot product of the dequantized operands,
  ``g1 = RN(1 / gate_up_global)``), ``up`` likewise, ``h = BF16(SwiGLU(gate, up))`` (FP32 SwiGLU-OAI), the Down input
  ``h`` quantized to NVFP4 per (token, expert) over the rank slice with the expert input global scale, partial ``= dot x alpha2[e]``.
* MXFP8 routed experts (dense-FFN layers, ``E < 384``) and the shared expert: gate / up = ``BF16(RN(acc))``, the
  SwiGLU in FP32 (routed: ``h`` kept in FP32; shared: ``a_s = BF16(.)``), the Down input quantized to MXFP8.
* FIN / OWNER: ``m = Sum_s w_s p_s + sh`` per rank, the eight ranks summed and rounded once to BF16 (``hidden``);
  ``output = BF16(hidden + residual_out)``; a capture row ``aux`` equals ``output``. A layer without a shared expert
  adds +0.

Router logit gate (``router_logit_gate``, a verdict of every checked call): the kernel's logits (its four
split partial records summed in split order) within the FP32 accumulation bound of the exact BF16 dot product.

Level 1 (``level1``): every quantization point -- xq (codes, UE8M0), xq4 (codes, E4M3 scales, s_t), the route (ids and
weights), the shared activation ``a_s`` and its MXFP8 image, the routed activation ``h`` and its NVFP4 / MXFP8 Down
image -- equals the reference value element by element, or carries a certificate: its exact value lies closer to the
rounding boundary than the FP32 accumulation error bound of that point (the selection keys of the fourth / fifth
expert for the route). An image computed from a kernel intermediate must equal the reference image of that
intermediate bit for bit. Level 2 (``level2``): the golden evaluated with the kernel's own intermediates (rs, route,
h, a_s) and FP64 sums; hidden / output / aux within 2 BF16 ulps of the addends, residual_out and route_ids bit for
bit. Both levels are diagnostics (reported, never a verdict).

Acceptance (``end_to_end`` on the golden of ``single_request_substitutes``): as the single-request stack's MoE
check, the golden evaluated with the kernel's own rs / h / a_s and its top-4 selection (the routing is functional
semantics: a selection that differs from the reference's is reported, not failed); every row of hidden / output / aux
within ``MOE_MAX_REL`` relative L2 and finite. Everything else (ulp distances, residual_out, route flips) is reported,
and so is the same row comparison against the golden evaluated from the inputs alone (every quantization point at its
reference value, the kernel's top-4 selection).

The arena record decoders (``decode_*``) and the expert table model (``build_table``) restate the layer's record
formats and its table construction. The cross-rank sums go through ``reduce`` (default: ``torch.distributed``
all-reduce when a process group is up, else the identity), so the small-size self-tests run on one CPU process.
"""

from __future__ import annotations

import ctypes
import math
import struct
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
import torch.distributed as dist

from tests.inference.high_tps.msa_v2.moe_nvfp4_reference import (
    e2m1_decode,
    static_nvfp4_encode,
    down_alpha,
    e4m3_decode,
    e4m3_rne_satfinite,
)
from tests.inference.high_tps.msa_v2.tp7_batch_reference import MOE_MAX_REL

HIDDEN = 7168
F_SLICE = 640
EXPERTS = 384
TOP_EXPERTS = 4
WORLD = 8
OWNER_ROWS = HIDDEN // WORLD
TOKEN_CAPACITY = 512
GROUP_CAP = 32  # tokens per NVFP4 expert group
CHUNK_TOKENS = 64  # tokens per MXFP8 chunk / shared block
SUB_ROWS = 8  # packed sub-block rows
EPS = 1.0e-6
ROUTED_SCALE = 2.0
SWIGLU_ALPHA = 1.702
SWIGLU_LIMIT = 7.0
FLT_MAX = 3.4028234663852886e38
_INV_RANGE = torch.tensor(1.0 / 2688.0, dtype=torch.float32).item()
_INV_SIX = torch.tensor(1.0 / 6.0, dtype=torch.float32).item()

# The acceptance gate (end_to_end): per-row relative L2 of hidden / output / aux against the staged golden within
# MOE_MAX_REL (tp7_batch_reference, as tests/inference/high_tps/msa_v2/test_ia_moe_q8_dcp8_tp8.py).
# Diagnostic bounds of level1 / level2 (reported).
MAX_ULPS = 2.0  # hidden / output / aux, BF16 ulps of the addends
MAX_FRAC = 2.0e-3  # share of elements more than 1 ulp apart
MAX_REL = MOE_MAX_REL  # row relative L2
RS_MAX_ULPS = 8.0  # the kernel's rs against torch's, FP32 ulps
EPS_MULT = 16.0  # FP32 accumulation bound: EPS_MULT 2^-24 x (row RMS of the accumulated values | sum of |products|)
SWIGLU_F32_ULPS = 8.0  # FP32 SwiGLU evaluation differences (expf-based sigmoid in the kernel)
SIGMOID_F32_ULPS = 4.0  # FP32 sigmoid evaluation differences of the route probabilities
MAX_ENUM = 64



class MoeArgsMx(ctypes.Structure):
    """The MoE kernel's argument block (moe_m3_abi.h MoeArgsMx; test_tp7_batch_moe_layout pins the field order and
    the size): tp7_batch_validation's delayed check sets delay_ns and trace in a call's MoE blobs at its offsets."""

    _fields_ = (
        [("rank", ctypes.c_int), ("nvfp4", ctypes.c_int), ("requests", ctypes.c_void_p)]
        + [("peers", ctypes.c_void_p * WORLD)]
        + [(name, ctypes.c_void_p) for name in (
            "attn_out", "residual_in", "norm_weight", "bias", "router_pages", "gu_pages",
            "down_pages", "hidden_states", "residual_out", "output", "route_ids", "ia_arena",
            "aux_out", "sh_gu_pages", "sh_down_pages", "g1", "alpha2", "down_input_global", "trace")]
        + [("delay_ns", ctypes.c_int), ("reserved", ctypes.c_int)]
    )


# Arena record formats (moe_m3_abi.h).
NORM_RS_REPS = 4
NORM_RS_STRIDE = 128
ROUTE_TOK_BYTES = 32
ROUTER_SPLITS = 4
HREC_RECORDS = F_SLICE // 16 * 6  # 240 records of three values per (token, selection)
XQ_PITCH = HIDDEN + 16  # the MXFP8 row at the shared GU's staging pitch
XQ4_STRIDE = 4096
XQ4_SCALE_OFF = HIDDEN // 2
XQ4_TOK_SCALE_OFF = XQ4_SCALE_OFF + HIDDEN // 16
DN_IMG_BYTES = 11776  # an NVFP4 group's Down B image
DN_IMG_SCALES_REL = (F_SLICE // 32) * GROUP_CAP * 16
DN_IMG_SCALE_PITCH = F_SLICE // 16  # the quantiser stores token j's 40 block scales at + 40 j (48 B reserved each)
QMX_ROW_STRIDE = F_SLICE + 48  # Qmx rows of the MXFP8 Down images
QMX_BYTES = 46592
QMX_SCL_REL = CHUNK_TOKENS * QMX_ROW_STRIDE
GROUPS_CAP = 448
CHUNKS_CAP = 416
SUBBLOCKS_CAP = 592
STAMP_NAMES = ("entry", "norm", "router", "route", "table", "pack", "gu", "down", "fin", "owner", "tail")

# Kind of a layer: "nvfp4" (384 NVFP4 routed experts) or "mxfp8" (E MXFP8 routed experts; E < 384 the dense-FFN form).
NVFP4_KEYS = ("norm_weight", "router", "bias", "gate_up_fp4", "gate_up_fp4_scales", "down_fp4", "down_fp4_scales",
              "gate_up_global", "down_global", "down_input_global", "sh_gate_up", "sh_gate_up_scales", "sh_down", "sh_down_scales")
MXFP8_KEYS = ("norm_weight", "router", "bias", "gate_up", "gate_up_scales", "down", "down_scales", "sh_gate_up",
              "sh_gate_up_scales", "sh_down", "sh_down_scales")
SHARED_KEYS = ("sh_gate_up", "sh_gate_up_scales", "sh_down", "sh_down_scales")


def has_shared(w: dict) -> bool:
    present = [w.get(k) is not None for k in SHARED_KEYS]
    if any(present) and not all(present):
        raise ValueError("the shared expert needs all four tensors or none")
    return all(present)


# ============================================================================================ synthetic layers
E4M3_SCALE_LOW, E4M3_SCALE_HIGH = 0x28, 0x48
UE8M0_LOW, UE8M0_HIGH = 118, 126


def make_generator(device, seed: int) -> torch.Generator:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return g


def _bf16(shape, g, scale):
    return (torch.randn(shape, generator=g, device=g.device) * scale).to(torch.bfloat16)


def _f32(shape, g, scale):
    return torch.randn(shape, generator=g, device=g.device) * scale


def _e4m3_bytes(shape, g, scale):
    return (torch.randn(shape, generator=g, device=g.device) * scale).to(torch.float8_e4m3fn).view(torch.uint8)


def _byte_range(shape, g, lo, hi):
    return torch.randint(lo, hi + 1, shape, dtype=torch.uint8, generator=g, device=g.device)


def make_mxfp8_weights(device, seed: int, rank: int, experts: int = EXPERTS) -> dict:
    """MXFP8 plan tensors of a rank: router / bias / norm replicated, the expert slices rank-local (the TP8 MoE
    tests' synthetic layer: the same generator streams, so a seed gives the same bytes in every process)."""

    g = make_generator(device, seed)
    local = make_generator(device, seed + 1000 + rank)
    gu_rows, groups = 2 * F_SLICE, HIDDEN // 32
    w = {
        "norm_weight": None,
        "router": _f32((EXPERTS, HIDDEN), g, 0.02),  # the FP32 checkpoint gate; BF16(.) = the BF16 router rows
        "bias": _f32((EXPERTS,), g, 0.1),
        "gate_up": _e4m3_bytes((experts, gu_rows, HIDDEN), local, 0.5),
        "gate_up_scales": _byte_range((experts, gu_rows, groups), local, UE8M0_LOW, UE8M0_HIGH),
        "down": _e4m3_bytes((experts, HIDDEN, F_SLICE), local, 0.5),
        "down_scales": _byte_range((experts, HIDDEN, F_SLICE // 32), local, UE8M0_LOW, UE8M0_HIGH),
        "sh_gate_up": _e4m3_bytes((gu_rows, HIDDEN), local, 0.5),
        "sh_gate_up_scales": _byte_range((gu_rows, groups), local, UE8M0_LOW, UE8M0_HIGH),
        "sh_down": _e4m3_bytes((HIDDEN, F_SLICE), local, 0.5),
        "sh_down_scales": _byte_range((HIDDEN, F_SLICE // 32), local, UE8M0_LOW, UE8M0_HIGH),
    }
    w["norm_weight"] = _bf16((HIDDEN,), g, 0.1)
    return w


def make_nvfp4_weights(device, seed: int, rank: int, *, per_expert_scale: bool = False) -> dict:
    """NVFP4 plan tensors of a rank (384 routed experts) with the MXFP8 shared expert."""

    base = make_mxfp8_weights(device, seed, rank, experts=1)
    g = make_generator(device, seed + 3000)
    local = make_generator(device, seed + 2000 + rank)
    w = {k: base[k] for k in ("norm_weight", "router", "bias", *SHARED_KEYS)}
    gu_rows = 2 * F_SLICE
    w["gate_up_fp4"] = _byte_range((EXPERTS, gu_rows, HIDDEN // 2), local, 0, 255)
    w["gate_up_fp4_scales"] = _byte_range((EXPERTS, gu_rows, HIDDEN // 16), local, E4M3_SCALE_LOW, E4M3_SCALE_HIGH)
    w["down_fp4"] = _byte_range((EXPERTS, HIDDEN, F_SLICE // 2), local, 0, 255)
    w["down_fp4_scales"] = _byte_range((EXPERTS, HIDDEN, F_SLICE // 16), local, E4M3_SCALE_LOW, E4M3_SCALE_HIGH)
    w["gate_up_global"] = 64.0 + 64.0 * torch.rand((EXPERTS,), generator=g, device=device, dtype=torch.float32)
    w["down_global"] = 64.0 + 64.0 * torch.rand((EXPERTS,), generator=g, device=device, dtype=torch.float32)
    w["down_input_global"] = torch.full_like(w["down_global"], 16.0)
    if per_expert_scale:
        w["down_input_global"][::2] = 7.0
    return w


def make_dense_weights(device, seed: int, rank: int, shared: str = "none") -> dict:
    """The dense-FFN form (layer 0): four MXFP8 experts, router zero, bias 1 on experts 0..3. ``shared``: "none" (the
    multi-request layer's dense form: no shared expert) or "zero" (an all-zero shared expert)."""

    w = make_mxfp8_weights(device, seed, rank, experts=4)
    route_dense(w)
    for k in SHARED_KEYS:
        w[k] = torch.zeros_like(w[k]) if shared == "zero" else None
    if shared not in ("none", "zero"):
        raise ValueError("shared must be 'none' or 'zero'")
    return w


def route_dense(w: dict) -> None:
    """Router zero (FP32 gate, BF16 zeros) and bias 1 on experts 0..3: every token selects experts 0, 1, 2, 3
    with weight 0.5."""

    w["router"] = torch.zeros_like(w["router"], dtype=torch.float32)
    bias = torch.zeros_like(w["bias"])
    bias[:TOP_EXPERTS] = 1.0
    w["bias"] = bias


def route_bias0(w: dict) -> None:
    """The seeded router with the bias zeroed (independent routing)."""

    w["bias"] = w["bias"] * 0.0


def make_inputs(device, seed: int, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = make_generator(device, seed)
    return _bf16((n, HIDDEN), g, 1.0), _bf16((n, HIDDEN), g, 1.0)


def zipf_sets(n: int, seed: int, s: float = 0.8) -> list[list[int]]:
    """Per token four distinct experts drawn from a Zipf(s) law over a random permutation of the experts."""

    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    p = torch.arange(1, EXPERTS + 1, dtype=torch.float64).pow(-s)
    p = p / p.sum()
    perm = torch.randperm(EXPERTS, generator=g)
    return [sorted(perm[torch.multinomial(p, TOP_EXPERTS, replacement=False, generator=g)].tolist())
            for _ in range(n)]


def design_route(w: dict, n_rows: torch.Tensor, sets: list[list[int]]) -> torch.Tensor:
    """Router rows / bias such that token t selects exactly sets[t] (bias 1 on every selected expert; the row of
    expert e is the sum of beta n[t] over its tokens). The FP32 rows are rounded to BF16 by the packer and the golden. Returns the expected ids (int64 [N, 4], ascending)."""

    device = n_rows.device
    g = make_generator(device, 777)
    router = _f32((EXPERTS, HIDDEN), g, 0.02)
    bias = torch.randn((EXPERTS,), generator=g, device=device) * 0.1
    rows: dict[int, list[torch.Tensor]] = {}
    for t, es in enumerate(sets):
        for k, e in enumerate(es):
            rows.setdefault(e, []).append(0.002 * (1.0 + 0.1 * k) * n_rows[t])
    for e, vs in rows.items():
        router[e] = torch.stack(vs).sum(0)
        bias[e] = 1.0
    w["router"], w["bias"] = router.float().contiguous(), bias
    return torch.tensor(sets, dtype=torch.int64, device=device)


# ============================================================================================ number formats
def bf16_round(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).to(torch.float32)


def swiglu_f32(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    g = gate.clamp(max=SWIGLU_LIMIT)
    u = up.clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
    return (g * torch.sigmoid(g * SWIGLU_ALPHA)) * (u + 1.0)


def swiglu64(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    g = gate.double().clamp(max=SWIGLU_LIMIT)
    u = up.double().clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
    return g / (1.0 + torch.exp(-SWIGLU_ALPHA * g)) * (u + 1.0)


def swiglu_grad64(gate: torch.Tensor, up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """|d SwiGLU / d gate|, |d SwiGLU / d up| (zero where the clamp holds)."""

    g64, u64 = gate.double(), up.double()
    gc = g64.clamp(max=SWIGLU_LIMIT)
    uc = u64.clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
    s = torch.sigmoid(SWIGLU_ALPHA * gc)
    dg = torch.where(g64 < SWIGLU_LIMIT, (s + gc * SWIGLU_ALPHA * s * (1 - s)) * (uc + 1.0), torch.zeros_like(g64))
    du = torch.where((u64 > -SWIGLU_LIMIT) & (u64 < SWIGLU_LIMIT), gc * s, torch.zeros_like(u64))
    return dg.abs(), du.abs()


def ulp_bf16(v: torch.Tensor) -> torch.Tensor:
    """BF16 ulp of |v| (FP64; 2^-133 at zero)."""

    a = v.double().abs()
    e = torch.floor(torch.log2(torch.where(a > 0, a, torch.ones_like(a))))
    return torch.where(a > 0, torch.exp2(e - 7), torch.full_like(a, 2.0 ** -133))


def ulp_f32(v: torch.Tensor) -> torch.Tensor:
    a = v.double().abs().clamp_min(2.0 ** -126)
    return torch.exp2(torch.floor(torch.log2(a)) - 23)


def mx_exponent(amax: torch.Tensor) -> torch.Tensor:
    """UE8M0 exponent of a group (int32): the smallest e with 448 2^e >= amax, on the FP32 bits of amax (-127 when
    448 2^-127 >= amax: a zero group). For BF16-valued amax this is the BF16 rule of the NORM / shared quantizers."""

    bits = amax.float().contiguous().view(torch.int32).to(torch.int64) & 0x7FFFFFFF
    be = bits >> 23
    m = bits & 0x7FFFFF
    zero = (be < 8) | ((be == 8) & (m <= 0x600000))
    e = (be - 127 - 8 + (m > 0x600000).to(torch.int64)).clamp(max=127)
    return torch.where(zero, torch.full_like(e, -127), e).to(torch.int32)


def pow2(k: torch.Tensor) -> torch.Tensor:
    """2^k as FP32 for integer k in [-149, 127], built from the bits (exact, subnormals included)."""

    k = k.to(torch.int32)
    normal = torch.bitwise_left_shift((k + 127).clamp(1, 254), 23)
    sub = torch.bitwise_left_shift(torch.ones_like(k), (k + 149).clamp(0, 22))
    return torch.where(k >= -126, normal, sub).view(torch.float32)


def mx_encode(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """MXFP8 of FP32 values along the last dim: (E4M3 codes uint8 [..., K], UE8M0 bytes uint8 [..., K / 32]); a
    group with exponent -127 stores zero codes."""

    shp = x.shape
    g = x.float().reshape(*shp[:-1], shp[-1] // 32, 32)
    e = mx_exponent(g.abs().amax(-1))
    mul = pow2(-e).unsqueeze(-1)
    codes = (g * mul).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    codes = torch.where((e == -127).unsqueeze(-1), torch.zeros_like(codes), codes)
    return codes.reshape(shp), (e + 127).to(torch.uint8)


def mx_decode(codes: torch.Tensor, scale_bytes: torch.Tensor) -> torch.Tensor:
    v = codes.contiguous().view(torch.float8_e4m3fn).to(torch.float32)
    s = torch.exp2(scale_bytes.to(torch.float32) - 127.0)
    return (v.view(*v.shape[:-1], scale_bytes.shape[-1], 32) * s.unsqueeze(-1)).view(v.shape)


def mx_values(x: torch.Tensor) -> torch.Tensor:
    return mx_decode(*mx_encode(x))


def mx_scale_bf16_bits(scale_bytes: torch.Tensor) -> torch.Tensor:
    """The BF16 scale words of the Qmx images: 2^(byte - 127) as BF16 bits (byte 0: 0x0040)."""

    b = scale_bytes.to(torch.int32)
    return torch.where(b == 0, torch.full_like(b, 0x0040), b << 7)


def nvfp4_encode_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """NVFP4 of FP32 rows [R, K]: (codes uint8 [R, K / 2], low nibble = even element; E4M3 block scales uint8
    [R, K / 16]; FP32 row scales s [R])."""

    x = x.float()
    R, K = x.shape
    amax = x.abs().amax(-1, keepdim=True)
    s = amax * torch.tensor(_INV_RANGE, dtype=torch.float32, device=x.device)
    inv_s = torch.where(s > 0, (1.0 / s).clamp(max=FLT_MAX), torch.zeros_like(s))
    blocks = x.view(R, K // 16, 16)
    bmax = blocks.abs().amax(-1, keepdim=True)
    sf = torch.where(bmax > 0, e4m3_rne_satfinite((bmax * torch.tensor(_INV_SIX, device=x.device)) * inv_s.unsqueeze(-1)),
                     torch.zeros_like(bmax))
    den = sf * s.unsqueeze(-1)
    mul = torch.where(den > 0, (1.0 / den).clamp(max=FLT_MAX), torch.zeros_like(den))
    v = blocks * mul
    # E2M1 magnitude index of |v| (round to nearest, ties to the even code, saturating at 6)
    a = v.abs()
    idx = ((a > 0.25).int() + (a >= 0.75).int() + (a > 1.25).int() + (a >= 1.75).int() + (a > 2.5).int()
           + (a >= 3.5).int() + (a > 5.0).int())
    code = (idx | (torch.signbit(v).int() << 3)).view(R, K)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).to(torch.uint8)
    return packed, sf.view(R, K // 16).to(torch.float8_e4m3fn).view(torch.uint8), s.view(R)


def nvfp4_decode_rows(codes: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """code x block scale [R, K] (the row scale not applied)."""

    return e2m1_decode(codes) * e4m3_decode(sf).repeat_interleave(16, -1)


def mx_dequant_weight(payload: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return mx_decode(payload, scales)


def nvfp4_dequant_weight(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return nvfp4_decode_rows(codes, scales)


# ============================================================================================ arena records
def _u32(raw: torch.Tensor) -> torch.Tensor:
    """uint8 [..., 4 k] -> the little-endian 32-bit words as int64 [..., k] (unsigned)."""

    return raw.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF


def _f32_of_words(words: torch.Tensor) -> torch.Tensor:
    w = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
    return w.view(torch.float32)


def decode_norm_rs(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """uint8 [N, 512] (4 replicas of 128 B: {rs, epoch}) -> (rs [N, 1] FP32 of replica 0, epochs [N, 4], replicas
    equal)."""

    w = _u32(raw).view(raw.shape[0], NORM_RS_REPS, NORM_RS_STRIDE // 4)
    rs = _f32_of_words(w[:, 0, 0]).clone().view(-1, 1)
    same = bool((w[:, :, 0] == w[:, :1, 0]).all())
    return rs, w[:, :, 1], same


def decode_route(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """uint8 [N, 32] ({ids01, ids23, w0, epoch}, {w1, w2, w3, epoch}) -> (ids int64 [N, 4], weights FP32 [N, 4],
    epochs [N, 2])."""

    w = _u32(raw).view(raw.shape[0], 2, 4)
    ids = torch.stack((w[:, 0, 0] & 0xFFFF, w[:, 0, 0] >> 16, w[:, 0, 1] & 0xFFFF, w[:, 0, 1] >> 16), -1)
    wt = _f32_of_words(torch.stack((w[:, 0, 2], w[:, 1, 0], w[:, 1, 1], w[:, 1, 2]), -1)).clone()
    return ids, wt, torch.stack((w[:, 0, 3], w[:, 1, 3]), -1)


def decode_router_partials(raw: torch.Tensor, experts: int = EXPERTS) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 [N, 4 x E x 8] ({partial, epoch} per token, split, expert) -> (partials FP32 [N, 4, E], epochs)."""

    w = _u32(raw).view(raw.shape[0], ROUTER_SPLITS, experts, 2)
    return _f32_of_words(w[..., 0]).clone(), w[..., 1]


def decode_h_records(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 [..., 240 x 16] tagged activation records of one (token, selection) -> (h FP32 [..., 640], tags
    [..., 240]). Record 6 c + r of 16-channel chunk c holds channels 16 c + 3 r .. + 2 (the sixth one channel)."""

    lead = raw.shape[:-1]
    w = _u32(raw).view(*lead, HREC_RECORDS, 4)
    vals = _f32_of_words(w[..., :3])
    r = torch.arange(HREC_RECORDS, device=raw.device)
    c0 = 16 * (r // 6) + 3 * (r % 6)
    full = (r % 6) < 5
    h = torch.zeros(*lead, F_SLICE, dtype=torch.float32, device=raw.device)
    h[..., c0] = vals[..., 0]
    h[..., c0[full] + 1] = vals[..., full, 1]
    h[..., c0[full] + 2] = vals[..., full, 2]
    return h, w[..., 3]


# A 32-element MXFP8 group at the staging pitch: word w (4 codes) holds elements XQ_WORD_START[w] .. + 3 (the
# mma.sync B-fragment order the NORM stores: quarter q of the group at words 4 (q & 1) + (q >> 1) and + 2).
XQ_WORD_START = (0, 16, 4, 20, 8, 24, 12, 28)


def decode_xq_pitched(raw: torch.Tensor) -> torch.Tensor:
    """uint8 [N, 7184] MXFP8 rows at the staging pitch -> codes uint8 [N, 7168] in element order."""

    n = raw.shape[0]
    grp = raw[:, :HIDDEN].reshape(n, HIDDEN // 32, 8, 4)
    out = torch.empty(n, HIDDEN // 32, 32, dtype=torch.uint8, device=raw.device)
    for w, start in enumerate(XQ_WORD_START):
        out[:, :, start:start + 4] = grp[:, :, w, :]
    return out.view(n, HIDDEN)


def decode_xq4(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """uint8 [N, 4096] -> (codes [N, 3584], E4M3 scales [N, 448], s_t FP32 [N])."""

    s = raw[:, XQ4_TOK_SCALE_OFF:XQ4_TOK_SCALE_OFF + 4].contiguous().view(torch.float32).view(-1).clone()
    return raw[:, :XQ4_SCALE_OFF].clone(), raw[:, XQ4_SCALE_OFF:XQ4_TOK_SCALE_OFF].clone(), s


def decode_act(raw: torch.Tensor) -> torch.Tensor:
    """uint8 [N, 1280] the shared activation rows -> FP32 [N, 640] (BF16 values)."""

    return raw.contiguous().view(torch.bfloat16).view(raw.shape[0], F_SLICE).float()


def decode_group_image(raw: torch.Tensor, npad: int, compact: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack the FP4 payload and token-major E4M3 block scales."""

    kcols = F_SLICE // 32
    codes = raw[:kcols * npad * 16].view(kcols, npad, 16).permute(1, 0, 2).reshape(npad, kcols * 16)
    offset = kcols * npad * 16 if compact else DN_IMG_SCALES_REL
    scales = raw[offset:offset + npad * DN_IMG_SCALE_PITCH].view(npad, DN_IMG_SCALE_PITCH)
    return codes.clone(), scales.clone()


def decode_qmx_image(raw: torch.Tensor, rows: int = CHUNK_TOKENS) -> tuple[torch.Tensor, torch.Tensor]:
    """A Qmx image of 64 rows (uint8 [46592]: rows of 688 B with the 640 codes in element order, then BF16 scale
    words [20][64]) -> (codes [rows, 640], BF16 scale bits int64 [rows, 20])."""

    codes = raw[:CHUNK_TOKENS * QMX_ROW_STRIDE].view(CHUNK_TOKENS, QMX_ROW_STRIDE)[:rows, :F_SLICE]
    scl = raw[QMX_SCL_REL:QMX_SCL_REL + (F_SLICE // 32) * CHUNK_TOKENS * 2].contiguous().view(torch.int16)
    bits = scl.to(torch.int64).view(F_SLICE // 32, CHUNK_TOKENS).T[:rows] & 0xFFFF
    return codes.clone(), bits.clone()


# ============================================================================================ expert table
@dataclass
class ExpertTable:
    """The (expert -> entries) table of one call: entry i = 4 t + s; list[eoff[e] + j] = i in increasing i;
    pos[i] = j; NVFP4 groups of <= 32 entries (gid = gbase[e] + q), packed 8-row sub-blocks (sb[e]), MXFP8 chunks of
    <= 64 entries (cid = cbase[e] + c)."""

    count: list[int]
    eoff: list[int]
    lst: list[int]
    pos: list[int]
    gbase: list[int]
    sb: list[int]
    cbase: list[int]
    groups: list[tuple[int, int, int, int, int, int]] = field(default_factory=list)  # (gid, e, q, n, npad, list0)
    chunks: list[tuple[int, int, int, int, int]] = field(default_factory=list)  # (cid, e, c, n, list0)

    def entry_of(self, list_pos: int) -> tuple[int, int]:
        i = self.lst[list_pos]
        return i // TOP_EXPERTS, i % TOP_EXPERTS

    def packed_subblock(self, e: int, q: int) -> int:
        return self.sb[e] + q * (GROUP_CAP // SUB_ROWS)


def build_table(route_ids: torch.Tensor, experts: int = EXPERTS) -> ExpertTable:
    ent = route_ids.reshape(-1).to(torch.int64).cpu()
    if ent.numel() and (int(ent.min()) < 0 or int(ent.max()) >= experts):
        raise ValueError("route ids outside the experts")
    count = torch.bincount(ent, minlength=experts)[:experts]
    order = torch.sort(ent, stable=True).indices
    eoff = [0]
    for c in count.tolist():
        eoff.append(eoff[-1] + c)
    lst = order.tolist()
    pos = [0] * ent.numel()
    for j, i in enumerate(lst):
        pos[i] = j - eoff[int(ent[i])]

    def scan(div: int) -> list[int]:
        out = [0]
        for c in count.tolist():
            out.append(out[-1] + (c + div - 1) // div)
        return out

    t = ExpertTable(count=count.tolist(), eoff=eoff, lst=lst, pos=pos, gbase=scan(GROUP_CAP), sb=scan(SUB_ROWS),
                    cbase=scan(CHUNK_TOKENS))
    for e in range(experts):
        ne = t.count[e]
        for q in range((ne + GROUP_CAP - 1) // GROUP_CAP):
            n = min(GROUP_CAP, ne - q * GROUP_CAP)
            t.groups.append((t.gbase[e] + q, e, q, n, (n + 7) & ~7, eoff[e] + q * GROUP_CAP))
        for c in range((ne + CHUNK_TOKENS - 1) // CHUNK_TOKENS):
            t.chunks.append((t.cbase[e] + c, e, c, min(CHUNK_TOKENS, ne - c * CHUNK_TOKENS),
                             eoff[e] + c * CHUNK_TOKENS))
    return t


def table_within_caps(t: ExpertTable) -> bool:
    return t.gbase[-1] <= GROUPS_CAP and t.cbase[-1] <= CHUNKS_CAP and t.sb[-1] <= SUBBLOCKS_CAP


# ============================================================================================ all-gather packets
def encode_packet_page(values: list[int], generation: int, epoch: int) -> list[list[int]]:
    """The 9 records (4 uint32 words each) of one 64-row page: data record r = rows 8 r .. + 7 as BF16 bits (two per
    word, the even row low), bit 31 of word 3 = generation, the displaced sign bit = bit r of header word 0; header =
    {signs, generation, 0, epoch}."""

    assert len(values) == 64
    recs, signs = [], 0
    for r in range(8):
        words = [(values[8 * r + 2 * k] & 0xFFFF) | ((values[8 * r + 2 * k + 1] & 0xFFFF) << 16) for k in range(4)]
        signs |= ((words[3] >> 31) & 1) << r
        words[3] = (words[3] & 0x7FFFFFFF) | ((generation & 1) << 31)
        recs.append(words)
    recs.append([signs, generation & 1, 0, epoch & 0xFFFFFFFF])
    return recs


def decode_packet_page(recs: list[list[int]], epoch: int) -> list[int] | None:
    """The read rule: the header carries ``epoch`` and every data record the header's generation; returns the 64
    BF16 values or None (the reader keeps polling)."""

    header = recs[8]
    if header[3] != (epoch & 0xFFFFFFFF):
        return None
    gen = header[1] & 1
    out = []
    for r in range(8):
        w = list(recs[r])
        if (w[3] >> 31) != gen:
            return None
        w[3] = (w[3] & 0x7FFFFFFF) | (((header[0] >> r) & 1) << 31)
        for k in range(4):
            out += [w[k] & 0xFFFF, w[k] >> 16]
    return out


def poison_packet_page(recs: list[list[int]], pattern: int) -> list[list[int]]:
    """The poisoning of one page: every word = pattern, the header keeps its generation (word 1 bit 0) and the data
    records get it in bit 31 of word 3."""

    w = pattern & 0xFFFFFFFF
    gen = recs[8][1] & 1
    out = [[w, w, w, (w & 0x7FFFFFFF) | (gen << 31)] for _ in range(8)]
    out.append([w, (w & ~1 & 0xFFFFFFFF) | gen, w, w])
    return out


def next_generation(recs: list[list[int]]) -> int:
    """The writer's generation: the complement of its own copy's header generation."""

    return (recs[8][1] & 1) ^ 1


# ============================================================================================ golden
def _default_reduce(t: torch.Tensor) -> torch.Tensor:
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(t)
    return t


def norm_rows(attn_out: torch.Tensor, residual: torch.Tensor, norm_weight: torch.Tensor,
              rs: torch.Tensor | None = None):
    """(z FP32, residual_out BF16, n FP32 BF16-valued, the rs used [N, 1], rs64 exact [N, 1] FP64, rs torch)."""

    z = attn_out.float() + residual.float()
    rs_torch = torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + EPS)
    rs64 = 1.0 / torch.sqrt(z.double().pow(2).mean(-1, keepdim=True) + EPS)
    rs_used = rs_torch if rs is None else rs.float().view(-1, 1)
    n = bf16_round((z * rs_used) * (1.0 + norm_weight.float()))
    return z, z.to(torch.bfloat16), n, rs_used, rs64, rs_torch


def router_split_dots(n: torch.Tensor, router: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact BF16-gate dot products and their absolute-product sums, in FP64."""

    if router.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"expected BF16 or FP32 router, got {router.dtype}")
    weight = router.bfloat16().double()
    n64 = n.double()
    inputs = n64.reshape(n.shape[0], ROUTER_SPLITS, -1).transpose(0, 1)
    weights = weight.reshape(router.shape[0], ROUTER_SPLITS, -1).permute(1, 2, 0)
    return (inputs @ weights).transpose(0, 1), (inputs.abs() @ weights.abs()).transpose(0, 1)


def router_logits64(n: torch.Tensor, router: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    logits, bound = router_split_dots(n, router)
    return logits.sum(1), bound.sum(1)


def contract_route(logit64: torch.Tensor, bias: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(ids int64 [N, 4], FP32 probabilities [N, E], FP32 keys [N, E]) of the reference route from the exact logits."""

    p = torch.sigmoid(logit64.float())
    key = p + bias.float()
    ids = torch.sort(key, dim=-1, descending=True, stable=True).indices[:, :TOP_EXPERTS]
    return ids, p, key


def route_weights(p: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """RN(RN(p_k / S) 2), S summed in selection order (FP32)."""

    ps = torch.gather(p, 1, ids)
    s = ((ps[:, 0] + ps[:, 1]) + ps[:, 2]) + ps[:, 3]
    s = torch.where(s > 0, s, torch.ones_like(s)).unsqueeze(-1)
    return (ps / s) * ROUTED_SCALE


def route_key_bounds(logit64: torch.Tensor, abs_dot: torch.Tensor, bias: torch.Tensor,
                     eps_mult: float = EPS_MULT) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(key64 = sigmoid(logit) + bias exact, the key error bound, the relative probability error bound) per (t, e):
    the FP32 accumulation of the logit (eps_mult 2^-24 (|n| |hi|), ``abs_dot`` of
    router_logits64) through sigmoid', the FP32 sigmoid evaluation and the rounding of p + bias."""

    p64 = torch.sigmoid(logit64)
    eps_logit = eps_mult * 2.0 ** -24 * abs_dot
    dp = p64 * (1 - p64) * eps_logit + SIGMOID_F32_ULPS * 2.0 ** -24 * p64
    key64 = p64 + bias.double()
    ek = dp + 2.0 ** -23 * key64.abs()
    return key64, ek, dp / p64.clamp_min(2.0 ** -126)


def certify_route(kernel_ids: torch.Tensor, contract_ids: torch.Tensor, key_c: torch.Tensor, key64: torch.Tensor,
                  ek: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per token: (differs, certified). A differing selection is certified when every pair the kernel orders against
    the reference order (by the reference keys, ties to the smaller id) has exact keys within the sum of their bounds:
    the kernel's selection then follows from keys inside the FP32 error bound (the fourth / fifth key gap)."""

    e = key_c.shape[1]
    differs = (kernel_ids != contract_ids).any(-1)
    certified = torch.ones_like(differs)
    rows = differs.nonzero().flatten().tolist()
    if not rows:
        return differs, certified
    ar = torch.arange(e, device=key_c.device)
    for t in rows:
        order = torch.sort(key_c[t], descending=True, stable=True).indices
        rank_c = torch.empty_like(order)
        rank_c[order] = ar
        rank_k = torch.full((e,), TOP_EXPERTS, dtype=torch.int64, device=key_c.device)
        kid = kernel_ids[t].long()
        if len(set(kid.tolist())) != TOP_EXPERTS:
            certified[t] = False
            continue
        rank_k[kid] = torch.arange(TOP_EXPERTS, device=key_c.device)
        ok = True
        for k in range(TOP_EXPERTS):
            a = int(kid[k])
            against = (rank_k > k) & (rank_c < rank_c[a])
            if bool(against.any()):
                gap = (key64[t, a] - key64[t, against]).abs()
                if bool((gap > ek[t, a] + ek[t, against]).any()):
                    ok = False
                    break
        certified[t] = ok
    return differs, certified


def moe_golden(attn_out: torch.Tensor, residual: torch.Tensor, w: dict, kind: str, kernel: dict | None = None,
               reduce: Callable[[torch.Tensor], torch.Tensor] | None = None,
               eps_mult: float = EPS_MULT) -> dict:
    """This rank's golden of one call (collective through ``reduce``).

    ``kernel`` (optional) substitutes the kernel's own intermediates for the golden's order-dependent values: ``rs``
    [N, 1]; ``route_ids`` [N, 4] and ``route_w`` [N, 4] (the route records); ``h`` [N, 4, F] (BF16-valued under
    NVFP4, FP32 under MXFP8); ``a_s`` [N, F]. The exact activations are evaluated for the route in use (the kernel's
    when given). Returns the reference images (xq, xq4), the reference route and its bounds, the exact activations with
    their certification inputs, the Down / shared partials and the outputs (``hidden64`` before rounding)."""

    kernel = kernel or {}
    reduce = reduce or _default_reduce
    dev = attn_out.device
    shared = has_shared(w)
    z, residual_out, n, rs_used, rs64, rs_torch = norm_rows(attn_out, residual, w["norm_weight"], kernel.get("rs"))
    rows, hidden = n.shape
    out: dict = {"residual_out": residual_out, "n": n, "rs_used": rs_used, "rs64": rs64, "rs_torch": rs_torch,
                 "z": z}
    out["xq_codes"], out["xq_scales"] = mx_encode(n)
    xq = mx_decode(out["xq_codes"], out["xq_scales"])
    if kind == "nvfp4":
        out["xq4_codes"], out["xq4_sf"], out["xq4_s"] = nvfp4_encode_rows(n)
        xa = nvfp4_decode_rows(out["xq4_codes"], out["xq4_sf"])
    # route
    split_logits, split_abs = router_split_dots(n, w["router"])
    logit64, abs_dot = split_logits.sum(1), split_abs.sum(1)
    ids_c, p_c, key_c = contract_route(logit64, w["bias"])
    key64, ek, rel_p = route_key_bounds(logit64, abs_dot, w["bias"], eps_mult)
    out.update(route_ids_c=ids_c, route_p=p_c, route_key=key_c, route_key64=key64, route_key_bound=ek,
               route_rel_p=rel_p, route_w_c=route_weights(p_c, ids_c), logit64=logit64, logit_abs_dot=abs_dot,
               split_logits=split_logits, split_abs=split_abs)
    sel = kernel["route_ids"].to(dev).long() if "route_ids" in kernel else ids_c
    wts = kernel["route_w"].to(dev).float() if "route_w" in kernel else route_weights(p_c, sel)
    out["route_ids_used"], out["route_w_used"] = sel, wts
    # experts
    part = torch.zeros(rows, TOP_EXPERTS, hidden, dtype=torch.float64, device=dev)
    if kind == "nvfp4":
        f = w["down_fp4"].shape[-1] * 2
        g1 = 1.0 / w["gate_up_global"].float()
        alpha2 = down_alpha(w["down_input_global"], w["down_global"])
    else:
        f = w["down"].shape[-1]
    h_exact = torch.zeros(rows, TOP_EXPERTS, f, dtype=torch.float32, device=dev)
    gate64 = torch.zeros(rows, TOP_EXPERTS, f, dtype=torch.float64, device=dev)
    up64 = torch.zeros_like(gate64)
    h_used_all = torch.zeros_like(h_exact)
    for e in torch.unique(sel.reshape(-1)).tolist():
        tok, slot = (sel == e).nonzero(as_tuple=True)
        if kind == "nvfp4":
            wgu = nvfp4_dequant_weight(w["gate_up_fp4"][e], w["gate_up_fp4_scales"][e])
            acc64 = xa[tok].double() @ wgu.double().T
            sg = out["xq4_s"][tok].view(-1, 1) * g1[e]
            gate64[tok, slot] = acc64[:, :f] * sg.double()
            up64[tok, slot] = acc64[:, f:] * sg.double()
            acc32 = acc64.float()
            h = bf16_round(swiglu_f32(acc32[:, :f] * sg, acc32[:, f:] * sg))
        else:
            wgu = mx_dequant_weight(w["gate_up"][e], w["gate_up_scales"][e])
            acc64 = xq[tok].double() @ wgu.double().T
            gate64[tok, slot] = acc64[:, :f]
            up64[tok, slot] = acc64[:, f:]
            gu = bf16_round(acc64.float())
            h = swiglu_f32(gu[:, :f], gu[:, f:])
        h_exact[tok, slot] = h
        h_used = h if "h" not in kernel else kernel["h"].to(dev).float()[tok, slot]
        h_used_all[tok, slot] = h_used
        if kind == "nvfp4":
            hc, hsf = static_nvfp4_encode(h_used, w["down_input_global"][e])
            wdn = nvfp4_dequant_weight(w["down_fp4"][e], w["down_fp4_scales"][e])
            part[tok, slot] = (nvfp4_decode_rows(hc, hsf).double() @ wdn.double().T) * alpha2[e].double()
        else:
            wdn = mx_dequant_weight(w["down"][e], w["down_scales"][e])
            part[tok, slot] = mx_values(h_used).double() @ wdn.double().T
    out.update(h_exact=h_exact, gate64=gate64, up64=up64, h_used=h_used_all, part_local=part)
    # shared expert (absent: +0)
    if shared:
        wgu_s = mx_dequant_weight(w["sh_gate_up"], w["sh_gate_up_scales"])
        fs = w["sh_down"].shape[-1]
        gu_s64 = xq.double() @ wgu_s.double().T
        gu_s = bf16_round(gu_s64.float())
        a_s = bf16_round(swiglu_f32(gu_s[:, :fs], gu_s[:, fs:]))
        a_used = a_s if "a_s" not in kernel else kernel["a_s"].to(dev).float()
        sh = mx_values(a_used).double() @ mx_dequant_weight(w["sh_down"], w["sh_down_scales"]).double().T
        out.update(a_s_exact=a_s, sh_gate64=gu_s64[:, :fs], sh_up64=gu_s64[:, fs:], a_s_used=a_used)
    else:
        sh = torch.zeros(rows, hidden, dtype=torch.float64, device=dev)
    out["sh_local"] = sh
    # tail: per rank sum_s w_s p_s + sh, the ranks summed, one rounding
    m_local = (part * wts.double().unsqueeze(-1)).sum(1) + sh
    m = reduce(m_local.clone())
    y = reduce(part.clone())
    shared64 = reduce(sh.clone())
    addends = torch.maximum((y * wts.double().unsqueeze(-1)).abs().amax(1), shared64.abs())
    hidden_bf = m.float().to(torch.bfloat16)
    output = (hidden_bf.float() + residual_out.float()).to(torch.bfloat16)
    out.update(m_local=m_local, hidden64=m, addends=addends, shared64=shared64, hidden_states=hidden_bf,
               output=output, route_ids=sel.to(torch.int32))
    return out


# ============================================================================================ certificates
def _bf16_scalar(v: float) -> float:
    return float(torch.tensor(v, dtype=torch.float32).to(torch.bfloat16).float())


def _bf16_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", _bf16_scalar(v)))[0] >> 16


def _bf16_from_bits(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (b & 0xFFFF) << 16))[0]


def _bf16_ulp(v: float) -> float:
    return 2.0 ** ((math.floor(math.log2(abs(v))) if v != 0 else -133) - 7)


def bf16_window(exact: float, eps: float) -> list[float] | None:
    """The BF16 values an FP32 sum within eps of ``exact`` can round to (v with |v - exact| <= eps + ulp(v) / 2, plus
    the nearest one), sorted; None when more than MAX_ENUM."""

    def reachable(v):
        return abs(v - exact) <= eps + _bf16_ulp(v) / 2 + 1e-300

    vals = {_bf16_scalar(exact)}
    for direction in (-1, 1):
        v = _bf16_scalar(exact)
        for _ in range(MAX_ENUM + 1):
            b = _bf16_bits(v)
            if v == 0.0:
                nb = 0x0001 if direction > 0 else 0x8001
            elif (v > 0) == (direction > 0):
                nb = b + 1
            else:
                nb = b - 1 if (b & 0x7FFF) > 0 else (0x8000 if direction < 0 else 0x0000)
            v = _bf16_from_bits(nb)
            if math.isinf(v) or math.isnan(v) or not reachable(v):
                break
            vals.add(v)
            if len(vals) > MAX_ENUM:
                return None
    return sorted(vals)


def _swiglu64_scalar(g: float, u: float) -> float:
    g = min(g, SWIGLU_LIMIT)
    u = min(max(u, -SWIGLU_LIMIT), SWIGLU_LIMIT)
    return g / (1.0 + math.exp(-SWIGLU_ALPHA * g)) * (u + 1.0)


def _swiglu_grad_scalar(g: float, u: float) -> tuple[float, float]:
    gc = min(g, SWIGLU_LIMIT)
    uc = min(max(u, -SWIGLU_LIMIT), SWIGLU_LIMIT)
    s = 1.0 / (1.0 + math.exp(-SWIGLU_ALPHA * gc))
    dg = (s + gc * SWIGLU_ALPHA * s * (1 - s)) * (uc + 1.0) if g < SWIGLU_LIMIT else 0.0
    du = gc * s if -SWIGLU_LIMIT < u < SWIGLU_LIMIT else 0.0
    return abs(dg), abs(du)


def certify_bf16_pair(gate64: float, up64: float, target: float, eps: float, h_fp32: bool = False) -> tuple[bool, dict]:
    """BF16 gate / up arithmetic (shared expert: a_s BF16; MXFP8 routed: h FP32): is ``target`` the SwiGLU of some
    BF16 gate / up within eps of the exact values (up to the FP32 SwiGLU evaluation difference)? A window holding more
    than MAX_ENUM BF16 values (a near-zero channel) is bounded by the derivative instead."""

    cg, cu = bf16_window(gate64, eps), bf16_window(up64, eps)
    detail = {"gate64": gate64, "up64": up64, "eps": eps}
    if cg is None or cu is None:
        dg, du = _swiglu_grad_scalar(gate64, up64)
        tol = (dg * (eps + _bf16_ulp(gate64)) + du * (eps + _bf16_ulp(up64))
               + (0.0 if h_fp32 else _bf16_ulp(target)) + 1e-30)
        dev = abs(target - _swiglu64_scalar(gate64, up64))
        detail.update(mode="bound", tol=tol, dev=dev)
        return dev <= tol, detail
    for g in cg:
        for u in cu:
            v = _swiglu64_scalar(g, u)
            delta = SWIGLU_F32_ULPS * 2.0 ** -24 * max(abs(v), 2.0 ** -126)
            ok = abs(v - target) <= delta if h_fp32 else abs(target - v) <= delta + _bf16_ulp(target) / 2
            if ok:
                detail.update(mode="enum", gate=g, up=u, swiglu64=v)
                return True, detail
    detail["mode"] = "enum"
    return False, detail


def _bf16_step(v: torch.Tensor, up: bool) -> torch.Tensor:
    """The adjacent BF16 value of BF16-valued v (toward +inf when ``up``, else toward -inf; through the signed zeros)."""

    bits = v.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    sign, mag = bits >> 15, bits & 0x7FFF
    away = (sign == 0) if up else (sign == 1)
    cross = torch.full_like(bits, 0x0001 if up else 0x8001)
    nb = torch.where(away, bits + 1, torch.where(mag > 0, bits - 1, cross))
    nb = torch.where(nb >= 0x8000, nb - 0x10000, nb).to(torch.int16)
    return nb.view(torch.bfloat16).float()


def certify_pairs_vectorized(gate64: torch.Tensor, up64: torch.Tensor, target: torch.Tensor, eps: torch.Tensor,
                             h_fp32: bool) -> torch.Tensor:
    """The neighbour pre-pass of certify_bf16_pair: the nearest BF16 gate / up and their reachable neighbours (3 x 3
    pairs); True where such a pair reproduces ``target``. Elements left False go to the full enumeration."""

    g0, u0 = bf16_round(gate64.float()), bf16_round(up64.float())
    cands_g = [g0, _bf16_step(g0, False), _bf16_step(g0, True)]
    cands_u = [u0, _bf16_step(u0, False), _bf16_step(u0, True)]

    def reachable(v, exact, nearest):
        if nearest:
            return torch.ones_like(v, dtype=torch.bool)
        return (v.double() - exact).abs() <= eps + ulp_bf16(v) / 2

    t64 = target.double()
    ok = torch.zeros_like(target, dtype=torch.bool)
    for i, g in enumerate(cands_g):
        rg = reachable(g, gate64, i == 0)
        for j, u in enumerate(cands_u):
            ru = reachable(u, up64, j == 0)
            v = swiglu64(g, u)
            delta = SWIGLU_F32_ULPS * 2.0 ** -24 * v.abs().clamp_min(2.0 ** -126)
            hit = (v - t64).abs() <= delta if h_fp32 else (t64 - v).abs() <= delta + ulp_bf16(target) / 2
            ok |= rg & ru & hit & torch.isfinite(v)
    return ok


def _row_rms(*parts: torch.Tensor) -> torch.Tensor:
    return torch.cat(parts, -1).double().pow(2).mean(-1, keepdim=True).sqrt()


def certify_h(h_k: torch.Tensor, golden: dict, kind: str, eps_mult: float = EPS_MULT) -> tuple[dict, list[dict]]:
    """Routed activations of the route in use against the exact ones. NVFP4 (FP32 gate / up, h BF16): equal, or
    |h - SwiGLU(exact)| <= (|dh/dg| + |dh/du|) eps + half a BF16 ulp. MXFP8 (BF16 gate / up, h FP32): within
    SWIGLU_F32_ULPS FP32 ulps of the reference value, or a BF16 gate / up pair within eps reproduces h. eps =
    eps_mult 2^-24 x RMS of the (token, selection)'s gate / up row. Returns (counts, the first certificates)."""

    gate64, up64, h_ref = golden["gate64"], golden["up64"], golden["h_exact"]
    eps = eps_mult * 2.0 ** -24 * _row_rms(gate64, up64)
    eps = eps.expand_as(gate64)
    finite = torch.isfinite(h_k)
    if kind == "nvfp4":
        flips = (h_k != h_ref) | ~finite
        exact = swiglu64(gate64, up64)
        dg, du = swiglu_grad64(gate64, up64)
        tol = (dg + du) * eps + 0.5 * ulp_bf16(exact) * 1.0000001 + 1e-30
        dev = (h_k.double() - exact).abs()
        cert = flips & finite & (dev <= tol)
        modes = {"bound": int(cert.sum())}
        bad = flips & ~cert
        sample = [{"idx": tuple(i), "h_kernel": float(h_k[tuple(i)]), "h_ref": float(h_ref[tuple(i)]),
                   "dev": float(dev[tuple(i)]), "tol": float(tol[tuple(i)])} for i in bad.nonzero()[:16].tolist()]
    else:
        close = (h_k.double() - h_ref.double()).abs() <= SWIGLU_F32_ULPS * ulp_f32(h_ref)
        flips = ~(close & finite)
        cert = torch.zeros_like(flips)
        idx = flips.nonzero(as_tuple=True)
        if idx[0].numel():
            pre = certify_pairs_vectorized(gate64[idx], up64[idx], h_k[idx], eps[idx], h_fp32=True) & finite[idx]
            cert[idx] = pre
        modes = {"neighbour": int(cert.sum()), "enum": 0, "bound": 0}
        sample = []
        rest = (flips & ~cert & finite).nonzero().tolist()
        for i in rest:
            ok, detail = certify_bf16_pair(float(gate64[tuple(i)]), float(up64[tuple(i)]), float(h_k[tuple(i)]),
                                           float(eps[tuple(i)]), h_fp32=True)
            if ok:
                cert[tuple(i)] = True
                modes[detail["mode"]] += 1
            elif len(sample) < 16:
                detail.update(idx=tuple(i), h_kernel=float(h_k[tuple(i)]), h_ref=float(h_ref[tuple(i)]))
                sample.append(detail)
        bad = flips & ~cert
        if len(sample) < 16:
            sample += [{"idx": tuple(i), "h_kernel": float(h_k[tuple(i)]), "non_finite": True}
                       for i in (bad & ~finite).nonzero()[:16 - len(sample)].tolist()]
    counts = {"elements": h_k.numel(), "flips": int(flips.sum()), "certified": int(cert.sum()),
              "uncertified": int((flips & ~cert).sum()), "modes": modes}
    return counts, sample


def certify_a_s(a_k: torch.Tensor, golden: dict, eps_mult: float = EPS_MULT) -> tuple[dict, list[dict]]:
    """Shared activation (BF16 gate / up, a_s BF16) against the exact one: equal, or a BF16 gate / up pair within eps
    of the exact values reproduces a_s (eps = eps_mult 2^-24 x the token's gate / up RMS)."""

    g64, u64, a_ref = golden["sh_gate64"], golden["sh_up64"], golden["a_s_exact"]
    eps = (eps_mult * 2.0 ** -24 * _row_rms(g64, u64)).expand_as(g64)
    finite = torch.isfinite(a_k)
    flips = (a_k != a_ref) | ~finite
    cert = torch.zeros_like(flips)
    idx = flips.nonzero(as_tuple=True)
    if idx[0].numel():
        cert[idx] = certify_pairs_vectorized(g64[idx], u64[idx], a_k[idx], eps[idx], h_fp32=False) & finite[idx]
    modes = {"neighbour": int(cert.sum()), "enum": 0, "bound": 0}
    sample = []
    for i in (flips & ~cert & finite).nonzero().tolist():
        ok, detail = certify_bf16_pair(float(g64[tuple(i)]), float(u64[tuple(i)]), float(a_k[tuple(i)]),
                                       float(eps[tuple(i)]))
        if ok:
            cert[tuple(i)] = True
            modes[detail["mode"]] += 1
        elif len(sample) < 16:
            detail.update(idx=tuple(i), a_s_kernel=float(a_k[tuple(i)]), a_s_ref=float(a_ref[tuple(i)]))
            sample.append(detail)
    counts = {"elements": a_k.numel(), "flips": int(flips.sum()), "certified": int(cert.sum()),
              "uncertified": int((flips & ~cert).sum()), "modes": modes}
    return counts, sample


# ============================================================================================ level 1 / level 2
@dataclass
class KernelImages:
    """The kernel's intermediates of one call (decoded from the MoE arena). Optional images may be None."""

    epoch: int
    rs: torch.Tensor  # [N, 1] FP32
    rs_epochs: torch.Tensor  # [N, 4]
    rs_replicas_equal: bool
    xq_codes: torch.Tensor  # [N, H] uint8
    xq_scales: torch.Tensor  # [N, H / 32] uint8
    route_ids: torch.Tensor  # [N, 4] int64 (the route records)
    route_w: torch.Tensor  # [N, 4] FP32
    route_epochs: torch.Tensor  # [N, 2]
    h: torch.Tensor  # [N, 4, F] FP32
    h_tags: torch.Tensor  # [N, 4, 240]
    xq4_codes: torch.Tensor | None = None  # NVFP4 layers
    xq4_sf: torch.Tensor | None = None
    xq4_s: torch.Tensor | None = None
    a_s: torch.Tensor | None = None  # layers with a shared expert
    a_s_image: tuple[torch.Tensor, torch.Tensor] | None = None  # (codes [N, F], BF16 scale bits [N, F / 32])
    h_image: dict | None = None  # per (token, selection): codes / scales of the Down input
    router_partials: tuple[torch.Tensor, torch.Tensor] | None = None  # ([N, 4, E] FP32, epochs)


@dataclass
class Report:
    failures: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    points: dict = field(default_factory=dict)  # per quantization point: elements / flips / certified / uncertified
    cells: list = field(default_factory=list)  # > 2 ulp elements (tag, token, column, got, want, ulp)

    def fail(self, msg: str) -> None:
        self.failures.append(msg)

    def merge(self, other: Report, prefix: str = "") -> None:
        self.failures += [f"{prefix}{f}" for f in other.failures]
        self.stats.update({f"{prefix}{k}": v for k, v in other.stats.items()})
        self.points.update({f"{prefix}{k}": v for k, v in other.points.items()})
        self.cells += other.cells


def single_request_substitutes(img: KernelImages, shared: bool) -> dict:
    """The kernel intermediates the single-request stack's MoE check evaluates its reference with (rs, the routed
    activations h, the shared activation a_s), plus the kernel's top-4 selection; the route weights stay the
    golden's."""

    sub = {"rs": img.rs, "route_ids": img.route_ids, "h": img.h}
    if shared and img.a_s is not None:
        sub["a_s"] = img.a_s
    return sub


def kernel_substitutes(img: KernelImages, shared: bool) -> dict:
    sub = {"rs": img.rs, "route_ids": img.route_ids, "route_w": img.route_w, "h": img.h}
    if shared and img.a_s is not None:
        sub["a_s"] = img.a_s
    return sub


def h_down_images(h: torch.Tensor, kind: str, gs: torch.Tensor | None, route_ids: torch.Tensor) -> dict:
    """Encode each routed activation with the scale of its selected expert."""

    n = h.shape[0]
    flat = h.reshape(n * TOP_EXPERTS, -1)
    if kind == "nvfp4":
        codes, sf = static_nvfp4_encode(flat, gs[route_ids.reshape(-1).long()])
        return {"codes": codes.view(n, TOP_EXPERTS, -1), "scales": sf.view(n, TOP_EXPERTS, -1)}
    codes, sb = mx_encode(flat)
    return {"codes": codes.view(n, TOP_EXPERTS, -1), "scales": mx_scale_bf16_bits(sb).view(n, TOP_EXPERTS, -1)}


def _point(rep: Report, name: str, elements: int, flips: int, certified: int) -> None:
    rep.points[name] = {"elements": elements, "flips": flips, "certified": certified,
                        "uncertified": flips - certified, "flip_rate": flips / max(elements, 1)}


def record_tags(img: KernelImages) -> Report:
    """Functional: every record of the call that the kernel tags (norm factors and their replicas, route records,
    h records, router partials) carries the call's epoch."""

    rep = Report()
    if not bool((img.rs_epochs == img.epoch).all()) or not img.rs_replicas_equal:
        rep.fail(f"norm factor records: epochs {img.rs_epochs.unique().tolist()[:6]} (expected {img.epoch}), "
                 f"replicas equal {img.rs_replicas_equal}")
    if not bool((img.route_epochs == img.epoch).all()):
        rep.fail(f"route records carry epochs {img.route_epochs.unique().tolist()[:6]} (expected {img.epoch})")
    if not bool((img.h_tags == img.epoch).all()):
        bad = (img.h_tags != img.epoch).any(-1).nonzero()[:6].tolist()
        rep.fail(f"h records of (token, selection) {bad} do not carry epoch {img.epoch}")
    if img.router_partials is not None and not bool((img.router_partials[1] == img.epoch).all()):
        rep.fail("router partial records carry a stale epoch")
    return rep


def router_golden(attn_out: torch.Tensor, residual: torch.Tensor, w: dict, rs: torch.Tensor) -> dict:
    """The router part of moe_golden with the given rs (the kernel's): {"logit64", "logit_abs_dot"} of its n rows."""

    n = norm_rows(attn_out, residual, w["norm_weight"], rs)[2]
    split_logits, split_abs = router_split_dots(n, w["router"])
    logit64, abs_dot = split_logits.sum(1), split_abs.sum(1)
    return {"logit64": logit64, "logit_abs_dot": abs_dot, "split_logits": split_logits, "split_abs": split_abs}


def router_logit_gate(golden: dict, img: KernelImages, eps_mult: float = EPS_MULT) -> Report:
    """Check the four FP32 partials summed in split order against the exact BF16 dot product."""

    rep = Report()
    if img.router_partials is None:
        rep.fail("router logit gate: no router partial records were read")
        return rep
    part = img.router_partials[0].to(golden["logit64"].device)
    split_dev = (part.double() - golden["split_logits"]).abs()
    split_over = (split_dev > eps_mult * 2.0 ** -24 * golden["split_abs"]) | ~torch.isfinite(part)
    if bool(split_over.any()):
        rep.fail(f"BF16 router gate: {int(split_over.sum())} split partials exceed their accumulation bound")
    logit_k = ((part[:, 0] + part[:, 1]) + part[:, 2]) + part[:, 3]
    dev = (logit_k.double() - golden["logit64"]).abs()
    bound = eps_mult * 2.0 ** -24 * golden["logit_abs_dot"]
    ratio = dev / bound.clamp_min(1e-300)
    rep.stats["router_logit_dev_over_bound"] = round(float(ratio.max()), 4)
    over = (dev > bound) | ~torch.isfinite(logit_k)
    rep.stats["router_logits_over_bound"] = int(over.sum())
    if bool(over.any()):
        t, e = over.nonzero()[0].tolist()
        rep.fail(f"router logits: {int(over.sum())} of {over.numel()} beyond the FP32 accumulation bound of the exact "
                 f"n hi^T (BF16 router gate; worst {float(ratio.max()):.1f} x the bound; first token "
                 f"{t} expert {e}: kernel {float(logit_k[t, e]):.7g}, exact {float(golden['logit64'][t, e]):.7g})")
    return rep


def level1(golden: dict, img: KernelImages, w: dict, kind: str, eps_mult: float = EPS_MULT) -> Report:
    """The quantization points of one call (golden = moe_golden with the kernel's substitutes)."""

    rep = record_tags(img)
    shared = has_shared(w)
    n = img.rs.shape[0]
    # NORM: rs against torch, then the images of n (computed with the kernel's rs) bit for bit
    rs_t, rs64 = golden["rs_torch"], golden["rs64"]
    rs_ulp = ((img.rs.double() - rs_t.double()).abs() / ulp_f32(rs_t)).max().item()
    rep.stats["rs_ulp_torch"] = round(rs_ulp, 2)
    rep.stats["rs_ulp_exact"] = round(((img.rs.double() - rs64).abs() / ulp_f32(rs64)).max().item(), 2)
    rs_ok = rs_ulp <= RS_MAX_ULPS and bool(torch.isfinite(img.rs).all())
    if not rs_ok:
        rep.fail(f"rs differs from torch's by {rs_ulp:.1f} FP32 ulp (> {RS_MAX_ULPS})")
    n_exact = bf16_round((golden["z"] * rs64.float()) * (1.0 + w["norm_weight"].float()))
    xq_exact = mx_encode(n_exact)
    d_codes = img.xq_codes != golden["xq_codes"]
    d_scales = img.xq_scales != golden["xq_scales"]
    if bool(d_codes.any()) or bool(d_scales.any()):
        t, c = d_codes.nonzero()[0].tolist() if bool(d_codes.any()) else (-1, -1)
        rep.fail(f"xq differs from MXFP8(n): {int(d_codes.sum())} codes, {int(d_scales.sum())} UE8M0 bytes "
                 f"(first code at token {t} column {c})")
    flips = int((golden["xq_codes"] != xq_exact[0]).sum() + (golden["xq_scales"] != xq_exact[1]).sum())
    _point(rep, "xq", img.xq_codes.numel() + img.xq_scales.numel(), flips, flips if rs_ok else 0)
    if kind == "nvfp4":
        d = [(img.xq4_codes != golden["xq4_codes"]), (img.xq4_sf != golden["xq4_sf"]),
             (img.xq4_s.view(-1).contiguous().view(torch.int32) != golden["xq4_s"].contiguous().view(torch.int32))]
        if any(bool(x.any()) for x in d):
            rep.fail(f"xq4 differs from NVFP4(n): {int(d[0].sum())} code bytes, {int(d[1].sum())} block scales, "
                     f"{int(d[2].sum())} token scales")
        e_codes, e_sf, e_s = nvfp4_encode_rows(n_exact)
        flips = int((golden["xq4_codes"] != e_codes).sum() + (golden["xq4_sf"] != e_sf).sum()
                    + (golden["xq4_s"] != e_s).sum())
        _point(rep, "xq4", img.xq4_codes.numel() + img.xq4_sf.numel() + n, flips, flips if rs_ok else 0)
    # router: the kernel's logits (its four split partials summed in split order) within the FP32 accumulation bound
    # of the exact dot products
    if img.router_partials is not None:
        part = img.router_partials[0].to(golden["logit64"].device)
        logit_k = ((part[:, 0] + part[:, 1]) + part[:, 2]) + part[:, 3]
        dev = (logit_k.double() - golden["logit64"]).abs()
        bound = eps_mult * 2.0 ** -24 * golden["logit_abs_dot"]
        rep.stats["router_logit_dev_over_bound"] = round((dev / bound.clamp_min(1e-300)).max().item(), 4)
        if bool((dev > bound).any()) or not bool(torch.isfinite(logit_k).all()):
            t, e = (dev > bound).nonzero()[0].tolist() if bool((dev > bound).any()) else (-1, -1)
            rep.fail(f"router logits beyond the FP32 accumulation bound (first token {t} expert {e})")
    # route: the ids against the reference (certificate: the key gaps), the weights against the reference weights of
    # the kernel's ids (certificate: the probability error bound)
    differs, cert = certify_route(img.route_ids, golden["route_ids_c"], golden["route_key"], golden["route_key64"],
                                  golden["route_key_bound"])
    _point(rep, "route_ids", n, int(differs.sum()), int((differs & cert).sum()))
    if bool((differs & ~cert).any()):
        bad = (differs & ~cert).nonzero().flatten()[:8].tolist()
        rep.fail(f"route of tokens {bad} differs from the reference top-4 without a key-gap certificate: kernel "
                 f"{img.route_ids[bad[0]].tolist()} reference {golden['route_ids_c'][bad[0]].tolist()}")
    w_c = route_weights(golden["route_p"], img.route_ids.to(golden["route_p"].device).long())
    rel = torch.gather(golden["route_rel_p"], 1, img.route_ids.to(golden["route_p"].device).long())
    tol = w_c.double() * (rel + rel.amax(-1, keepdim=True) + 4 * 2.0 ** -24)
    dw = (img.route_w.double() - w_c.double()).abs()
    w_flip = img.route_w != w_c
    w_cert = w_flip & (dw <= tol)
    _point(rep, "route_w", img.route_w.numel(), int(w_flip.sum()), int(w_cert.sum()))
    if bool((w_flip & ~w_cert).any()) or not bool(torch.isfinite(img.route_w).all()):
        i = (w_flip & ~w_cert).nonzero()[:1].tolist()
        rep.fail(f"route weights differ from RN(RN(p / S) 2) beyond the bound at {i}: "
                 f"{[float(img.route_w[tuple(j)]) for j in i]} vs {[float(w_c[tuple(j)]) for j in i]}")
    # shared activation and its MXFP8 image
    if shared:
        if img.a_s is None:
            rep.fail("the layer has a shared expert but no a_s image was read")
        else:
            counts, sample = certify_a_s(img.a_s, golden, eps_mult)
            _point(rep, "a_s", counts["elements"], counts["flips"], counts["certified"])
            rep.stats["a_s_modes"] = counts["modes"]
            if counts["uncertified"]:
                rep.fail(f"{counts['uncertified']} a_s elements differ from the exact activation without a "
                         f"certificate; first {sample[:2]}")
            if img.a_s_image is not None:
                codes, sb = mx_encode(img.a_s)
                bits = mx_scale_bf16_bits(sb)
                dc, ds = img.a_s_image[0] != codes, img.a_s_image[1] != bits
                if bool(dc.any()) or bool(ds.any()):
                    rep.fail(f"the shared Down image differs from MXFP8(a_s): {int(dc.sum())} codes, "
                             f"{int(ds.sum())} scales")
                e_codes, e_sb = mx_encode(golden["a_s_exact"])
                flips = int((codes != e_codes).sum() + (sb != e_sb).sum())
                _point(rep, "a_s_mx", codes.numel() + sb.numel(), flips,
                       flips if counts["uncertified"] == 0 else 0)
    # routed activation and its Down image
    counts, sample = certify_h(img.h, golden, kind, eps_mult)
    _point(rep, "h", counts["elements"], counts["flips"], counts["certified"])
    rep.stats["h_modes"] = counts["modes"]
    if counts["uncertified"]:
        rep.fail(f"{counts['uncertified']} h elements differ from the exact activation without a certificate; "
                 f"first {sample[:2]}")
    if img.h_image is not None:
        gs = w.get("down_input_global")
        want = h_down_images(img.h, kind, gs, img.route_ids)
        exact = h_down_images(golden["h_exact"], kind, gs, img.route_ids)
        mism = {k: int((img.h_image[k] != want[k]).sum()) for k in want}
        if any(mism.values()):
            rep.fail(f"the routed Down image differs from the reference image of the kernel's h: {mism}")
        flips = sum(int((want[k] != exact[k]).sum()) for k in want)
        elements = sum(want[k].numel() for k in want)
        name = "h_nvfp4" if kind == "nvfp4" else "h_mx"
        _point(rep, name, elements, flips, flips if counts["uncertified"] == 0 else 0)
        rep.stats["h_image_pad_rows_zero"] = img.h_image.get("pad_rows_zero", True)
        if not img.h_image.get("pad_rows_zero", True):
            rep.fail("padding rows of the routed Down image are not zero")
    return rep


_BIT_VIEW = {torch.bfloat16: torch.int16, torch.float16: torch.int16, torch.float32: torch.int32,
             torch.float64: torch.int64}


def bit_diff(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elements whose bit patterns differ (floating tensors compared as integers, so NaN sentinels and signed zeros
    compare by their bits, not by IEEE equality)."""

    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(f"bit comparison of {tuple(a.shape)} {a.dtype} with {tuple(b.shape)} {b.dtype}")
    view = _BIT_VIEW.get(a.dtype)
    return (a.view(view) != b.view(view)) if view is not None else (a != b)


def bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return not bool(bit_diff(a, b).any())


def ulp_units(got: torch.Tensor, target: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """|got - target| in BF16 ulps of ``scale`` (FP64)."""

    base = scale.double().clamp_min(2.0 ** -126)
    return (got.double() - target.double()).abs() / torch.exp2(torch.floor(torch.log2(base)) - 7)


def level2(golden: dict, outputs: dict, columns: slice | None = None, aux: torch.Tensor | None = None,
           tag: str = "", max_cells: int = 64) -> Report:
    """Outputs of one call against the golden evaluated with the kernel's intermediates. ``columns``: the owner slice
    a layer without TAIL writes (None: whole rows). hidden / output / aux <= MAX_ULPS BF16 ulps of the addends, at
    most MAX_FRAC of the elements beyond 1 ulp, row relative L2 <= MAX_REL; residual_out and route_ids bit for bit."""

    rep = Report()
    cols = columns if columns is not None else slice(None)
    n = golden["n"].shape[0]
    if not torch.equal(outputs["residual_out"][:n], golden["residual_out"]):
        diff = outputs["residual_out"][:n] != golden["residual_out"]
        rep.fail(f"residual_out differs from BF16(attn_out + residual) on {int(diff.sum())} elements (tokens "
                 f"{diff.any(-1).nonzero().flatten()[:8].tolist()})")
    rid = outputs["route_ids"][:n].to(golden["route_ids"].device)
    if not torch.equal(rid.int(), golden["route_ids"].int()):
        bad = (rid.int() != golden["route_ids"].int()).any(-1).nonzero().flatten()[:8].tolist()
        rep.fail(f"route_ids differ from the route records on tokens {bad}")
    h64 = golden["hidden64"][:, cols]
    base = torch.maximum(golden["addends"][:, cols], h64.abs())
    checks = [("hidden_states", outputs["hidden_states"][:n, cols], h64, base),
              ("output", outputs["output"][:n, cols], golden["output"][:, cols].double(),
               torch.maximum(base, golden["residual_out"][:, cols].double().abs()))]
    if aux is not None:
        checks.append(("aux", aux[:n, cols], golden["output"][:, cols].double(),
                       torch.maximum(base, golden["residual_out"][:, cols].double().abs())))
        if not torch.equal(aux[:n, cols], outputs["output"][:n, cols]):
            rep.fail("aux differs from output")
    for key, got, target, scale in checks:
        g = got.double()
        if not bool(torch.isfinite(g).all()):
            rep.fail(f"{key} has non-finite values")
        u = ulp_units(got, target, scale)
        u = torch.where(torch.isfinite(u), u, torch.full_like(u, float("inf")))
        rel = ((g - target).norm(dim=-1) / target.norm(dim=-1).clamp_min(1e-30)).max().item()
        frac = (u > 1).double().mean().item()
        umax = u.max().item()
        rep.stats[f"{key}"] = {"max_ulp": round(umax, 3), "frac_gt1": round(frac, 6), "rel_l2": float(f"{rel:.3e}")}
        if umax > MAX_ULPS or frac > MAX_FRAC or rel > MAX_REL:
            rep.fail(f"{key}: max {umax:.2f} ulp, {100 * frac:.3f}% > 1 ulp, row rel L2 {rel:.2e}")
        over = (u > MAX_ULPS).nonzero()
        col0 = cols.start or 0
        for t, c in over[:max_cells].tolist():
            rep.cells.append({"tag": tag, "key": key, "token": t, "column": c + col0, "got": float(got[t, c]),
                              "want": float(target[t, c]), "ulp": round(float(u[t, c]), 2)})
        if over.shape[0]:
            rep.stats[f"{key}_cells_gt{int(MAX_ULPS)}"] = int(over.shape[0])
    return rep


def end_to_end(golden: dict, outputs: dict, kernel_route_ids: torch.Tensor, columns: slice | None = None,
               aux: torch.Tensor | None = None) -> Report:
    """Outputs of one call against a golden (moe_golden with the kernel substitutes of the comparison: those of
    ``single_request_substitutes`` for the acceptance, ``{"route_ids": ...}`` alone for the report from the inputs).
    ``columns``: the owner slice a layer without TAIL writes (None: whole rows). Fails on a row of hidden / output /
    aux past MOE_MAX_REL relative L2 or a non-finite value; reports the per-row relative L2 (median, p99, max and
    its row), the ulp distances, residual_out mismatches and the route flips against the reference selection with the
    fourth / fifth key gap of each flipped token."""

    rep = Report()
    cols = columns if columns is not None else slice(None)
    n = golden["n"].shape[0]
    # The targets are the golden's BF16 rows (one rounding of the FP64 sums, as the layer rounds): the BF16 rounding
    # itself is ~1.6e-3 RMS relative, so a comparison with the unrounded sums would spend most of the threshold.
    h64 = golden["hidden64"][:, cols]
    base = torch.maximum(golden["addends"][:, cols], h64.abs())
    out_scale = torch.maximum(base, golden["residual_out"][:, cols].double().abs())
    checks = [("hidden_states", outputs["hidden_states"][:n, cols], golden["hidden_states"][:, cols].double(), base),
              ("output", outputs["output"][:n, cols], golden["output"][:, cols].double(), out_scale)]
    if aux is not None:
        checks.append(("aux", aux[:n, cols], golden["output"][:, cols].double(), out_scale))
    for key, got, target, scale in checks:
        g = got.double()
        finite = bool(torch.isfinite(g).all())
        rel = (g - target).norm(dim=-1) / target.norm(dim=-1).clamp_min(1e-30)
        rel = torch.where(torch.isfinite(rel), rel, torch.full_like(rel, float("inf")))
        worst = int(rel.argmax())
        u = ulp_units(got, target, scale)
        u = torch.where(torch.isfinite(u), u, torch.full_like(u, float("inf")))
        rep.stats[key] = {"rel_l2_max": float(f"{float(rel[worst]):.3e}"), "rel_l2_row": worst,
                          "rel_l2_median": float(f"{float(rel.median()):.3e}"),
                          "rel_l2_p99": float(f"{float(torch.quantile(rel.clamp_max(1e30), 0.99)):.3e}"),
                          "max_ulp": round(float(u.max()), 3), "frac_gt1": round(float((u > 1).double().mean()), 6)}
        if not finite:
            rep.fail(f"{key} has non-finite values")
        if float(rel[worst]) > MOE_MAX_REL:
            bad = (rel > MOE_MAX_REL).nonzero().flatten()
            rep.fail(f"{key}: {bad.numel()} rows past rel L2 {MOE_MAX_REL:.0e} (worst row {worst}: "
                     f"{float(rel[worst]):.3e}; rows {bad[:8].tolist()})")
    diff = outputs["residual_out"][:n] != golden["residual_out"]
    rep.stats["residual_out_mismatches"] = int(diff.sum())
    ids_k = torch.sort(kernel_route_ids.to(golden["route_ids_c"].device).long(), -1).values
    ids_c = torch.sort(golden["route_ids_c"].long(), -1).values
    flipped = (ids_k != ids_c).any(-1).nonzero().flatten()
    keys = torch.sort(golden["route_key64"].double(), -1, descending=True).values
    gaps = (keys[:, TOP_EXPERTS - 1] - keys[:, TOP_EXPERTS]).abs()
    rep.stats["route_flips"] = {"tokens": int(flipped.numel()), "first": flipped[:8].tolist(),
                                "key_gap_4_5": [float(f"{float(gaps[t]):.3e}") for t in flipped[:8].tolist()]}
    return rep


__all__ = [
    "ExpertTable", "KernelImages", "Report", "bit_diff", "bit_equal", "build_table", "certify_a_s", "certify_bf16_pair", "certify_h",
    "certify_route", "decode_act", "decode_group_image", "decode_h_records", "decode_norm_rs", "decode_packet_page",
    "decode_qmx_image", "decode_route", "decode_router_partials", "decode_xq4", "decode_xq_pitched",
    "design_route", "encode_packet_page", "end_to_end", "h_down_images", "kernel_substitutes", "level1", "level2",
    "make_dense_weights", "make_inputs", "make_mxfp8_weights", "make_nvfp4_weights", "moe_golden", "mx_decode",
    "mx_encode", "mx_exponent", "nvfp4_decode_rows", "nvfp4_encode_rows", "poison_packet_page", "record_tags", "route_bias0",
    "route_dense", "router_golden", "router_logit_gate", "router_logits64", "single_request_substitutes", "zipf_sets",
    "MoeArgsMx",
]
