"""Torch reference of one layer of the eight-rank DCP8 + TP8 sparse-layer stack (``ia_moe_q8_dcp8``), per rank.

The layer has three parts, each evaluated here from the dequantized weights of the plan (the same synthetic bytes the
module packs) with exact sums in FP64 rounded once where the module rounds:

* the index half (the block selection of the layer): the MXFP8 image of ``Norm(x_idx, input_gamma)`` under the
  kernels' activation rule (the BF16-truncated amax exponent, +1 above mantissa 0.75), the index projection
  ``BF16(xq @ W^T)`` of the rank's two index Q heads and the replicated index K head, Gemma RMSNorm and RoPE of the
  rows, the NVFP4 group-16 codec of the Q rows (scale ``E4M3(RN(amax x RN(1/6)))``, E2M1 codes by exact midpoints),
  the score of block ``b`` for token ``t`` = the maximum over the 16 index heads and the block's four centroids of the
  exact dot product, times ``RN(1/sqrt(128))`` (the bits ``0x3DB504F3``), its descending key, and the
  selection: every visible block when the token sees at most 128 blocks, else the forced window (the first
  ``idx_force_begin`` and the last ``idx_force_end`` visible blocks) plus the best of the others under (key
  descending, block id ascending); the K rows of the step into the raw-key ring and the compression of a completed
  block (softmax-pooled centroids of its four 4-token windows, BF16, NVFP4);
* the attention half (the rank's 16 query heads, the rank's partial of the output projection): the MXFP8 image of
  ``Norm(x + r)`` (FP32 sum), the Q / K projections, Gemma RMSNorm and RoPE, the E4M3 K row of the step, attention
  over the selected blocks' rows ``<= position`` in two forms (exact softmax; and the emulation of the kernel's items:
  per owner rank items of eight ascending local blocks, E4M3 probabilities against the item maximum, BF16 item
  outputs, their log-sum-exp merge), the MXFP8 image of the BF16 head outputs and the rank's Wo partial rounded to
  BF16 (the module's reduce-scatter records; the row owner sums the eight partials and rounds once); the items, the
  merge and the MXFP8 rule on their own also serve the stage-by-stage checks of the kernel's intermediates;
* the MoE half (``moe_reference``): NVFP4 routed experts or MXFP8 routed experts (``E < 384``: the dense-FFN form)
  with the MXFP8 shared expert on the rank's 640-wide intermediate slice, the rank partials summed over the group;
  the reference can also take the kernel's own norm statistic and expert activations in place of its order-dependent
  values, so that the arithmetic downstream of them is compared on its own.

The attention partial and the MoE half are collective over the default ``torch.distributed`` group (``all_reduce``):
every rank calls them in the same order.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from tests.inference.high_tps.msa_v2.moe_nvfp4_reference import (
    e2m1_decode,
    e4m3_decode,
    nvfp4_quantize_rows,
    route,
)

TOKENS = 8
HIDDEN = 7168
HEADS = 16  # query heads of a rank
HEAD_DIM = 256
VALUE_DIM = 192
ROPE_HALF = 32
INDEX_HEADS = 16
INDEX_DIM = 128
CENTROIDS = 4
BLOCK_TOKENS = 16
TOP_K_BLOCKS = 128
TAIL_ROWS = 32
WORLD = 8
ITEM_BLOCKS = 8  # local blocks of one owner rank per attention item of the kernel
EPS = 1.0e-6
TOP_EXPERTS = 4
ROUTED_SCALE = 2.0
SWIGLU_ALPHA = 1.702
SWIGLU_LIMIT = 7.0
INDEX_SCORE_SCALE_BITS = 0x3DB504F3  # DCP8 scoring and centroid compression: RN(1/sqrt(128))
TP7_SCORE_SCALE = float.fromhex("0x1.0527dcp-3")  # FP32 bits 0x3e0293ee


def bf16_round(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).to(torch.float32)


def gemma_norm(z: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """BF16(z x rsqrt(mean(z^2) + eps) x (1 + gamma)) over the last dim, in FP32 (torch's reduction order)."""

    rs = torch.rsqrt((z * z).mean(-1, keepdim=True) + EPS)
    return bf16_round((z * rs) * (1.0 + gamma.float()))


def rope_rows(v: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """RoPE of dims (d, d + 32), d < 32, of BF16-valued rows, each output rounded to BF16."""

    a, b = v[..., :ROPE_HALF], v[..., ROPE_HALF:2 * ROPE_HALF]
    out = v.clone()
    out[..., :ROPE_HALF] = bf16_round(a * cos - b * sin)
    out[..., ROPE_HALF:2 * ROPE_HALF] = bf16_round(a * sin + b * cos)
    return out


def mx_dequant(payload: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """MXFP8 bytes [n, k] (E4M3) and UE8M0 scale bytes [n, k / 32] -> FP32 [n, k]."""

    n, k = payload.shape
    w = payload.contiguous().view(torch.float8_e4m3fn).float().view(n, k // 32, 32)
    return (w * torch.exp2(scales.float() - 127.0)[..., None]).view(n, k)


def _mx_exponent(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = v.abs().amax(-1, keepdim=True)
    bits = (amax.view(torch.int32) >> 16) & 0xFFFF
    be = (bits >> 7) & 0xFF
    e = (be - 127 - 8 + ((bits & 0x7F) > 0x60).to(torch.int32)).clamp(-127, 127)
    return e, be == 0


def mx_image(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The kernels' MXFP8 activation rule on BF16-valued rows [n, k]: (E4M3 bytes [n, k], UE8M0 bytes [n, k / 32])."""

    n, k = x.shape
    v = x.view(n, k // 32, 32)
    e, zero = _mx_exponent(v)
    e = torch.where(zero, torch.full_like(e, -127), e)
    q = (v * torch.exp2(-e.float())).to(torch.float8_e4m3fn).view(torch.uint8)
    q = torch.where(zero, torch.zeros_like(q), q)
    return q.view(n, k), (e + 127).to(torch.uint8).view(n, k // 32)


def mx_image_values(x: torch.Tensor) -> torch.Tensor:
    """The dequantized values of ``mx_image(x)``."""

    codes, scales = mx_image(x)
    return mx_dequant(codes, scales)


def dot64(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a [m, k] @ b [n, k]^T summed in FP64 (exact for the products of the quantized operands), rounded to FP32."""

    return (a.double() @ b.double().T).float()


# ------------------------------------------------------------------------------------------------------- index half
def nvfp4_encode(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The index NVFP4 codec of BF16-valued rows [n, 128]: (packed E2M1 codes [n, 64], low nibble = even dim; E4M3
    scale bytes [n, 8])."""

    n = rows.shape[0]
    v = rows.view(n, 8, 16)
    inv6 = torch.tensor(1.0 / 6.0, dtype=torch.float32, device=rows.device)
    sf = (v.abs().amax(-1) * inv6).to(torch.float8_e4m3fn)
    sf_bytes = sf.view(torch.uint8)
    scale = sf.float()[..., None]
    m = v.abs()
    code = ((m > 0.25 * scale).int() + (m >= 0.75 * scale).int() + (m > 1.25 * scale).int()
            + (m >= 1.75 * scale).int() + (m > 2.5 * scale).int() + (m >= 3.5 * scale).int()
            + (m > 5.0 * scale).int())
    code = code | ((v.view(torch.int32) >> 28) & 8)
    code = torch.where((sf_bytes == 0)[..., None], torch.zeros_like(code), code)
    packed = (code[..., 0::2] | (code[..., 1::2] << 4)).to(torch.uint8)
    return packed.view(n, 64), sf_bytes.view(n, 8)


def nvfp4_decode(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Packed codes [..., 64] and E4M3 scale bytes [..., 8] -> FP32 [..., 128]."""

    v = e2m1_decode(codes).view(*codes.shape[:-1], 8, 16) * e4m3_decode(scales)[..., None]
    return v.reshape(*codes.shape[:-1], INDEX_DIM)


def index_head_rows(projection: torch.Tensor, gamma: torch.Tensor, cos: torch.Tensor,
                    sin: torch.Tensor) -> torch.Tensor:
    """Gemma RMSNorm and RoPE of BF16-valued index projection rows [n, 128] (cos / sin [n, 32])."""

    return rope_rows(gemma_norm(projection, gamma), cos, sin)


def compress_block(ring_rows: torch.Tensor, query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The compressed index rows of one 16-token block from its BF16 K rows [16, 128] (positions 16 b ..): per 4-token
    window the softmax over the rows' pooling logits (dot with ``query`` x the score scale), the weighted row in BF16,
    NVFP4 coded; returns (codes [4, 64], scales [4, 8])."""

    sm = torch.tensor(INDEX_SCORE_SCALE_BITS, dtype=torch.int32).view(torch.float32).to(ring_rows.device)
    k = ring_rows.view(CENTROIDS, 4, INDEX_DIM)
    prod = (k * query[None, None, :]).view(CENTROIDS, 4, 4, 32)  # lane l holds dims l + 32 i
    x = ((prod[..., 0, :] + prod[..., 1, :]) + prod[..., 2, :]) + prod[..., 3, :]
    for s in (16, 8, 4, 2, 1):
        x = x[..., :s] + x[..., s:2 * s]
    t = x[..., 0] * sm
    if not bool(torch.isfinite(t).all()):
        raise ValueError("non-finite pooling logit: the inputs leave the reference's range")
    e = torch.exp(t - t.amax(-1, keepdim=True))
    z = ((e[:, 0] + e[:, 1]) + e[:, 2]) + e[:, 3]
    w = e / z[:, None]
    c = ((w[:, 0, None] * k[:, 0] + w[:, 1, None] * k[:, 1]) + w[:, 2, None] * k[:, 2]) + w[:, 3, None] * k[:, 3]
    return nvfp4_encode(bf16_round(c))


def desc_key(score: torch.Tensor) -> torch.Tensor:
    """The descending sort key of FP32 scores as int64 (unsigned 32-bit values; -0 keys as +0)."""

    b = score.view(torch.int32).long() & 0xFFFFFFFF
    b = torch.where(b == 0x80000000, torch.zeros_like(b), b)
    return torch.where((b & 0x80000000) != 0, (~b) & 0xFFFFFFFF, b | 0x80000000)


def force_plan(visible: int, force_begin: int, force_end: int) -> tuple[int, int, int]:
    """(nb, ne, needed): the forced window [0, nb) u [ne, visible) and the number of blocks chosen among [nb, ne)."""

    nb = min(max(force_begin, 0), visible)
    ne = max(visible - max(force_end, 0), nb)
    forced = visible - (ne - nb)
    return nb, ne, max(TOP_K_BLOCKS - forced, 0)


def select_blocks(keys: torch.Tensor, visible: int, force_begin: int, force_end: int) -> torch.Tensor:
    """Ascending block ids of one token: all visible blocks when there are at most 128, else the forced window and the
    first ``needed`` of the other visible blocks in (key descending, id ascending)."""

    dev = keys.device
    if visible <= TOP_K_BLOCKS:
        return torch.arange(visible, device=dev)
    nb, ne, needed = force_plan(visible, force_begin, force_end)
    order = torch.sort(keys[nb:ne], descending=True, stable=True).indices[:needed]
    chosen = torch.arange(nb, ne, device=dev)[order]
    forced = torch.cat([torch.arange(nb, device=dev), torch.arange(ne, visible, device=dev)])
    return torch.sort(torch.cat([forced, chosen])).values


def index_score_maxima(q_rows: torch.Tensor, idx_cache: torch.Tensor, idx_scales: torch.Tensor,
                       blocks: int) -> torch.Tensor:
    """FP64 dot products reduced over the 16 heads and four centroids of each block."""
    cent = nvfp4_decode(idx_cache[:blocks], idx_scales[:blocks]).view(blocks * CENTROIDS, INDEX_DIM).double()
    dots = q_rows.double() @ cent.T
    return dots.view(TOKENS, INDEX_HEADS, blocks, CENTROIDS).amax(3).amax(1)


def selection_keys(q_rows: torch.Tensor, idx_cache: torch.Tensor, idx_scales: torch.Tensor,
                   blocks: int) -> torch.Tensor:
    """Descending FP32 score keys for DCP8."""
    best = index_score_maxima(q_rows, idx_cache, idx_scales, blocks)
    sm = torch.tensor(INDEX_SCORE_SCALE_BITS, dtype=torch.int32).view(torch.float32).to(q_rows.device)
    return desc_key(best.float() * sm)


def fp16_score_keys(maxima: torch.Tensor) -> torch.Tensor:
    """Scale FP32 maxima, clamp with CUDA fmax/fmin semantics, then rank the stored FP16 values."""
    scaled = maxima.float() * TP7_SCORE_SCALE
    clipped = scaled.nan_to_num(nan=-65504.0).clamp(-65504.0, 65504.0)
    return desc_key(clipped.half().float())


def selection_keys_fp16(q_rows: torch.Tensor, idx_cache: torch.Tensor, idx_scales: torch.Tensor,
                        blocks: int) -> torch.Tensor:
    """Descending TP7 keys before applying the visibility and forced windows."""
    return fp16_score_keys(index_score_maxima(q_rows, idx_cache, idx_scales, blocks))


def selection_records(ids: torch.Tensor, rank: int, visible: int, epoch: int, records: int, slots: int) -> torch.Tensor:
    """The selection records of one token on ``rank`` (int32 [records, 4]) from its ascending global block ids."""

    counts = [int((ids % WORLD == r).sum()) for r in range(WORLD)]
    local = (ids[ids % WORLD == rank] // WORLD).tolist()
    out = torch.zeros((records, 4), dtype=torch.int64)
    w0 = sum(counts[r] << (8 * r) for r in range(4))
    w1 = sum(counts[4 + r] << (8 * r) for r in range(4))
    out[0] = torch.tensor([w0, w1, counts[rank] | (visible << 8), epoch])
    table = local + [0] * (slots * (records - 1) - len(local))
    for i in range(records - 1):
        six = table[slots * i:slots * i + slots]
        out[1 + i] = torch.tensor([six[0] | (six[1] << 16), six[2] | (six[3] << 16), six[4] | (six[5] << 16), epoch])
    return torch.where(out >= 2 ** 31, out - 2 ** 32, out).to(torch.int32)  # the uint32 words as int32


# --------------------------------------------------------------------------------------------------- attention half
SOFTMAX_SCALE_LOG2E = 0.0625 * 1.4426950408889634  # 1 / sqrt(256) in base 2 (an FP32 scalar where it is applied)
LN2 = 0.6931471805599453


def attention_inputs(w: dict, x_in: torch.Tensor, r_in: torch.Tensor, past: int,
                     rope: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The E4M3 query rows of the rank's heads (FP32 values [8, 16, 256]) and the step's E4M3 K rows (FP32 [8, 256]):
    the MXFP8 image of ``Norm(x + r)`` (FP32 sum), the Q / K projections, Gemma RMSNorm and RoPE."""

    xq = mx_image_values(gemma_norm(x_in.float() + r_in.float(), w["input_gamma"]))
    q = bf16_round(dot64(xq, mx_dequant(w["wq"], w["wq_scales"]))).view(TOKENS, HEADS, HEAD_DIM)
    k = bf16_round(dot64(xq, mx_dequant(w["wk"], w["wk_scales"])))
    cos, sin = rope[past:past + TOKENS, :ROPE_HALF], rope[past:past + TOKENS, ROPE_HALF:]
    qn = rope_rows(gemma_norm(q, w["q_gamma"]), cos[:, None], sin[:, None]).to(torch.float8_e4m3fn).float()
    kn = rope_rows(gemma_norm(k, w["k_gamma"]), cos, sin).to(torch.float8_e4m3fn).float()
    return qn, kn


def split_blocks(ids: torch.Tensor) -> torch.Tensor:
    """The kernel's attention items of one token from its ascending global block ids: int64 [S, 8], row ``i`` = the
    blocks of global split slot ``i`` (owner rank ascending, then the owner's local splits of eight ascending blocks;
    -1 pads the last split of an owner)."""

    rows = []
    for r in range(WORLD):
        local = ids[ids % WORLD == r]
        for s0 in range(0, local.numel(), ITEM_BLOCKS):
            row = torch.full((ITEM_BLOCKS,), -1, dtype=torch.int64, device=ids.device)
            part = local[s0:s0 + ITEM_BLOCKS]
            row[:part.numel()] = part
            rows.append(row)
    return torch.stack(rows)


def attention_items(q: torch.Tensor, k_cache: torch.Tensor, splits: torch.Tensor, qpos: int,
                    step: tuple[int, torch.Tensor] | None = None) -> dict:
    """The kernel's attention items of one token and one head group, exact where the kernel's sums are FP32.

    ``q``: the E4M3 values of the group's 16 query rows (FP32 [16, 256]); ``k_cache``: the global E4M3 K rows (uint8
    [rows, 256], position p at row p); ``splits``: ``split_blocks`` of the token; ``qpos``: the token's position;
    ``step`` (optional): (past, FP32 [8, 256]) rows that replace the cache rows at positions past .. past + 7.

    Per item (global split slot): the scores ``s`` of the 128 keys (eight 16-row panels; the rows <= qpos visible) as
    FP32 values, the split maximum ``m``, ``p = exp2(s c - m c)`` in the kernel's FP32 arithmetic (c = RN(scale x log2
    e)), ``P = E4M3(p)``, ``l`` the exact sum of the unrounded p, the output ``o / l`` with ``o = sum P v`` exact (FP64
    [S, 16, 192]) and its absolute mass ``sum P |v| / l``, and the log2-sum-exp ``m c + log2 l`` (FP64 [S, 16]).
    Returns those with the operands of a probability's other E4M3 rounding: ``p``, ``pq`` [S, 16, 128], ``v`` [S,
    128, 192], ``o``, ``l``."""

    dev = q.device
    n = splits.shape[0]
    pos = (splits[:, :, None] * BLOCK_TOKENS + torch.arange(BLOCK_TOKENS, device=dev)).reshape(n, -1)
    valid = (splits[:, :, None] >= 0).expand(-1, -1, BLOCK_TOKENS).reshape(n, -1) & (pos <= qpos)
    kv = k_cache[pos.clamp_min(0)].view(torch.float8_e4m3fn).float()
    if step is not None:
        past, rows = step
        new = valid & (pos >= past)
        kv[new] = rows[pos[new] - past]
    s = torch.einsum("hd,skd->shk", q.double(), kv.double()).float()
    s = torch.where(valid[:, None], s, torch.full_like(s, -torch.inf))
    c = torch.tensor(SOFTMAX_SCALE_LOG2E, dtype=torch.float32, device=dev)
    m = s.amax(-1, keepdim=True)
    p = torch.where(valid[:, None], torch.exp2(s * c - m * c), torch.zeros_like(s))
    pq = p.to(torch.float8_e4m3fn).float()
    l = p.double().sum(-1, keepdim=True)
    v = kv[..., HEAD_DIM - VALUE_DIM:].double()
    o = torch.einsum("shk,skv->shv", pq.double(), v)
    mass = torch.einsum("shk,skv->shv", pq.double(), v.abs()) / l
    lse = (m * c).double()[..., 0] + torch.log2(l[..., 0])
    return {"out": o / l, "mass": mass, "lse": lse, "p": p, "pq": pq, "v": v, "o": o, "l": l}


def combine_items(values: torch.Tensor, lse: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The COMBINE of one token, exact: the item outputs ``values`` (BF16 values [S, 16, 192]) weighted by the softmax
    in base 2 of their log2-sum-exps ``lse`` [S, 16]; returns the head outputs and their absolute mass (FP64 [16,
    192])."""

    w = torch.softmax(lse.double() * LN2, 0)[..., None]
    return (w * values.double()).sum(0), (w * values.double().abs()).sum(0)


def mx_codes(x: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """The E4M3 bytes of BF16-valued rows [n, k] under given UE8M0 scale bytes [n, k / 32] (saturating; payload 0
    under scale byte 0), as the kernels quantize a group once its exponent is chosen."""

    n, k = x.shape
    e = scales.to(torch.int32) - 127
    v = (x.view(n, k // 32, 32) * torch.exp2(-e.float())[..., None]).clamp(-448.0, 448.0)
    q = v.to(torch.float8_e4m3fn).view(torch.uint8)
    return torch.where((scales == 0)[..., None], torch.zeros_like(q), q).view(n, k)


def attention_partial(w: dict, x_in: torch.Tensor, r_in: torch.Tensor, past: int, rope: torch.Tensor,
                      k_cache: torch.Tensor, lists: list[torch.Tensor]):
    """This rank's partial of the layer's attention output (FP32 [8, 7168] of BF16 values; the BF16 rounding of the
    FP32 sum over the ranks is the row) in the exact-softmax form and in the item emulation, the E4M3 query rows of
    the rank's heads (FP32 [8, 16, 256]) and the E4M3 K rows of the step (FP32 [8, 256]).

    ``w``: the rank's attention-half plan tensors; ``x_in`` / ``r_in``: the layer's inputs (their FP32 sum feeds the
    norm); ``k_cache``: the global K rows (E4M3 bytes [rows, 256], position p at row p; the step's own rows are taken
    from this reference); ``lists[t]``: the ascending global block ids token ``t`` attends.

    The partial is the exact product of the MXFP8 image of the BF16 head outputs with the rank's Wo, rounded to BF16:
    the module's reduce-scatter records carry every rank's partial as BF16 and the row owner sums the eight in FP32
    before its one BF16 rounding (left out, that rounding alone puts the row 0.26% off in relative L2)."""

    dev = x_in.device
    qn, kn = attention_inputs(w, x_in, r_in, past, rope)
    offsets = torch.arange(BLOCK_TOKENS, device=dev)

    def keys(pos: torch.Tensor) -> torch.Tensor:
        rows = k_cache[pos].view(torch.float8_e4m3fn).float()
        new = pos >= past
        if bool(new.any()):
            rows[new] = kn[pos[new] - past]
        return rows

    exact = torch.zeros((TOKENS, HEADS, VALUE_DIM), device=dev)
    items = torch.zeros((TOKENS, HEADS, VALUE_DIM), device=dev)
    for t in range(TOKENS):
        ids = lists[t]
        pos = (ids[:, None] * BLOCK_TOKENS + offsets[None]).reshape(-1)
        kt = keys(pos[pos <= past + t])
        exact[t] = torch.softmax((qn[t] @ kt.T) / 16.0, -1) @ kt[:, HEAD_DIM - VALUE_DIM:]
        it = attention_items(qn[t], k_cache, split_blocks(ids), past + t, (past, kn))
        items[t] = combine_items(bf16_round(it["out"].float()), it["lse"])[0].float()
    wo = mx_dequant(w["wo"], w["wo_scales"])
    part = bf16_round(dot64(mx_image_values(bf16_round(exact.reshape(TOKENS, HEADS * VALUE_DIM))), wo))
    part_items = bf16_round(dot64(mx_image_values(bf16_round(items.reshape(TOKENS, HEADS * VALUE_DIM))), wo))
    return part, part_items, qn, kn


def attention_rows(w: dict, x_in: torch.Tensor, r_in: torch.Tensor, past: int, rope: torch.Tensor,
                   k_cache: torch.Tensor, lists: list[torch.Tensor]):
    """The layer's attention output rows (collective): (exact-softmax golden, item-emulation golden) BF16-valued FP32
    [8, 7168], and this rank's E4M3 query rows and view of the step's E4M3 K rows."""

    part, part_items, qn, kn = attention_partial(w, x_in, r_in, past, rope, k_cache, lists)
    dist.all_reduce(part)
    dist.all_reduce(part_items)
    return bf16_round(part), bf16_round(part_items), qn, kn


# --------------------------------------------------------------------------------------------------------- MoE half
def _swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    g = gate.clamp(max=SWIGLU_LIMIT)
    u = up.clamp(min=-SWIGLU_LIMIT, max=SWIGLU_LIMIT)
    return (g * torch.sigmoid(g * SWIGLU_ALPHA)) * (u + 1.0)


def _mx_values(x: torch.Tensor) -> torch.Tensor:
    """MXFP8 quantize-dequantize of the MoE activations along the last dim (groups of 32, the smallest e with
    448 x 2^e >= amax)."""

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


def _nvfp4_weight(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return e2m1_decode(codes) * e4m3_decode(scales).repeat_interleave(16, -1)


def norm_factor(attn_out: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """The MoE norm's reciprocal-root statistic ``rsqrt(mean(z^2) + eps)`` of ``z = attn_out + residual`` (FP32)."""

    z = attn_out.float() + residual.float()
    return torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + EPS)


def moe_reference(attn_out: torch.Tensor, residual: torch.Tensor, w: dict, kernel: dict | None = None) -> dict:
    """The layer's MoE half on this rank's plan tensors ``w`` (NVFP4 routed experts when ``gate_up_fp4`` is given, else
    MXFP8 routed experts) for the inputs ``attn_out`` / ``residual`` (BF16 [8, 7168]); collective.

    ``kernel`` (optional) holds the kernel's own intermediates of the call, used in place of the reference's
    order-dependent values: ``rs`` [8, 1] (the norm statistic), ``h`` [8, 4, 640] (the routed activations of this rank's
    slice per token and selection: BF16-valued under NVFP4, FP32 under MXFP8) and ``a_s`` [8, 640] (the shared
    expert's BF16 activation). Returns ``hidden_states`` / ``residual_out`` / ``output`` (BF16), ``route_ids`` (int32
    [8, 4]), the FP32 addends ``routed`` / ``shared`` of ``hidden_states``, ``addends`` (per element the largest
    magnitude among the terms of ``hidden_states = BF16(sum_k w_k y_k) + shared``: the weighted expert rows, their sum
    and the shared row), and the exact activations ``h_exact`` / ``a_s_exact`` with their magnitudes ``h_scale`` /
    ``a_s_scale`` (the larger of the activation and its gate / up)."""

    kernel = kernel or {}
    z = attn_out.float() + residual.float()
    residual_out = z.to(torch.bfloat16)
    rs = kernel.get("rs", norm_factor(attn_out, residual))
    n = bf16_round((z * rs) * (1.0 + w["norm_weight"].float()))
    sel, weights = route(n, w["router"], w["bias"])
    rows = n.shape[0]
    part = torch.zeros(rows, TOP_EXPERTS, HIDDEN, dtype=torch.float32, device=n.device)
    nvfp4 = "gate_up_fp4" in w
    f = (w["gate_up_fp4"] if nvfp4 else w["gate_up"]).shape[1] // 2
    h_exact = torch.zeros(rows, TOP_EXPERTS, f, dtype=torch.float32, device=n.device)
    h_scale = torch.zeros_like(h_exact)
    if nvfp4:
        xa, s = nvfp4_quantize_rows(n)
        g1 = 1.0 / w["gate_up_global"].float()
        g2 = 1.0 / w["down_global"].float()
    else:
        xq = _mx_values(n)
    for e in torch.unique(sel.reshape(-1)).tolist():
        tok, slot = (sel == e).nonzero(as_tuple=True)
        if nvfp4:
            acc = dot64(xa[tok], _nvfp4_weight(w["gate_up_fp4"][e], w["gate_up_fp4_scales"][e]))
            sg = s[tok] * g1[e]
            gate, up = acc[:, :f] * sg, acc[:, f:] * sg
            h = bf16_round(_swiglu(gate, up))
        else:
            gu = bf16_round(dot64(xq[tok], mx_dequant(w["gate_up"][e], w["gate_up_scales"][e])))
            gate, up = gu[:, :f], gu[:, f:]
            h = _swiglu(gate, up)
        h_exact[tok, slot] = h
        h_scale[tok, slot] = torch.maximum(h.abs(), torch.maximum(gate.abs(), up.abs()))
        h_used = kernel["h"][tok, slot] if "h" in kernel else h
        if nvfp4:
            ha, s2 = nvfp4_quantize_rows(h_used)
            part[tok, slot] = dot64(ha, _nvfp4_weight(w["down_fp4"][e], w["down_fp4_scales"][e])) * (s2 * g2[e])
        else:
            part[tok, slot] = dot64(_mx_values(h_used), mx_dequant(w["down"][e], w["down_scales"][e]))
    dist.all_reduce(part)
    y = bf16_round(part)
    fs = w["sh_down"].shape[1]
    gu = bf16_round(dot64(_mx_values(n), mx_dequant(w["sh_gate_up"], w["sh_gate_up_scales"])))
    a_s = bf16_round(_swiglu(gu[:, :fs], gu[:, fs:]))
    a_s_scale = torch.maximum(a_s.abs(), torch.maximum(gu[:, :fs].abs(), gu[:, fs:].abs()))
    sh = dot64(_mx_values(kernel.get("a_s", a_s)), mx_dequant(w["sh_down"], w["sh_down_scales"]))
    dist.all_reduce(sh)
    shared = bf16_round(sh)
    terms = y * weights[..., None]
    r = terms[:, 0]
    for k in range(1, TOP_EXPERTS):
        r = r + terms[:, k]
    routed = bf16_round(r)
    hidden = (routed + shared).to(torch.bfloat16)
    output = (hidden.float() + residual_out.float()).to(torch.bfloat16)
    addends = torch.maximum(terms.abs().amax(1), torch.maximum(routed.abs(), shared.abs()))
    return {"hidden_states": hidden, "residual_out": residual_out, "output": output, "route_ids": sel.to(torch.int32),
            "routed": routed, "shared": shared, "addends": addends, "h_exact": h_exact, "h_scale": h_scale,
            "a_s_exact": a_s, "a_s_scale": a_s_scale}


__all__ = ["BLOCK_TOKENS", "HEADS", "TAIL_ROWS", "attention_items", "attention_rows", "bf16_round", "combine_items",
           "compress_block", "desc_key", "dot64", "force_plan", "gemma_norm", "index_head_rows", "moe_reference",
           "mx_codes", "mx_dequant", "mx_image", "norm_factor", "nvfp4_decode", "nvfp4_encode", "select_blocks",
           "selection_keys", "selection_keys_fp16", "selection_records", "split_blocks"]
