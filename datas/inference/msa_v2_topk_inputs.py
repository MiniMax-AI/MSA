"""Synthetic cases and inputs for the MSA v2 indexer TopK benchmarks.

The manifest defines batch sizes, query lengths, KV length ranges and seeds.
Each case draws its request lengths locally. Layer profiles use deterministic
test parameters for the score surface and the quantized index Q/K inputs.

* :func:`score_surface` builds one layer's FP32 dense score surface
  ``[rows, kv_block_stride]`` as the score GEMM stores it (``-1e30`` at the
  forced blocks and at slots ``>= V``), the input of the TopK stage.
* :func:`indexer_inputs` builds one layer's BF16 index Q ``[rows, 16, 128]``
  and paged compact NVFP4 index K (``[pages, 32, 64]`` packed, split-order
  E4M3 scale ``[pages, 2, 32, 4]``) for the Q4KV4 batch indexer; every layer of
  a case shares one page table.

Loading cases needs no PyTorch; generation does. Same code, PyTorch build and
device type reproduce the same bytes.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from functools import cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
CASES_PATH = DATA_DIR / "msa_v2_topk_cases_v1.json"
DATASET = "synthetic-v1"
SUITES = ("smoke", "full")
WORKLOADS = ("decode", "extend")
MODALITIES = ("text", "multimodal")

NUM_LAYERS = 68
INDEX_HEADS = 16
INDEX_DIM = 128
ROPE_DIM = 64
BLOCK_SIZE = 16
PAGE_SIZE = 128
BLOCKS_PER_PAGE = PAGE_SIZE // BLOCK_SIZE
CENTERS_PER_BLOCK = 4
CENTER_ROWS_PER_PAGE = BLOCKS_PER_PAGE * CENTERS_PER_BLOCK
NVFP4_GROUP = 16
TOPK = 128
MAX_KV_LEN = 524288
INVALID_SCORE = -1.0e30
# Size of an artificial image span in the multimodal scenario.
VISION_SPAN_BLOCKS = 36
VISION_MIN_BLOCKS = 96


@dataclass(frozen=True)
class TopkCase:
    """One step (decode) or row window (extend) of synthetic request lengths."""

    case_id: str
    workload: str
    modality: str
    seed: int
    q_lens: tuple[int, ...]
    seq_lens: tuple[int, ...]
    init_blocks: int = 1
    local_blocks: int = 9

    @property
    def batch_size(self) -> int:
        return len(self.seq_lens)

    @property
    def rows(self) -> int:
        return sum(self.q_lens)

    @property
    def max_kv_len(self) -> int:
        """The step's longest request, rounded up to a whole page (the plan's ``max_kv_len``)."""
        return (max(self.seq_lens) + PAGE_SIZE - 1) // PAGE_SIZE * PAGE_SIZE

    @property
    def kv_block_stride(self) -> int:
        """Row stride of the dense score surface (32-block aligned)."""
        blocks = (self.max_kv_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        return (blocks + 31) // 32 * 32

    def visible_blocks(self) -> list[int]:
        """Visible 16-token blocks per row (bottom-right causal)."""
        out = []
        for q, kv in zip(self.q_lens, self.seq_lens):
            out.extend((kv - q + i + 1 + BLOCK_SIZE - 1) // BLOCK_SIZE for i in range(q))
        return out


def _validate_case(raw: dict, init_blocks: int, local_blocks: int) -> TopkCase:
    seed = int(raw["seed"])
    batch = int(raw["batch_size"])
    query = int(raw["query_length"])
    low, high = raw["kv_range"]
    if batch < 1 or not 1 <= query <= low <= high <= MAX_KV_LEN:
        raise ValueError(f"{raw['case_id']}: invalid synthetic case dimensions")
    rng = random.Random(seed)
    case = TopkCase(
        case_id=str(raw["case_id"]),
        workload=str(raw["workload"]),
        modality=str(raw["modality"]),
        seed=seed,
        q_lens=(query,) * batch,
        seq_lens=tuple(rng.randint(low, high) for _ in range(batch)),
        init_blocks=init_blocks,
        local_blocks=local_blocks,
    )
    if case.workload not in WORKLOADS or case.modality not in MODALITIES:
        raise ValueError(f"{case.case_id}: unknown workload or modality")
    return case


@cache
def _load_manifest() -> tuple[dict, tuple[TopkCase, ...]]:
    data = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    if data.get("schema_version") != 1 or data.get("dataset") != DATASET:
        raise ValueError("unsupported TopK case manifest schema")
    init_blocks = int(data["init_blocks"])
    local_blocks = int(data["local_blocks"])
    cases = tuple(_validate_case(raw, init_blocks, local_blocks) for raw in data["cases"])
    ids = [c.case_id for c in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate TopK case ids")
    suites = {name: tuple(data["suites"][name]) for name in SUITES}
    if set(suites["full"]) != set(ids) or not set(suites["smoke"]) <= set(ids):
        raise ValueError("TopK suites must reference manifest cases (full = every case)")
    return suites, cases


def load_topk_cases(suite: str = "full") -> tuple[TopkCase, ...]:
    """Cases of ``suite`` (``smoke`` or ``full``) in manifest order."""
    if suite not in SUITES:
        raise ValueError(f"suite must be one of {SUITES}")
    suites, cases = _load_manifest()
    wanted = set(suites[suite])
    return tuple(c for c in cases if c.case_id in wanted)


def _synthetic_layer(layer: int) -> dict:
    # Vary the noise level and position bias across the synthetic layer bank.
    phase = layer / (NUM_LAYERS - 1)
    return {
        "score_mean": phase - 0.5,
        "score_std": 1 + phase,
        "score_skew": phase - 0.25,
        "prefix_boost_1_4": 1.0,
        "prefix_boost_5_16": 0.5,
        "recency_boost_tail8": 0.5 + phase,
        "recency_boost_tail32": 0.25,
        "pos_32bin_delta": [phase * i / 31 for i in range(32)],
        "acf_generator": {"len_short": 4, "len_long": 16, "w_short": 0.25, "w_long": 0.125},
        "burst_generator": {"burst_width_blocks": 3, "burst_prob": 1 / 32, "burst_amp_sigma": 1.0},
        "nvfp4_lattice_step": 1 / 4096,
        "within_block_center_corr": 0.5,
        "sub_bf16_mean": phase,
        "sub_bf16_std": 1 + phase,
    }


@cache
def load_topk_profile() -> dict:
    """Construct synthetic score and latent parameters for the two benchmark scenarios."""
    modalities = {}
    for modality in MODALITIES:
        multimodal = modality == "multimodal"
        corr = 0.5 if multimodal else 0.25
        template = {
            "q_dim_rms": [0.5 + (i % 8) / 8 for i in range(INDEX_DIM)],
            "k_dim_rms": [1.0 + (i % 4) / 4 for i in range(INDEX_DIM)],
            "q_head_cos": [
                [1.0 if i == j else corr for j in range(INDEX_HEADS)]
                for i in range(INDEX_HEADS)
            ],
        }
        profile = {
            "decode_lag1_score_corr": corr,
            "latent_templates": {"0": template},
            "layers": [_synthetic_layer(layer) for layer in range(NUM_LAYERS)],
        }
        if multimodal:
            profile["vision_blocks"] = {"block_fraction": 0.25, "vision_score_mean": -0.5, "text_score_mean": 0.0}
        modalities[modality] = profile
    return {"dataset": DATASET, "schema_version": 1, "num_layers": NUM_LAYERS, "modalities": modalities}


def layer_seed(case: TopkCase, layer: int) -> int:
    """Seed of one layer's inputs, from the case id, case seed and layer."""
    digest = hashlib.sha256(f"{case.case_id}:{case.seed}:{layer}".encode()).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def _modality_profile(modality: str) -> dict:
    return load_topk_profile()["modalities"][modality]


def _layer_profile(modality: str, layer: int) -> dict:
    if not 0 <= layer < NUM_LAYERS:
        raise ValueError(f"layer must be in [0, {NUM_LAYERS})")
    return _modality_profile(modality)["layers"][layer]


def _box_smooth(x, width: int):
    """Variance-preserving moving average along the last dim (replicated edges)."""
    import torch.nn.functional as F

    if width <= 1 or x.shape[-1] < 4:
        return x
    pad_l = width // 2
    pad_r = width - 1 - pad_l
    padded = F.pad(x.unsqueeze(1), (pad_l, pad_r), mode="replicate")
    return F.avg_pool1d(padded, kernel_size=width, stride=1).squeeze(1) * math.sqrt(float(width))


def _burst_envelope(trigger, width: int, scale: float):
    """Box-shaped bursts of ``width`` blocks around each triggered block."""
    import torch.nn.functional as F

    pad = (width // 2, width - 1 - width // 2)
    padded = F.pad(trigger.unsqueeze(1), pad, mode="constant", value=0.0)
    return F.avg_pool1d(padded, kernel_size=width, stride=1).squeeze(1) * (width * scale)


def _position_prior(cfg: dict, max_blocks: int, init_blocks: int, device):
    """Interpolated 32-bin position profile plus the prefix boost after the forced init blocks."""
    import torch
    import torch.nn.functional as F

    bins = torch.tensor(cfg["pos_32bin_delta"], dtype=torch.float32, device=device)
    prior = F.interpolate(bins.view(1, 1, -1), size=max_blocks, mode="linear", align_corners=True)
    prior = prior.view(max_blocks)
    first = float(bins[0])
    if init_blocks + 4 <= max_blocks:
        boost = max(0.0, float(cfg["prefix_boost_1_4"]) - first)
        prior[init_blocks : init_blocks + 4] += boost
    if init_blocks + 16 <= max_blocks:
        boost = max(0.0, float(cfg["prefix_boost_5_16"]) - first)
        prior[init_blocks + 4 : init_blocks + 16] += boost
    return prior


def _row_layout(case: TopkCase, device):
    """(request of each row [rows], visible blocks per row [rows]) as int32 tensors."""
    import torch

    seq = torch.tensor(case.seq_lens, dtype=torch.int32, device=device)
    q = torch.tensor(case.q_lens, dtype=torch.int32, device=device)
    request = torch.arange(case.batch_size, device=device, dtype=torch.int32)
    request = torch.repeat_interleave(request, q)
    starts = torch.cumsum(q, dim=0) - q
    offset = torch.arange(case.rows, device=device, dtype=torch.int32) - starts[request]
    row_kv = (seq[request] - q[request] + offset + 1).clamp_min(0)
    visible = ((row_kv + BLOCK_SIZE - 1) // BLOCK_SIZE).to(torch.int32)
    return request, visible


def score_surface(
    case: TopkCase,
    layer: int,
    *,
    device="cuda",
    seed: int | None = None,
    kv_block_stride: int | None = None,
):
    """One layer's FP32 dense score surface and visible blocks per row.

    Returns ``(scores [rows, kv_block_stride] float32, visible_blocks [rows] int32)``.
    Slots ``>= V`` and the forced blocks (``[0, init_blocks)``, ``[V - local_blocks, V)``)
    hold ``-1e30``, as the score GEMM stores them.
    """
    import torch

    device = torch.device(device)
    seed = layer_seed(case, layer) if seed is None else int(seed)
    stride = case.kv_block_stride if kv_block_stride is None else int(kv_block_stride)
    cfg = _layer_profile(case.modality, layer)
    mod = _modality_profile(case.modality)
    request, visible = _row_layout(case, device)
    bs, rows = case.batch_size, case.rows
    max_vis = max(1, int(max(case.visible_blocks())))
    if stride < max_vis or stride % 4:
        raise ValueError(f"kv_block_stride must be >= {max_vis} and a multiple of 4")
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # Request-level block field: short and long smoothed components plus i.i.d. blocks.
    acf = cfg["acf_generator"]
    len_s, len_l = int(acf["len_short"]), int(acf["len_long"])
    raw_ws, raw_wl = float(acf["w_short"]), float(acf["w_long"])
    smooth_cap = 0.46
    scale_sm = min(1.0, smooth_cap / max(raw_ws + raw_wl, 1e-6))
    ws = math.sqrt(raw_ws * scale_sm)
    wl = math.sqrt(raw_wl * scale_sm)
    wi = math.sqrt(max(0.10, 1.0 - (raw_ws + raw_wl) * scale_sm))
    noise_s = torch.randn((bs, max_vis), generator=gen, device=device, dtype=torch.float32)
    noise_l = torch.randn((bs, max_vis), generator=gen, device=device, dtype=torch.float32)
    req_field = ws * _box_smooth(noise_s, len_s) + wl * _box_smooth(noise_l, len_l)

    # Sparse multi-block semantic bursts of the request.
    burst = cfg["burst_generator"]
    b_width = max(2, min(4, int(burst["burst_width_blocks"])))
    burst_prob = float(burst["burst_prob"])
    trigger = (torch.rand((bs, max_vis), generator=gen, device=device) < burst_prob).float()
    magnitude = -torch.log(torch.rand((bs, max_vis), generator=gen, device=device).clamp_min(1e-6))
    burst_scale = float(burst["burst_amp_sigma"]) * 0.28
    req_bursts = _burst_envelope(trigger * magnitude, b_width, burst_scale)

    # Row innovations: i.i.d. and short-smoothed Gaussian plus a signed Gumbel (skewness) term.
    row_iid = torch.randn((rows, max_vis), generator=gen, device=device, dtype=torch.float32)
    row_short = _box_smooth(
        torch.randn((rows, max_vis), generator=gen, device=device, dtype=torch.float32),
        max(2, min(4, len_s // 2)),
    )
    u_gumbel = torch.rand((rows, max_vis), generator=gen, device=device).clamp(1e-6, 1.0 - 1e-6)
    gumbel = (-torch.log(-torch.log(u_gumbel)) - 0.5772156649) * 0.7796968
    rho = 0.68
    if max(case.q_lens) > 1:
        rho = max(0.0, min(0.96, float(mod["decode_lag1_score_corr"])))
    skew = float(cfg["score_skew"])
    gumbel_sign = -1.0 if skew < 0.0 else 1.0
    gumbel_mix = min(0.55, abs(skew) / 1.25)
    gauss_mix = math.sqrt(max(0.10, 1.0 - gumbel_mix**2))
    block_iid = torch.randn((bs, max_vis), generator=gen, device=device, dtype=torch.float32)
    req_combined = req_field + wi * block_iid
    innovation = (
        gauss_mix * (0.30 * row_short + 0.70 * row_iid) + (gumbel_sign * gumbel_mix) * gumbel
    )
    latent = (
        math.sqrt(rho) * req_combined[request]
        + math.sqrt(max(0.04, 1.0 - rho)) * innovation
        + req_bursts[request]
    )
    latent_std = latent.std(dim=-1, keepdim=True).clamp_min(1e-5)
    z = (latent - latent.mean(dim=-1, keepdim=True)) / latent_std

    target_std = float(cfg["score_std"])
    scores = float(cfg["score_mean"]) + target_std * z
    scores = scores + _position_prior(cfg, max_vis, case.init_blocks, device).unsqueeze(0)

    # Recency ramp ahead of each row's local blocks.
    block = torch.arange(max_vis, device=device, dtype=torch.float32).unsqueeze(0)
    ranked_end = (visible - case.local_blocks).clamp_min(1).float().unsqueeze(1)
    distance = (ranked_end - 1.0 - block).clamp_min(0.0)
    tail8 = max(0.0, float(cfg["recency_boost_tail8"]))
    tail32 = max(0.0, float(cfg["recency_boost_tail32"]))
    ramp = (tail8 - tail32) * torch.exp(-distance / 6.0) + tail32 * torch.exp(-distance / 28.0)
    scores = torch.where(block < ranked_end, scores + ramp, scores)

    # Multimodal requests: screenshot spans score lower than text blocks.
    vision = mod.get("vision_blocks")
    if vision is not None and max_vis >= VISION_MIN_BLOCKS:
        fraction = float(vision["block_fraction"])
        delta = float(vision["vision_score_mean"]) - float(vision["text_score_mean"])
        spans = max(1, int(round((max_vis * fraction) / float(VISION_SPAN_BLOCKS))))
        mask = torch.zeros((bs, max_vis), dtype=torch.bool, device=device)
        span_start = torch.randint(
            4, max(5, max_vis - 40), (bs, spans), generator=gen, device=device
        )
        span_offset = torch.arange(VISION_SPAN_BLOCKS, device=device)[None, None, :]
        span_idx = (span_start.unsqueeze(-1) + span_offset).clamp(max=max_vis - 1).reshape(bs, -1)
        mask.scatter_(1, span_idx, True)
        scores = torch.where(mask[request], scores + delta, scores)

    # Discrete score lattice of the NVFP4 score products.
    step = min(float(cfg["nvfp4_lattice_step"]), 0.00035 * target_std)
    if step > 0.0:
        scores = torch.round(scores / step) * step

    out = torch.full((rows, stride), INVALID_SCORE, dtype=torch.float32, device=device)
    out[:, :max_vis] = scores
    column = torch.arange(stride, device=device, dtype=torch.int32).unsqueeze(0)
    v = visible.unsqueeze(1)
    live = column < v
    forced = live & ((column < case.init_blocks) | (column >= (v - case.local_blocks).clamp_min(0)))
    out = torch.where(live & ~forced, out, torch.full_like(out, INVALID_SCORE))
    return out.contiguous(), visible.contiguous()


def _shared_page_table(case: TopkCase, device, seed: int):
    """Shuffled logical-to-physical 128-token page table (page 0 is the unused pad page)."""
    import torch

    max_pages = (case.max_kv_len + PAGE_SIZE - 1) // PAGE_SIZE
    pages = [max(1, (k + PAGE_SIZE - 1) // PAGE_SIZE) for k in case.seq_lens]
    live = sum(pages)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed) + case.batch_size * 997 + case.max_kv_len)
    perm = (torch.randperm(live, device=device, generator=gen) + 1).to(torch.int32)
    table = torch.zeros((case.batch_size, max_pages), dtype=torch.int32, device=device)
    cursor = 0
    for b, n in enumerate(pages):
        table[b, :n] = perm[cursor : cursor + n]
        cursor += n
    return table, live + 1


def _latent_factors(modality: str, device):
    """Synthetic per-channel RMS and the head correlation Cholesky factor."""
    import torch

    tpl = _modality_profile(modality)["latent_templates"]["0"]
    q_rms = torch.tensor(tpl["q_dim_rms"], dtype=torch.float32, device=device)
    k_rms = torch.tensor(tpl["k_dim_rms"], dtype=torch.float32, device=device)
    cmat = torch.tensor(tpl["q_head_cos"], dtype=torch.float32, device=device)
    return q_rms, k_rms, torch.linalg.cholesky(cmat)


def _quantize_nvfp4(x):
    """NVFP4 of ``[..., D]``: E2M1 codes (round to nearest even), one E4M3 scale (amax / 6) per 16.

    Returns ``packed [..., D/2]`` uint8 (even value in the low nibble) and
    ``scale [..., D/16]`` float8_e4m3fn.
    """
    import torch

    shape = x.shape
    dim = shape[-1]
    grouped = x.float().reshape(-1, dim // NVFP4_GROUP, NVFP4_GROUP)
    peak = grouped.abs().amax(dim=-1)
    scale = (peak / 6.0).clamp(min=0.0, max=448.0).to(torch.float8_e4m3fn)
    scale_f = scale.float()
    inv = torch.where(peak > 0.0, 1.0 / scale_f.clamp_min(1e-12), torch.zeros_like(scale_f))
    scaled = grouped * inv.unsqueeze(-1)
    sign = (scaled < 0.0).to(torch.uint8) << 3
    mag = scaled.abs()
    code = (
        (mag > 0.25).to(torch.uint8)
        + (mag >= 0.75).to(torch.uint8)
        + (mag > 1.25).to(torch.uint8)
        + (mag >= 1.75).to(torch.uint8)
        + (mag > 2.50).to(torch.uint8)
        + (mag >= 3.50).to(torch.uint8)
        + (mag > 5.00).to(torch.uint8)
    )
    nibbles = (sign | code).reshape(*shape[:-1], dim // 2, 2)
    packed = (nibbles[..., 0] | (nibbles[..., 1] << 4)).contiguous()
    return packed, scale.reshape(*shape[:-1], dim // NVFP4_GROUP).contiguous()


def indexer_inputs(
    case: TopkCase,
    layer: int,
    *,
    device="cuda",
    seed: int | None = None,
    page_seed: int | None = None,
) -> dict:
    """One layer's Q4KV4 batch-indexer inputs.

    Returns ``q`` BF16 ``[rows, 16, 128]``, ``k_cache`` uint8 ``[pages, 32, 64]``,
    ``k_scale`` uint8 split-order ``[pages, 2, 32, 4]``, ``page_table`` int32
    ``[batch, max_kv_len / 128]``, ``seq_lens`` int32 ``[batch]`` (device) and
    ``cu_seqlens_q`` int32 ``[batch + 1]`` (CPU). The page table depends only on the
    case (``page_seed``, default the case seed), so every layer shares one plan.
    """
    import torch

    device = torch.device(device)
    seed = layer_seed(case, layer) if seed is None else int(seed)
    page_seed = case.seed if page_seed is None else int(page_seed)
    cfg = _layer_profile(case.modality, layer)
    bs, rows = case.batch_size, case.rows
    page_table, num_pages = _shared_page_table(case, device, page_seed)
    max_pages = page_table.shape[1]
    max_blocks = max_pages * BLOCKS_PER_PAGE
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 17)

    q_rms, k_rms, head_chol = _latent_factors(case.modality, device)
    center_corr = max(0.05, min(0.95, float(cfg["within_block_center_corr"])))
    sub_mean = float(cfg["sub_bf16_mean"])
    sub_std = max(0.35, float(cfg["sub_bf16_std"]))
    burst = cfg["burst_generator"]
    b_width = max(2, min(4, int(burst["burst_width_blocks"])))

    # Shared bias, anchor, burst and 6-D semantic directions per request.
    s_qk = float((q_rms * k_rms).sum().item()) / math.sqrt(float(INDEX_DIM))
    if sub_mean < 0.2:
        f_bias = min(0.68, abs(sub_mean - 0.55) / max(s_qk, 1.0))
    else:
        f_bias = min(0.35, abs(sub_mean) / max(s_qk, 1.0))
    bias_sign = -1.0 if (sub_mean - 0.55) < 0.0 else 1.0
    n_sem = 6
    raw_basis = torch.randn(
        (bs, 3 + n_sem, INDEX_DIM), generator=gen, device=device, dtype=torch.float32
    )
    q_orth, _ = torch.linalg.qr(raw_basis.transpose(1, 2))
    basis = q_orth.transpose(1, 2) * math.sqrt(float(INDEX_DIM))
    proto_bias, proto_anchor, proto_burst = basis[:, 0], basis[:, 1], basis[:, 2]
    proto_sem = basis[:, 3:]
    rem_budget = max(0.15, 1.0 - f_bias - 0.06)
    sem_std = max(0.0, sub_std - 0.65)
    f_sem = min(rem_budget * 0.55, (sem_std * math.sqrt(float(n_sem))) / max(s_qk, 1.0))
    f_orth = max(0.08, rem_budget - f_sem)

    # Index Q: correlated heads around the request's directions.
    q_t = torch.tensor(case.q_lens, dtype=torch.int32, device=device)
    request = torch.repeat_interleave(torch.arange(bs, device=device, dtype=torch.int32), q_t)
    z_q = torch.randn(
        (rows, INDEX_HEADS, INDEX_DIM), generator=gen, device=device, dtype=torch.float32
    )
    q_corr = torch.einsum("ij,qjd->qid", head_chol, z_q)
    z_sem = torch.randn(
        (rows, INDEX_HEADS, n_sem), generator=gen, device=device, dtype=torch.float32
    )
    q_sem = torch.einsum("ij,qjk->qik", head_chol, z_sem) / math.sqrt(float(n_sem))
    q_sem_vec = torch.einsum("qhk,qkd->qhd", q_sem, proto_sem[request])
    q_raw = (
        math.sqrt(f_orth) * q_corr
        + math.sqrt(f_sem) * q_sem_vec
        + math.sqrt(f_bias) * proto_bias[request].unsqueeze(1)
        + 0.22 * proto_burst[request].unsqueeze(1)
        + 0.18 * proto_anchor[request].unsqueeze(1)
    )
    q_now = q_raw.pow(2).mean(dim=(0, 1), keepdim=True).sqrt().clamp_min(1e-5)
    q = (q_raw * (q_rms.view(1, 1, INDEX_DIM) / q_now)).to(torch.bfloat16).contiguous()

    # Compact K centers of every logical block: smooth semantic coordinates, bursts,
    # prefix and recency anchors, then four correlated centers per block.
    blk_orth = torch.randn(
        (bs, max_blocks, INDEX_DIM), generator=gen, device=device, dtype=torch.float32
    )
    sem_s = torch.randn((bs * n_sem, max_blocks), generator=gen, device=device)
    sem_s = _box_smooth(sem_s, 6).view(bs, n_sem, max_blocks)
    sem_l = torch.randn((bs * n_sem, max_blocks), generator=gen, device=device)
    sem_l = _box_smooth(sem_l, 32).view(bs, n_sem, max_blocks)
    sem_i = torch.randn((bs, n_sem, max_blocks), generator=gen, device=device)
    sem_coords = (0.55 * sem_s + 0.50 * sem_l + 0.67 * sem_i).permute(0, 2, 1)
    sem_coords = sem_coords / math.sqrt(float(n_sem))
    burst_prob = float(burst["burst_prob"])
    trigger = (torch.rand((bs, max_blocks), generator=gen, device=device) < burst_prob).float()
    magnitude = torch.rand((bs, max_blocks), generator=gen, device=device).clamp_min(1e-5)
    magnitude = -torch.log(magnitude)
    burst_env = _burst_envelope(trigger * magnitude, b_width, 0.28)
    block = torch.arange(max_blocks, device=device, dtype=torch.float32).unsqueeze(0)
    seq_t = torch.tensor(case.seq_lens, dtype=torch.int32, device=device)
    req_visible = ((seq_t + BLOCK_SIZE - 1) // BLOCK_SIZE).float().unsqueeze(1)
    prefix_env = 0.34 * torch.exp(-block / 4.5)
    recency_env = 0.32 * torch.exp(-(req_visible - 1.0 - block).clamp_min(0.0) / 14.0)
    recency_env = recency_env * (block < req_visible).float()
    k_sem_vec = torch.einsum("bmk,bkd->bmd", sem_coords, proto_sem)
    blk_shared = (
        math.sqrt(f_orth) * blk_orth
        + math.sqrt(f_sem) * k_sem_vec
        + burst_env.unsqueeze(-1) * proto_burst.unsqueeze(1)
        + (bias_sign * math.sqrt(f_bias)) * proto_bias.unsqueeze(1)
        + (prefix_env + recency_env).unsqueeze(-1) * proto_anchor.unsqueeze(1)
    )
    center_innov = torch.randn(
        (bs, max_blocks, CENTERS_PER_BLOCK, INDEX_DIM), generator=gen, device=device
    )
    centers = (
        math.sqrt(center_corr) * blk_shared.unsqueeze(2)
        + math.sqrt(1.0 - center_corr) * center_innov
    )
    k_now = centers.pow(2).mean(dim=(0, 1, 2), keepdim=True).sqrt().clamp_min(1e-5)
    centers = (centers * (k_rms.view(1, 1, 1, INDEX_DIM) / k_now)).reshape(
        bs, max_pages, CENTER_ROWS_PER_PAGE, INDEX_DIM
    )
    physical = torch.zeros(
        (num_pages, CENTER_ROWS_PER_PAGE, INDEX_DIM), dtype=torch.float32, device=device
    )
    for b, kv in enumerate(case.seq_lens):
        n = min(max_pages, max(1, (kv + PAGE_SIZE - 1) // PAGE_SIZE))
        physical[page_table[b, :n].long()] = centers[b, :n]
    del centers, center_innov, blk_shared, blk_orth

    k_cache, k_scale = _quantize_nvfp4(physical)
    # Split scale order: [pages, 2, 32, 4] with split[p, s, r, j] = natural[p, r, 4 * s + j].
    k_scale = k_scale.view(torch.uint8).reshape(num_pages, CENTER_ROWS_PER_PAGE, 2, 4)
    k_scale = k_scale.permute(0, 2, 1, 3)
    cu = [0]
    for ql in case.q_lens:
        cu.append(cu[-1] + ql)
    return dict(
        q=q,
        k_cache=k_cache.contiguous(),
        k_scale=k_scale.contiguous(),
        page_table=page_table,
        seq_lens=seq_t.contiguous(),
        cu_seqlens_q=torch.tensor(cu, dtype=torch.int32),
    )


__all__ = [
    "TopkCase",
    "indexer_inputs",
    "layer_seed",
    "load_topk_cases",
    "load_topk_profile",
    "score_surface",
]
