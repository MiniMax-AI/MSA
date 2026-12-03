"""Compact4 Q8KV4 correctness gate for SM100/SM103 (bs=1).

The Q8KV4 variant reads an E4M3 query and an NVFP4-packed key with a per-16
channel E4M3 scale, dequantizes K to E4M3 on device, and runs the exact
top-128 block selection of the shared TopK stage. This test builds valid Q8KV4
inputs with four synthetic centers per block (quantize K -> NVFP4 nibbles + per-16
E4M3 scale, cast Q -> E4M3), then checks three things in FP32 and FP16 score
modes:

* selection: the kernel's ``topk_idx`` / ``topk_length`` is the exact top-128
  of the kernel's OWN stored ``topk_score`` surface (lowest-block-id
  tie-break, forced frontier block, ascending valid prefix, -1 padding);
* score: the FP32 ``topk_score`` matches an fp32 dequant-reround reference on
  valid slots (atol/rtol ~1e-4); invalid slots are exactly -1.0e30 (-inf in
  FP16), and FP16 storage equals the FP32 scores rounded once;
* determinism: two runner invocations are bitwise identical on every output.

Quantization is lossy by design, so the reference dequantizes K exactly as the
kernel does (E2M1 nibble -> f16, x per-16 E4M3 scale, RE-ROUND to E4M3) and
scores E4M3 Q x E4M3 K in fp32 -- a faithful oracle for the kernel surface, not
the pre-quantization bf16 scores. Shapes cover small, mid and large (many
pages) cases across the 4096-, 8192- and 16384-block TopK bitmap tiers,
decode-sized calls (q_len 8) across every TopK key-count rung, and two data
distributions (gaussian and a clustered structure that stresses tie-breaks).
"""

from __future__ import annotations

import math
from contextlib import contextmanager

import pytest
import torch

from inference.msa_v2.indexer.q8kv4 import InferenceIndexerRunner

INDEX_HEADS = 16
INDEX_DIM = 128
BLOCK_SIZE = 16
PAGE_SIZE = 128
CENTROIDS = 4
COMPACT_PAGE_SIZE = 32
SCALE_GROUP_SIZE = 16
TOPK_CAPACITY = 128
LOG2_E = math.log2(math.e)
INVALID_SCORE = -1.0e30
E4M3 = torch.float8_e4m3fn

# Signed E2M1 look-up table: magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6} at codes
# 0..7 and their negatives at codes 8..15 (code 8 is -0.0).
_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_VALUES = _E2M1_MAGNITUDES + tuple(-v for v in _E2M1_MAGNITUDES)
# Bucketize boundaries between adjacent E2M1 magnitudes (round-to-nearest).
_E2M1_BOUNDARIES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)

pytestmark = pytest.mark.gpu


def _has_sm100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10


@contextmanager
def _fp32_matmul():
    """Force true IEEE fp32 matmul so the reference matches the kernel tightly.

    The kernel accumulates E4M3 x E4M3 products in fp32; TF32 (10-bit mantissa)
    would blow the 1e-4 score tolerance, so the reference disables it.
    """
    prev_cuda = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_cuda
        torch.backends.cudnn.allow_tf32 = prev_cudnn


def _quantize_k_to_nvfp4(k_e4m3):
    """Quantize E4M3 K ``[n, 1, 128]`` -> packed NVFP4 + per-16 E4M3 scale.

    Returns ``(fp4_packed [n, 1, 64] uint8, scale_fp8 [n, 1, 8] e4m3)``: each
    16-channel group is scaled by ``amax / 6`` (rounded to E4M3), then every
    channel is rounded to the nearest signed E2M1 code and two codes are packed
    per byte (even channel low nibble, odd channel high nibble).
    """
    device = k_e4m3.device
    vals = k_e4m3.float()
    n, h, d = vals.shape
    num_groups = d // SCALE_GROUP_SIZE
    grouped = vals.reshape(n, h, num_groups, SCALE_GROUP_SIZE)
    amax = grouped.abs().amax(dim=-1)

    scale_f = torch.where(amax == 0, 1.0, amax / 6.0).to(E4M3).float()
    tiny = torch.finfo(E4M3).tiny
    scale_f = torch.where((amax != 0) & (scale_f == 0), tiny, scale_f)
    scaled = (grouped / scale_f.unsqueeze(-1)).reshape(n, h, d)

    boundaries = torch.tensor(_E2M1_BOUNDARIES, dtype=torch.float32, device=device)
    magnitude = torch.bucketize(scaled.abs(), boundaries).to(torch.uint8)
    sign = (scaled < 0).to(torch.uint8) * 8
    nibbles = sign | magnitude
    fp4_packed = nibbles[:, :, 0::2] | (nibbles[:, :, 1::2] << 4)
    scale_fp8 = scale_f.to(E4M3)
    return fp4_packed, scale_fp8


def _dequant_nvfp4_reround(fp4_packed, scale_fp8):
    """Dequantize packed NVFP4 back to the exact E4M3 K the kernel scores.

    E2M1 nibble -> fp16 value, multiplied by the per-16 E4M3 scale, then
    RE-ROUNDED to E4M3 (the value the E4M3 x E4M3 MMA actually consumes) and
    returned as fp32 ``[n, 1, 128]``.
    """
    device = scale_fp8.device
    n, h, _ = fp4_packed.shape
    num_groups = INDEX_DIM // SCALE_GROUP_SIZE
    lut = torch.tensor(_E2M1_VALUES, dtype=torch.float16, device=device)
    lo = (fp4_packed & 0xF).long()
    hi = ((fp4_packed >> 4) & 0xF).long()
    out = torch.empty(n, h, INDEX_DIM, dtype=torch.float16, device=device)
    out[:, :, 0::2] = lut[lo]
    out[:, :, 1::2] = lut[hi]
    out.reshape(n, h, num_groups, SCALE_GROUP_SIZE).mul_(
        scale_fp8.to(torch.float16).unsqueeze(-1)
    )
    return out.to(E4M3).float()


def _draw_bf16_inputs(distribution, q_len, kv_len, device, gen):
    """Draw pre-quantization bf16 ``qi`` / ``ki`` for one distribution.

    The caller passes the compact center-row count as ``kv_len``, so ``ki``
    holds one row per center. ``gaussian`` is i.i.d. normal. ``clustered``
    builds K rows from a small codebook of prototype directions plus mild
    noise, so many blocks share near-equal scores -- exercising the exact
    top-128 tie-break and the NVFP4 per-group scaling under duplicated
    magnitudes.
    """
    qi = torch.randn(
        (q_len, INDEX_HEADS, INDEX_DIM),
        generator=gen,
        device=device,
        dtype=torch.float32,
    ).bfloat16()
    if distribution == "gaussian":
        ki = torch.randn(
            (kv_len, 1, INDEX_DIM),
            generator=gen,
            device=device,
            dtype=torch.float32,
        ).bfloat16()
    elif distribution == "clustered":
        codebook = torch.randn(
            (8, INDEX_DIM), generator=gen, device=device, dtype=torch.float32
        )
        pick = torch.randint(
            0, codebook.shape[0], (kv_len,), generator=gen, device=device
        )
        noise = torch.randn(
            (kv_len, INDEX_DIM), generator=gen, device=device, dtype=torch.float32
        )
        ki = (codebook[pick] + 0.1 * noise).unsqueeze(1).bfloat16()
    else:
        raise ValueError(f"unknown distribution: {distribution}")
    return qi, ki


def _build_q8kv4_inputs(distribution, q_len, kv_len, device, gen):
    """Build the kernel-fed Q8KV4 tensors plus the fp32 reference K.

    Each logical 128-token page contains 32 center rows. These rows are cast
    to E4M3, quantized to NVFP4 and laid out as ``[pages, 1, 32, *]``.
    """
    qi_bf16, ki_bf16 = _draw_bf16_inputs(
        distribution, q_len, ((kv_len + 15) // 16) * CENTROIDS, device, gen
    )
    q_e4m3 = qi_bf16.to(E4M3).contiguous()

    num_pages = (kv_len + PAGE_SIZE - 1) // PAGE_SIZE
    padded = num_pages * COMPACT_PAGE_SIZE
    compact_rows = ((kv_len + 15) // 16) * CENTROIDS
    k_flat = torch.zeros((padded, 1, INDEX_DIM), device=device, dtype=E4M3)
    k_flat[:compact_rows] = ki_bf16.to(E4M3)
    fp4_flat, scale_flat = _quantize_k_to_nvfp4(k_flat)

    k_packed = (
        fp4_flat.reshape(num_pages, COMPACT_PAGE_SIZE, 1, INDEX_DIM // 2)
        .transpose(1, 2)
        .contiguous()
    )  # [pages, 1, 32, 64]
    k_scale = (
        scale_flat.reshape(
            num_pages, COMPACT_PAGE_SIZE, 1, INDEX_DIM // SCALE_GROUP_SIZE
        )
        .transpose(1, 2)
        .contiguous()
    )  # [pages, 1, 32, 8]
    k_ref_fp32 = _dequant_nvfp4_reround(fp4_flat, scale_flat)[
        :compact_rows, 0, :
    ].contiguous()
    q_ref_fp32 = q_e4m3.float().contiguous()
    return q_e4m3, k_packed, k_scale, q_ref_fp32, k_ref_fp32


def _reference_topk_score(q_ref, k_ref, q_len, kv_len, sm_scale):
    """Dense fp32 block score ``[q_len, nb]`` (-inf past the frontier block).

    Computed one head at a time so the dense ``[q_len, 4 * nb]`` center logits
    never exceed a single head's footprint. ``q_ref`` and ``k_ref`` are the
    fp32 values of the E4M3 Q and the re-rounded E4M3 dequant of K, so the dot
    reproduces the kernel's E4M3 x E4M3 -> fp32 MMA.
    """
    device = q_ref.device
    t = torch.arange(q_len, device=device, dtype=torch.int64)
    visible = kv_len - q_len + t + 1
    vb = torch.div(visible + BLOCK_SIZE - 1, BLOCK_SIZE, rounding_mode="floor")
    nb = (kv_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    topk_score = torch.full((q_len, nb), -torch.inf, device=device)
    with _fp32_matmul():
        for h in range(INDEX_HEADS):
            scores = torch.mm(q_ref[:, h], k_ref.T).mul_(sm_scale)
            block_max_log2 = scores.view(q_len, nb, CENTROIDS).amax(dim=-1) * LOG2_E
            torch.maximum(topk_score, block_max_log2, out=topk_score)
    bids = torch.arange(nb, device=device)
    topk_score.masked_fill_(bids[None, :] >= vb[:, None], -torch.inf)
    return vb, topk_score


def _expected_selection(topk_score, vb):
    """Exact top-128 per row from the kernel's own dense score ``[q_len, nb]``.

    Blocks ``[0, vb - 1)`` compete by score with ties broken toward the lowest
    block id, the frontier block ``vb - 1`` is always taken, and the result is
    the ascending valid prefix with -1 padding (the ``topk_idx`` contract).
    """
    q_len, nb = topk_score.shape
    device = topk_score.device
    bids = torch.arange(nb, device=device)
    frontier = vb - 1
    key = torch.where(bids[None, :] >= frontier[:, None], torch.inf, -topk_score)
    order = torch.sort(key, dim=1, stable=True).indices[:, : TOPK_CAPACITY - 1]
    slots = torch.arange(TOPK_CAPACITY - 1, device=device)
    take = slots[None, :] < frontier.clamp(max=TOPK_CAPACITY - 1)[:, None]
    chosen = torch.where(take, order, nb)
    chosen = torch.cat([chosen, frontier[:, None]], dim=1)
    chosen = torch.sort(chosen, dim=1).values
    chosen = chosen.masked_fill(chosen == nb, -1)
    return chosen.to(torch.int32), vb.clamp(max=TOPK_CAPACITY).to(torch.int32)


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
@pytest.mark.parametrize(
    "shape",
    [
        (2, 4096),  # 256 blocks -> 4096-block tier (small)
        (64, 8193),  # 513 blocks -> 4096-block tier (mid)
        (512, 100096),  # 6256 blocks -> 8192-block tier (large, many pages)
        (16, 16384),  # few rows, 1024 blocks: cluster score + select
        (12, 8192),  # 12 queries, 512 blocks: cluster score + select
        (8, 60000),  # few rows, 3750 blocks: fused dequant score + few-row TopK
        (2, 200000),  # few rows, 12500 blocks: 16384-block tier split-row TopK
        (256, 90000),  # mid rows, 5625 blocks: 8192-block tier capped few-row TopK
    ],
    ids=["q2_kv4096", "q64_kv8193", "q512_kv100096", "q16_kv16384", "q12_kv8192", "q8_kv60000",
         "q2_kv200000", "q256_kv90000"],
)
@pytest.mark.parametrize("distribution", ["gaussian", "clustered"])
@pytest.mark.parametrize("use_fp16_score", [False, True], ids=["fp32", "fp16"])
def test_q8kv4_indexer_contract(shape, distribution, use_fp16_score):
    """FP16 mode stores the FP32 mode's scores rounded once and selects on them."""
    _check_indexer_contract(shape, distribution, use_fp16_score)


@pytest.mark.skipif(not _has_sm100(), reason="SM100-class CUDA device required")
@pytest.mark.parametrize(
    "kv_len",
    [
        4097, 8192, 12288, 16384,  # one-panel cluster score + select
        40960, 49152, 57344,  # 4096-block tier key-count rungs
        81920, 98304, 114688, 131072,  # 8192-block tier key-count rungs
        147456, 163840,  # 16384-block tier key-count rungs
        163841,  # first split-row length past the rungs
    ],
)
def test_q8kv4_indexer_decode_dispatch(kv_len):
    """Decode-sized calls (q_len 8) hit every score schedule and TopK rung."""
    _check_indexer_contract((8, kv_len), "clustered", False)


def _check_indexer_contract(shape, distribution, use_fp16_score):
    q_len, kv_len = shape
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(q_len + kv_len + len(distribution))
    (q_e4m3, k_packed, k_scale, q_ref, k_ref) = _build_q8kv4_inputs(
        distribution, q_len, kv_len, device, gen
    )
    sm_scale = INDEX_DIM**-0.5

    runner = InferenceIndexerRunner(
        q_len, kv_len, device, use_fp16_score=use_fp16_score
    )
    topk_idx, topk_length = runner.run(q_e4m3, k_packed, k_scale)
    torch.cuda.synchronize()
    nb = (kv_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    idx32, len32 = topk_idx[0], topk_length[0]
    score = runner.workspace.topk_score
    # run() returns workspace views: snapshot before the second launch.
    first = (idx32.clone(), len32.clone(), score.clone())
    idx_long = idx32.long()
    len_long = len32.long()

    vb, ref_score = _reference_topk_score(q_ref, k_ref, q_len, kv_len, sm_scale)

    # structural invariants
    expected_len = vb.clamp(max=TOPK_CAPACITY)
    assert torch.equal(len_long, expected_len)
    slots = torch.arange(TOPK_CAPACITY, device=device)
    valid = slots[None, :] < len_long[:, None]
    assert bool(((idx_long >= 0) | ~valid).all())
    assert bool(((idx_long < vb[:, None]) | ~valid).all())
    assert bool(((idx_long == -1) | valid).all())
    assert bool(((idx_long == (vb - 1)[:, None]) & valid).any(dim=1).all())
    ordered = torch.sort(torch.where(valid, idx_long, vb[:, None]), dim=1).values
    assert not bool(((ordered[:, 1:] == ordered[:, :-1]) & valid[:, 1:]).any())

    # (b) workspace topk_score: invalid slots (incl. stride padding) exactly
    # -1.0e30, which FP16 storage rounds to -inf.
    stride_bids = torch.arange(score.shape[1], device=device)
    invalid = stride_bids[None, :] >= vb[:, None]
    invalid_value = -torch.inf if use_fp16_score else INVALID_SCORE
    assert bool((score[invalid] == invalid_value).all())

    # (b) FP32 scores vs fp32 dequant-reround reference, valid slots only; the
    # FP16 surface must equal the FP32 surface rounded once to FP16.
    if use_fp16_score:
        assert score.dtype == torch.float16
        fp32_runner = InferenceIndexerRunner(q_len, kv_len, device)
        fp32_runner.run(q_e4m3, k_packed, k_scale)
        torch.cuda.synchronize()
        assert torch.equal(score, fp32_runner.workspace.topk_score.to(torch.float16))
        fp32_score = fp32_runner.workspace.topk_score.clone()
        fp32_runner.close()
    else:
        fp32_score = score
    ts32 = fp32_score[:, :nb]
    mask = torch.isfinite(ref_score)
    err = (ts32 - ref_score).abs()
    assert bool((err[mask] <= 1e-4 + 1e-4 * ref_score[mask].abs()).all())
    ts = score[:, :nb].float()

    # (a) exact selection on the kernel's own surface
    exp_idx, exp_len = _expected_selection(ts, vb)
    assert torch.equal(len32, exp_len)
    assert torch.equal(idx32, exp_idx)

    # (c) determinism: a second run is bitwise identical on every output
    topk_idx2, topk_length2 = runner.run(q_e4m3, k_packed, k_scale)
    torch.cuda.synchronize()
    assert torch.equal(topk_idx2[0], first[0])
    assert torch.equal(topk_length2[0], first[1])
    assert torch.equal(runner.workspace.topk_score, first[2])
    runner.close()
