"""Reproducible CPU tensor inputs for MSA v2 attention tests."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Mapping

if __package__:
    from .tensors import cumulative_lengths, make_disjoint_page_table
else:
    from tensors import cumulative_lengths, make_disjoint_page_table

PAGE_SIZE = 128
SCALE_GROUP_SIZE = 16
BLOCK_SIZE = 16
TOPK = 128
MAX_KV = 524288
# Bound temporary float32 storage even for large production batches.
_KV_CHUNK = 8192
_QUERY_CHUNK = 64


def _shape_json(shape: Mapping) -> bytes:
    return json.dumps(
        {name: shape[name] for name in ("bs", "q", "kv")},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def shape_seed(shape: Mapping, seed: int) -> int:
    """Derive a seed from the ordered lengths and caller's seed."""
    digest = hashlib.sha256(str(seed).encode() + b":" + _shape_json(shape)).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def _quantize_nvfp4(keys):
    """Encode E4M3 keys as E2M1 nibbles with a per-16-channel E4M3 scale.

    Scale is amax/6 rounded to E4M3; all-zero groups use 1. E2M1 rounds to
    nearest with ties to even and saturation at 6. Even channels occupy the
    low nibble. This encodes inputs; it does not run a GPU kernel.
    """
    import torch

    grouped = keys.float().reshape(
        *keys.shape[:-1], keys.shape[-1] // SCALE_GROUP_SIZE, SCALE_GROUP_SIZE
    )
    amax = grouped.abs().amax(dim=-1)
    scale_f = torch.where(amax == 0, 1.0, amax / 6).to(torch.float8_e4m3fn).float()
    scale_f = torch.where(
        (amax != 0) & (scale_f == 0), torch.finfo(torch.float8_e4m3fn).tiny, scale_f
    )
    scaled = (grouped / scale_f.unsqueeze(-1)).reshape(keys.shape)
    magnitude = scaled.abs().contiguous()
    midpoints = torch.tensor(
        (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0), device="cpu", dtype=torch.float32
    )
    code = torch.bucketize(magnitude, midpoints)
    tie_up = (code % 2 == 1) & (magnitude == midpoints[code.clamp_max(6)])
    code = (code + tie_up).to(torch.uint8)
    code |= (scaled < 0).to(torch.uint8) << 3
    packed = code[..., 0::2] | (code[..., 1::2] << 4)
    return packed.contiguous(), scale_f.to(torch.float8_e4m3fn).contiguous()


def _random_fp8(shape, generator, std, chunk_size):
    import torch

    result = torch.empty(shape, dtype=torch.float8_e4m3fn, device="cpu")
    for start in range(0, shape[0], chunk_size):
        chunk_shape = (min(chunk_size, shape[0] - start), *shape[1:])
        block = torch.randn(
            chunk_shape, generator=generator, device="cpu", dtype=torch.float32
        ).mul_(std)
        result[start : start + len(block)] = block.to(result.dtype)
    return result


def _random_kv(tokens, dim, generator, std):
    import torch

    keys = torch.empty((tokens, 1, dim), dtype=torch.float8_e4m3fn, device="cpu")
    packed = torch.empty((tokens, 1, dim // 2), dtype=torch.uint8, device="cpu")
    scales = torch.empty(
        (tokens, 1, dim // SCALE_GROUP_SIZE), dtype=keys.dtype, device="cpu"
    )
    for start in range(0, tokens, _KV_CHUNK):
        block = (
            torch.randn(
                (min(_KV_CHUNK, tokens - start), 1, dim),
                generator=generator,
                device="cpu",
                dtype=torch.float32,
            )
            .mul_(std)
            .to(keys.dtype)
        )
        block_packed, block_scales = _quantize_nvfp4(block)
        keys[start : start + len(block)] = block
        packed[start : start + len(block)] = block_packed
        scales[start : start + len(block)] = block_scales
    return keys, packed, scales


def _attention_topk(q_lens, kv_lens, seed):
    """Sample unordered distinct history blocks, followed by the local block."""
    import torch

    indices = torch.full((1, sum(q_lens), TOPK), -1, dtype=torch.int32, device="cpu")
    lengths = torch.empty((1, sum(q_lens)), dtype=torch.int32, device="cpu")
    rng = random.Random(seed)
    row = 0
    for q_len, kv_len in zip(q_lens, kv_lens):
        for query in range(q_len):
            local = (kv_len - q_len + query) // BLOCK_SIZE
            count = min(TOPK, local + 1)
            history = rng.sample(range(local), count - 1)
            indices[0, row, :count] = torch.tensor(
                history + [local], dtype=torch.int32, device="cpu"
            )
            lengths[0, row] = count
            row += 1
    return indices, lengths


def generate_inputs(
    shape: Mapping,
    *,
    seed: int = 0,
    layout: str = "flat",
) -> dict[str, dict]:
    """Return ``q8kv4``/``q8kv8`` attention cases containing actual CPU ``tensors``.

    ``shape`` is ``{bs, q, kv}``, with ordered per-request length arrays.
    KV defaults to flat; ``layout='paged'`` adds a page table. Data generation
    does not imply backend support for a shape or layout; lengths, including
    odd Q, are never rounded.

    Both precisions share Q and metadata tensors. Q8KV4 KV is quantized from
    the Q8KV8 cache. Clone shared tensors before mutating one variant.
    PyTorch is imported lazily and global random state is untouched.
    """
    import torch

    bs = shape["bs"]
    q_lens, kv_lens = list(shape["q"]), list(shape["kv"])
    if type(bs) is not int or bs <= 0 or len(q_lens) != bs or len(kv_lens) != bs:
        raise ValueError("bs must be positive and match both Q/KV length arrays")
    if any(type(value) is not int for value in (*q_lens, *kv_lens)):
        raise ValueError("Q/KV lengths must be integers")
    if sum(q_lens) <= 0 or any(q < 0 or kv < q for q, kv in zip(q_lens, kv_lens)):
        raise ValueError("each request requires 0 <= Q <= KV and total Q > 0")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if layout not in ("flat", "paged"):
        raise ValueError("layout must be flat or paged")
    shape = {"bs": bs, "q": q_lens, "kv": kv_lens}
    generator = torch.Generator(device="cpu").manual_seed(seed)
    heads, dim, std = 128, 256, 0.25
    metadata = {}
    if layout == "paged":
        table, num_pages = make_disjoint_page_table(
            kv_lens,
            max_cols=max((kv + PAGE_SIZE - 1) // PAGE_SIZE for kv in kv_lens),
            generator=generator,
            device="cpu",
            page_size=PAGE_SIZE,
        )
        metadata["page_table"] = table
        tokens = num_pages * PAGE_SIZE
    else:
        tokens = sum(kv_lens)
    query = _random_fp8((sum(q_lens), heads, dim), generator, std, _QUERY_CHUNK)
    keys, packed, scales = _random_kv(tokens, dim, generator, std)
    if layout == "paged":
        keys = keys.view(-1, 1, PAGE_SIZE, dim)
        packed = packed.view(-1, 1, PAGE_SIZE, dim // 2)
        scales = scales.view(-1, 1, PAGE_SIZE, dim // SCALE_GROUP_SIZE)
    metadata["q"] = query
    metadata["topk_indices"], metadata["topk_length"] = _attention_topk(
        q_lens, kv_lens, seed
    )
    metadata["cu_seqlens_q"] = torch.tensor(
        cumulative_lengths(q_lens), dtype=torch.int32, device="cpu"
    )
    metadata["cu_seqlens_k"] = torch.tensor(
        cumulative_lengths(kv_lens), dtype=torch.int32, device="cpu"
    )
    if layout == "paged":
        metadata["seq_lens"] = torch.tensor(kv_lens, dtype=torch.int32, device="cpu")
    data8 = {"kv": keys}
    data4 = {"kv": packed, "kv_scale": scales}
    common = {
        "operator": "attention",
        "shape": shape,
        "seed": seed,
        "layout": layout,
        "sm_scale": dim**-0.5,
    }
    return {
        "q8kv4": {**common, "precision": "q8kv4", "tensors": {**metadata, **data4}},
        "q8kv8": {**common, "precision": "q8kv8", "tensors": {**metadata, **data8}},
    }
