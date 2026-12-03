"""Independent packed-NVFP4 fixtures and full-output FP32 reference."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import itertools
import logging
import random
import threading
import time
import os

import torch

from inference.msa_v2.attention import (
    BatchAttentionWithPagedKVCacheWrapper,
    BatchPrefillWithRaggedKVCacheWrapper,
)
from inference.msa_v2.attention.q8kv4.gqa128.interface import _Q8Kv4AttentionBackend

# Paged cache layouts: True keeps contiguous [pages, 1, 128, W] caches;
# "component" stores packed KV and scales side by side inside wider per-page
# rows (16-byte offsets); "separate" gives each its own padded page stride.
# Bytes outside the views hold NaN codes, so a stray read poisons the output.
PAGED_LAYOUTS = (True, "component", "separate")
_COMPONENT_ROW_BYTES = 16 + 128 * 128 + 32 + 128 * 16 + 16
_COMPONENT_SCALE_OFFSET = 16 + 128 * 128 + 32
_SEPARATE_KV = (128 * 128 + 48, 48)
_SEPARATE_SCALE = (128 * 16 + 16, 16)
_NAN_BYTE = 0x7F


@dataclass
class Inputs:
    q: torch.Tensor
    kv: torch.Tensor
    scales: torch.Tensor
    indices: torch.Tensor
    lengths: torch.Tensor
    cu_q: torch.Tensor
    cu_k: torch.Tensor
    pages: torch.Tensor
    qs: tuple[int, ...]
    ks: tuple[int, ...]
    paged: bool | str
    # Host copies: plans read only host offsets.
    cu_q_host: torch.Tensor
    cu_k_host: torch.Tensor


def _page_view(storage, values, page_stride, offset):
    """Copy [pages, 1, 128, W] values into a strided [pages, 128, W] view."""
    pages, width = values.shape[0], values.shape[-1]
    view = torch.as_strided(
        storage.view(values.dtype),
        (pages, 128, width),
        (page_stride, width, 1),
        storage_offset=offset,
    )
    view.copy_(values.view(pages, 128, width))
    return view


def _strided_caches(kv, scales, layout):
    """In-place cache views of the given layout holding the same values."""
    pages = kv.shape[0]
    poison = 0x7F  # E4M3 NaN, an E2M1 pair of 6 and -6 otherwise.
    if layout == "component":
        rows = torch.full(
            (pages * _COMPONENT_ROW_BYTES,), poison, dtype=torch.uint8, device=kv.device
        )
        return (
            _page_view(rows, kv, _COMPONENT_ROW_BYTES, 16),
            _page_view(rows, scales, _COMPONENT_ROW_BYTES, _COMPONENT_SCALE_OFFSET),
        )
    views = []
    for values, (stride, offset) in ((kv, _SEPARATE_KV), (scales, _SEPARATE_SCALE)):
        pool = torch.full(
            (pages * stride + offset,), poison, dtype=torch.uint8, device=kv.device
        )
        views.append(_page_view(pool, values, stride, offset))
    return tuple(views)


def _poison_unread(kv, scales, pages, ks):
    """E4M3 NaN scales wherever a step must not read: pages it does not
    reference and the token slots past each request's KV length on its own
    last page (shared pages hold another request's live tokens)."""
    host = pages.cpu()
    owners = Counter()
    for b, length in enumerate(ks):
        owners.update(host[b, : (length + 127) // 128].tolist())
    scale_bytes = scales.view(torch.uint8)
    unread = torch.ones(kv.shape[0], dtype=torch.bool)
    unread[list(owners)] = False
    unread = unread.nonzero().flatten().to(kv.device)
    scale_bytes[unread] = _NAN_BYTE
    kv[unread] = _NAN_BYTE
    for b, length in enumerate(ks):
        last = int(host[b, (length - 1) // 128]) if length else -1
        if length % 128 and owners[last] == 1:
            scale_bytes[last].reshape(128, 16)[length % 128 :] = _NAN_BYTE


def make_inputs(qs, ks, *, paged=False, seed=1701, stale_nan=False):
    """``stale_nan`` (paged only) fills every byte the kernels must not read
    with E4M3 NaN scales (see ``_poison_unread``)."""
    qs, ks = tuple(qs), tuple(ks)
    device = torch.device("cuda:0")
    generator = torch.Generator(device=device).manual_seed(seed)
    q = (
        torch.randn((sum(qs), 128, 256), generator=generator, device=device) * 0.25
    ).to(torch.float8_e4m3fn)
    max_pages = (max(ks) + 127) // 128
    page_count = len(qs) * max_pages + 2
    page_ids = list(range(page_count))
    random.Random(seed).shuffle(page_ids)
    pages = torch.tensor(page_ids[: len(qs) * max_pages], dtype=torch.int32).view(
        len(qs), max_pages
    )
    if len(qs) > 1:
        pages[1, 0] = pages[0, 0]  # Shared physical prefix and permuted pages.
    tokens = page_count * 128 if paged else sum(ks)
    kv = torch.randint(
        0, 256, (tokens, 1, 128), generator=generator, dtype=torch.uint8, device=device
    )
    scales = (
        torch.rand((tokens, 1, 16), generator=generator, device=device) * 0.2 + 0.025
    ).to(torch.float8_e4m3fn)
    indices = torch.full((1, sum(qs), 128), -1000000, dtype=torch.int32)
    lengths = torch.empty((1, sum(qs)), dtype=torch.int32)
    rng = random.Random(seed)
    row = 0
    for qlen, klen in zip(qs, ks):
        for query in range(qlen):
            local = (klen - qlen + query) // 16
            count = min((0, 1, 2, 127, 128, 8, 17)[row % 7], local + 1)
            history = rng.sample(range(local), max(0, count - 1))
            if count:
                indices[0, row, :count] = torch.tensor(history + [local])
            lengths[0, row] = count
            row += 1
    cu_q_host = torch.tensor([0] + list(itertools.accumulate(qs)), dtype=torch.int32)
    cu_q = cu_q_host.to(device)
    cu_k_host = torch.tensor([0] + list(itertools.accumulate(ks)), dtype=torch.int32)
    cu_k = cu_k_host.to(device)
    if paged:
        kv = kv.view(page_count, 1, 128, 128)
        scales = scales.view(page_count, 1, 128, 16)
        if paged is not True:
            kv, scales = _strided_caches(kv, scales, paged)
        if stale_nan:
            _poison_unread(kv, scales, pages, ks)
    return Inputs(
        q,
        kv,
        scales,
        indices.to(device),
        lengths.to(device),
        cu_q,
        cu_k,
        pages.to(device),
        qs,
        ks,
        paged,
        cu_q_host,
        cu_k_host,
    )


def uniform_q(inputs):
    """Whether every request has the same positive query length."""
    return len(set(inputs.qs)) == 1 and inputs.qs[0] > 0


def plan(inputs, wrapper=None):
    """Plan one step's requests; every layer passes its TopK to run().

    Paged plans with one query length use the public paged wrapper, which
    selects the decode or paged prefill kernel; mixed (or zero) query lengths
    plan the backend through host cu_seqlens_q.
    """
    if inputs.paged and not uniform_q(inputs) and not isinstance(
        wrapper, BatchAttentionWithPagedKVCacheWrapper
    ):
        wrapper = wrapper or _Q8Kv4AttentionBackend(inputs.q.device)
        wrapper.plan_paged(
            inputs.pages, inputs.cu_k.diff(), cu_seqlens_q=inputs.cu_q_host
        )
    elif inputs.paged:
        wrapper = wrapper or BatchAttentionWithPagedKVCacheWrapper()
        wrapper.plan(
            inputs.cu_q_host,
            inputs.cu_k.diff(),
            inputs.pages,
            kv_dtype=torch.uint8,
        )
    else:
        wrapper = wrapper or BatchPrefillWithRaggedKVCacheWrapper()
        wrapper.plan(inputs.cu_q_host, inputs.cu_k_host)
    return wrapper


def layer_topk(inputs):
    """Positional run() TopK of one layer."""
    return (inputs.indices, inputs.lengths)


def run(wrapper, inputs, *, kv=None, out=None):
    kv = inputs.kv if kv is None else kv
    if isinstance(wrapper, _Q8Kv4AttentionBackend):
        return wrapper.run(inputs.q, kv, inputs.scales, *layer_topk(inputs), out=out)
    return wrapper.run(
        inputs.q,
        kv,
        *layer_topk(inputs),
        kv_scale=inputs.scales,
        out=out,
    )


def backend(wrapper):
    if isinstance(wrapper, _Q8Kv4AttentionBackend):
        return wrapper
    return (
        wrapper._inner
        if isinstance(wrapper, BatchAttentionWithPagedKVCacheWrapper)
        else wrapper._backend
    )


def dequantize_e4m3(packed, scales):
    """E4M3 KV ``[..., 256]`` of packed NVFP4 ``[..., 128]`` and E4M3 scales
    ``[..., 16]``: E2M1 x scale in f16, clamped to +-448 and rounded to E4M3."""
    table = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        dtype=torch.float16,
        device=packed.device,
    )
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2).long()
    values = table[codes] * scales.half().repeat_interleave(16, dim=-1)
    return values.clamp(-448, 448).to(torch.float8_e4m3fn)


def reference(inputs):
    """Compute every output element from logical metadata, without kernel helpers."""
    packed = inputs.kv.reshape(-1, 128)
    values = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device=packed.device,
    )
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1).long()
    decoded = values[codes] * inputs.scales.reshape(-1, 16).float().repeat_interleave(
        16, dim=1
    )
    decoded = decoded.clamp(-448, 448).to(torch.float8_e4m3fn).float()
    out = torch.zeros(
        (sum(inputs.qs), 128, 192), dtype=torch.float32, device=packed.device
    )
    topk = inputs.indices.cpu()
    lengths = inputs.lengths.cpu()
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        row = offset = 0
        for batch, (qlen, klen) in enumerate(zip(inputs.qs, inputs.ks)):
            for query in range(qlen):
                live = int(lengths[0, row])
                if live:
                    blocks = topk[0, row, :live].to(
                        device=packed.device, dtype=torch.long
                    )
                    pos = (
                        blocks[:, None] * 16 + torch.arange(16, device=packed.device)
                    ).flatten()
                    pos = pos[pos < klen - qlen + query + 1]
                    phys = (
                        inputs.pages[batch].long()[pos // 128] * 128 + pos % 128
                        if inputs.paged
                        else pos + offset
                    )
                    keys = decoded[phys]
                    probability = torch.softmax(
                        inputs.q[row].float() @ keys.T / 16, dim=-1
                    )
                    out[row] = probability @ keys[:, 64:]
                row += 1
            offset += klen
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
    return out.to(torch.bfloat16)


def assert_close(actual, expected):
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    error = (actual.float() - expected.float()).abs()
    torch.testing.assert_close(actual, expected, atol=0.125, rtol=0.0625)
    assert error.mean().item() <= 0.004
    assert (error > 1 / 64).float().mean().item() <= 0.0125


@contextmanager
def timed_run():
    """Keep compilation outside the 30-second device-run watchdog."""
    timer = threading.Timer(30, lambda: os._exit(124))
    timer.daemon = True
    torch.cuda.synchronize()
    start = time.perf_counter()
    timer.start()
    try:
        yield
        torch.cuda.synchronize()
        logging.getLogger(__name__).info(
            "Ran in %.3fms", (time.perf_counter() - start) * 1000
        )
    finally:
        timer.cancel()
