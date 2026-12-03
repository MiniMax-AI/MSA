"""Deterministic input builders for the inference prefill attention tests.

Inputs use the interface's head-major ``topk_indices [1, qlen, 128]`` /
``topk_length [1, qlen]`` convention; live blocks follow the bottom-right
causal rule (position <= kv_len - qlen + token).
"""

from __future__ import annotations

import torch

HEADS = 8
HEAD_DIM = 256
HEAD_DIM_V = 192
TOPK_CAPACITY = 128
BLOCK_SIZE = 16


def make_qkv(
    qlen: int, kv_len: int, *, seed: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    q = (
        torch.randn((qlen, HEADS, HEAD_DIM), generator=generator, device=device)
        * 0.5
    ).to(torch.float8_e4m3fn)
    kv = (
        torch.randn((kv_len, 1, HEAD_DIM), generator=generator, device=device)
        * 0.5
    ).to(torch.float8_e4m3fn)
    return q, kv


def make_full_span_topk(
    qlen: int, kv_len: int, *, device: torch.device
) -> torch.Tensor:
    """Build unordered full-span history with the local block last."""

    history_count = TOPK_CAPACITY - 1
    slots = torch.arange(history_count, dtype=torch.int64, device=device)
    topk = torch.empty(
        (1, qlen, TOPK_CAPACITY), dtype=torch.int32, device=device
    )
    for token in range(qlen):
        query_position = kv_len - qlen + token
        local_block = query_position // BLOCK_SIZE
        if local_block < history_count:
            raise ValueError("full TopK requires at least 127 causal history blocks")
        bin_lo = (slots * local_block) // history_count
        bin_hi = ((slots + 1) * local_block) // history_count
        jitter = (slots * 13 + token * 17) % (bin_hi - bin_lo)
        history = bin_lo + jitter
        permutation = (slots * 37 + token * 19) % history_count
        topk[0, token, :-1].copy_(history[permutation].to(torch.int32))
        topk[0, token, -1] = local_block
    return topk


def make_boundary_topk(
    qlen: int,
    kv_len: int,
    live_lengths: list[int],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build unique unordered history, local-block-last, and -1 padding."""

    topk = torch.full(
        (1, qlen, TOPK_CAPACITY), -1, dtype=torch.int32, device=device
    )
    for token, length in enumerate(live_lengths):
        query_position = kv_len - qlen + token
        local_block = query_position // BLOCK_SIZE
        if length < 0 or length > min(TOPK_CAPACITY, local_block + 1):
            raise ValueError("live length exceeds the causal block capacity")
        if length == 0:
            continue
        history_count = length - 1
        if history_count:
            slots = torch.arange(history_count, dtype=torch.int64, device=device)
            bin_lo = (slots * local_block) // history_count
            bin_hi = ((slots + 1) * local_block) // history_count
            jitter = (slots * 13 + token * 17) % (bin_hi - bin_lo)
            history = bin_lo + jitter
            if history_count > 2:
                history = torch.cat((history[::2], history[1::2]))
            history = history.roll((token * 11) % history_count)
            topk[0, token, :history_count] = history.to(torch.int32)
        topk[0, token, history_count] = local_block
    lengths = torch.tensor([live_lengths], dtype=torch.int32, device=device)
    return topk, lengths
