"""GPU input preparation for the attention validation CLI."""

import logging
import threading
import time

from datas.inference.msa_v2_inputs import BLOCK_SIZE, TOPK

LOGGER = logging.getLogger(__name__)


class UnsupportedShape(ValueError):
    """A requested path cannot represent this shape under its public ABI."""


def useful_attention_flops(q_lens, kv_lens):
    """Count every selected causal token without materializing per-query tensors."""
    history_tokens = (TOPK - 1) * BLOCK_SIZE

    def prefix(tokens):
        dense = min(tokens, history_tokens)
        blocks, tail = divmod(tokens - dense, BLOCK_SIZE)
        return (
            dense * (dense + 1) // 2
            + blocks
            * (BLOCK_SIZE * history_tokens + BLOCK_SIZE * (BLOCK_SIZE + 1) // 2)
            + tail * history_tokens
            + tail * (tail + 1) // 2
        )

    tokens = sum(prefix(kv) - prefix(kv - q) for q, kv in zip(q_lens, kv_lens))
    return 2 * 128 * (256 + 192) * tokens


def page_metadata(kv_lens, seed):
    """Prepare only small page metadata on CPU, including partial and scratch pages."""
    import torch

    from datas.inference.tensors import make_disjoint_page_table

    generator = torch.Generator(device="cpu").manual_seed(seed)
    columns = max((length + 127) // 128 for length in kv_lens)
    table, pages = make_disjoint_page_table(
        kv_lens,
        max_cols=(columns + 3) // 4 * 4,
        generator=generator,
        device="cpu",
        page_size=128,
    )
    info = torch.zeros((pages, 2), dtype=torch.int64)
    offset = 0
    for batch, length in enumerate(kv_lens):
        count = (length + 127) // 128
        ids = table[batch, :count].long()
        starts = torch.arange(count, dtype=torch.int64) * 128
        info[ids, 0] = starts + offset
        info[ids, 1] = (length - starts).clamp(max=128)
        offset += length
    return table, info


def make_inputs_cuda(case, precision, seed, *, on_timeout=None):
    """Generate one precision directly in both required GPU layouts.

    Philox/Box-Muller inputs are reproducible within this backend. They have
    the CPU generator's distribution and quantization contract, but not its
    RNG sequence. No process-global CPU or CUDA RNG state is consumed.
    """
    import torch
    import tvm_ffi

    from datas.inference.msa_v2_inputs import shape_seed
    from datas.inference.tensors import cumulative_lengths
    from tests.inference.msa_v2.attention.input_kernels import compile_inputs

    seed = shape_seed(case, seed)
    major, minor = torch.cuda.get_device_capability()
    compiled = compile_inputs(f"sm_{major}{minor}a", precision)
    qs, ks = case["q"], case["kv"]
    table, info = page_metadata(ks, seed)
    pages, queries, tokens = info.shape[0], sum(qs), sum(ks)
    fp4 = precision == "q8kv4"
    heads, head_dim = 128, 256
    dtype, dim = (
        (torch.uint8, head_dim // 2) if fp4 else (torch.float8_e4m3fn, head_dim)
    )
    query = torch.empty(
        (queries, heads, head_dim), dtype=torch.float8_e4m3fn, device="cuda"
    )
    paged = torch.empty((pages, 1, 128, dim), dtype=dtype, device="cuda")
    flat = torch.empty((tokens, 1, dim), dtype=dtype, device="cuda")
    paged_scale = flat_scale = None
    if fp4:
        paged_scale = torch.empty(
            (pages, 1, 128, head_dim // 16), dtype=query.dtype, device="cuda"
        )
        flat_scale = torch.empty(
            (tokens, 1, head_dim // 16), dtype=query.dtype, device="cuda"
        )
    unused_scale = torch.empty((1, 1), dtype=query.dtype, device="cuda")
    cu_q_host = torch.tensor(cumulative_lengths(qs), dtype=torch.int32)
    cu_k_host = torch.tensor(cumulative_lengths(ks), dtype=torch.int32)
    cu_q, cu_k = cu_q_host.cuda(), cu_k_host.cuda()
    kv_lens = torch.tensor(ks, dtype=torch.int32, device="cuda")
    indices = torch.empty((queries, 128), dtype=torch.int32, device="cuda")
    lengths = torch.empty(queries, dtype=torch.int32, device="cuda")
    page_info, page_table = info.cuda(), table.cuda()
    torch.cuda.synchronize()
    start = time.perf_counter()
    watchdog = threading.Timer(30, on_timeout) if on_timeout is not None else None
    if watchdog is not None:
        watchdog.daemon = True
        watchdog.start()
    try:
        with tvm_ffi.use_torch_stream():
            compiled(
                query.view(queries, heads * head_dim // 16, 16),
                paged.view(pages, 128 * head_dim // 16, 8 if fp4 else 16),
                paged_scale.view(pages, 128 * head_dim // 16) if fp4 else unused_scale,
                flat.view(tokens, head_dim // 16, 8 if fp4 else 16),
                flat_scale.view(tokens, head_dim // 16) if fp4 else unused_scale,
                page_info,
                cu_q,
                kv_lens,
                indices,
                lengths,
                seed,
            )
        torch.cuda.synchronize()
    finally:
        if watchdog is not None:
            watchdog.cancel()
            watchdog.join()
    LOGGER.info(
        "Fused input preparation run: %.3fms", (time.perf_counter() - start) * 1000
    )
    result = {
        "q": query,
        "kv": flat,
        "scale": flat_scale,
        "paged_kv": paged,
        "paged_scale": paged_scale,
        "indices": indices.unsqueeze(0),
        "lengths": lengths.unsqueeze(0),
        "pages": page_table,
        "cu_q": cu_q,
        "cu_k": cu_k,
        "cu_q_host": cu_q_host,
        "cu_k_host": cu_k_host,
        "qs": qs,
        "ks": ks,
        "sm_scale": head_dim**-0.5,
        "useful_flops": useful_attention_flops(qs, ks),
        "seed": seed,
    }
    return result
