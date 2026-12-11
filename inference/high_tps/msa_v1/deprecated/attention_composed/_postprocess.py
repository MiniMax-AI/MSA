"""Build the SGLang-independent MiniMax postprojection CUDA operators."""

import hashlib
from functools import cache
from pathlib import Path

import torch


@cache
def get_postprocess_module(device_index: int):
    """Compile once before capture, with a source fingerprint in the cache key."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Attention postprocess JIT is not allowed during capture")
    from inference.high_tps.msa_v1.common.jit import load_cuda_extension

    root = Path(__file__).resolve().parents[2]
    sources = (
        root / "csrc/deprecated/attention_composed_subgraph/postprocess.cu",
        root / "csrc/deprecated/attention_composed/tail.cu",
    )
    digest = hashlib.sha256()
    for source in sources:
        digest.update(source.read_bytes())
    major, minor = torch.cuda.get_device_capability(device_index)
    if (major, minor) not in ((10, 0), (10, 3)):
        raise ValueError("postprocess requires SM100 or SM103")
    arch = f"{major}{minor}a"
    return load_cuda_extension(
        name=f"_m3_attention_postprocess_{digest.hexdigest()[:12]}_{arch}",
        sources=[str(source) for source in sources],
        extra_cflags=["-O2", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
        ],
        verbose=False,
    )
