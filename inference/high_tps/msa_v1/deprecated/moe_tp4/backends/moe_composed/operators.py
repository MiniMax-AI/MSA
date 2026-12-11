"""CUDA operators for the model-specific gaps in FlashInfer's MoE API."""

import hashlib
from functools import cache
from pathlib import Path

import torch


@cache
def get_operators(device_index: int):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("MoE operator JIT is not allowed during CUDA Graph capture")
    from inference.high_tps.msa_v1.common.jit import load_cuda_extension

    source = Path(__file__).resolve().parents[4] / "csrc/deprecated/moe_tp4_composed/operators.cu"
    major, minor = torch.cuda.get_device_capability(device_index)
    if (major, minor) not in ((10, 0), (10, 3)):
        raise ValueError("composed MoE requires SM100 or SM103")
    arch = f"{major}{minor}a"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    return load_cuda_extension(
        name=f"_msa_v1_moe_tp4_composed_{digest}_{arch}",
        sources=[str(source)],
        extra_cflags=["-O2", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
        ],
        verbose=False,
    )
