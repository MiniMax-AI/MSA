"""JIT build of the die-aware GEMM extension (PyBind + CUDA, one shared object per architecture)."""

from __future__ import annotations

from pathlib import Path

from ops.common import jit as common_jit

_CSRC = Path(__file__).resolve().parent / "csrc"
_SOURCES = (
    "api/gemm_api.cpp",
    "api/gemm_binding.cpp",
    "api/bf16_planner.cpp",
    "src/bf16_gemm.cu",
    "src/mxfp8_gemm.cu",
    "src/nvfp4_expert_dgrad.cu",
    "src/nvfp4_grouped_gemm.cu",
)
_INCLUDE_DIRS = ("api", "include")
_CUDA_CFLAGS = ("-lineinfo", "-std=c++17")


def load_extension(device=None):
    """The extension for the architecture of ``device`` (built on first use, then cached per process)."""

    return common_jit.load_extension(
        name="gemm",
        csrc=_CSRC,
        sources=_SOURCES,
        include_dirs=_INCLUDE_DIRS,
        device=device,
        extra_cuda_cflags=_CUDA_CFLAGS,
    )


__all__ = ["load_extension"]
