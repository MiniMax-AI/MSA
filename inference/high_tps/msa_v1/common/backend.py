"""Live host runtime extension: the decode plan (PlanInfo) and the TP4 NVLS workspace."""

import os


def _jit_compile_cpp_backend():
    """JIT-compile the host runtime with torch.utils.cpp_extension.load()."""
    from torch.utils.cpp_extension import CUDA_HOME
    from inference.high_tps.msa_v1.common.jit import load_cuda_extension

    pkg_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csrc_dir = os.path.join(pkg_dir, "csrc")
    extra_include = [csrc_dir]
    if CUDA_HOME:
        extra_include.append(os.path.join(CUDA_HOME, "include"))
    return load_cuda_extension(
        name="_msa_v1_common_cpp",
        sources=[
            os.path.join(csrc_dir, name)
            for name in (
                "common/api/bindings.cpp",
                "common/api/plan.cpp",
                "common/runtime/tp4_nvls_workspace.cpp",
            )
        ],
        extra_include_paths=extra_include,
        extra_ldflags=["-lcuda"],
        extra_cflags=["-std=c++20", "-O2"],
        verbose=False,
    )


_cpp = None


def _get_cpp():
    global _cpp
    if _cpp is None:
        _cpp = _jit_compile_cpp_backend()
    return _cpp
