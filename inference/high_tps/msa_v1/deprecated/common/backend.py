"""Host extension of the deprecated M3 decode MegaKernel and its JIT FFI registration.

PlanInfo comes from the live host extension (common/backend.py), which is loaded first.
"""

import os

from inference.high_tps.msa_v1.common import backend as _live_backend


def _jit_compile_cpp_backend():
    """JIT-compile the C++ backend using torch.utils.cpp_extension.load()."""
    import tvm_ffi
    from torch.utils.cpp_extension import CUDA_HOME
    from inference.high_tps.msa_v1.common.jit import load_cuda_extension

    pkg_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    csrc_dir = os.path.join(pkg_dir, "csrc")
    tvm_ffi_dir = os.path.dirname(tvm_ffi.__file__)

    extra_include = [
        csrc_dir,
        os.path.join(tvm_ffi_dir, "include"),
    ]
    if CUDA_HOME:
        extra_include.append(os.path.join(CUDA_HOME, "include"))
    cpp = load_cuda_extension(
        name="_msa_v1_m3_decode_cpp",
        sources=[
            os.path.join(csrc_dir, name)
            for name in [
                "deprecated/attention_mega_v0/api/attn_api.cpp",
                "deprecated/attention_mega_v0/api/attn_validation.cpp",
                "deprecated/common/api/bindings.cpp",
                "deprecated/common/api/common_validation.cpp",
                "deprecated/common/api/support.cpp",
                "deprecated/layer_tp4_mega/api/mega_api.cpp",
                "deprecated/moe_tp4_mega_v0/api/moe_mega_validation.cpp",
                "deprecated/common/runtime/m3_decode_variant_manager.cpp",
            ]
        ],
        extra_include_paths=extra_include,
        extra_ldflags=[
            f"-L{os.path.join(tvm_ffi_dir, 'lib')}",
            "-ltvm_ffi",
            f"-Wl,-rpath,{os.path.join(tvm_ffi_dir, 'lib')}",
            "-lcuda",
        ],
        extra_cflags=["-std=c++20", "-O2"],
        verbose=False,
    )
    return cpp


_cpp = None


def _get_cpp():
    global _cpp
    if _cpp is None:
        _live_backend._get_cpp()  # registers PlanInfo, which the MegaKernel entry points accept
        _cpp = _jit_compile_cpp_backend()
    return _cpp


try:
    import tvm_ffi

    from inference.high_tps.msa_v1.deprecated.common import jit as _jit

    def _jit_get_m3_decode_variant(
        router_gamma_prepacked=True,
        indexer_topk_items_per_thread=0,
        wave_balanced_indexer_pages=False,
        mask_padded_moe_routes=False,
        wait_deadline=False,
    ):
        return _jit.get_m3_decode_variant(
            router_gamma_prepacked=bool(router_gamma_prepacked),
            indexer_topk_items_per_thread=int(indexer_topk_items_per_thread),
            wave_balanced_indexer_pages=bool(wave_balanced_indexer_pages),
            mask_padded_moe_routes=bool(mask_padded_moe_routes),
            wait_deadline=bool(wait_deadline),
        )._fn

    def _jit_get_m3_decode_mega_atten_variant(wait_deadline=False, enable_placement=False):
        return _jit.get_m3_decode_mega_atten_variant(
            wait_deadline=bool(wait_deadline), enable_placement=bool(enable_placement)
        )._fn

    tvm_ffi.register_global_func(
        "msa_v1_m3_decode.jit_get_m3_decode_variant",
        _jit_get_m3_decode_variant,
        override=True,
    )
    tvm_ffi.register_global_func(
        "msa_v1_m3_decode.jit_get_m3_decode_mega_atten_variant",
        _jit_get_m3_decode_mega_atten_variant,
        override=True,
    )
except ImportError:
    pass
