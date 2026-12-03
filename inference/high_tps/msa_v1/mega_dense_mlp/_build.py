"""JIT build and cache of the mega dense MLP extensions, one per kernel (csrc/mega_dense_mlp/<kernel>).

The builder is shared with the MoE kernels (inference.high_tps.msa_v1.common.moe_runtime): module
msa_v1_mega_dense_mlp_<kernel>_<digest>, cache directory CACHE_BASE/mega_dense_mlp/<kernel>/<digest>; building
requires ALLOW_JIT, otherwise a current cached build must exist.
"""

from inference.high_tps.msa_v1.common import moe_runtime
from inference.high_tps.msa_v1.mega_dense_mlp.dispatch import KERNELS, fits, select_kernel

FAMILY = moe_runtime.KernelFamily(
    name="mega_dense_mlp",
    title="mega dense MLP",
    kernels=KERNELS,
    sources=("api/mega_dense_mlp_api.cpp", "src/mega_dense_mlp_kernel.cu"),
    implicit_layout=frozenset(("b2",)),
    select_kernel=select_kernel,
    fits=fits,
)


def get_module(kernel):
    """Load (building when ALLOW_JIT is set) the extension of one kernel."""
    return moe_runtime.get_module(FAMILY, kernel)
