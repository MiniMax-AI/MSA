"""JIT build and cache of the mega MoE extensions, one per kernel (csrc/mega_moe/<kernel>).

The builder is shared with the non-mega MoE (inference.high_tps.msa_v1.common.moe_runtime): module
msa_v1_mega_moe_<kernel>_<digest>, cache directory CACHE_BASE/mega_moe/<kernel>/<digest>; building
requires ALLOW_JIT, otherwise a current cached build must exist.
"""

from inference.high_tps.msa_v1.common import moe_runtime
from inference.high_tps.msa_v1.mega_moe.dispatch import ALL_KERNELS, fits, select_kernel

FAMILY = moe_runtime.KernelFamily(
    name="mega_moe",
    title="mega MoE",
    kernels=ALL_KERNELS,
    sources=("api/mega_moe_api.cpp", "src/mega_moe_kernel.cu"),
    implicit_layout=frozenset(("b1", "b2")),
    select_kernel=select_kernel,
    fits=fits,
)
