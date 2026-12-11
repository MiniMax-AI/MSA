"""JIT build and cache of the non-mega MoE extensions, one per kernel (csrc/moe/<kernel>).

The builder is shared with the mega MoE (inference.high_tps.msa_v1.common.moe_runtime): module
msa_v1_moe_<kernel>_<digest>, cache directory CACHE_BASE/moe/<kernel>/<digest>; building requires
ALLOW_JIT, otherwise a current cached build must exist.
"""

from inference.high_tps.msa_v1.common import moe_runtime
from inference.high_tps.msa_v1.moe.dispatch import KERNELS, fits, select_kernel

FAMILY = moe_runtime.KernelFamily(
    name="moe",
    title="MoE",
    kernels=KERNELS,
    sources=("api/moe_api.cpp", "src/moe_kernel.cu"),
    implicit_layout=frozenset(("b1",)),
    select_kernel=select_kernel,
    fits=fits,
)


def source_tree(kernel):
    """The csrc directory of one kernel."""
    return FAMILY.source_tree(kernel)


def get_module(kernel):
    """Load (building when ALLOW_JIT is set) the extension of one kernel."""
    return moe_runtime.get_module(FAMILY, kernel)
