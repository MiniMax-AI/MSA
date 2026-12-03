"""Build and load the stack's test extension of the multi-request TP7 module.

The extension holds every host entry of the stack's plan extension (``ia_moe_q8_tp7_batch``), the launch entries and
whole-range kernel instances of its kernel extension (``ia_moe_q8_tp7_batch_full``) and the test-only entries under
``TEST_CSRC`` (this directory's mirror of the module's csrc/): the slab views
(``api_slab_test.cpp``), the MoE half's MoE-only context, predecessor stand-in (``moe_feed.cu``), hooked launch, arena
reads, poisoning and rank-0 hog kernel (``api_moe_test.cpp``, ``moe_hog.cu``), bound by ``api_test_module.cpp``. It is
compiled with the stack's CUDA flags and include roots, plus the module's ``common/api`` for the host headers the
test units include, and cached like the module's own extensions; within a torch.distributed job the first process of
the node builds while the others wait at a barrier. Once loaded, ``_build.load_extension(EXTENSION, device)`` returns
it too, so a wrapper whose ``_extension_name`` is ``EXTENSION`` plans on it.
"""

from __future__ import annotations

import hashlib
import logging
import os
import sys
import threading
import time
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[4]
MODULE = "ia_moe_q8_tp7_batch"  # the plan extension
KERNELS = "ia_moe_q8_tp7_batch_full"  # the whole-range kernel extension
EXTENSION = "ia_moe_q8_tp7_batch_test"
CSRC = ROOT / "inference/high_tps/msa_v2/tp8/ia_moe_q8_tp7_batch/csrc"
TEST_CSRC = Path(__file__).resolve().parent / "tp8/ia_moe_q8_tp7_batch/csrc"
API_INCLUDE = CSRC / "common/api"  # api_common.h, api_moe.h of the module's host API
TEST_BINDING = TEST_CSRC / "common/api/api_test_module.cpp"
TEST_HOST = (TEST_CSRC / "common/api/api_slab_test.cpp", TEST_CSRC / "common/api/api_moe_test.cpp")
TEST_CUDA = (TEST_CSRC / "moe/src/moe_feed.cu", TEST_CSRC / "moe/src/moe_hog.cu")

logger = logging.getLogger(__name__)
_loaded: dict[str, ModuleType] = {}
_lock = threading.Lock()


def _build_module():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from inference.high_tps.msa_v2 import _build

    return _build


def stack_test_files() -> tuple[list[Path], list[Path], list[Path]]:
    """(host sources, CUDA sources, include directories): those of the plan extension and of the whole-range kernel
    extension, their binding units replaced by the test one; the kernel extension's include roots first."""

    build = _build_module()
    host, cuda, include = build._module_files(MODULE)
    k_host, k_cuda, k_include = build._module_files(KERNELS)
    roots = list(dict.fromkeys([*k_include, *include]))
    return ([TEST_BINDING, *host[1:], *k_host[1:], *TEST_HOST], [*cuda, *k_cuda, *TEST_CUDA],
            [*roots, API_INCLUDE])


def _digest(build, arch: str) -> str:
    import torch

    specs = (build._module_spec(MODULE), build._module_spec(KERNELS))
    digest = hashlib.sha256(arch.encode())
    for define in dict.fromkeys(d for spec in specs for d in spec.defines):
        digest.update(define.encode())
    roots = [CSRC / root for root in dict.fromkeys(r for spec in specs for r in spec.op_roots)] + [TEST_CSRC]
    for path in sorted(p for root in roots for p in root.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    digest.update(Path(__file__).read_bytes())
    digest.update(Path(build.__file__).read_bytes())
    digest.update(sys.version.encode())
    digest.update(torch.__version__.encode())
    digest.update(str(build.cuda_home()).encode())
    return digest.hexdigest()[:16]


def _build_and_load(arch: str) -> ModuleType:
    from torch.utils import cpp_extension

    build = _build_module()
    build.require_cuda_version((13, 4), component="TP7 multi-request test extension")
    version = build.cuda_version()
    spec = build._module_spec(MODULE)
    defines = [f"-D{define}" for define in spec.defines]
    host, cuda, include = stack_test_files()
    name = f"tp7_batch_stack_test_{arch}_cuda{version[0]}{version[1]}_{_digest(build, arch)}"
    cache_dir = build._cache_root() / name
    cache_dir.mkdir(parents=True, exist_ok=True)
    previous_home = cpp_extension.CUDA_HOME
    previous_arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
    cpp_extension.CUDA_HOME = str(build.cuda_home())
    os.environ["TORCH_CUDA_ARCH_LIST"] = build.torch_cuda_arch(arch, component="high_tps")
    started = time.time()
    try:
        extension = cpp_extension.load(
            name=name,
            sources=[str(path) for path in (*host, *cuda)],
            extra_include_paths=[str(path) for path in include],
            extra_cflags=["-O3", "-std=c++17", *defines],
            extra_cuda_cflags=[*build._CUDA_FLAGS[build._MODULE_FLAGS.get(MODULE, "strict")], *defines],
            extra_ldflags=["-lcuda", "-lcudart", f"-Wl,-rpath,{build.cuda_home() / 'lib64'}"],
            build_directory=str(cache_dir),
            verbose=False,
            with_cuda=True,
        )
    finally:
        cpp_extension.CUDA_HOME = previous_home
        if previous_arch_list is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = previous_arch_list
    logger.info("Compiled the TP7 multi-request test extension in %.1fs", time.time() - started)
    return extension


def _register(build, arch: str, extension: ModuleType) -> None:
    """Make ``build.load_extension(EXTENSION, ...)`` return ``extension`` in this process."""

    host, cuda, _ = stack_test_files()
    spec = build._module_spec(MODULE)
    build._MODULES.setdefault(EXTENSION, spec._replace(  # absolute paths: they resolve as given under csrc/
        api=str(host[0]), api_parts=tuple(str(p) for p in host[1:]), sources=tuple(str(p) for p in cuda),
        csrc=MODULE))
    build._loaded_extensions[(EXTENSION, arch)] = extension


def load_stack_test_extension(device) -> ModuleType:
    """Build once per process (rank-ordered within a torch.distributed job) and return the extension."""

    import torch.distributed as dist

    build = _build_module()
    arch = build.target_arch(device)
    with _lock:
        if arch in _loaded:
            return _loaded[arch]
        if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
            extension = _build_and_load(arch)
        else:
            local_rank = int(os.environ.get("LOCAL_RANK", dist.get_rank()))
            extension = _build_and_load(arch) if local_rank == 0 else None
            dist.barrier()
            if extension is None:
                extension = _build_and_load(arch)
        _register(build, arch, extension)
        _loaded[arch] = extension
        return extension


__all__ = ["CSRC", "EXTENSION", "KERNELS", "TEST_CSRC", "TEST_CUDA", "TEST_HOST", "TEST_BINDING",
           "load_stack_test_extension", "stack_test_files"]
