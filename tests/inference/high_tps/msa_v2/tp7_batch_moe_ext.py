"""Build and load the MoE-only test extension of the multi-request TP7 module.

The extension holds the MoE half's host entries (plan_moe, plan_moe_nvfp4, moe_args, launch_moe,
close_moe) and its test entries (the MoE-only context over CUDA IPC, the predecessor stand-in,
the launch with trace / delay hooks, arena reads and probes, poisoning and the rank-0 hog). It is
compiled with the module's strict CUDA flags and cached like the module's own extensions; within a
torch.distributed job the first process of the node builds while the others wait at a barrier.
The MoE kernel's instances come from ``kernel_root``: the master root ``moe`` (every request
count) or a segment's copy ``moe_b<min>_<max>`` (built with its own ``segment.h``).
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
CSRC = ROOT / "inference/high_tps/msa_v2/tp8/ia_moe_q8_tp7_batch/csrc"
# The test-only units: this directory's mirror of the module's csrc/.
TEST_CSRC = Path(__file__).resolve().parent / "tp8/ia_moe_q8_tp7_batch/csrc"
# The module's op roots: common/ (host API, shared headers, packers, IPC) and the MoE kernel roots.
API_SOURCES = (CSRC / "common/api/api_moe.cpp", TEST_CSRC / "common/api/api_moe_test.cpp",
               TEST_CSRC / "common/api/moe_test_module.cpp")
# The test-only sources and the shared units of common/.
TEST_SOURCES = (TEST_CSRC / "moe/src/moe_feed.cu", TEST_CSRC / "moe/src/moe_hog.cu", CSRC / "common/src/moe_pack.cu",
                CSRC / "common/src/moe_ipc.cu")


def cuda_sources(kernel_root: str = "moe") -> tuple[Path, ...]:
    return (CSRC / kernel_root / "src/moeb_entry.cu", *TEST_SOURCES)


def include_roots(kernel_root: str = "moe") -> tuple[str, ...]:
    """The kernel root ahead of common/, as the module's own builds order them."""

    return (kernel_root, "common")


def include_dirs(kernel_root: str = "moe") -> list[Path]:
    """The roots' include/sm103, then the module's common/api (the host headers of the test units)."""

    return [*(CSRC / root / "include" / "sm103" for root in include_roots(kernel_root)), CSRC / "common/api"]


CUDA_SOURCES = cuda_sources()
INCLUDE_ROOTS = include_roots()

logger = logging.getLogger(__name__)
_loaded: dict[tuple[str, str], ModuleType] = {}
_lock = threading.Lock()


def _build_module():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from inference.high_tps.msa_v2 import _build

    return _build


def _digest(build, arch: str, kernel_root: str) -> str:
    import torch

    digest = hashlib.sha256(f"{arch}/{kernel_root}".encode())
    for path in sorted((*CSRC.rglob("*"), *TEST_CSRC.rglob("*"))):
        if path.is_file():
            digest.update(str(path.relative_to(ROOT)).encode())
            digest.update(path.read_bytes())
    digest.update(Path(__file__).read_bytes())
    digest.update(Path(build.__file__).read_bytes())
    digest.update(sys.version.encode())
    digest.update(torch.__version__.encode())
    digest.update(str(build.cuda_home()).encode())
    return digest.hexdigest()[:16]


def _build_and_load(arch: str, kernel_root: str) -> ModuleType:
    from torch.utils import cpp_extension

    build = _build_module()
    build.require_cuda_version((13, 4), component="TP7 multi-request MoE")
    version = build.cuda_version()
    tag = "" if kernel_root == "moe" else f"_{kernel_root}"
    name = f"tp7_batch_moe_test{tag}_{arch}_cuda{version[0]}{version[1]}_{_digest(build, arch, kernel_root)}"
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
            sources=[str(path) for path in (*API_SOURCES, *cuda_sources(kernel_root))],
            extra_include_paths=[str(path) for path in include_dirs(kernel_root)],
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=list(build._CUDA_FLAGS["strict"]),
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
    logger.info("Compiled the TP7 multi-request MoE test extension (%s) in %.1fs", kernel_root, time.time() - started)
    return extension


def load_moe_test_extension(device, kernel_root: str = "moe") -> ModuleType:
    """Build once per process (rank-ordered within a torch.distributed job) and return the extension."""

    import torch.distributed as dist

    if not (CSRC / kernel_root / "src" / "moeb_entry.cu").exists():
        raise ValueError(f"no MoE kernel root {kernel_root!r} under {CSRC}")
    arch = _build_module().target_arch(device)
    key = (arch, kernel_root)
    with _lock:
        if key in _loaded:
            return _loaded[key]
        if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
            extension = _build_and_load(arch, kernel_root)
        else:
            local_rank = int(os.environ.get("LOCAL_RANK", dist.get_rank()))
            extension = _build_and_load(arch, kernel_root) if local_rank == 0 else None
            dist.barrier()
            if extension is None:
                extension = _build_and_load(arch, kernel_root)
        _loaded[key] = extension
        return extension


__all__ = [
    "API_SOURCES",
    "CSRC",
    "CUDA_SOURCES",
    "INCLUDE_ROOTS",
    "TEST_CSRC",
    "TEST_SOURCES",
    "cuda_sources",
    "include_dirs",
    "include_roots",
    "load_moe_test_extension",
]
