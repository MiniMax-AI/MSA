"""Shared public-toolchain discovery for MSA v1 JIT extensions."""

from __future__ import annotations

import fcntl
import hashlib
import logging
import os
import re
import shutil
import subprocess
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Iterator

_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_BUNDLED_CUTLASS = Path(__file__).resolve().parents[1] / "_vendor/cutlass"
MM_SPARSE_TARGET_ARCH = "MM_SPARSE_TARGET_ARCH"
_LOGGER = logging.getLogger(__name__)


def normalize_target_arch(
    value: str, *, component: str = "MM-Sparse", supported_arches=("100a", "103a")
) -> str:
    """Normalize a supported architecture into its family-specific target."""

    arch = value.strip().lower().replace("+ptx", "")
    arch = arch.replace("sm_", "").replace("compute_", "").replace(".", "")
    normalized = arch if arch.endswith("a") else f"{arch}a"
    if normalized in supported_arches:
        return normalized
    supported = " and ".join(f"SM{item}" for item in supported_arches)
    raise RuntimeError(f"{component} supports only {supported}; got {value!r}")


def target_arch(
    device=None, *, component: str = "MM-Sparse", supported_arches=("100a", "103a")
) -> str:
    """Select an architecture from a tensor device or the offline-build override.

    Runtime callers must pass the device of an input tensor. The environment
    variable is intentionally considered only when no device is available.
    """

    import torch

    if device is not None:
        device = (
            torch.device("cuda", device)
            if isinstance(device, int)
            else torch.device(device)
        )
        if device.type != "cuda":
            raise RuntimeError(f"{component} requires a CUDA device; got {device}")
        major, minor = torch.cuda.get_device_capability(device)
        return normalize_target_arch(
            f"{major}{minor}a", component=component, supported_arches=supported_arches
        )

    if value := os.environ.get(MM_SPARSE_TARGET_ARCH):
        return normalize_target_arch(
            value, component=component, supported_arches=supported_arches
        )

    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        return normalize_target_arch(
            f"{major}{minor}a", component=component, supported_arches=supported_arches
        )

    # Preserve the historical offline default. Reproducible AOT builds should
    # always set MM_SPARSE_TARGET_ARCH explicitly.
    return "103a"


def torch_cuda_arch(arch: str, *, component: str = "MM-Sparse") -> str:
    """Return the torch cpp-extension spelling for a normalized target."""

    normalized = normalize_target_arch(arch, component=component)
    return "10.0a" if normalized == "100a" else "10.3a"


def _unique_paths(candidates: list[Path]) -> tuple[Path, ...]:
    unique = []
    seen = set()
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return tuple(unique)


def _nvcc_version(root: Path) -> tuple[int, int] | None:
    nvcc = root / "bin/nvcc"
    if not nvcc.is_file():
        return None
    try:
        result = subprocess.run(
            [str(nvcc), "--version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(r"release\s+(\d+)\.(\d+)", result.stdout + result.stderr)
    if result.returncode != 0 or match is None:
        return None
    return int(match.group(1)), int(match.group(2))


@lru_cache(maxsize=1)
def cuda_home() -> Path:
    """Return the first runnable CUDA toolkit selected through public mechanisms."""

    candidates = []
    if value := os.environ.get("CUDA_HOME"):
        candidates.append(Path(value))
    if value := os.environ.get("CUDACXX"):
        candidates.append(Path(value).parent.parent)

    try:
        from torch.utils import cpp_extension

        if cpp_extension.CUDA_HOME:
            candidates.append(Path(cpp_extension.CUDA_HOME))
    except ImportError:
        pass

    if nvcc := shutil.which("nvcc"):
        candidates.append(Path(nvcc).parent.parent)
    candidates.append(Path("/usr/local/cuda"))

    attempted = []
    for candidate in _unique_paths(candidates):
        attempted.append(str(candidate))
        if _nvcc_version(candidate) is not None:
            return candidate
    raise RuntimeError(
        "No runnable CUDA toolkit was found. Set CUDA_HOME or CUDACXX to a "
        f"toolkit containing a host-compatible bin/nvcc. Tried: {attempted}"
    )


@lru_cache(maxsize=1)
def cuda_version() -> tuple[int, int]:
    version = _nvcc_version(cuda_home())
    if version is None:
        raise RuntimeError(f"Unable to determine NVCC version under {cuda_home()}")
    return version


def require_cuda_version(
    minimum: tuple[int, int] = (13, 4),
    *,
    component: str,
    toolkit_root: Path | None = None,
) -> tuple[int, int]:
    root = cuda_home() if toolkit_root is None else toolkit_root
    version = cuda_version() if toolkit_root is None else _nvcc_version(root)
    if version is None:
        raise RuntimeError(f"Unable to determine NVCC version under {root}")
    if version < minimum:
        raise RuntimeError(
            f"{component} requires CUDA Toolkit {minimum[0]}.{minimum[1]} or "
            f"newer; selected {root} reports {version[0]}.{version[1]}"
        )
    return version


@lru_cache(maxsize=1)
def cutlass_root() -> Path:
    """Locate an explicit override, bundled headers, or an editable submodule."""

    candidates = []
    for variable in ("CUTLASS_ROOT", "CUTLASS_PATH"):
        if value := os.environ.get(variable):
            candidates.append(Path(value))
    candidates.extend((_BUNDLED_CUTLASS, _REPOSITORY_ROOT / "third_party/cutlass"))

    attempted = []
    for candidate in _unique_paths(candidates):
        attempted.append(str(candidate))
        if (candidate / "include/cutlass/cutlass.h").is_file():
            return candidate
    raise RuntimeError(
        "CUTLASS headers were not found. Reinstall the complete MSA wheel, "
        "initialize third_party/cutlass for an editable install, or set "
        f"CUTLASS_ROOT explicitly. Tried: {attempted}"
    )


@lru_cache(maxsize=1)
def cutlass_fingerprint() -> str:
    """Include header contents, including advanced overrides, in JIT identity."""

    root = cutlass_root()
    digest = hashlib.sha256()
    for directory in ("include", "tools/util/include"):
        for path in sorted((root / directory).rglob("*")):
            if path.is_file():
                content = path.read_bytes()
                digest.update(path.relative_to(root).as_posix().encode())
                digest.update(len(content).to_bytes(8, "little"))
                digest.update(content)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def compiler_fingerprint() -> str:
    """Distinguish CUDA patch releases and host compilers in persistent caches."""

    digest = hashlib.sha256()
    for command in (
        [str(cuda_home() / "bin/nvcc"), "--version"],
        [os.environ.get("CXX", "c++"), "--version"],
    ):
        result = subprocess.run(command, capture_output=True, check=True, timeout=10)
        digest.update(repr(command).encode())
        digest.update(result.stdout)
        digest.update(result.stderr)
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


# torch.utils.cpp_extension up to torch 2.13 guards a build directory with a FileBaton: an
# O_EXCL file named "lock" that other processes poll until it disappears. A builder that dies
# mid-compile (SIGKILL, OOM killer, container eviction) leaves that file behind, and every
# later process that loads the same extension then waits forever without any output.
# torch 2.14 replaced it with an OS-level lock that its holder's death releases.
_TORCH_BATON_NAME = "lock"


@lru_cache(maxsize=1)
def _torch_uses_file_baton() -> bool:
    from torch.utils import cpp_extension

    return hasattr(cpp_extension, "FileBaton") and not hasattr(cpp_extension, "FileLock")


@contextmanager
def jit_build_lock(build_directory: str | os.PathLike) -> Iterator[None]:
    """Serialize one extension build directory across processes, robust to killed builders.

    Holds an fcntl lock on ``<build_directory>/build.lock`` around the build. The kernel
    releases it when the holder exits, however it exits. Every MSA builder of the
    directory takes this lock before calling ``cpp_extension.load``, so with a torch that
    still uses FileBaton, a baton file that exists while we hold it was left by a dead
    builder; remove it.
    """

    directory = Path(build_directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "build.lock").open("a") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            baton = directory / _TORCH_BATON_NAME
            if _torch_uses_file_baton() and baton.exists():
                _LOGGER.warning(
                    "Removing a stale torch extension lock left by an interrupted build: %s",
                    baton,
                )
                baton.unlink(missing_ok=True)
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


__all__ = [
    "MM_SPARSE_TARGET_ARCH",
    "cuda_home",
    "cuda_version",
    "cutlass_root",
    "jit_build_lock",
    "normalize_target_arch",
    "require_cuda_version",
    "target_arch",
    "torch_cuda_arch",
]
