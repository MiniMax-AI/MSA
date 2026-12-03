"""C++/CUDA JIT build and load shared by the training operators.

Every extension is built with ``torch.utils.cpp_extension.load`` into
``$TORCH_EXTENSIONS_DIR/minimax_msa/ops/<name>/<name>_<arch>_cuda<XY>_<digest>``. The digest covers the operator's
csrc tree, external include directories, this module, the Python, PyTorch and C++ ABI versions, the CUDA toolkit
location and version, the host and device compiler identities and the compile and link flags, so an artifact is never
reused across toolchains. Each process builds an extension once per (name, architecture). Processes that load the same
extension at the same time, for example the ranks of one node, are serialized by the lock file that
``cpp_extension.load`` holds in the build directory: one process builds, the others wait for it and load the result.
Loading involves no ``torch.distributed`` communication, so any subset of ranks may load an extension at any time.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import ModuleType

logger = logging.getLogger(__name__)

SUPPORTED_ARCHES = ("100a", "103a")
MIN_CUDA_VERSION = (13, 4)
MM_SPARSE_TARGET_ARCH = "MM_SPARSE_TARGET_ARCH"
_COMPONENT = "ops"
_OFFLINE_DEFAULT_ARCH = "103a"
_NAME_PATTERN = re.compile(r"[a-z][a-z0-9_]*")
_COMMON_CFLAGS = ("-O3", "-DNDEBUG")
_COMMON_CUDA_CFLAGS = ("-O3", "-DNDEBUG")

_loaded_extensions: dict[tuple[str, str], ModuleType] = {}
_extension_lock = threading.Lock()


# --- CUDA toolchain discovery (self-contained: training packages do not import inference) ---


def _normalize_arch(value: str) -> str:
    arch = value.strip().lower().replace("+ptx", "")
    arch = arch.replace("sm_", "").replace("compute_", "").replace(".", "")
    normalized = arch if arch.endswith("a") else f"{arch}a"
    if normalized in SUPPORTED_ARCHES:
        return normalized
    supported = " and ".join(f"SM{item}" for item in SUPPORTED_ARCHES)
    raise RuntimeError(f"{_COMPONENT} supports only {supported}; got {value!r}")


def target_arch(device=None) -> str:
    """Build target ``"100a"`` or ``"103a"`` of ``device``.

    Runtime callers pass the device of an input tensor (a ``torch.device``, a device string or an index); its compute
    capability decides. Only without a device, as in an offline build, ``MM_SPARSE_TARGET_ARCH`` selects the target,
    then the current CUDA device, then SM103. Raises ``RuntimeError`` for other architectures.
    """
    import torch

    if device is not None:
        device = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
        if device.type != "cuda":
            raise RuntimeError(f"{_COMPONENT} requires a CUDA device; got {device}")
        major, minor = torch.cuda.get_device_capability(device)
        return _normalize_arch(f"{major}{minor}a")
    if value := os.environ.get(MM_SPARSE_TARGET_ARCH):
        return _normalize_arch(value)
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        return _normalize_arch(f"{major}{minor}a")
    return _OFFLINE_DEFAULT_ARCH


def _torch_cuda_arch(arch: str) -> str:
    return "10.0a" if _normalize_arch(arch) == "100a" else "10.3a"


def _unique_paths(paths: list[Path]) -> tuple[Path, ...]:
    unique = []
    seen = set()
    for path in paths:
        resolved = path.expanduser().resolve()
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
            [str(nvcc), "--version"], capture_output=True, text=True, check=False, timeout=10
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(r"release\s+(\d+)\.(\d+)", result.stdout + result.stderr)
    if result.returncode != 0 or match is None:
        return None
    return int(match.group(1)), int(match.group(2))


@lru_cache(maxsize=1)
def _cuda_home() -> Path:
    """First runnable CUDA toolkit among CUDA_HOME, CUDACXX, PyTorch's choice, PATH and /usr/local/cuda."""
    toolkits = []
    if value := os.environ.get("CUDA_HOME"):
        toolkits.append(Path(value))
    if value := os.environ.get("CUDACXX"):
        toolkits.append(Path(value).parent.parent)
    from torch.utils import cpp_extension

    if cpp_extension.CUDA_HOME:
        toolkits.append(Path(cpp_extension.CUDA_HOME))
    if nvcc := shutil.which("nvcc"):
        toolkits.append(Path(nvcc).parent.parent)
    toolkits.append(Path("/usr/local/cuda"))

    attempted = []
    for toolkit in _unique_paths(toolkits):
        attempted.append(str(toolkit))
        if _nvcc_version(toolkit) is not None:
            return toolkit
    raise RuntimeError(
        "No runnable CUDA toolkit was found. Set CUDA_HOME or CUDACXX to a toolkit containing a "
        f"host-compatible bin/nvcc. Tried: {attempted}"
    )


@lru_cache(maxsize=1)
def _cuda_version() -> tuple[int, int]:
    version = _nvcc_version(_cuda_home())
    if version is None:
        raise RuntimeError(f"Unable to determine the NVCC version under {_cuda_home()}")
    if version < MIN_CUDA_VERSION:
        raise RuntimeError(
            f"{_COMPONENT} requires CUDA Toolkit {MIN_CUDA_VERSION[0]}.{MIN_CUDA_VERSION[1]} or newer; "
            f"selected {_cuda_home()} reports {version[0]}.{version[1]}"
        )
    return version


@lru_cache(maxsize=1)
def _compiler_fingerprint() -> str:
    """Identity of nvcc (patch releases included) and of the host compilers PyTorch invokes."""
    digest = hashlib.sha256()
    commands = [[str(_cuda_home() / "bin/nvcc"), "--version"], [os.environ.get("CXX", "c++"), "--version"]]
    if value := os.environ.get("CC"):
        commands.append([value, "--version"])
    for command in commands:
        result = subprocess.run(command, capture_output=True, check=True, timeout=10)
        digest.update(repr(command).encode())
        digest.update(result.stdout)
        digest.update(result.stderr)
    return digest.hexdigest()


def _cache_root() -> Path:
    root = Path(os.environ.get("TORCH_EXTENSIONS_DIR", Path.home() / ".cache/torch_extensions"))
    return root.expanduser() / "minimax_msa" / "ops"


# --- Build specification ---


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _hash_tree(digest, root: Path, label: str) -> None:
    for path in sorted(root.rglob("*")):
        if path.is_file():
            content = path.read_bytes()
            digest.update(f"{label}/{path.relative_to(root).as_posix()}".encode())
            digest.update(len(content).to_bytes(8, "little"))
            digest.update(content)


@dataclass(frozen=True)
class _BuildSpec:
    name: str
    arch: str
    csrc: Path
    sources: tuple[Path, ...]
    include_dirs: tuple[Path, ...]
    extra_cuda_cflags: tuple[str, ...]
    extra_ldflags: tuple[str, ...]

    @classmethod
    def create(cls, name, arch, csrc, sources, include_dirs, extra_cuda_cflags, extra_ldflags) -> "_BuildSpec":
        if not isinstance(name, str) or not _NAME_PATTERN.fullmatch(name):
            raise ValueError(f"extension name must match {_NAME_PATTERN.pattern}; got {name!r}")
        csrc = Path(csrc).resolve()
        if not csrc.is_dir():
            raise ValueError(f"csrc must be an existing directory; got {csrc}")
        if isinstance(sources, (str, Path)) or not sources:
            raise ValueError("sources must be a non-empty sequence of paths")
        resolved_sources = []
        for source in sources:
            path = (csrc / source).resolve()
            if not _inside(path, csrc) or not path.is_file():
                raise ValueError(f"source {source} is not a file inside {csrc}")
            resolved_sources.append(path)
        if isinstance(include_dirs, (str, Path)):
            raise ValueError("include_dirs must be a sequence of paths")
        resolved_includes = []
        for include in include_dirs:
            path = (csrc / include).resolve()
            if not path.is_dir():
                raise ValueError(f"include directory {include} does not exist")
            resolved_includes.append(path)
        for flags, label in ((extra_cuda_cflags, "extra_cuda_cflags"), (extra_ldflags, "extra_ldflags")):
            if isinstance(flags, str) or not all(isinstance(flag, str) for flag in flags):
                raise ValueError(f"{label} must be a sequence of strings")
        return cls(
            name,
            arch,
            csrc,
            tuple(resolved_sources),
            tuple(resolved_includes),
            tuple(extra_cuda_cflags),
            tuple(extra_ldflags),
        )

    def ldflags(self) -> tuple[str, ...]:
        home = _cuda_home()
        stubs = home / "lib64/stubs"
        link_stubs = (f"-L{stubs}",) if stubs.is_dir() else ()
        return ("-lcuda", *link_stubs, f"-Wl,-rpath,{home / 'lib64'}", *self.extra_ldflags)

    def digest(self) -> str:
        import torch

        digest = hashlib.sha256()
        digest.update(f"{self.name}\0{self.arch}".encode())
        _hash_tree(digest, self.csrc, "csrc")
        for source in self.sources:
            digest.update(f"source:{source.relative_to(self.csrc).as_posix()}".encode())
        for index, include in enumerate(self.include_dirs):
            if _inside(include, self.csrc):
                digest.update(f"include:{include.relative_to(self.csrc).as_posix()}".encode())
            else:
                _hash_tree(digest, include, f"include{index}")
        digest.update(Path(__file__).read_bytes())
        digest.update(sys.version.encode())
        digest.update(torch.__version__.encode())
        digest.update(str(torch._C._GLIBCXX_USE_CXX11_ABI).encode())
        digest.update(str(_cuda_home()).encode())
        digest.update(str(_cuda_version()).encode())
        digest.update(_compiler_fingerprint().encode())
        flags = (_COMMON_CFLAGS, _COMMON_CUDA_CFLAGS, self.extra_cuda_cflags, self.ldflags())
        digest.update(repr(flags).encode())
        return digest.hexdigest()[:16]

    def uri(self) -> str:
        major, minor = _cuda_version()
        return f"{self.name}_{self.arch}_cuda{major}{minor}_{self.digest()}"

    def build_directory(self) -> Path:
        return _cache_root() / self.name / self.uri()


def _build_and_load(spec: _BuildSpec) -> ModuleType:
    from torch.utils import cpp_extension

    build_directory = spec.build_directory()
    build_directory.mkdir(parents=True, exist_ok=True)
    started_at = time.perf_counter()
    previous_cuda_home = cpp_extension.CUDA_HOME
    previous_arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
    cpp_extension.CUDA_HOME = str(_cuda_home())
    os.environ["TORCH_CUDA_ARCH_LIST"] = _torch_cuda_arch(spec.arch)
    try:
        extension = cpp_extension.load(
            name=f"minimax_msa_ops_{build_directory.name}",
            sources=[str(source) for source in spec.sources],
            extra_include_paths=[str(include) for include in spec.include_dirs],
            extra_cflags=list(_COMMON_CFLAGS),
            extra_cuda_cflags=[*_COMMON_CUDA_CFLAGS, *spec.extra_cuda_cflags],
            extra_ldflags=list(spec.ldflags()),
            build_directory=str(build_directory),
            verbose=False,
            with_cuda=True,
        )
    finally:
        cpp_extension.CUDA_HOME = previous_cuda_home
        if previous_arch_list is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = previous_arch_list
    logger.info(
        "JIT build of ops extension %s for SM%s took %.1fs", spec.name, spec.arch, time.perf_counter() - started_at
    )
    return extension


def load_extension(
    *,
    name: str,
    csrc: Path,
    sources: Sequence[Path],
    include_dirs: Sequence[Path] = (),
    device=None,
    extra_cuda_cflags: Sequence[str] = (),
    extra_ldflags: Sequence[str] = (),
) -> ModuleType:
    """Build (once per process and (name, architecture)) and return the PyBind extension ``name``.

    ``sources`` and relative ``include_dirs`` are resolved against ``csrc``; every source must lie inside ``csrc``.
    The architecture is ``target_arch(device)``; pass the device of the input tensors. ``-lcuda`` and an rpath to the
    toolkit's ``lib64`` are always linked. Requires CUDA Toolkit 13.4 or newer. Concurrent processes are serialized by
    the build directory's lock file (see the module docstring); no collective communication is involved. Raises
    ``ValueError`` for invalid arguments and ``RuntimeError`` when no suitable toolkit is found or the build fails.
    """
    arch = target_arch(device)
    key = (name, arch)
    extension = _loaded_extensions.get(key)
    if extension is not None:
        return extension
    with _extension_lock:
        extension = _loaded_extensions.get(key)
        if extension is None:
            spec = _BuildSpec.create(name, arch, csrc, sources, include_dirs, extra_cuda_cflags, extra_ldflags)
            extension = _build_and_load(spec)
            _loaded_extensions[key] = extension
    return extension


__all__ = ["load_extension", "target_arch"]
