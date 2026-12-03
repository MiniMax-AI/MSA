"""JIT build support shared by the high_tps modules (SM103 only)."""

from __future__ import annotations

import hashlib
import logging
import os
from functools import lru_cache
import subprocess
import shutil
import re
import sys
import threading
import time
from pathlib import Path
from types import ModuleType
from typing import NamedTuple


logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parent

# --- CUDA toolchain helpers (self-contained; this path has no dependency on other inference modules) ---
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

    if value := os.environ.get("MM_SPARSE_TARGET_ARCH"):
        return normalize_target_arch(
            value, component=component, supported_arches=supported_arches
        )

    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        return normalize_target_arch(
            f"{major}{minor}a", component=component, supported_arches=supported_arches
        )

    # Offline default. Reproducible AOT builds should
    # always set MM_SPARSE_TARGET_ARCH explicitly.
    return "103a"


def torch_cuda_arch(arch: str, *, component: str = "MM-Sparse") -> str:
    """Return the torch cpp-extension spelling for a normalized target."""

    normalized = normalize_target_arch(arch, component=component)
    return "10.0a" if normalized == "100a" else "10.3a"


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

    toolkits = []
    if value := os.environ.get("CUDA_HOME"):
        toolkits.append(Path(value))
    if value := os.environ.get("CUDACXX"):
        toolkits.append(Path(value).parent.parent)

    try:
        from torch.utils import cpp_extension

        if cpp_extension.CUDA_HOME:
            toolkits.append(Path(cpp_extension.CUDA_HOME))
    except ImportError:
        pass

    if nvcc := shutil.which("nvcc"):
        toolkits.append(Path(nvcc).parent.parent)
    toolkits.append(Path("/usr/local/cuda"))

    attempted = []
    for toolkit in _unique_paths(toolkits):
        attempted.append(str(toolkit))
        if _nvcc_version(toolkit) is not None:
            return toolkit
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
    minimum: tuple[int, int],
    *,
    component: str,
) -> tuple[int, int]:
    version = cuda_version()
    if version < minimum:
        raise RuntimeError(
            f"{component} requires CUDA Toolkit {minimum[0]}.{minimum[1]} or "
            f"newer; selected {cuda_home()} reports {version[0]}.{version[1]}"
        )
    return version


_cuda_home = cuda_home
_resolve_target_arch = target_arch
_resolve_torch_arch = torch_cuda_arch

_COMPONENT = "high_tps"
_SUPPORTED_ARCHES = ("103a",)
_MIN_CUDA = (13, 4)

# module name -> (pybind source under csrc/api, CUDA sources under csrc/src). A variant of a module built from the same
# sources with other compile-time constants names its source directory and its defines in a _Variant; its extension is
# cached and loaded under its own name. A module whose host API spans several sources names the binding unit (the one
# PYBIND11_MODULE) in ``api`` and the other host sources in ``api_parts``. A module whose csrc/ holds several op roots
# (csrc/<op>/{api,src,include}) names them in ``op_roots`` in include order; its ``api``, ``api_parts`` and ``sources``
# are then paths under csrc/ and its source digest covers those op roots alone.
class _Variant(NamedTuple):
    api: str
    sources: tuple[str, ...]
    csrc: str  # the module directory that holds csrc/
    defines: tuple[str, ...] = ()
    api_parts: tuple[str, ...] = ()
    op_roots: tuple[str, ...] = ()


# The multi-request TP7 stack's extensions (its csrc/ holds one op root per responsibility, csrc/README.md). The plan
# extension ia_moe_q8_tp7_batch holds the host API of csrc/common and the plan-time packers, no layer kernel. Every
# kernel extension holds the launch entries of csrc/common/api, the range report csrc/common/src/segment_info.cu and
# one instance of each layer kernel:
# ia_moe_q8_tp7_batch_full the whole-range instances of the kernel roots csrc/moe, attn, idx (every B), and
# ia_moe_q8_tp7_batch_<segment> the request-count segment's own copies csrc/<kernel>_<segment>. The kernel extensions
# define the same unmangled C entry points; torch.utils.cpp_extension loads each with RTLD_LOCAL, so the names of one
# never resolve to another's.
_TP7_BATCH_PLAN_API = tuple(f"common/api/{f}" for f in ("api_slab.cpp", "api_attn.cpp", "api_indexer.cpp",
                                                        "api_moe.cpp"))
# The index kernel's page packer lives in its whole-range root and reads its unit page layout (indexer_tc_layout.h).
_TP7_BATCH_PLAN_UNITS = ("idx/src/indexer_batch_pack.cu",
                         *(f"common/src/{f}" for f in ("moe_pack.cu", "moe_ipc.cu", "ia_pack.cu")))
# The layer kernels' translation units in a kernel root or a segment root <kernel>_<segment>.
_TP7_BATCH_KERNEL_UNITS = {"moe": "moeb_entry.cu", "idx": "indexer_batch_entry.cu", "attn": "ia_tp7m_kernel.cu"}
_TP7_BATCH_SEGMENTS = ("b2_4", "b5_8", "b9_16", "b17_32", "b33_64")


def _tp7_batch_kernels(segment: str | None) -> _Variant:
    """The kernel extension of a request-count segment (None: the whole-range instances)."""

    units = tuple(f"{kernel}{'_' + segment if segment else ''}/src/{unit}"
                  for kernel, unit in _TP7_BATCH_KERNEL_UNITS.items())
    # include order: the whole-range roots moe, attn, idx; a segment's copies moe, idx, attn; then common
    roots = (tuple(f"{kernel}_{segment}" for kernel in _TP7_BATCH_KERNEL_UNITS) if segment
             else ("moe", "attn", "idx"))
    return _Variant("common/api/api_kernel_module.cpp", (*units, "common/src/segment_info.cu"), "ia_moe_q8_tp7_batch",
                    (), ("common/api/api_kernels.cpp",), (*roots, "common"))


_MODULES: dict[str, tuple[str, tuple[str, ...]] | _Variant] = {
    "indexer_attention": (
        "indexer_attention_api.cpp",
        ("attn_kernel.cu", "idx_kernel.cu", "m3_fabric.cu", "m3_pack.cu"),
    ),
    "indexer_attention_q1": (
        "indexer_attention_api.cpp",
        ("attn_kernel.cu", "idx_kernel.cu", "m3_fabric.cu", "m3_pack.cu"),
    ),
    "dense_attention_q8": (
        "dense_attention_api.cpp",
        ("attn_kernel.cu", "m3_fabric.cu", "m3_pack.cu"),
    ),
    "dense_mlp_q8": (
        "dense_mlp_api.cpp",
        ("dense_mlp_kernel.cu", "m3_fabric.cu", "m3_pack.cu"),
    ),
    "dense_attention_q1": (
        "dense_attention_api.cpp",
        ("attn_kernel.cu", "m3_fabric.cu", "m3_pack.cu"),
    ),
    "dense_mlp_q1": (
        "dense_mlp_api.cpp",
        ("dense_mlp_kernel.cu", "m3_fabric.cu", "m3_pack.cu"),
    ),
    "head_verify_q8": (
        "head_verify_api.cpp",
        ("head_kernel.cu", "head_pack.cu", "m3_fabric.cu"),
    ),
    "head_draft_q1": (
        "head_draft_api.cpp",
        ("head_kernel.cu", "head_pack.cu", "m3_fabric.cu"),
    ),
    "moe_mxfp8_q1": (
        "moe_mxfp8_api.cpp",
        ("moe_mxfp8_kernel.cu", "m3_fabric.cu", "m3_pack.cu"),
    ),
    "moe_mxfp8_q8": (
        "moe_mxfp8_api.cpp",
        ("moe_mxfp8_kernel.cu", "m3_fabric.cu", "m3_pack.cu"),
    ),
    "nextn_glue_q8": (
        "nextn_glue_api.cpp",
        ("nextn_glue_kernel.cu", "m3_pack.cu", "m3_fabric.cu"),
    ),
    "nextn_glue_q1": (
        "nextn_glue_api.cpp",
        ("nextn_glue_kernel.cu", "m3_pack.cu", "m3_fabric.cu"),
    ),
    "ia_moe_q8_stack": (
        "ia_moe_api.cpp",
        ("ia_moe_kernel.cu", "ia_fabric.cu", "ia_pack.cu", "moe_fabric.cu", "moe_pack.cu"),
    ),
    # The eight-rank DCP8 + TP8 layer stack (one node, arenas over CUDA IPC).
    "ia_moe_q8_dcp8": (
        "ia_moe_api.cpp",
        ("ia_moe_kernel.cu", "ia_pack.cu", "moe_ipc.cu", "moe_pack.cu"),
    ),
    "ia_moe_q8_tp8": _Variant(
        "ia_moe_api.cpp",
        ("ia_moe_kernel.cu", "ia_pack.cu", "moe_ipc.cu", "moe_pack.cu"),
        "ia_moe_q8_tp8",
        ("M3_ATTENTION_TP8=1",),
    ),
    "ia_moe_q8_tp7": _Variant(
        "ia_moe_api.cpp",
        ("ia_moe_kernel.cu", "indexer_kernel.cu", "moe_entry.cu", "ia_pack.cu", "moe_ipc.cu", "moe_pack.cu"),
        "ia_moe_q8_tp7",
        (),
    ),
    # The single-request TP7 stack on the multi-request stack's paged pools (one request of eight rows per call).
    "ia_moe_q8_tp7_paged": _Variant(
        "ia_moe_api.cpp",
        ("ia_moe_kernel.cu", "indexer_kernel.cu", "moe_entry.cu", "ia_pack.cu", "moe_ipc.cu", "moe_pack.cu"),
        "ia_moe_q8_tp7_paged",
        (),
    ),
    # The multi-request TP7 stack (B = 2 .. 64 requests of eight rows): its plan extension, the whole-range kernel
    # instances and the kernel instances of its request-count segments (B = 2..4, 5..8, 9..16, 17..32, 33..64).
    "ia_moe_q8_tp7_batch": _Variant(
        "common/api/api_module.cpp",
        _TP7_BATCH_PLAN_UNITS,
        "ia_moe_q8_tp7_batch",
        (),
        _TP7_BATCH_PLAN_API,
        ("idx", "common"),
    ),
    "ia_moe_q8_tp7_batch_full": _tp7_batch_kernels(None),
    **{f"ia_moe_q8_tp7_batch_{segment}": _tp7_batch_kernels(segment) for segment in _TP7_BATCH_SEGMENTS},
    "ia_moe_q1_stack": (
        "ia_moe_api.cpp",
        ("ia_attn_kernel.cu", "ia_idx_kernel.cu", "moe_kernel.cu", "stack_fabric.cu", "stack_pack.cu"),
    ),
    "dspark_draft": (
        "dspark_draft_api.cpp",
        ("draft_layers.cu", "draft_commit.cu", "m3_fabric.cu"),
    ),
    "runtime": (
        "step_control_api.cpp",
        ("step_control.cu",),
    ),
    # The TP8 form of the verify head (eight ranks of one node, 148 SMs, arenas mapped through CUDA IPC).
    "head_verify_q8_tp8": _Variant(
        "head_verify_api.cpp",
        ("head_kernel.cu", "head_pack.cu", "m3_ipc.cu"),
        "head_verify_q8",
        ("M3_WORLD=8", "M3_GRID=148"),
    ),
    # The DSpark draft on the eight ranks of one node (arenas mapped through CUDA IPC).
    "dspark_draft_tp8": (
        "dspark_draft_api.cpp",
        ("draft_layers.cu", "draft_commit.cu", "m3_ipc.cu"),
    ),
    # The batched TP8 verify head (eight ranks of one node, 148 SMs, arenas mapped through CUDA IPC): up to 64 requests
    # per call, the call's request count a device word; the shard stream is a tensor-core GEMM over the call's rows.
    "head_verify_q8_tp8_batch": _Variant(
        "head_verify_api.cpp",
        ("head_gemm_kernel.cu", "head_gemm_pack.cu", "m3_ipc.cu"),
        "head_verify_q8_tp8_batch",
        ("M3_WORLD=8", "M3_GRID=148", "M3_HEAD_BCAP=64"),
    ),
    # The batched TP8 DSpark draft: one call serves every request of the step (up to 64).
    "dspark_draft_tp8_batch": _Variant(
        "dspark_draft_api.cpp",
        ("draft_layers.cu", "draft_commit.cu", "m3_ipc.cu"),
        "dspark_draft_tp8_batch",
        ("DSPARK_TP=8", "DSPARK_BCAP=64", "DSPARK_CTX_RING=2048"),
    ),
}


_TP8_MODULES = frozenset(['ia_moe_q8_dcp8', 'ia_moe_q8_tp8', 'ia_moe_q8_tp7', 'ia_moe_q8_tp7_batch', 'dspark_draft_tp8',
                          'head_verify_q8_tp8_batch', 'dspark_draft_tp8_batch', 'ia_moe_q8_tp7_paged'])
_TP16_MODULES = frozenset(['ia_moe_q8_stack', 'ia_moe_q1_stack', 'indexer_attention', 'indexer_attention_q1', 'dspark_draft', 'moe_mxfp8_q8', 'moe_mxfp8_q1', 'dense_attention_q8', 'dense_attention_q1', 'dense_mlp_q8', 'dense_mlp_q1', 'head_draft_q1', 'nextn_glue_q8', 'nextn_glue_q1'])


def _module_spec(module: str) -> _Variant:
    spec = _MODULES[module]
    if not isinstance(spec, _Variant):
        spec = _Variant(spec[0], spec[1], module)
    group = "tp8" if spec.csrc in _TP8_MODULES else "tp16" if spec.csrc in _TP16_MODULES else None
    return spec._replace(csrc=f"{group}/{spec.csrc}") if group else spec


# CUDA compile flags. "strict" keeps IEEE division / square root and forbids FMA
# contraction so that kernels reproduce their reference arithmetic bit for bit;
# "plain" lets the compiler contract multiply-adds (the draft network and the step
# control word logic are specified with contraction).
_CUDA_FLAGS: dict[str, tuple[str, ...]] = {
    "strict": (
        "-O3",
        "--fmad=false",
        "-ftz=false",
        "-prec-div=true",
        "-prec-sqrt=true",
        "--expt-relaxed-constexpr",
    ),
    "plain": ("-O3", "--expt-relaxed-constexpr"),
}
_MODULE_FLAGS: dict[str, str] = {"dspark_draft": "plain", "dspark_draft_tp8": "plain", "dspark_draft_tp8_batch": "plain",
                                  "runtime": "plain"}

_loaded_extensions: dict[tuple[str, str], ModuleType] = {}
_extension_lock = threading.Lock()


def target_arch(device=None) -> str:
    """Resolve the build target of ``device``; only SM103 (``103a``) is supported."""

    return _resolve_target_arch(
        device, component=_COMPONENT, supported_arches=_SUPPORTED_ARCHES
    )


def _cuda_version() -> tuple[int, int]:
    return require_cuda_version(_MIN_CUDA, component=_COMPONENT)


def _cxx_standard() -> str:
    """The C++ standard of the host and CUDA sources: the PyTorch headers of 2.14 and later need C++20."""

    import torch

    major, minor = (int(part) for part in torch.__version__.split(".")[:2])
    return "-std=c++20" if (major, minor) >= (2, 14) else "-std=c++17"


def _source_digest(module: str) -> str:
    import torch

    spec = _module_spec(module)
    csrc = _ROOT / spec.csrc / "csrc"
    digest = hashlib.sha256()
    for define in spec.defines:
        digest.update(define.encode())
    roots = [csrc / root for root in spec.op_roots] or [csrc]
    for path in sorted(p for root in roots for p in root.rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(_ROOT)).encode())
            digest.update(path.read_bytes())
    digest.update(Path(__file__).read_bytes())
    digest.update(sys.version.encode())
    digest.update(torch.__version__.encode())
    digest.update(str(torch._C._GLIBCXX_USE_CXX11_ABI).encode())
    digest.update(str(_cuda_home()).encode())
    digest.update(str(_cuda_version()).encode())
    return digest.hexdigest()[:16]


def _module_files(module: str) -> tuple[list[Path], list[Path], list[Path]]:
    """(host sources, CUDA sources, include directories) of a module's extension."""

    spec = _module_spec(module)
    csrc = _ROOT / spec.csrc / "csrc"
    if spec.op_roots:
        host = [csrc / spec.api, *(csrc / part for part in spec.api_parts)]
        return host, [csrc / cu for cu in spec.sources], [csrc / root / "include" / "sm103" for root in spec.op_roots]
    host = [csrc / "api" / spec.api, *(csrc / "api" / part for part in spec.api_parts)]
    return host, [csrc / "src" / cu for cu in spec.sources], [csrc / "include" / "sm103"]


def _cache_root() -> Path:
    root = Path(
        os.environ.get("TORCH_EXTENSIONS_DIR", Path.home() / ".cache/torch_extensions")
    ).expanduser()
    return root / "minimax_msa"


def _build_and_load(module: str, arch: str) -> ModuleType:
    from torch.utils import cpp_extension

    spec = _module_spec(module)
    host_sources, cu_sources, include_dirs = _module_files(module)
    defines = [f"-D{define}" for define in spec.defines]
    version = _cuda_version()
    digest = _source_digest(module)
    uri = f"high_tps_msa_v2_{module}_{arch}_cuda{version[0]}{version[1]}_{digest}"
    cache_dir = _cache_root() / uri
    cache_dir.mkdir(parents=True, exist_ok=True)
    started_at = time.time()
    previous_cuda_home = cpp_extension.CUDA_HOME
    previous_arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
    cpp_extension.CUDA_HOME = str(_cuda_home())
    os.environ["TORCH_CUDA_ARCH_LIST"] = _resolve_torch_arch(arch, component=_COMPONENT)
    try:
        extension = cpp_extension.load(
            name=f"minimax_msa_{uri}",
            sources=[str(path) for path in (*host_sources, *cu_sources)],
            extra_include_paths=[str(path) for path in include_dirs],
            extra_cflags=["-O3", _cxx_standard(), *defines],
            extra_cuda_cflags=[*_CUDA_FLAGS[_MODULE_FLAGS.get(module, "strict")], _cxx_standard(), *defines],
            extra_ldflags=[
                "-lcuda",
                "-lcudart",
                f"-Wl,-rpath,{_cuda_home() / 'lib64'}",
            ],
            build_directory=str(cache_dir),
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
        "Compiled inference.high_tps.msa_v2.%s in %.1fs", module, time.time() - started_at
    )
    return extension


def load_extension(module: str, device) -> ModuleType:
    """Build once per process and return the extension of ``module`` for ``device``."""

    if module not in _MODULES:
        raise ValueError(f"unknown high_tps module {module!r}")
    _cuda_version()
    arch = target_arch(device)
    key = (module, arch)
    if key in _loaded_extensions:
        return _loaded_extensions[key]
    with _extension_lock:
        if key not in _loaded_extensions:
            _loaded_extensions[key] = _build_and_load_rank_ordered(module, arch)
    return _loaded_extensions[key]


def _build_and_load_rank_ordered(module: str, arch: str) -> ModuleType:
    """Serialize the JIT build across a torch.distributed group.

    Every rank of a TP16 job shares one extension cache; letting all ranks call
    ``cpp_extension.load`` at once races on the build directory and some ranks import
    before the shared object exists. The first process of each node builds first, the
    others wait at a barrier and then load the already built shared object.
    """

    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return _build_and_load(module, arch)
    # The extension cache is node-local, so the first process of every node builds it.
    local_rank = int(os.environ.get("LOCAL_RANK", dist.get_rank()))
    extension = None
    if local_rank == 0:
        extension = _build_and_load(module, arch)
    dist.barrier()
    if extension is None:
        extension = _build_and_load(module, arch)
    return extension


__all__ = ["load_extension", "target_arch"]
