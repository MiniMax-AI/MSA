"""Persistent AOT cache for CuTe DSL compiled kernels.

Saves compiled TVM FFI kernels as .o files on first compile,
loads them on subsequent runs to skip JIT compilation.

Environment variables:
    MSA_V2_AOT_CACHE: Override cache directory
        (default: ~/.cache/minfer/msa_v2)
    MSA_V2_AOT_DISABLE=1: Disable AOT cache entirely
"""

import contextlib
import hashlib
import logging
import os
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path

import cutlass
import cutlass.cute as cute

try:
    import tvm_ffi
except ImportError:
    tvm_ffi = None

logger = logging.getLogger(__name__)

_AOT_CACHE_DIR = os.environ.get(
    "MSA_V2_AOT_CACHE",
    os.path.expanduser("~/.cache/minfer/msa_v2"),
)
_AOT_DISABLE = os.environ.get("MSA_V2_AOT_DISABLE", "0") == "1"
_CUTLASS_DSL_VERSION = getattr(cutlass, "__version__", "unknown")
_CUTLASS_CUDA_VERSION = (
    cutlass.CUDA_VERSION.major,
    cutlass.CUDA_VERSION.minor,
)
_TVM_FFI_VERSION = getattr(tvm_ffi, "__version__", "unavailable")
_SOURCE_ROOT = Path(__file__).resolve().parents[1]

_loaded_modules: dict[str, object] = {}
_COMPILE_LOCK = threading.Lock()


def _iter_package_sources(source_root: Path):
    """Yield importable Python source files in deterministic path order."""

    for src in sorted(source_root.rglob("*.py")):
        relative = src.relative_to(source_root)
        if not src.stem.isidentifier():
            continue
        if any(not part.isidentifier() for part in relative.parts[:-1]):
            continue
        yield src, relative


def _hash_source_tree(source_root: Path) -> str:
    """Hash MSA v2 sources and runtime ABI stamps for AOT invalidation."""

    h = hashlib.sha256()
    h.update(f"py={sys.version_info.major}.{sys.version_info.minor}".encode())
    h.update(f"cutlass={_CUTLASS_DSL_VERSION}".encode())
    h.update(f"cutlass_cuda={_CUTLASS_CUDA_VERSION}".encode())
    h.update(f"tvm_ffi={_TVM_FFI_VERSION}".encode())
    for src, relative in _iter_package_sources(source_root):
        h.update(relative.as_posix().encode())
        content = src.read_bytes()
        h.update(len(content).to_bytes(8, "little"))
        h.update(content)
    return h.hexdigest()


@lru_cache(maxsize=1)
def _compute_source_fingerprint() -> str:
    """Return the process-stable fingerprint for all MSA v2 device sources."""

    return _hash_source_tree(_SOURCE_ROOT)


def _key_to_path(key: tuple) -> str:
    h = hashlib.sha256(repr(key).encode()).hexdigest()[:16]
    name = str(key[0]).replace("/", "_")
    return os.path.join(
        _AOT_CACHE_DIR,
        _compute_source_fingerprint(),
        f"{name}_{h}",
    )


def try_load_aot(key: tuple):
    if _AOT_DISABLE:
        return None
    obj_path = _key_to_path(key) + ".o"
    if not os.path.isfile(obj_path):
        return None
    func_name = str(key[0])
    try:
        if obj_path not in _loaded_modules:
            _loaded_modules[obj_path] = cute.runtime.load_module(
                obj_path, enable_tvm_ffi=True
            )
        loaded = getattr(_loaded_modules[obj_path], func_name)
        logger.debug("AOT cache hit: %s", func_name)
        return loaded
    except Exception as e:
        logger.warning("Failed to load AOT kernel from %s: %s", obj_path, e)
        return None


def save_aot(key: tuple, compiled) -> None:
    if _AOT_DISABLE:
        return
    if not hasattr(compiled, "export_to_c"):
        return
    obj_path = _key_to_path(key) + ".o"
    os.makedirs(os.path.dirname(obj_path), exist_ok=True)
    writer_id = (
        f"{os.environ.get('HOSTNAME', 'host')}."
        f"{os.environ.get('RANK', '0')}.{os.getpid()}"
    )
    tmp_path = obj_path + f".tmp.{writer_id}"
    func_name = str(key[0])
    try:
        t0 = time.time()
        compiled.export_to_c(tmp_path, function_name=func_name)
        os.replace(tmp_path, obj_path)
        dt = time.time() - t0
        logger.debug("Saved AOT kernel %s to %s in %.1fs", func_name, obj_path, dt)
    except Exception as e:
        logger.warning("Failed to save AOT kernel %s: %s", func_name, e)
        Path(tmp_path).unlink(missing_ok=True)


@contextlib.contextmanager
def _plain_kernel_symbols():
    """Compile with plain kernel symbol names.

    The pinned CuTe DSL release keys its ptxas cache by mangled ``cutlass``
    symbols, which breaks AOT object reuse across processes; reverting to the
    base mangling for the duration of a compile keeps symbols stable.
    """

    from cutlass.base_dsl.dsl import BaseDSL
    from cutlass.cutlass_dsl.cutlass import CutlassBaseDSL

    with _COMPILE_LOCK:
        original = CutlassBaseDSL.mangle_name
        CutlassBaseDSL.mangle_name = BaseDSL.mangle_name
        try:
            yield
        finally:
            CutlassBaseDSL.mangle_name = original


def compile_or_load(key: tuple, compile_fn, log_prefix: str = "aot_cache"):
    """Try loading an AOT-cached kernel; otherwise invoke ``compile_fn`` and persist.

    ``compile_fn`` is a zero-arg callable that returns the ``cute.compile`` result.
    Logs cache hit / miss and JIT compile time. The returned object is what the
    caller should stash in its in-memory compile-cache dict.
    """
    loaded = try_load_aot(key)
    if loaded is not None:
        return loaded
    logger.debug("[%s] AOT cache miss: %s; starting cute.compile", log_prefix, key[0])
    t0 = time.time()
    with _plain_kernel_symbols():
        compiled = compile_fn()
    logger.debug(
        "[%s] cute.compile done: %s in %.1fs",
        log_prefix,
        key[0],
        time.time() - t0,
    )
    save_aot(key, compiled)
    return compiled
