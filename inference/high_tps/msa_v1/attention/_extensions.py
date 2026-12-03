"""JIT build and cache of the TP4 decode Attention kernel extensions, one per range of requests.

Both kinds of Attention kernels use it: the non-mega stage-kernel chains (family ``attention``,
sources csrc/attention/<tree>) and the single-kernel ``mega`` backend (family
``mega_attention``, sources csrc/mega_attention/<tree>). Each extension compiles one source tree
(one kernel instance per request count of its range) into its own torch extension with its own
module and cache names; the trees use distinct top-level C++ namespaces, and -fno-gnu-unique keeps
the function-local statics of inline functions private to each shared object, so every extension
of both families loads into one process.

Each family has its own request-count ranges (ExtensionFamily(ranges=...), RANGES by default); a
build variant must be given the ranges of its default build.

A family may have a build variant (ExtensionFamily(variant=..., defines=..., distinct_trees=...)):
the listed trees built again, with extra compile definitions or from a separate source directory
(csrc/<family>/<source>), under their own module names, cache directories and arena keys; the trees
not listed are the default build's extensions (the same Extension, hence the same module). A tree
built again from its own directory shares its top-level namespace and global symbols with the
default build: the two shared objects coexist because each is loaded with RTLD_LOCAL (Python's
default), which keeps every definition private to its own shared object.
"""

import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import sysconfig
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from inference.high_tps.msa_v1.common import jit as _jit

_CSRC = Path(__file__).resolve().parents[1] / "csrc"
# Shared headers outside the source trees that the kernels include.
_SHARED_HEADERS = (
    "common/kernel/include/sm100_m3_decode_topk_runtime.hpp",
    "common/kernel/include/tp4_mailbox_layout.hpp",
    "common/kernel/include/tp4_multi_request_layout.hpp",
    "common/kernel/include/tp4_nvls_layout.hpp",
)
_CPP_FLAGS = ("-O3", "-std=c++20", "-fno-gnu-unique")
# Exact IEEE arithmetic except where the code requests approximate operations itself.
_CUDA_FLAGS = (
    "-O3",
    "-std=c++20",
    "-Xcompiler=-fno-gnu-unique",
    "-lineinfo",
    "--ftz=false",
    "--prec-div=true",
    "--prec-sqrt=true",
    "--fmad=false",
    "-gencode=arch=compute_100a,code=sm_100a",
    "-gencode=arch=compute_103a,code=sm_103a",
)
_LINK_FLAGS = ("-lcuda",)
# The request-count ranges (tree, requests per call) of the non-mega family, the default of
# ExtensionFamily (the mega family's are mega_attention._build.RANGES).
RANGES = (
    ("b1_2", range(1, 3)),
    ("b3_8", range(3, 9)),
    ("b9_12", range(9, 13)),
    ("b13_16", range(13, 17)),
    ("b17_24", range(17, 25)),
    ("b25_32", range(25, 33)),
)
_modules = {}
_module_lock = threading.Lock()
_initialized = set()


@dataclass(frozen=True)
class Extension:
    """The kernel instances for `batches` requests per call, built from csrc/<family>/<tree>."""

    tree: str
    batches: range
    family: str
    # The build variant of the tree (None: the default build), its extra compile definitions and the
    # csrc/<family> directory of its sources (None: the tree's own directory).
    variant: str | None = None
    defines: tuple = ()
    source: str | None = None

    @property
    def directory(self) -> Path:
        return _CSRC / self.family / (self.source or self.tree)

    @property
    def arena_key(self) -> str:
        """The context's arena family of this extension's kernel instances (a variant's instances
        keep their own counters)."""
        return self.family if self.variant is None else f"{self.family}:{self.variant}"

    @property
    def sources(self) -> tuple:
        return (f"api/{self.family}_api.cpp",) + tuple(
            f"src/{self.family}_b{batch}.cu" for batch in self.batches
        )


class ExtensionFamily:
    """The extensions of one kind of Attention kernel, one per range of requests per call.

    family: the csrc directory, module-name and cache-directory component; title: the kernel's
    name in errors; backend: the backend's name in errors; ranges: (tree, requests per call) of
    the extensions, disjoint ranges that serve 1..max_batch requests together. variant: a build
    variant of the family;
    distinct_trees maps the trees it builds: tree -> None (built from the tree's own directory with
    the compile definitions `defines`, e.g. "-DNAME=1") or tree -> (source, defines) (the tree's
    sources in a separate csrc/<family>/<source> directory, built with these compile definitions
    instead of `defines`); its other trees are the default build's extensions.
    """

    def __init__(self, family, title, backend, *, ranges=RANGES, variant=None, defines=(),
                 distinct_trees=None):
        if variant is None and (defines or distinct_trees):
            raise ValueError("compile definitions and distinct trees belong to a build variant")
        if variant is not None and not distinct_trees:
            raise ValueError("a build variant names the trees it builds")
        builds = {}
        for tree, spec in (distinct_trees or {}).items():
            if tree not in dict(ranges):
                raise ValueError(f"unknown {family} tree: {tree}")
            if spec is None:
                source, tree_defines = None, tuple(defines)
            else:
                source, tree_defines = spec[0], tuple(spec[1])
            if source is None and not tree_defines:
                raise ValueError(f"the {variant} build of {tree} from its own directory needs compile definitions")
            if source is not None and not (_CSRC / family / source).is_dir():
                raise ValueError(f"the {variant} build of {tree} has no source directory csrc/{family}/{source}")
            builds[tree] = (source, tree_defines)
        self.title, self.backend = title, backend
        self.extensions = tuple(
            Extension(tree, batches, family, variant, builds[tree][1], builds[tree][0])
            if tree in builds
            else Extension(tree, batches, family)
            for tree, batches in ranges
        )
        self.by_tree = {extension.tree: extension for extension in self.extensions}
        self.max_batch = max(extension.batches.stop - 1 for extension in self.extensions)

    def extension_for(self, batch: int) -> Extension:
        """The extension serving `batch` requests per call."""
        for extension in self.extensions:
            if batch in extension.batches:
                return extension
        raise ValueError(
            f"the {self.backend} backend serves 1..{self.max_batch} requests per call, not {batch}"
        )

    def get_extension_module(self, extension: Extension, device: int):
        """Load (building when ALLOW_JIT is set) and initialize one extension for a device."""
        digest = _build_digest(extension, _toolchain_identity(self.title))
        with _module_lock:
            if digest not in _modules:
                module = _load_or_build(self.title, extension, digest)
                served = tuple(sorted(module.batch_sizes()))
                if served != tuple(extension.batches):
                    raise RuntimeError(
                        f"{self.title} extension {extension.tree} serves {served} requests per "
                        f"call, expected {tuple(extension.batches)}"
                    )
                _modules[digest] = module
            module = _modules[digest]
            if (digest, device) not in _initialized:
                module.init(device)
                _initialized.add((digest, device))
            return module

    def get_module(self, device: int, batch: int):
        """The initialized extension module serving `batch` requests per call on `device`."""
        return self.get_extension_module(self.extension_for(batch), device)


@lru_cache(maxsize=None)
def _toolchain_identity(title):
    from torch.utils.cpp_extension import CUDA_HOME

    if CUDA_HOME is None:
        raise RuntimeError(f"{title} requires a CUDA toolkit")
    compiler = Path(CUDA_HOME) / "bin" / "nvcc"
    host_compiler = shutil.which(os.environ.get("CXX", "c++"))
    if host_compiler is None:
        raise RuntimeError(f"{title} requires a C++ compiler")
    versions = [
        subprocess.run([str(tool), "--version"], capture_output=True, text=True, check=True).stdout
        for tool in (compiler, host_compiler)
    ]
    return (
        str(compiler.resolve()),
        versions[0],
        str(Path(host_compiler).resolve()),
        versions[1],
        str(sysconfig.get_config_var("SOABI")),
        str(torch.__version__),
        str(torch.version.cuda),
        str(torch._C._GLIBCXX_USE_CXX11_ABI),
    )


def _build_digest(extension, identity):
    digest = hashlib.sha256()
    for value in (*identity, *_CPP_FLAGS, *_CUDA_FLAGS, *_LINK_FLAGS, *extension.defines,
                  extension.source or "", *extension.sources):
        digest.update(value.encode() + b"\0")
    files = sorted(p for p in extension.directory.rglob("*") if p.is_file())
    files += [_CSRC / header for header in _SHARED_HEADERS]
    for path in files:
        digest.update(path.relative_to(_CSRC).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def _import_library(title, name, library):
    specification = importlib.util.spec_from_file_location(name, library)
    if specification is None or specification.loader is None:
        raise RuntimeError(f"cannot load the {title} extension {library}")
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    try:
        specification.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def _load_or_build(title, extension, digest):
    from inference.high_tps.msa_v1.common.jit import load_cuda_extension

    variant = "" if extension.variant is None else f"_{extension.variant}"
    name = f"msa_v1_{extension.family}{variant}_{extension.tree}_" + digest[:20]
    cache_directory = _jit.CACHE_BASE / extension.family / extension.tree
    if extension.variant is not None:
        cache_directory /= extension.variant
    cache_directory /= digest
    library = cache_directory / (name + ".so")
    with _jit._cache_file_lock(name + ".compile"):
        if _jit._cached_variant_is_current(library, digest):
            return _import_library(title, name, library)
        if "ALLOW_JIT" not in os.environ:
            raise RuntimeError(
                f"JIT disabled and a current {title} kernel was not found: "
                f"{library}. The cached binary is missing, invalid, or was built from "
                "different kernel sources."
            )
        fingerprint = cache_directory / ".build_fingerprint"
        cache_directory.mkdir(parents=True, exist_ok=True)
        library.unlink(missing_ok=True)
        fingerprint.unlink(missing_ok=True)
        module = load_cuda_extension(
            name=name,
            sources=[str(extension.directory / source) for source in extension.sources],
            extra_include_paths=[str(extension.directory), str(_CSRC)],
            extra_cflags=[*_CPP_FLAGS, *extension.defines],
            extra_cuda_cflags=[*_CUDA_FLAGS, *extension.defines],
            extra_ldflags=list(_LINK_FLAGS),
            build_directory=str(cache_directory),
            with_cuda=True,
            verbose=False,
        )
        if not _jit._shared_object_is_usable(library):
            raise RuntimeError(f"{title} build produced an invalid shared object")
        staged = cache_directory / f".build_fingerprint.{os.getpid()}.tmp"
        staged.write_text(digest + "\n")
        os.replace(staged, fingerprint)
        return module
