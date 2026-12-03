"""Shared host runtime of the q=8 MoE TP8 behind Attention DP2 x TP4 (both kinds: `moe`, `mega_moe`).

A kernel family names one csrc directory of source trees, one per kernel (csrc/<family>/<kernel>). Each tree
builds into its own torch extension (module msa_v1_<family>_<kernel>_<digest>, cache directory
CACHE_BASE/<family>/<kernel>/<digest>); the trees use distinct top-level C++ namespaces and -fno-gnu-unique keeps
the function-local statics of inline functions private to each shared object, so every kernel of both families
loads into one process. The digest covers the toolchain, the flags and every file of the tree; building requires
ALLOW_JIT, otherwise a current cached build must exist.

Every kernel owns a private IPC arena per rank (zeroed once, exchanged once among the eight ranks). The context,
runner and plan classes here hold the behaviour common to both families; each package binds its family and
exports its own subclasses.
"""

import hashlib
import importlib.util
import math
import os
import shutil
import socket
import subprocess
import sys
import sysconfig
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from collections.abc import Callable

import torch
import torch.distributed as dist

from inference.high_tps.msa_v1.common import jit as _jit

GROUP_RANKS = 4
HIDDEN = 6144
_CSRC = Path(__file__).resolve().parents[1] / "csrc"
# torch >= 2.14 headers require C++20
_CPP_FLAGS = ("-O3", "-std=c++20", "-fno-gnu-unique")
# IEEE division, square root and denormals except where the code requests approximate or
# flush-to-zero operations explicitly; FMA contraction allowed.
_CUDA_FLAGS = (
    "-O3",
    "-std=c++20",
    "-Xcompiler=-fno-gnu-unique",
    "--ftz=false",
    "--prec-div=true",
    "--prec-sqrt=true",
    "-gencode=arch=compute_100a,code=sm_100a",
    "-gencode=arch=compute_103a,code=sm_103a",
)
_LINK_FLAGS = ("-lcuda",)


@dataclass(frozen=True)
class KernelFamily:
    """One kind of MoE kernels: its csrc directory, source names and request-layout selection.

    `implicit_layout` kernels bind the layout without request counts (the one-request kernel binds the
    group holding the request in its workspace; the two-request kernel serves one request per group).
    """

    name: str
    title: str
    kernels: tuple
    sources: tuple
    implicit_layout: frozenset
    select_kernel: Callable
    fits: Callable

    def source_tree(self, kernel):
        """The csrc directory of one kernel."""
        if kernel not in self.kernels:
            raise ValueError(f"unknown {self.title} kernel {kernel!r}")
        return _CSRC / self.name / kernel


_modules = {}
_module_lock = threading.Lock()


@lru_cache(maxsize=1)
def _toolchain_identity():
    from torch.utils.cpp_extension import CUDA_HOME

    if CUDA_HOME is None:
        raise RuntimeError("the MoE kernels require a CUDA toolkit")
    compiler = Path(CUDA_HOME) / "bin" / "nvcc"
    host_compiler = shutil.which(os.environ.get("CXX", "c++"))
    if host_compiler is None:
        raise RuntimeError("the MoE kernels require a C++ compiler")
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


def _build_digest(tree, label, sources):
    """Invalidate the extension for every source, flag and toolchain change."""
    digest = hashlib.sha256()
    for value in (label, *_toolchain_identity(), *_CPP_FLAGS, *_CUDA_FLAGS, *_LINK_FLAGS, *sources):
        digest.update(value.encode() + b"\0")
    for path in sorted(p for p in tree.rglob("*") if p.is_file()):
        digest.update(path.relative_to(tree).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def _import_library(name, library, title):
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


def _load_or_build(tree, family, label, sources, digest, title):
    from inference.high_tps.msa_v1.common.jit import load_cuda_extension

    name = f"msa_v1_{family}_{label}_" + digest[:20]
    cache_directory = _jit.CACHE_BASE / family / label / digest
    library = cache_directory / (name + ".so")
    with _jit._cache_file_lock(name + ".compile"):
        if _jit._cached_variant_is_current(library, digest):
            return _import_library(name, library, title)
        if "ALLOW_JIT" not in os.environ:
            raise RuntimeError(
                f"JIT disabled and a current {title} extension {label} was not found: {library}. "
                "The cached binary is missing, invalid, or was built from different sources."
            )
        fingerprint = cache_directory / ".build_fingerprint"
        cache_directory.mkdir(parents=True, exist_ok=True)
        library.unlink(missing_ok=True)
        fingerprint.unlink(missing_ok=True)
        module = load_cuda_extension(
            name=name,
            sources=[str(tree / source) for source in sources],
            extra_include_paths=[str(tree)],
            extra_cflags=list(_CPP_FLAGS),
            extra_cuda_cflags=list(_CUDA_FLAGS),
            extra_ldflags=list(_LINK_FLAGS),
            build_directory=str(cache_directory),
            with_cuda=True,
            verbose=False,
        )
        if not _jit._shared_object_is_usable(library):
            raise RuntimeError(f"the {title} extension {label} build produced an invalid shared object")
        staged = cache_directory / f".build_fingerprint.{os.getpid()}.tmp"
        staged.write_text(digest + "\n")
        os.replace(staged, fingerprint)
        return module


def load_extension(tree, family, label, sources, title):
    """Load (building when ALLOW_JIT is set) the extension of one source tree."""
    digest = _build_digest(tree, label, sources)
    with _module_lock:
        if digest not in _modules:
            _modules[digest] = _load_or_build(tree, family, label, sources, digest, title)
        return _modules[digest]


def get_module(family, kernel):
    """The extension of one kernel of `family`."""
    return load_extension(family.source_tree(kernel), family.name, kernel, family.sources, family.title)


def _gather_errors(group, error):
    errors = [None] * dist.get_world_size(group)
    dist.all_gather_object(errors, error, group=group)
    return [item for item in errors if item]


def raise_on_every_rank(group, error, title):
    """Gather this rank's error message (None when it has none) and raise ValueError on every rank if any rank
    has one."""
    errors = [None] * dist.get_world_size(group)
    dist.all_gather_object(errors, error, group=group)
    failed = [f"rank {rank}: {item}" for rank, item in enumerate(errors) if item]
    if failed:
        raise ValueError(f"{title} preparation failed: " + "; ".join(failed[:4]))


class Workspace:
    """One kernel's IPC arena on every rank, shared only by sequential plans."""

    def __init__(self, context, kernel, *arguments):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("workspace creation is not allowed during capture")
        family = context.family
        self.title = family.title
        self.kernel = kernel
        self.implicit_layout = kernel in family.implicit_layout
        self.device = context.device
        self.group = context.group
        self.closed = False
        self.module = None
        self.native = None
        error = None
        try:
            self.module = get_module(family, kernel)
            self.native = self.module.Workspace(self.device.index, context.rank, *arguments)
        except Exception as exception:  # noqa: BLE001 - propagate the failure to every rank
            error = str(exception)
        if errors := _gather_errors(self.group, error):
            if self.native is not None:
                self.native.close()
            raise RuntimeError(f"{self.title} workspace creation failed ({kernel}): " + str(errors))
        peers = [None] * 8
        dist.all_gather_object(
            peers,
            (socket.gethostname(), self.native.device_uuid(), self.native.ipc_handle()),
            group=self.group,
        )
        if len({peer[0] for peer in peers}) != 1:
            raise ValueError(f"the {self.title} requires all eight ranks on one node")
        if len({peer[1] for peer in peers}) != 8:
            raise ValueError(f"the {self.title} requires eight distinct CUDA devices")
        try:
            self.native.connect([peer[2] for peer in peers])
        except Exception as exception:  # noqa: BLE001 - propagate the failure to every rank
            error = str(exception)
        if errors := _gather_errors(self.group, error):
            self.native.close_imports()
            dist.barrier(group=self.group)
            self.native.close()
            raise RuntimeError(f"{self.title} IPC connection failed ({kernel}): " + str(errors))

    def close(self):
        """Collectively close the peer mappings first, then free every owner arena."""
        if self.closed:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("workspace destruction is not allowed during capture")
        with torch.cuda.device(self.device):
            torch.cuda.synchronize()
            dist.barrier(group=self.group)
            error = None
            try:
                self.native.close_imports()
            except Exception as exception:  # noqa: BLE001 - propagate the failure to every rank
                error = str(exception)
            if errors := _gather_errors(self.group, error):
                raise RuntimeError(f"{self.title} IPC close failed ({self.kernel}): " + str(errors))
            dist.barrier(group=self.group)
            self.native.close()
        self.closed = True


def _weight_tensors(weights, fc2_alpha):
    return (
        weights.router_weight,
        weights.router_correction_bias,
        weights.shared_fc1_weight,
        weights.shared_fc1_weight_sf,
        weights.shared_fc2_weight,
        weights.shared_fc2_weight_sf,
        weights.routed_fc1_weight,
        weights.routed_fc1_weight_sf,
        weights.routed_fc2_weight,
        weights.routed_fc2_weight_sf,
        weights.routed_fc1_alpha,
        fc2_alpha,
    )


class NativePlan:
    """Bound tensors and immutable launch metadata of one kernel for one request layout.

    `extra` tensors follow the fifteen contract tensors (a kernel's optional inputs).
    """

    def __init__(self, workspace, requests, weights, fc2_alpha, hidden, residual, output, extra=()):
        self.workspace = workspace
        tensors = (hidden, residual, output, *_weight_tensors(weights, fc2_alpha), *extra)
        if workspace.implicit_layout:
            self.native = workspace.module.Plan(workspace.native, *tensors)
        else:
            self.native = workspace.module.Plan(workspace.native, requests[0], requests[1], *tensors)

    def run(self):
        if self.workspace.closed:
            raise RuntimeError(f"the {self.workspace.title} workspace is closed")
        self.native.run()


class Dp2Tp8Context:
    """Collectively created resources of sequential plans of any request layout (one kernel family).

    Ranks 4g..4g+3 of the eight-rank group form data-parallel group g. Each kernel's IPC workspace
    is created collectively by the first plan that uses it (the one-request kernel keeps one per
    group holding the request). Plans share one output buffer of 8 * max_group_requests rows (zeroed
    once); each call overwrites its group's leading rows. Call close on every rank after all uses
    and graphs have finished. A context must not be shared by concurrent streams: plans share its
    output and IPC workspaces only under serialized calls (every rank, the same order, one stream),
    the documented exception to the repository rule that plans do not share a writable workspace.
    """

    family = None
    max_group_requests = 32

    def __init__(self, *, group, group_id):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("context creation is not allowed during capture")
        if not isinstance(group_id, str) or not group_id:
            raise ValueError("group_id must be a non-empty string")
        if not dist.is_initialized() or dist.get_world_size(group) != 2 * GROUP_RANKS:
            raise ValueError("an initialized single-node eight-rank process group is required")
        self.group = group
        self.rank = dist.get_rank(group)
        self.data_parallel_group = self.rank // GROUP_RANKS
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.closed = False
        self._workspaces = {}
        identifiers = [None] * 8
        dist.all_gather_object(identifiers, group_id, group=group)
        if len(set(identifiers)) != 1:
            raise ValueError("all eight ranks must create the same context")
        # Zeroed once, so rows past a call's own stay finite when a caller reads them as padding.
        self.output = torch.zeros(
            (8 * self.max_group_requests, HIDDEN), dtype=torch.bfloat16, device=self.device
        )

    def workspace(self, kernel, *arguments):
        """The IPC workspace of `kernel` (created collectively on first use)."""
        key = (kernel, *arguments)
        if key not in self._workspaces:
            self._workspaces[key] = Workspace(self, kernel, *arguments)
        return self._workspaces[key]

    def close(self):
        if self.closed:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("context destruction is not allowed during capture")
        with torch.cuda.device(self.device):
            torch.cuda.synchronize()
            for workspace in self._workspaces.values():
                workspace.close()
            self._workspaces.clear()
            self.closed = True


class Dp2Tp8Runner:
    """Own one layer's immutable rank-local TP8 weights, shared by the plans of every request layout.

    Subclasses bind `family`, `weights_type`, `context_type` and `plan_type`.
    """

    family = None
    weights_type = None
    context_type = None
    plan_type = None

    @torch.no_grad()
    def __init__(self, *, weights, tp_context, routed_scaling_factor=2.0):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("runner creation is not allowed during capture")
        if not isinstance(weights, self.weights_type):
            raise TypeError(f"weights must be {self.weights_type.__name__}")
        if not isinstance(tp_context, self.context_type):
            raise TypeError(f"tp_context must be a {self.context_type.__name__} of the {self.family.title}")
        if not math.isfinite(routed_scaling_factor) or routed_scaling_factor <= 0:
            raise ValueError("routed_scaling_factor must be finite and positive")
        self.device = weights.validate()
        if tp_context.closed or self.device != tp_context.device:
            raise ValueError("weights require an open TP context on the same device")
        if self.device.index != torch.cuda.current_device():
            raise ValueError("select the weights' CUDA device before construction")
        if torch.cuda.get_device_capability(self.device) not in ((10, 0), (10, 3)):
            raise ValueError(f"the {self.family.title} requires SM100 or SM103")
        self.weights = weights
        self.tp_context = tp_context
        self.routed_scaling_factor = float(routed_scaling_factor)
        # The kernels apply one effective FC2 scale per expert.
        self.fc2_alpha = weights.routed_fc2_alpha * self.routed_scaling_factor

    def select_kernel(self, requests):
        """The kernel this runner uses for `requests` = (n_0, n_1)."""
        return self.family.select_kernel(*requests)

    def plan_inputs(self, kernel):
        """Optional tensors bound after the contract tensors of `kernel`'s plans."""
        return ()

    def prepare(self, *, q_len, requests, hidden, residual, kernel=None):
        """Collectively bind this rank's BF16 [8 n_g, 6144] rows of a call of `requests` = (n_0, n_1).

        Data-parallel group g holds n_g requests of eight tokens, request-major; its four ranks
        pass bitwise identical rows. A rank whose group holds no request (only in a call of one
        request) passes [0, 6144] tensors and receives an empty output. `kernel` overrides
        select_kernel's choice with another kernel whose capacity holds the layout. Every rank must
        prepare the same layouts in the same order.
        """
        title = self.family.title
        if q_len != 8:
            raise ValueError(f"the {title} supports only q_len=8")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("plan preparation is not allowed during capture")
        context = self.tp_context
        if context.closed:
            raise RuntimeError("the MoE context is closed")
        if self.device.index != torch.cuda.current_device():
            raise ValueError("select the weights' CUDA device before preparation")
        if not isinstance(requests, tuple) or len(requests) != 2:
            raise ValueError("requests must be a tuple (n_0, n_1)")
        chosen = self.select_kernel(requests)
        if kernel is None:
            kernel = chosen
        elif kernel not in self.family.kernels or not self.family.fits(kernel, *requests):
            raise ValueError(f"kernel {kernel!r} cannot serve the layout {requests}")
        layouts = [None] * 8
        dist.all_gather_object(layouts, (requests, kernel), group=context.group)
        if len(set(layouts)) != 1:
            raise ValueError("all eight ranks must prepare the same layout and kernel")
        rows = 8 * requests[context.data_parallel_group]
        error = None
        for tensor in (hidden, residual):
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.shape != (rows, HIDDEN)
                or tensor.dtype != torch.bfloat16
                or tensor.device != self.device
                or not tensor.is_contiguous()
                or tensor.requires_grad
                or tensor.data_ptr() % 16
            ):
                error = (
                    f"hidden and residual must be aligned contiguous BF16 [{rows}, {HIDDEN}] on "
                    "the weights' CUDA device, without gradients"
                )
        # Raise on every rank, so no rank is left waiting in the collective plan creation.
        raise_on_every_rank(context.group, error, title)
        return self.plan_type(self, kernel, requests, hidden, residual)


class Dp2Tp8Plan:
    """Sequential plan with stable input and output addresses.

    Warm up collectively before graph capture and keep the plan, its runner and its context alive
    until every graph using it is destroyed. `output` is this group's [8 n_g, 6144] rows of the
    context's shared output, overwritten by the next call of any plan of the context.
    """

    def __init__(self, runner, kernel, requests, hidden, residual):
        self.runner = runner
        self.kernel = kernel
        self.requests = requests
        self.hidden = hidden
        self.residual = residual
        self.tp_context = runner.tp_context
        self.output = self.tp_context.output[: hidden.shape[0]]
        if kernel == "b1":
            # The one-request kernel binds the group holding the request in its workspace.
            workspace = self.tp_context.workspace(kernel, 0 if requests[0] else 1)
        else:
            workspace = self.tp_context.workspace(kernel)
        self._native, error = None, None
        try:
            self._native = NativePlan(
                workspace,
                requests,
                runner.weights,
                runner.fc2_alpha,
                hidden,
                residual,
                self.output,
                runner.plan_inputs(kernel),
            )
        except Exception as exception:  # noqa: BLE001 - raise the failure on every rank
            error = f"{type(exception).__name__}: {exception}"
        raise_on_every_rank(self.tp_context.group, error, runner.family.title)

    @torch.no_grad()
    def run(self):
        """Enqueue the MoE call on the current stream; returns this group's output rows."""
        if self.tp_context.closed:
            raise RuntimeError("the MoE context is closed")
        if torch.cuda.current_device() != self.tp_context.device.index:
            raise RuntimeError("select the plan's CUDA device before execution")
        self._native.run()
        return self.output
