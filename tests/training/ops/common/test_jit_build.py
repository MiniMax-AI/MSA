"""Architecture selection, argument validation and cache reuse of the shared C++/CUDA JIT."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

from ops.common import jit, locality

REPO_ROOT = Path(__file__).resolve().parents[4]
OTHER_ARCH = {"100a": "103a", "103a": "100a"}


def _child_environment(**overrides: str) -> dict[str, str]:
    environment = dict(os.environ)
    environment.pop(jit.MM_SPARSE_TARGET_ARCH, None)
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT / "training"), str(REPO_ROOT), environment.get("PYTHONPATH", "")]
    )
    environment.update(overrides)
    return environment


def _locality_spec(arch: str):
    return jit._BuildSpec.create(
        "locality", arch, locality._CSRC, locality._SOURCES, locality._INCLUDE_DIRS, (), ()
    )


def test_tensor_device_overrides_offline_build_arch(monkeypatch) -> None:
    device = torch.device("cuda:3")
    monkeypatch.setenv(jit.MM_SPARSE_TARGET_ARCH, "100a")
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda requested=None: (10, 3) if requested == device else (10, 0)
    )
    assert jit.target_arch(device) == "103a"
    assert jit.target_arch(3) == "103a"
    assert jit.target_arch("cuda:3") == "103a"


def test_offline_build_uses_requested_arch(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv(jit.MM_SPARSE_TARGET_ARCH, "10.0a")
    assert jit.target_arch() == "100a"
    monkeypatch.setenv(jit.MM_SPARSE_TARGET_ARCH, "sm_103")
    assert jit.target_arch() == "103a"
    monkeypatch.delenv(jit.MM_SPARSE_TARGET_ARCH)
    assert jit.target_arch() == "103a"


def test_rejects_unsupported_architectures(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda requested=None: (9, 0))
    with pytest.raises(RuntimeError, match="supports only"):
        jit.target_arch(torch.device("cuda:0"))
    monkeypatch.setenv(jit.MM_SPARSE_TARGET_ARCH, "120a")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="supports only"):
        jit.target_arch()
    with pytest.raises(RuntimeError, match="CUDA device"):
        jit.target_arch(torch.device("cpu"))


def test_rejects_invalid_build_arguments(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv(jit.MM_SPARSE_TARGET_ARCH, "103a")
    csrc = tmp_path / "csrc"
    (csrc / "src").mkdir(parents=True)
    (csrc / "src/unit.cu").write_text("// unit\n")
    outside = tmp_path / "outside.cu"
    outside.write_text("// outside\n")
    cases = (
        (dict(name="Bad-Name", sources=["src/unit.cu"]), "name"),
        (dict(name="ops_invalid", sources=[]), "sources"),
        (dict(name="ops_invalid", sources="src/unit.cu"), "sources"),
        (dict(name="ops_invalid", sources=["src/missing.cu"]), "inside"),
        (dict(name="ops_invalid", sources=[outside]), "inside"),
        (dict(name="ops_invalid", sources=["../outside.cu"]), "inside"),
        (dict(name="ops_invalid", sources=["src/unit.cu"], include_dirs=["missing"]), "include"),
        (dict(name="ops_invalid", sources=["src/unit.cu"], extra_cuda_cflags="-O3"), "extra_cuda_cflags"),
        (dict(name="ops_invalid", sources=["src/unit.cu"], extra_ldflags=[1]), "extra_ldflags"),
    )
    for arguments, message in cases:
        with pytest.raises(ValueError, match=message):
            jit.load_extension(csrc=csrc, **arguments)
    with pytest.raises(ValueError, match="csrc"):
        jit.load_extension(name="ops_invalid", csrc=tmp_path / "missing", sources=["src/unit.cu"])


def test_build_directory_is_keyed_by_arch_toolchain_and_sources(tmp_path) -> None:
    try:
        jit._cuda_version()
    except RuntimeError as error:
        pytest.skip(f"a CUDA Toolkit 13.4+ is required: {error}")
    spec = _locality_spec("103a")
    directory = spec.build_directory()
    assert directory == _locality_spec("103a").build_directory()
    assert directory.parent == jit._cache_root() / "locality"
    major, minor = jit._cuda_version()
    assert directory.name.startswith(f"locality_103a_cuda{major}{minor}_")
    assert _locality_spec("100a").build_directory() != directory
    flagged = jit._BuildSpec.create(
        "locality", "103a", locality._CSRC, locality._SOURCES, locality._INCLUDE_DIRS, ("-lineinfo",), ()
    )
    assert flagged.build_directory() != directory

    csrc = tmp_path / "csrc"
    (csrc / "src").mkdir(parents=True)
    unit = csrc / "src/unit.cu"
    unit.write_text("// first\n")
    first = jit._BuildSpec.create("unit", "103a", csrc, ["src/unit.cu"], (), (), ()).build_directory()
    unit.write_text("// second\n")
    second = jit._BuildSpec.create("unit", "103a", csrc, ["src/unit.cu"], (), (), ()).build_directory()
    assert first != second


@pytest.mark.gpu
def test_extension_is_built_once_and_reused(cuda_device, monkeypatch) -> None:
    from torch.utils import cpp_extension

    arch = jit.target_arch(cuda_device)
    extension = jit.load_extension(
        name="locality",
        csrc=locality._CSRC,
        sources=locality._SOURCES,
        include_dirs=locality._INCLUDE_DIRS,
        device=cuda_device,
    )
    directory = _locality_spec(arch).build_directory()
    assert Path(extension.__file__).parent == directory

    calls = []
    original = cpp_extension.load
    monkeypatch.setattr(cpp_extension, "load", lambda *args, **kwargs: calls.append(1) or original(*args, **kwargs))
    # The tensor device decides the architecture even when the offline override names the other one.
    monkeypatch.setenv(jit.MM_SPARSE_TARGET_ARCH, OTHER_ARCH[arch])
    again = jit.load_extension(
        name="locality",
        csrc=locality._CSRC,
        sources=locality._SOURCES,
        include_dirs=locality._INCLUDE_DIRS,
        device=cuda_device,
    )
    assert again is extension
    assert not calls

    # A new process loads the persistent artifact without rebuilding it.
    shared_object = Path(extension.__file__)
    modified = shared_object.stat().st_mtime_ns
    environment = _child_environment()
    probe = (
        "import torch; from ops.common import locality; "
        f"locality.domain_count({cuda_device.index}); "
        "print(next(iter(locality._extensions.values())).__file__)"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe], env=environment, capture_output=True, text=True, timeout=300, check=True
    )
    assert Path(result.stdout.strip().splitlines()[-1]) == shared_object
    assert shared_object.stat().st_mtime_ns == modified


@pytest.mark.gpu
def test_concurrent_processes_build_the_extension_once(cuda_device, tmp_path, ops_suite) -> None:
    """Processes that load the same extension at once (no torch.distributed) share one build: the build directory's
    lock lets one process compile while the others wait and load its result."""
    if ops_suite != "full":
        pytest.skip("compiles the extension from scratch; runs in the full suite")
    cache = tmp_path / "torch_extensions"
    environment = _child_environment(TORCH_EXTENSIONS_DIR=str(cache))
    probe = (
        "import json, torch; from ops.common import locality; "
        f"count = locality.domain_count({cuda_device.index}); "
        "print(json.dumps({'count': count, 'module': next(iter(locality._extensions.values())).__file__}))"
    )
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", probe], env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        for _ in range(3)
    ]
    results = []
    for process in processes:
        stdout, stderr = process.communicate(timeout=900)
        assert process.returncode == 0, stderr[-4000:]
        results.append(json.loads(stdout.strip().splitlines()[-1]))
    modules = {Path(result["module"]) for result in results}
    assert len(modules) == 1
    assert len({result["count"] for result in results}) == 1
    (module,) = modules
    assert module.is_file() and module.parent.parent == cache / "minimax_msa" / "ops" / "locality"
    assert not (module.parent / "lock").exists()
    log = (module.parent / ".ninja_log").read_text().splitlines()
    outputs = Counter(line.split("\t")[3] for line in log if line and not line.startswith("#"))
    assert outputs and max(outputs.values()) == 1, outputs
