# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Tests for public CUDA and CUTLASS toolchain discovery."""

from importlib import import_module
from pathlib import Path

import pytest
import torch
from torch.utils import cpp_extension

from inference.msa_v1 import _build_utils


@pytest.fixture(autouse=True)
def _clear_discovery_caches():
    _build_utils.cuda_home.cache_clear()
    _build_utils.cuda_version.cache_clear()
    _build_utils.cutlass_root.cache_clear()
    yield
    _build_utils.cuda_home.cache_clear()
    _build_utils.cuda_version.cache_clear()
    _build_utils.cutlass_root.cache_clear()


def test_cuda_discovery_skips_non_runnable_toolkits(monkeypatch) -> None:
    invalid = Path("/tmp/non-runnable-cuda").resolve()
    fallback = Path("/usr/local/cuda").resolve()
    monkeypatch.setenv("CUDA_HOME", str(invalid))
    monkeypatch.delenv("CUDACXX", raising=False)
    monkeypatch.setattr(cpp_extension, "CUDA_HOME", str(invalid))
    monkeypatch.setattr(_build_utils.shutil, "which", lambda _: None)
    monkeypatch.setattr(
        _build_utils,
        "_nvcc_version",
        lambda root: (12, 9) if root == fallback else None,
    )

    assert _build_utils.cuda_home() == fallback
    assert _build_utils.cuda_version() == (12, 9)


def test_cutlass_discovery_uses_repository_submodule(monkeypatch) -> None:
    monkeypatch.setenv("CUTLASS_ROOT", "/tmp/missing-cutlass")
    monkeypatch.delenv("CUTLASS_PATH", raising=False)
    expected = Path(__file__).resolve().parents[3] / "third_party/cutlass"
    assert _build_utils.cutlass_root() == expected.resolve()


@pytest.mark.parametrize("version", [(13, 3), (13, 4)])
@pytest.mark.parametrize("module_name", [
    "inference.dequant.nvfp4_to_fp8.jit",
    "inference.msa_v1.attention.decode.q8kv4.jit",
    "inference.msa_v1.attention.prefill.q8kv4.jit",
    "inference.msa_v1.indexer.decode.q8kv4.jit",
    "inference.high_tps.msa_v1.deprecated.attention_composed_subgraph.cluster8.jit",
])
def test_cuda_jit_toolkit_floor(monkeypatch, module_name, version):
    module = import_module(module_name)
    monkeypatch.setattr(_build_utils, "cuda_version", lambda: version)
    monkeypatch.setattr(_build_utils, "cuda_home", lambda: Path("/opt/cuda"))
    module._cuda_version.cache_clear()
    try:
        if version == (13, 3):
            with pytest.raises(RuntimeError, match=r"requires CUDA Toolkit 13\.4.*reports 13\.3"):
                module._cuda_version()
        else:
            assert module._cuda_version() == version
    finally:
        module._cuda_version.cache_clear()


def test_topk_rejects_old_nvcc_before_build(monkeypatch):
    from inference.msa_v1.indexer._common.topk_select import build

    monkeypatch.setattr(_build_utils, "cuda_version", lambda: (13, 3))
    monkeypatch.setattr(_build_utils, "cuda_home", lambda: Path("/opt/cuda"))
    with pytest.raises(RuntimeError, match=r"requires CUDA Toolkit 13\.4"):
        build.load_extension.__wrapped__()


@pytest.mark.parametrize("minor", [3, 4])
def test_high_tps_v1_checks_pytorch_toolkit(tmp_path, monkeypatch, minor):
    from inference.high_tps.msa_v1.common.jit import load_cuda_extension

    compiler = tmp_path / "bin/nvcc"
    compiler.parent.mkdir()
    compiler.write_text(f"#!/bin/sh\necho 'Cuda compilation tools, release 13.{minor}'\n")
    compiler.chmod(0o755)
    monkeypatch.setattr(cpp_extension, "CUDA_HOME", str(tmp_path))
    monkeypatch.setattr(cpp_extension, "load", lambda *, name: name)
    if minor == 3:
        with pytest.raises(RuntimeError, match=r"requires CUDA Toolkit 13\.4"):
            load_cuda_extension(name="test")
    else:
        assert load_cuda_extension(name="test") == "test"


def test_tensor_device_overrides_offline_target(monkeypatch) -> None:
    requested_devices = []
    monkeypatch.setenv("MM_SPARSE_TARGET_ARCH", "100a")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda device=None: requested_devices.append(device) or (10, 3),
    )

    device = torch.device("cuda:7")
    assert _build_utils.target_arch(device) == "103a"
    assert requested_devices == [device]


def test_offline_target_uses_namespaced_environment(monkeypatch) -> None:
    monkeypatch.setenv("MM_SPARSE_TARGET_ARCH", "sm_100a")
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "10.3a")

    assert _build_utils.target_arch() == "100a"
    assert _build_utils.torch_cuda_arch("103a") == "10.3a"


def test_unsupported_tensor_device_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda device=None: (9, 0),
    )

    with pytest.raises(RuntimeError, match="supports only SM100a and SM103a"):
        _build_utils.target_arch(torch.device("cuda:0"))


def test_sm107_is_opt_in_and_builds_its_own_target() -> None:
    with pytest.raises(RuntimeError, match="supports only SM100a and SM103a"):
        _build_utils.torch_cuda_arch("107a")
    sm107 = ("100a", "103a", "107a")
    assert _build_utils.torch_cuda_arch("107a", supported_arches=sm107) == "10.7a"
    assert _build_utils.torch_cuda_arch("103a", supported_arches=sm107) == "10.3a"
