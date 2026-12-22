# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Architecture selection tests for the NVFP4 dequant JIT."""

from __future__ import annotations

import torch

from inference.dequant.nvfp4_to_fp8 import jit


def test_tensor_device_overrides_offline_build_arch(monkeypatch) -> None:
    device = torch.device("cuda:4")
    monkeypatch.setenv("MM_SPARSE_TARGET_ARCH", "100a")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda requested: (10, 3) if requested == device else (10, 0),
    )
    jit._target_arch.cache_clear()
    try:
        assert jit._target_arch(device) == "103a"
    finally:
        jit._target_arch.cache_clear()


def test_offline_precompile_uses_requested_arch(monkeypatch) -> None:
    monkeypatch.setenv("MM_SPARSE_TARGET_ARCH", "10.0a")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    jit._target_arch.cache_clear()
    try:
        assert jit._target_arch() == "100a"
    finally:
        jit._target_arch.cache_clear()


def test_only_sm107_builds_the_fp16_fallback(monkeypatch, tmp_path) -> None:
    builds = []
    monkeypatch.setattr(jit, "_cuda_version", lambda: (13, 5))
    monkeypatch.setattr(jit, "_source_digest", lambda: "0" * 16)
    monkeypatch.setattr(jit, "_cache_root", lambda: tmp_path)
    monkeypatch.setattr(jit, "_cuda_home", lambda: tmp_path)
    monkeypatch.setattr(jit, "cutlass_root", lambda: tmp_path)
    monkeypatch.setattr(
        jit.cpp_extension, "load", lambda **kwargs: builds.append(kwargs) or object()
    )
    for arch, fallback in (("100a", False), ("103a", False), ("107a", True)):
        jit.JitSpec(target_arch=arch).build_and_load()
        flags = builds[-1]["extra_cuda_cflags"]
        assert ("-DMINIMAX_DEQUANT_FORCE_FP16_FALLBACK" in flags) is fallback
        assert jit._compiled_backend_name(arch) == (
            "fp16_fallback" if fallback else "qmul4"
        )
