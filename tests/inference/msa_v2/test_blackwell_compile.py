"""Compile affected kernels for both Blackwell targets without executing them."""

from __future__ import annotations

import importlib
import logging
import time

import cutlass
import cutlass.cute as cute  # noqa: PLR0402
import pytest
import torch
from packaging.version import Version

logger = logging.getLogger(__name__)
pytestmark = pytest.mark.gpu


from tests.inference.test_blackwell_compile import _compile_factory_for_arch


@pytest.mark.parametrize("capability", ((10, 0), (10, 3)))
@pytest.mark.parametrize(
    "variant", (1, 2, 18, 20, 52, 1024 + 148, 1024 + 152, 2048 + 152)
)
def test_tp1_decode_compiles_for_blackwell(
    monkeypatch: pytest.MonkeyPatch,
    capability: tuple[int, int],
    variant: int,
) -> None:
    from inference.msa_v2.attention.q8kv8.gqa128 import interface

    assert Version(cutlass.__version__) >= Version("4.8.1")
    arch = f"sm_{capability[0]}{capability[1]}a"
    original_compile = cute.compile
    kernels = []

    def compile_target(kernel, *args, options):
        assert kernel.use_tmem_load_reduce == (capability == (10, 3))
        started_at = time.perf_counter()
        result = original_compile(kernel, *args, options=f"{options} --gpu-arch={arch}")
        logger.info(
            "%s variant=%d compiled in %.3fs",
            arch,
            variant,
            time.perf_counter() - started_at,
        )
        kernels.append(result)
        return result

    monkeypatch.setattr(
        interface.torch.cuda, "get_device_capability", lambda _device: capability
    )
    monkeypatch.setattr(interface, "compile_or_load", lambda _key, fn, **_kwargs: fn())
    monkeypatch.setattr(cute, "compile", compile_target)
    interface._TP1_DECODE_COMPILE_CACHE.clear()
    try:
        interface._compile_tp1_decode(
            torch.device("cuda:0"), interface._Tp1DecodeVariant(variant)
        )
    finally:
        interface._TP1_DECODE_COMPILE_CACHE.clear()
    assert len(kernels) == 1


@pytest.mark.parametrize("capability", ((10, 0), (10, 3)))
def test_tp1_paged_prefill_compiles_for_blackwell(monkeypatch, capability):
    """The paged prefill (per-row metadata) translates TopK in the kernel."""

    from inference.msa_v2.attention.q8kv8.gqa128 import interface

    _compile_factory_for_arch(
        monkeypatch,
        interface,
        capability,
        interface._PREFILL_COMPILE_CACHE,
        lambda: interface._compile_prefill(
            torch.device("cuda:0"),
            return_lse=False,
            single_sequence_direct_map=False,
            paged_kv=True,
        ),
    )


@pytest.mark.parametrize("capability", ((10, 0), (10, 3)))
@pytest.mark.parametrize(
    ("training", "nonlocal_lse"), ((False, False), (True, False), (True, True))
)
@pytest.mark.parametrize("direct_map", (False, True))
def test_fp8_prefill_compiles_for_blackwell(
    monkeypatch, capability, training, nonlocal_lse, direct_map
):
    module = importlib.import_module(
        "msa_v2.attention.interface"
        if training
        else "inference.msa_v2.attention.q8kv8.gqa128.interface"
    )
    q = torch.empty((8, 128, 256), dtype=torch.float8_e4m3fn)
    out = torch.empty((8, 128, 192), dtype=torch.bfloat16)
    lse = torch.empty((8, 128), dtype=torch.float32)
    if training:
        cache = module._FP8_FWD_COMPILE_CACHE

        def invoke():
            return module._compile_sparse_attn_fp8_fwd(
                q=q,
                kv=torch.empty((256, 1, 256), dtype=q.dtype),
                topK_indices=torch.empty((1, 8, 128), dtype=torch.int32),
                topK_length=torch.empty((1, 8), dtype=torch.int32),
                sparse_block_size=16,
                fragment_indices=None
                if direct_map
                else torch.empty((2,), dtype=torch.int32),
                out=out,
                lse=lse,
                single_sequence_direct_map=direct_map,
                nonlocal_lse=torch.empty_like(lse) if nonlocal_lse else None,
            )
    else:
        cache = module._PREFILL_COMPILE_CACHE

        def invoke():
            return module._compile_prefill(
                q.device, return_lse=True, single_sequence_direct_map=direct_map
            )

    _compile_factory_for_arch(monkeypatch, module, capability, cache, invoke)
