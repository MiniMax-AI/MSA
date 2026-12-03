"""NVFP4 quantization of the BF16 index Q (Q4KV4): the standalone kernel, which shares its PTX with the Q4KV4
score kernel, equals the oracle's replica of sglang's ``_quantize_nvfp4`` byte for byte."""

import pytest
import torch

from tests.inference.msa_v2.unified.caches import quantize_index_q_nvfp4


def _require_blackwell():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100-class CUDA device required")


def _quantize(q: torch.Tensor):
    import cutlass.cute as cute
    from cutlass import Int32, Int64

    from inference.msa_v2.indexer._runtime import as_dynamic_tensor
    from tests.inference.msa_v2.indexer.q4kv4.index_q_nvfp4_quant import IndexQNvfp4QuantSm100

    rows = q.shape[0]
    packed = torch.empty((rows, 16, 64), dtype=torch.uint8, device=q.device)
    scale = torch.empty((rows, 16, 8), dtype=torch.uint8, device=q.device)
    args = [as_dynamic_tensor(q.view(torch.uint8).view(rows, -1)), as_dynamic_tensor(packed.view(rows, -1)),
            as_dynamic_tensor(scale.view(rows, -1)), Int32(rows), Int64(q.stride(0) * 2)]
    fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    compiled = cute.compile(IndexQNvfp4QuantSm100(), *args, fake_stream, options="--enable-tvm-ffi")
    compiled(*args)
    torch.cuda.synchronize()
    return packed, scale.view(torch.float8_e4m3fn)


def _check(q: torch.Tensor):
    want_packed, want_scale = quantize_index_q_nvfp4(q)
    got_packed, got_scale = _quantize(q)
    assert torch.equal(got_scale.view(torch.uint8), want_scale.view(torch.uint8)), "scales differ"
    assert torch.equal(got_packed, want_packed), "codes differ"


@pytest.mark.parametrize("rows,seed", [(1, 0), (7, 1), (300, 2)])
def test_random_rows_match_sglang_bitwise(rows, seed):
    _require_blackwell()
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn((rows, 16, 128), generator=gen, device="cuda").to(torch.bfloat16)
    _check(q)


def test_edge_groups_match_sglang_bitwise():
    """All-zero groups, -0.0, groups whose scale rounds to zero, saturating peaks, wide dynamic range."""
    _require_blackwell()
    gen = torch.Generator(device="cuda").manual_seed(7)
    q = torch.randn((64, 16, 128), generator=gen, device="cuda")
    groups = q.view(64, 16, 8, 16)
    groups[0] = 0.0
    groups[1] = -0.0
    groups[2] *= 1e-6  # peak / 6 below the smallest E4M3 subnormal
    groups[3] *= 2e-3  # subnormal scales
    groups[4] *= 3000.0  # scale saturates at 448
    groups[5, :, :, 0] = 6.0 * 448.0
    groups[6] = groups[6].sign() * torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0] * 2, device="cuda")
    groups[7] *= torch.logspace(-8, 8, 16, device="cuda")
    _check(q.to(torch.bfloat16))


def test_row_stride():
    """Rows taken from a wider projection output (row stride larger than 4096 bytes)."""
    _require_blackwell()
    gen = torch.Generator(device="cuda").manual_seed(3)
    wide = torch.randn((33, 16 * 128 + 256), generator=gen, device="cuda").to(torch.bfloat16)
    q = wide[:, 128 : 128 + 16 * 128].view(33, 16, 128)
    want_packed, want_scale = quantize_index_q_nvfp4(q)
    import cutlass.cute as cute
    from cutlass import Int32, Int64

    from inference.msa_v2.indexer._runtime import as_dynamic_tensor
    from tests.inference.msa_v2.indexer.q4kv4.index_q_nvfp4_quant import IndexQNvfp4QuantSm100

    packed = torch.empty((33, 16, 64), dtype=torch.uint8, device="cuda")
    scale = torch.empty((33, 16, 8), dtype=torch.uint8, device="cuda")
    base = wide.view(torch.uint8)[:, 256:]
    args = [as_dynamic_tensor(base), as_dynamic_tensor(packed.view(33, -1)), as_dynamic_tensor(scale.view(33, -1)),
            Int32(33), Int64(wide.stride(0) * 2)]
    fake_stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    compiled = cute.compile(IndexQNvfp4QuantSm100(), *args, fake_stream, options="--enable-tvm-ffi")
    compiled(*args)
    torch.cuda.synchronize()
    assert torch.equal(scale, want_scale.view(torch.uint8)) and torch.equal(packed, want_packed)
