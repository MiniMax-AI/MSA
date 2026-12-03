"""Exhaustive finite-scale regression for packed FP4-to-FP8 dequantization."""

import logging
import time

import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass import Int32, Uint8
from cutlass.cute.runtime import from_dlpack
from inference.msa_v2.attention.q8kv4.gqa128.decode import _dequant_group32_store
from tests.inference.msa_v2.attention.q8kv4.gqa128.utils import timed_run

pytestmark = pytest.mark.gpu


class _DequantizeGroups:
    def __init__(self, mixed):
        self.mixed = mixed

    @cute.jit
    def __call__(self, mOut: cute.Tensor, stream):
        self.kernel(mOut).launch(grid=(32, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, mOut: cute.Tensor):
        t = cute.arch.thread_idx()[0]
        b = cute.arch.block_idx()[0]
        row = b * 128 + t
        smem = cutlass.utils.SmemAllocator()
        s = smem.allocate_tensor(Uint8, cute.make_layout((4096,)), byte_alignment=128)
        base = (s.iterator + t * 32).toint().to(Int32)
        code = Int32(row & 15)
        scale = Int32(row >> 4)
        word0 = Int32(0)
        word1 = Int32(0)
        for i in cutlass.range_constexpr(8):
            word0 = word0 | (
                ((code + Int32(i if self.mixed else 0)) & Int32(15)) << Int32(i * 4)
            )
            word1 = word1 | (
                ((code + Int32(i + 8 if self.mixed else 0)) & Int32(15)) << Int32(i * 4)
            )
        # Adjacent groups use different scales; test both pair positions.
        scales = (
            scale
            | ((scale ^ Int32(0x55)) << 8)
            | ((scale ^ Int32(0xAA)) << 16)
            | ((scale ^ Int32(0xFF)) << 24)
        )
        _dequant_group32_store(
            base, word0, word1, word0, word1, scales, scale_high_half=False
        )
        cute.arch.sync_threads()
        for j in cutlass.range_constexpr(32):
            mOut[row, j] = s[t * 32 + j]
        _dequant_group32_store(
            base, word0, word1, word0, word1, scales, scale_high_half=True
        )
        cute.arch.sync_threads()
        for j in cutlass.range_constexpr(32):
            mOut[row, 32 + j] = s[t * 32 + j]


@pytest.mark.parametrize("mixed", [False, True], ids=["uniform", "mixed_nibbles"])
def test_dequantize_packed_groups(mixed):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("SM100 or SM103 is required")
    out = torch.empty((4096, 64), device="cuda", dtype=torch.uint8)
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    major, minor = torch.cuda.get_device_capability()
    start = time.perf_counter()
    fn = cute.compile(
        _DequantizeGroups(mixed),
        from_dlpack(out, assumed_align=128),
        stream,
        options=f"--enable-tvm-ffi --gpu-arch=sm_{major}{minor}a",
    )
    logging.getLogger(__name__).info("Compiled in %.3fs", time.perf_counter() - start)
    with timed_run():
        fn(out)
    lut = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device="cuda",
        dtype=torch.float16,
    )
    rows = torch.arange(4096, device="cuda")
    codes = (rows & 15)[:, None]
    offsets = (
        torch.arange(32, device="cuda")
        if mixed
        else torch.zeros(32, device="cuda", dtype=torch.int64)
    )
    values = lut[(codes + offsets) & 15].repeat(1, 2)
    scale = rows >> 4
    scale_bytes = torch.stack(
        [scale, scale ^ 0x55, scale ^ 0xAA, scale ^ 0xFF], dim=1
    ).to(torch.uint8)
    scales = scale_bytes.view(torch.float8_e4m3fn).half()
    expected = (values * scales.repeat_interleave(16, dim=1)).clamp(-448, 448)
    expected = expected.to(torch.float8_e4m3fn).view(torch.uint8)
    # All 16 FP4 codes x all 254 finite E4M3 scales, in both scale-pair positions.
    finite = torch.isfinite(scales).repeat_interleave(16, dim=1)
    assert int(finite.sum()) == 260096
    torch.testing.assert_close(out[finite], expected[finite], atol=0, rtol=0)
