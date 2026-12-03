"""Device mask coverage for empty, partial, and full reordered KV tiles."""

import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass import Int32, Int64
from cutlass.cute.runtime import from_dlpack

from inference.msa_v2.attention.q8kv4.gqa128.decode import (
    SparseAttentionDecodeTp1Q8Kv4FusedSm100,
)
from tests.inference.msa_v2.attention.q8kv4.gqa128.utils import timed_run

pytestmark = pytest.mark.gpu


class _LocalScoreMasks:
    def __init__(self):
        self.attention = SparseAttentionDecodeTp1Q8Kv4FusedSm100(head_dim=256)

    @cute.jit
    def __call__(self, out: cute.Tensor, stream):
        self.kernel(out).launch(grid=(138, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, out: cute.Tensor):
        row = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        if row < 129 * 17 * 8:
            rank = row % 8
            local_valid = (row // 8) % 17
            topk_length = row // (8 * 17)
            masks = self.attention._local_score_mask(
                Int32(topk_length), Int32(local_valid), Int32(rank)
            )
            for chunk in cutlass.range_constexpr(4):
                out[row, chunk] = Int64(masks[chunk])


def test_reordered_local_score_masks():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("SM100 or SM103 is required")
    out = torch.empty((129 * 17 * 8, 4), dtype=torch.int64, device="cuda")
    major, minor = torch.cuda.get_device_capability()
    fn = cute.compile(
        _LocalScoreMasks(),
        from_dlpack(out, assumed_align=16),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options=f"--enable-tvm-ffi --gpu-arch=sm_{major}{minor}a",
    )
    with timed_run():
        fn(out)

    # Independently enumerate token visibility in the final source tile,
    # which rank zero processes first. Other split ranks are unmasked.
    expected = []
    for length in range(129):
        source_first_block = max(0, (length + 7) // 8 - 1) * 8
        for local_valid in range(17):
            words = [0, 0, 0, 0]
            for token in range(128):
                block = source_first_block + token // 16
                visible = block < length - 1 or (
                    block == length - 1 and token % 16 < local_valid
                )
                if visible:
                    words[token // 32] |= 1 << (token % 32)
            for rank in range(8):
                expected.append(words if rank == 0 else [0xFFFFFFFF] * 4)
    assert torch.equal(out.cpu(), torch.tensor(expected, dtype=torch.int64))
