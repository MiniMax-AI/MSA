"""Refresh per-query request mapping and causal bounds on device."""

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda

from inference.msa_v2.attention._runtime import SPARSE_BLOCK_SIZE


class _RefreshRaggedRows:
    """Recompute per-row request and causal KV bounds from device ``cu_seqlens_q`` and ``seq_lens``."""

    def __init__(self) -> None:
        self.threads = 256

    @cute.jit
    def __call__(
        self,
        mCuSeqlensQ: cute.Tensor,
        mSeqLens: cute.Tensor,
        mRowRequest: cute.Tensor,
        mRowOffsetFromEnd: cute.Tensor,
        mRowKvLen: cute.Tensor,
        mRowLocalValid: cute.Tensor,
        mRowVisibleBlocks: cute.Tensor,
        batch: cutlass.Int32,
        num_rows: cutlass.Int32,
        stream: cuda.CUstream = None,
    ):
        grid_x = (num_rows + cutlass.Int32(self.threads - 1)) // cutlass.Int32(
            self.threads
        )
        if grid_x < cutlass.Int32(1):
            grid_x = cutlass.Int32(1)
        self.kernel(
            mCuSeqlensQ,
            mSeqLens,
            mRowRequest,
            mRowOffsetFromEnd,
            mRowKvLen,
            mRowLocalValid,
            mRowVisibleBlocks,
            batch,
            num_rows,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mCuSeqlensQ: cute.Tensor,
        mSeqLens: cute.Tensor,
        mRowRequest: cute.Tensor,
        mRowOffsetFromEnd: cute.Tensor,
        mRowKvLen: cute.Tensor,
        mRowLocalValid: cute.Tensor,
        mRowVisibleBlocks: cute.Tensor,
        batch: cutlass.Int32,
        num_rows: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        row = bid * cutlass.Int32(self.threads) + tid
        if row < num_rows:
            total_live = mCuSeqlensQ[batch]
            if row < total_live:
                first = cutlass.Int32(0)
                last = batch
                while last - first > cutlass.Int32(1):
                    mid = (first + last) // cutlass.Int32(2)
                    if mCuSeqlensQ[mid] <= row:
                        first = mid
                    else:
                        last = mid
                q_end = mCuSeqlensQ[first + cutlass.Int32(1)]
                offset = q_end - cutlass.Int32(1) - row
                kv_len = mSeqLens[first] - offset
                pos = kv_len - cutlass.Int32(1)
                mRowRequest[row] = first
                mRowOffsetFromEnd[row] = offset
                mRowKvLen[row] = kv_len
                mRowLocalValid[row] = pos % cutlass.Int32(
                    SPARSE_BLOCK_SIZE
                ) + cutlass.Int32(1)
                mRowVisibleBlocks[row] = pos // cutlass.Int32(
                    SPARSE_BLOCK_SIZE
                ) + cutlass.Int32(1)
            else:
                mRowRequest[row] = cutlass.Int32(0)
                mRowOffsetFromEnd[row] = cutlass.Int32(0)
                mRowKvLen[row] = cutlass.Int32(1)
                mRowLocalValid[row] = cutlass.Int32(1)
                mRowVisibleBlocks[row] = cutlass.Int32(0)
