"""Compact populated KV slots into attention TopK indices."""

import cutlass
from cutlass import Int32
import cutlass.cute as cute
import cuda.bindings.driver as cuda

from inference.msa_v2.common.scan import _warp_scan_inclusive_s32
from inference.msa_v2.attention._runtime import SPARSE_BLOCK_SIZE, TOPK_CAPACITY


class _PackRowSlotTopk:
    """Compact per-row slot block tags into dense slot TopK indices and lengths.

    One warp (32 lanes x 4 columns) processes one query row of 128 packed KV
    block slots. Non-negative slot tags mark active slots; when ``has_seq_lens``
    is nonzero, the slot matching ``(row_seq_lens[r] - 1) >> 4`` is placed last
    as the causal frontier block and ``mLocalValidOut[r]`` receives the live
    token count ``((row_seq_lens[r] - 1) & 15) + 1`` of that frontier block.
    """

    def __init__(self, *, use_pdl: bool = True) -> None:
        self.warps_per_cta = 4
        self.threads = self.warps_per_cta * 32
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        mSlotIds: cute.Tensor,
        mRowSeqLens: cute.Tensor,
        mTopkOut: cute.Tensor,
        mLengthsOut: cute.Tensor,
        mLocalValidOut: cute.Tensor,
        rows: Int32,
        row_stride: Int32,
        has_seq_lens: Int32,
        stream: cuda.CUstream = None,
    ):
        grid_x = (rows + Int32(self.warps_per_cta - 1)) // Int32(self.warps_per_cta)
        if grid_x < Int32(1):
            grid_x = Int32(1)
        self.kernel(
            mSlotIds,
            mRowSeqLens,
            mTopkOut,
            mLengthsOut,
            mLocalValidOut,
            rows,
            row_stride,
            has_seq_lens,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mSlotIds: cute.Tensor,
        mRowSeqLens: cute.Tensor,
        mTopkOut: cute.Tensor,
        mLengthsOut: cute.Tensor,
        mLocalValidOut: cute.Tensor,
        rows: Int32,
        row_stride: Int32,
        has_seq_lens: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = tidx // Int32(32)
        lane = tidx % Int32(32)
        row = bidx * Int32(self.warps_per_cta) + warp

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        rIds = cute.make_rmem_tensor((4,), Int32)
        rIds.fill(Int32(-1))
        last_blk = Int32(-2)
        local_valid = Int32(1)
        if row < rows:
            base = row * row_stride + lane * Int32(4)
            for j in cutlass.range_constexpr(4):
                rIds[j] = mSlotIds[base + Int32(j)]
            if has_seq_lens != Int32(0):
                seq_len = mRowSeqLens[row]
                if seq_len > Int32(0):
                    pos = seq_len - Int32(1)
                    last_blk = pos >> Int32(4)
                    local_valid = (pos & Int32(SPARSE_BLOCK_SIZE - 1)) + Int32(1)

        if row < rows:
            local_last = Int32(TOPK_CAPACITY)
            for j in cutlass.range_constexpr(4):
                col = lane * Int32(4) + Int32(j)
                blk = rIds[j]
                if (blk >= Int32(0)) & (blk == last_blk) & (col < local_last):
                    local_last = col
            last_col = local_last
            for step in cutlass.range_constexpr(5):
                other = cute.arch.shuffle_sync_bfly(last_col, offset=1 << step)
                if other < last_col:
                    last_col = other

            rEarly = cute.make_rmem_tensor((4,), Int32)
            lane_count = Int32(0)
            for j in cutlass.range_constexpr(4):
                col = lane * Int32(4) + Int32(j)
                is_early = (
                    Int32(1) if (rIds[j] >= Int32(0)) & (col != last_col) else Int32(0)
                )
                rEarly[j] = is_early
                lane_count = lane_count + is_early

            lane_incl = _warp_scan_inclusive_s32(lane_count, lane)
            lane_excl = lane_incl - lane_count
            n_early = cute.arch.shuffle_sync(lane_incl, offset=Int32(31))
            has_last = Int32(1) if last_col < Int32(TOPK_CAPACITY) else Int32(0)
            total_valid = n_early + has_last

            out_base = row * Int32(TOPK_CAPACITY)
            pos = lane_excl
            for j in cutlass.range_constexpr(4):
                col = lane * Int32(4) + Int32(j)
                if rEarly[j] != Int32(0):
                    mTopkOut[out_base + pos] = col
                    pos = pos + Int32(1)
                elif col == last_col:
                    mTopkOut[out_base + n_early] = col
            for j in cutlass.range_constexpr(4):
                col = lane * Int32(4) + Int32(j)
                if col >= total_valid:
                    mTopkOut[out_base + col] = Int32(-1)
            if lane == Int32(0):
                mLengthsOut[row] = total_valid
                if has_seq_lens != Int32(0):
                    mLocalValidOut[row] = local_valid
