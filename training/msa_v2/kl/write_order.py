"""Build deterministic dKI writer ranks for SM100 sparse KL backward."""

from typing import Optional

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Uint32, const_expr

import cuda.bindings.driver as cuda

from msa_v2._common import utils


WRITER_RANK_NUM_WARPS = 8


class SparseKlBackwardWriterRankSm100:
    """Assign unordered, unique topK contributions exclusive per-block ranks."""

    def __init__(
        self,
        *,
        block_size: int = 16,
        topk_capacity: int = 128,
        num_warps: int = WRITER_RANK_NUM_WARPS,
        ignore_local_block: bool = False,
    ):
        if block_size != 16:
            raise ValueError("deterministic KL writer ranks require block_size=16")
        if num_warps <= 0 or num_warps > 32:
            raise ValueError("writer-rank num_warps must be in [1, 32]")
        self.block_size = block_size
        self.topk_capacity = topk_capacity
        self.num_warps = num_warps
        self.ignore_local_block = ignore_local_block
        self.query_word_size = 32

    @cute.jit
    def __call__(
        self,
        mTopKIdx: cute.Tensor,
        mTopKLength: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        mWriterRank: cute.Tensor,
        mDkiSemaphore: cute.Tensor,
        stream: cuda.CUstream = None,
    ):
        if const_expr(
            mTopKIdx.element_type != Int32
            or mTopKLength.element_type != Int32
            or mCuSeqlensQ.element_type != Int32
            or mCuSeqlensK.element_type != Int32
        ):
            raise TypeError("KL sparse metadata must be int32")
        if const_expr(
            mFragmentIndices is not None
            and mFragmentIndices.element_type != Int32
        ):
            raise TypeError("fragment indices must be int32")
        if const_expr(mWriterRank.element_type != Int32):
            raise TypeError("writer ranks must be int32")
        if const_expr(mDkiSemaphore.element_type != Int32):
            raise TypeError("dKI semaphore must be int32")

        grid = (
            mCuSeqlensQ.shape[0] - 1,
            1,
            1,
        )
        self.kernel(
            mTopKIdx,
            mTopKLength,
            mCuSeqlensQ,
            mCuSeqlensK,
            mFragmentIndices,
            mWriterRank,
            mDkiSemaphore,
        ).launch(
            grid=grid,
            block=(self.num_warps * self.query_word_size, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mTopKIdx: cute.Tensor,
        mTopKLength: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        mWriterRank: cute.Tensor,
        mDkiSemaphore: cute.Tensor,
    ):
        tidx = cute.arch.thread_idx()[0]
        lane_idx = cute.arch.lane_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        group_start, _, _ = cute.arch.block_idx()
        num_batch = Int32(mCuSeqlensQ.shape[0] - 1)
        root_idx = (
            group_start
            if const_expr(mFragmentIndices is None)
            else mFragmentIndices[group_start]
        )

        if root_idx == group_start:
            group_end = group_start + Int32(1)
            if const_expr(mFragmentIndices is not None):
                while (
                    group_end < num_batch
                    and mFragmentIndices[group_end] == group_start
                ):
                    group_end += Int32(1)

            k_start = mCuSeqlensK[group_start]
            group_k_len = mCuSeqlensK[group_end] - k_start
            fragment_idx = group_start
            while fragment_idx < group_end:
                q_start = mCuSeqlensQ[fragment_idx]
                q_end = mCuSeqlensQ[fragment_idx + Int32(1)]
                q_len = q_end - q_start
                k_len = mCuSeqlensK[fragment_idx + Int32(1)] - k_start
                q_word_count = cute.ceil_div(q_len, self.query_word_size)

                q_word_group_count = cute.ceil_div(q_word_count, self.num_warps)
                for q_word_group in cutlass.range(q_word_group_count, unroll=1):
                    q_word = q_word_group * Int32(self.num_warps) + warp_idx
                    q_local = q_word * Int32(self.query_word_size) + lane_idx
                    q_abs = q_start + q_local
                    topk_len = Int32(0)
                    q_logical = Int32(0)
                    if q_word < q_word_count and q_local < q_len:
                        topk_len = mTopKLength[0, q_abs]
                        q_logical = k_len - q_len + q_local
                        if const_expr(self.ignore_local_block):
                            # Must match the main kernel's KL set: a ranked
                            # entry that never writes would stall its block.
                            topk_len = utils.exclude_local_block(
                                mTopKIdx,
                                Int32(0),
                                q_abs,
                                topk_len,
                                q_logical,
                                self.block_size,
                            )

                    lane_bit = utils.shl_u32(Uint32(1), Uint32(lane_idx))
                    lower_mask = lane_bit - Uint32(1)

                    # Phase 1: publish this word group's KV membership.
                    self._collect_membership(
                        mTopKIdx,
                        mDkiSemaphore,
                        q_abs,
                        topk_len,
                        k_start,
                        k_len,
                        q_logical,
                        lane_bit,
                        warp_idx,
                    )
                    cute.arch.sync_threads()

                    # Phase 2: read the stable snapshot and store writer ranks.
                    self._store_writer_ranks(
                        mTopKIdx,
                        mWriterRank,
                        mDkiSemaphore,
                        q_abs,
                        topk_len,
                        k_start,
                        k_len,
                        q_logical,
                        lower_mask,
                        warp_idx,
                    )
                    cute.arch.sync_threads()

                    # Phase 3: advance each KV prefix exactly once.
                    self._advance_prefixes(
                        mTopKIdx,
                        mDkiSemaphore,
                        q_abs,
                        topk_len,
                        k_start,
                        k_len,
                        q_logical,
                        lower_mask,
                        warp_idx,
                    )
                    cute.arch.sync_threads()

                    # Phase 4: retire the snapshot for the next word group.
                    self._clear_membership(
                        mTopKIdx,
                        mDkiSemaphore,
                        q_abs,
                        topk_len,
                        k_start,
                        k_len,
                        q_logical,
                        warp_idx,
                    )
                    cute.arch.sync_threads()
                fragment_idx += Int32(1)

            num_blocks = cute.ceil_div(group_k_len, self.block_size)
            for block_idx in cutlass.range(
                tidx,
                num_blocks,
                self.num_warps * self.query_word_size,
                unroll=1,
            ):
                global_row = k_start + block_idx * Int32(self.block_size)
                for column in cutlass.range_constexpr(self.num_warps + 1):
                    mDkiSemaphore[global_row, column] = Int32(0)

    @cute.jit
    def _collect_membership(
        self,
        mTopKIdx: cute.Tensor,
        mDkiSemaphore: cute.Tensor,
        q_abs: Int32,
        topk_len: Int32,
        k_start: Int32,
        k_len: Int32,
        q_logical: Int32,
        lane_bit: Uint32,
        warp_idx: Int32,
    ) -> None:
        """Collect query membership for each KV block in this word group."""
        for entry in cutlass.range(Int32(self.topk_capacity), unroll=1):
            if entry < topk_len:
                kv_block = mTopKIdx[0, q_abs, entry]
                block_start = kv_block * Int32(self.block_size)
                if block_start < k_len and block_start <= q_logical:
                    global_row = k_start + block_start
                    bitmap_ptr = (
                        mDkiSemaphore[global_row, None].iterator
                        + warp_idx
                        + Int32(1)
                    )
                    cute.arch.atomic_or(
                        bitmap_ptr,
                        lane_bit,
                        sem="release",
                        scope="gpu",
                    )

    @cute.jit
    def _store_writer_ranks(
        self,
        mTopKIdx: cute.Tensor,
        mWriterRank: cute.Tensor,
        mDkiSemaphore: cute.Tensor,
        q_abs: Int32,
        topk_len: Int32,
        k_start: Int32,
        k_len: Int32,
        q_logical: Int32,
        lower_mask: Uint32,
        warp_idx: Int32,
    ) -> None:
        """Store exclusive ranks from the stable prefix and membership."""
        for entry in cutlass.range(Int32(self.topk_capacity), unroll=1):
            if entry < topk_len:
                kv_block = mTopKIdx[0, q_abs, entry]
                block_start = kv_block * Int32(self.block_size)
                writer_rank = Int32(-1)
                if block_start < k_len and block_start <= q_logical:
                    global_row = k_start + block_start
                    counter_ptr = mDkiSemaphore[global_row, None].iterator
                    prefix = cute.arch.atomic_add(
                        counter_ptr,
                        Int32(0),
                        sem="acquire",
                        scope="gpu",
                    )
                    prior_count = Int32(0)
                    for prior_warp in cutlass.range_constexpr(self.num_warps):
                        if Int32(prior_warp) < warp_idx:
                            prior_bitmap = Uint32(
                                cute.arch.atomic_add(
                                    counter_ptr
                                    + Int32(prior_warp)
                                    + Int32(1),
                                    Int32(0),
                                    sem="acquire",
                                    scope="gpu",
                                )
                            )
                            prior_count += Int32(
                                cute.arch.popc(prior_bitmap)
                            )
                    bitmap = Uint32(
                        cute.arch.atomic_add(
                            counter_ptr + warp_idx + Int32(1),
                            Int32(0),
                            sem="acquire",
                            scope="gpu",
                        )
                    )
                    writer_rank = (
                        prefix
                        + prior_count
                        + Int32(cute.arch.popc(bitmap & lower_mask))
                    )
                mWriterRank[0, q_abs, entry] = writer_rank

    @cute.jit
    def _advance_prefixes(
        self,
        mTopKIdx: cute.Tensor,
        mDkiSemaphore: cute.Tensor,
        q_abs: Int32,
        topk_len: Int32,
        k_start: Int32,
        k_len: Int32,
        q_logical: Int32,
        lower_mask: Uint32,
        warp_idx: Int32,
    ) -> None:
        """Advance each KV prefix once after every rank reader finishes."""
        for entry in cutlass.range(Int32(self.topk_capacity), unroll=1):
            if entry < topk_len:
                kv_block = mTopKIdx[0, q_abs, entry]
                block_start = kv_block * Int32(self.block_size)
                if block_start < k_len and block_start <= q_logical:
                    global_row = k_start + block_start
                    counter_ptr = mDkiSemaphore[global_row, None].iterator
                    prior_count = Int32(0)
                    contributor_count = Int32(0)
                    bitmap = Uint32(0)
                    for writer_warp in cutlass.range_constexpr(self.num_warps):
                        writer_bitmap = Uint32(
                            cute.arch.atomic_add(
                                counter_ptr
                                + Int32(writer_warp)
                                + Int32(1),
                                Int32(0),
                                sem="acquire",
                                scope="gpu",
                            )
                        )
                        contributor_count += Int32(
                            cute.arch.popc(writer_bitmap)
                        )
                        if Int32(writer_warp) < warp_idx:
                            prior_count += Int32(
                                cute.arch.popc(writer_bitmap)
                            )
                        if Int32(writer_warp) == warp_idx:
                            bitmap = writer_bitmap
                    if (
                        prior_count == Int32(0)
                        and (bitmap & lower_mask) == Uint32(0)
                    ):
                        cute.arch.atomic_add(
                            counter_ptr,
                            contributor_count,
                            sem="release",
                            scope="gpu",
                        )

    @cute.jit
    def _clear_membership(
        self,
        mTopKIdx: cute.Tensor,
        mDkiSemaphore: cute.Tensor,
        q_abs: Int32,
        topk_len: Int32,
        k_start: Int32,
        k_len: Int32,
        q_logical: Int32,
        warp_idx: Int32,
    ) -> None:
        """Clear membership after all prefix readers have retired."""
        for entry in cutlass.range(Int32(self.topk_capacity), unroll=1):
            if entry < topk_len:
                kv_block = mTopKIdx[0, q_abs, entry]
                block_start = kv_block * Int32(self.block_size)
                if block_start < k_len and block_start <= q_logical:
                    global_row = k_start + block_start
                    bitmap_ptr = (
                        mDkiSemaphore[global_row, None].iterator
                        + warp_idx
                        + Int32(1)
                    )
                    cute.arch.atomic_exch(
                        bitmap_ptr,
                        Int32(0),
                        sem="release",
                        scope="gpu",
                    )


__all__ = ["SparseKlBackwardWriterRankSm100", "WRITER_RANK_NUM_WARPS"]
