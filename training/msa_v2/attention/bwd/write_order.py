"""Build deterministic dKV writer ranks for SM100 GQA128 backward."""

from typing import Optional

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32, Uint64, const_expr

import cuda.bindings.driver as cuda


class SparseAttentionBackwardWriteOrderSm100:
    """Build packed contributor bitmaps and exclusive writer prefixes."""

    def __init__(
        self,
        *,
        sparse_block_size: int,
        is_causal: bool = True,
    ):
        if sparse_block_size not in (16, 32, 64, 128):
            raise ValueError("sparse_block_size must be one of {16, 32, 64, 128}")
        self.sparse_block_size = sparse_block_size
        self.is_causal = is_causal
        self.query_word_size = 32
        self.sync_unit_size = 16
        self.kv_group_size = 256
        self.sync_units_per_group = self.kv_group_size // self.sync_unit_size
        self.sparse_blocks_per_group = self.kv_group_size // self.sparse_block_size
        self.sync_units_per_sparse_block = self.sparse_block_size // self.sync_unit_size

    @cute.jit
    def __call__(
        self,
        mQ2KIndices: cute.Tensor,
        mTopkLength: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        mWriteOrder: cute.Tensor,
        max_seqlen_k: Int32,
        stream: cuda.CUstream = None,
    ):
        if const_expr(mQ2KIndices.element_type != Int32):
            raise TypeError("q2k indices must be int32")
        if const_expr(mTopkLength.element_type != Int32):
            raise TypeError("topk lengths must be int32")
        if const_expr(mCuSeqlensQ.element_type != Int32 or mCuSeqlensK.element_type != Int32):
            raise TypeError("cu_seqlens must be int32")
        if const_expr(
            mFragmentIndices is not None
            and mFragmentIndices.element_type != Int32
        ):
            raise TypeError("fragment indices must be int32")
        if const_expr(mWriteOrder.element_type != Int64):
            raise TypeError("write-order metadata must be int64")

        grid = (
            cute.ceil_div(max_seqlen_k, self.kv_group_size),
            mQ2KIndices.shape[0],
            mCuSeqlensQ.shape[0] - 1,
        )
        self.kernel(
            mQ2KIndices,
            mTopkLength,
            mCuSeqlensQ,
            mCuSeqlensK,
            mFragmentIndices,
            mWriteOrder,
        ).launch(
            grid=grid,
            block=(self.query_word_size, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mQ2KIndices: cute.Tensor,
        mTopkLength: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        mWriteOrder: cute.Tensor,
    ):
        lane_idx = cute.arch.lane_idx()
        kv_group, head_idx, group_start = cute.arch.block_idx()
        num_batch = Int32(mCuSeqlensQ.shape[0] - 1)
        root_idx = (
            group_start
            if const_expr(mFragmentIndices is None)
            else mFragmentIndices[group_start]
        )

        first_sparse_block = kv_group * Int32(self.sparse_blocks_per_group)
        sparse_block_end = first_sparse_block + Int32(self.sparse_blocks_per_group)
        num_sync_units = Int32(mWriteOrder.shape[1])

        # Only the first logical fragment of a shared-K group builds metadata.
        # Keeping one CTA alive across the whole contiguous group makes writer
        # ranks increase by global Q index across every fragment sharing K.
        if root_idx == group_start:
            group_end = group_start + Int32(1)
            if const_expr(mFragmentIndices is not None):
                while (
                    group_end < num_batch
                    and mFragmentIndices[group_end] == group_start
                ):
                    group_end += Int32(1)

            k_start = mCuSeqlensK[group_start]
            first_sync_unit = kv_group * Int32(self.sync_units_per_group)

            # Lanes 0-15 each carry the exclusive prefix for one 16-token unit.
            prefix = Int32(0)
            fragment_idx = group_start
            while fragment_idx < group_end:
                q_start = mCuSeqlensQ[fragment_idx]
                q_end = mCuSeqlensQ[fragment_idx + Int32(1)]
                q_len = q_end - q_start
                k_len = mCuSeqlensK[fragment_idx + Int32(1)] - k_start
                q_word_count = (
                    q_len + Int32(self.query_word_size - 1)
                ) // Int32(self.query_word_size)
                q_word_base = (
                    q_start
                    + Int32(self.query_word_size - 1) * fragment_idx
                ) // Int32(self.query_word_size)

                for q_word in cutlass.range(q_word_count, unroll=1):
                    q_local = q_word * Int32(self.query_word_size) + lane_idx
                    q_abs = q_start + q_local
                    membership = Uint32(0)

                    if q_local < q_len:
                        topk_len = mTopkLength[head_idx, q_abs]

                        # TopK is unordered. Missing a contributor changes the
                        # semaphore rank and can strand later backward CTAs.
                        for entry in cutlass.range(topk_len, unroll=1):
                            kv_block = mQ2KIndices[head_idx, q_abs, entry]
                            if (
                                kv_block >= first_sparse_block
                                and kv_block < sparse_block_end
                            ):
                                local_sparse_block = kv_block - first_sparse_block
                                unit_begin = local_sparse_block * Int32(
                                    self.sync_units_per_sparse_block
                                )
                                unit_count = Int32(
                                    self.sync_units_per_sparse_block
                                )

                                # The main kernel can drop only the upper N64 of
                                # the final selected 128-token causal block.
                                if const_expr(
                                    self.is_causal
                                    and self.sparse_block_size == 128
                                ):
                                    causal_limit = q_local + k_len - q_len
                                    upper_n64_start = (
                                        kv_block
                                        * Int32(self.sparse_block_size)
                                        + Int32(64)
                                    )
                                    if (
                                        entry == topk_len - Int32(1)
                                        and upper_n64_start > causal_limit
                                    ):
                                        unit_count = Int32(4)

                                for unit_offset in cutlass.range_constexpr(
                                    self.sync_units_per_sparse_block
                                ):
                                    if Int32(unit_offset) < unit_count:
                                        membership = membership | (
                                            Uint32(1)
                                            << Uint32(
                                                unit_begin + Int32(unit_offset)
                                            )
                                        )

                    for unit_local in cutlass.range_constexpr(
                        self.sync_units_per_group
                    ):
                        bitmap = cute.arch.vote_ballot_sync(
                            (
                                membership
                                & (Uint32(1) << Uint32(unit_local))
                            )
                            != Uint32(0)
                        )
                        if lane_idx == Int32(unit_local):
                            sync_unit = first_sync_unit + Int32(unit_local)
                            if sync_unit < num_sync_units:
                                packed = (
                                    Uint64(Uint32(prefix)) << Uint64(32)
                                ) | Uint64(Uint32(bitmap))
                                mWriteOrder[
                                    head_idx,
                                    sync_unit,
                                    q_word_base + q_word,
                                ] = Int64(packed)
                            prefix += Int32(cute.arch.popc(Uint32(bitmap)))
                fragment_idx += Int32(1)


__all__ = ["SparseAttentionBackwardWriteOrderSm100"]
