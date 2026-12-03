"""Combined CuTe host launcher for the SM100/SM103 MSA Indexer forward."""

from typing import Optional

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda

from msa_v2.indexer.indexer_gemm_sm100 import (
    MsaIndexerGemmSm100,
    MsaIndexerC4LseMergeSm100,
)
from msa_v2.indexer.compact_schedule import CompactScheduleCheck
from msa_v2.indexer.indexer_topk import MsaIndexerTopkSm100


class MsaIndexerForwardSm100:
    """Launch PDL-enabled K1 and K2 (with fused selected LSE) from one host function."""

    def __init__(
        self,
        *,
        init_blocks: int,
        local_blocks: int,
        causal: bool = True,
        deterministic: bool = False,
        use_tmem_load_reduce: bool = False,
        use_fp16_score: bool = False,
        ignore_local_block: bool = False,
        compression_centers: int = 0,
        c4_ring: bool = True,
        topk_config: tuple = (),
        compact_topk_configs: tuple = (),
    ):
        self.check = CompactScheduleCheck()
        self.merge = MsaIndexerC4LseMergeSm100()
        self.gemm = MsaIndexerGemmSm100(
            causal=causal,
            use_pdl=True,
            use_tmem_load_reduce=use_tmem_load_reduce,
            use_fp16_score=use_fp16_score,
            compression_centers=compression_centers,
            c4_ring=c4_ring,
        )
        self.topk = MsaIndexerTopkSm100(
            causal=causal,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            use_pdl=True,
            fuse_lse=True,
            deterministic=deterministic,
            use_fp16_score=use_fp16_score,
            ignore_local_block=ignore_local_block,
            **dict(topk_config),
        )

        self.compact_topks = tuple(
            MsaIndexerTopkSm100(
                causal=causal,
                init_blocks=init_blocks,
                local_blocks=local_blocks,
                use_pdl=True,
                fuse_lse=True,
                deterministic=deterministic,
                use_fp16_score=use_fp16_score,
                ignore_local_block=ignore_local_block,
                **dict(config),
            )
            for config in compact_topk_configs
        )

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mTopkScore: cute.Tensor,
        mBlockLseLog2: cute.Tensor,
        mIdxLse: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mTaskBatchIdx: cute.Tensor,
        mTaskQClusterBegin: cute.Tensor,
        mTopkTaskBatchIdx: cute.Tensor,
        mTopkTaskQLocalBegin: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        mTopkLse: cute.Tensor,
        batch: cutlass.Int32,
        total_q: cutlass.Int32,
        num_topk_task_slots: cutlass.Int32,
        max_seqlen_q: cutlass.Int32,
        sm_scale: cutlass.Float32,
        mFragmentIndices: Optional[cute.Tensor],
        mChunkInfo: Optional[cute.Tensor],
        mPartials: Optional[cute.Tensor],
        mTaskInfo: Optional[cute.Tensor],
        mMergeTable: Optional[cute.Tensor],
        num_split_tasks: cutlass.Int32,
        mScoreRowOffsets: Optional[cute.Tensor] = None,
        compact_topk_tasks: Optional[tuple] = None,
        mCompactKiOffsets: Optional[cute.Tensor] = None,
        max_seqlen_k: cutlass.Int32 = 0,
        stream: cuda.CUstream = None,
    ):
        if cutlass.const_expr(mCompactKiOffsets is not None):
            self.check(
                mCuSeqlensQ,
                mCuSeqlensK,
                mCompactKiOffsets,
                mFragmentIndices,
                mScoreRowOffsets,
                cutlass.Int32(cute.size(mK, mode=[0])),
                max_seqlen_q,
                max_seqlen_k,
                cutlass.Int64(cute.size(mTopkScore)),
                stream,
            )
        self.gemm(
            mQ,
            mK,
            mTopkScore,
            mBlockLseLog2,
            mIdxLse,
            mCuSeqlensQ,
            mCuSeqlensK,
            sm_scale,
            batch,
            total_q,
            mTaskBatchIdx,
            mTaskQClusterBegin,
            mFragmentIndices,
            mChunkInfo,
            mPartials,
            mTaskInfo,
            stream,
            mScoreRowOffsets=mScoreRowOffsets,
        )
        if cutlass.const_expr(mMergeTable is not None):
            self.merge(mPartials, mMergeTable, mIdxLse, num_split_tasks, stream)
        if cutlass.const_expr(mScoreRowOffsets is None):
            self.topk(
                mTopkScore,
                mCuSeqlensQ,
                mCuSeqlensK,
                mTopkIdx,
                mTopkLength,
                batch,
                max_seqlen_q,
                mFragmentIndices,
                mBlockLseLog2,
                mTopkLse,
                mTopkTaskBatchIdx,
                mTopkTaskQLocalBegin,
                num_topk_task_slots,
                stream,
            )
        else:
            for i in cutlass.range_constexpr(len(self.compact_topks)):
                task_batch, task_q_begin, task_count = compact_topk_tasks[i]
                self.compact_topks[i](
                    mTopkScore,
                    mCuSeqlensQ,
                    mCuSeqlensK,
                    mTopkIdx,
                    mTopkLength,
                    batch,
                    max_seqlen_q,
                    mFragmentIndices,
                    mBlockLseLog2,
                    mTopkLse,
                    task_batch,
                    task_q_begin,
                    task_count,
                    stream,
                    mScoreRowOffsets=mScoreRowOffsets,
                )


__all__ = ["MsaIndexerForwardSm100"]
