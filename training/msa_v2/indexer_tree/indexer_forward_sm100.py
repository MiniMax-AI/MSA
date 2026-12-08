"""Tree forward launch: sparse GEMM statistics followed by TopK.

Per-block score and LSE rows are packed via ``mScoreRowOffsets`` over each
query's visible blocks. Prefix rows index ``[0, candidate_counts[q])`` directly;
branched rows pass compact slot bases in ``tree`` and remap selected slots
through ``topk_tree``.
"""

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda

from msa_v2.indexer.indexer_topk import MsaIndexerTopkSm100
from msa_v2.indexer_tree.indexer_gemm_sm100 import TreeIndexerGemmSm100


class TreeIndexerForwardSm100:
    def __init__(
        self,
        *,
        deterministic=False,
        use_fp16_score=False,
        use_tmem_load_reduce=False,
        init_blocks=0,
        local_blocks=1,
        ignore_local_block=False,
        compressed_ki=False,
    ):
        # Compact KI holds one center per four tokens; K tiles then cover 128
        # centers (512 tokens) and use the compact-center epilogue.
        self.gemm = TreeIndexerGemmSm100(
            use_pdl=True,
            use_fp16_score=use_fp16_score,
            use_tmem_load_reduce=use_tmem_load_reduce,
            compression_centers=4 if compressed_ki else 0,
        )
        self.topk = MsaIndexerTopkSm100(
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            use_pdl=True,
            fuse_lse=True,
            deterministic=deterministic,
            use_fp16_score=use_fp16_score,
            ignore_local_block=ignore_local_block,
        )

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mScore: cute.Tensor,
        mBlockLse: cute.Tensor,
        mIdxLse: cute.Tensor,
        mCuQ: cute.Tensor,
        mCuK: cute.Tensor,
        mTaskBatch: cute.Tensor,
        mTaskQ: cute.Tensor,
        mIndices: cute.Tensor,
        mLengths: cute.Tensor,
        mSelectedLse: cute.Tensor,
        mScoreRowOffsets: cute.Tensor,
        tree: tuple,
        topk_tree: tuple,
        total_q: cutlass.Int32,
        sm_scale: cutlass.Float32,
        stream: cuda.CUstream,
    ):
        self.gemm(
            mQ,
            mK,
            mScore,
            mBlockLse,
            mIdxLse,
            mCuQ,
            mCuK,
            sm_scale,
            cutlass.Int32(1),
            total_q,
            mTaskBatch,
            mTaskQ,
            None,
            stream=stream,
            tree=tree,
            mScoreRowOffsets=mScoreRowOffsets,
        )
        self.topk(
            mScore,
            mCuQ,
            mCuK,
            mIndices,
            mLengths,
            cutlass.Int32(1),
            total_q,
            None,
            mBlockLse,
            mSelectedLse,
            stream=stream,
            tree=topk_tree,
            mScoreRowOffsets=mScoreRowOffsets,
        )
