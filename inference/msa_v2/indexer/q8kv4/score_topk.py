"""Launch compact Q8KV4 dequant, scores and TopK on SM100/SM103.

A plan's schedule kernel (``schedule``) has written the score work
tables before any run. The K dequant stage converts the packed NVFP4 centers of
the requests whose score schedule reads E4M3 tiles into the plan's workspace;
fused-dequant score CTAs convert their K tiles themselves. A paged plan runs up
to two score launches, one over its decode requests (at most sixteen queries
each) and one over its extend requests, which write disjoint score rows;
contiguous plans hold one request and one launch. The score GEMM writes the
dense FP32 or FP16 ``topk_score``; TopK chooses its launch shape from the
query-row count, score-row stride and bitmap tier, selects the exact top-128
blocks of every query row and writes ``topk_idx`` / ``topk_length``: over the
plan's flat score rows and the schedule's per-row visible block counts (paged
plans), or over the single request's ``cu_seqlens`` (contiguous plans). All
launches are PDL-chained and TopK is the terminal kernel; plans of short decode
rows instead score and select in one cluster score launch.
"""

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda

from inference.msa_v2.indexer._runtime import ScoreVariant
from inference.msa_v2.indexer.q8kv4.score import (
    InferenceIndexerGemmSm100,
)
from inference.msa_v2.indexer.q8kv4.index_k_dequant import (
    Nvfp4DequantPagedSm100,
    Nvfp4DequantSm100,
)
from inference.msa_v2.indexer.common.topk import InferenceIndexerTopkSm100

# Score variants the decode launch of a paged plan can run.
_DECODE_VARIANTS_FUSED = (
    ScoreVariant.TINY_FUSED,
    ScoreVariant.NARROW_FUSED,
    ScoreVariant.LATENCY_FUSED,
    ScoreVariant.LATENCY_ONE_FUSED,
    ScoreVariant.LATENCY_ONE_FUSED_SPLIT,
    ScoreVariant.CLUSTER_SHORT,
    ScoreVariant.CLUSTER,
    ScoreVariant.CLUSTER_ONE,
    ScoreVariant.CLUSTER_ONE_KEYS2,
    ScoreVariant.CLUSTER_ONE_KEYS3,
)


# SM100 runs its main launch (the contiguous request, or a paged plan's extend
# requests) on the tiled schedules over the K dequant workspace only.
_TILED_VARIANTS = (
    ScoreVariant.NARROW,
    ScoreVariant.WIDE,
    ScoreVariant.Q12,
    ScoreVariant.TRIPLE,
    ScoreVariant.REUSE,
    ScoreVariant.LATENCY,
    ScoreVariant.TINY,
    ScoreVariant.MID,
)


class InferenceIndexerForwardSm100:
    """Launch K dequant, the plan's score launches and the PDL-chained TopK.

    ``paged`` plans read request pages through the page table with any page
    stride (``scale_split`` selects the sglang scale order); contiguous plans
    hold one request whose packed centers start at row 0.
    """

    def __init__(
        self,
        *,
        max_kv_blocks: int = 32768,
        score_dtype: type[cutlass.Numeric] = cutlass.Float32,
        paged: bool = False,
        scale_split: bool = False,
        init_blocks: int = 0,
        local_blocks: int = 1,
    ):
        # Score rows short enough for one cluster to score and select live in
        # the 4096-block tier; larger tiers never plan the cluster kernels. A
        # tiled score launch is always followed by a TopK kernel (no TMEM), so
        # in every tier it claims its TMEM at entry and releases that kernel
        # right away; the cluster score+select kernel never takes the early
        # release.
        self.paged = paged
        self.gemm = InferenceIndexerGemmSm100(
            use_pdl=True,
            score_dtype=score_dtype,
            early_tmem_release=True,
            paged=paged,
            scale_split=scale_split,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
        )
        self.cluster_select = (
            self.gemm.cluster_select_enabled and max_kv_blocks <= 4096
        )
        # The base TopK CTA size follows the bitmap tier: 256 threads (128 per
        # query row) up to 8192 blocks, 512 threads (256 per row) above.
        # One-row radix CTAs stage their row in shared memory once, so only
        # the first histogram pass reads the scores from global memory.
        self.topk = InferenceIndexerTopkSm100(
            use_pdl=True,
            max_kv_blocks=max_kv_blocks,
            threads_per_cta=256 if max_kv_blocks <= 8192 else 512,
            stage_row_in_smem=True,
            # Few-row FP32 launches (decode) select each row in one
            # register-resident CTA whose key slots per thread follow the
            # score-row stride; 16384-tier strides above 10240 blocks and
            # launches of more than one row per SM stage each row in shared
            # memory and split it over sixteen warps. 4096-tier launches of
            # at most one eight-query panel release the next kernel at entry,
            # so its CTAs launch and set up while this grid waits for the
            # scores.
            few_row_selector=True,
            few_row_bulk_rows=True,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
        )
        if paged:
            self.k_dequant = Nvfp4DequantPagedSm100(use_pdl=True, scale_split=scale_split)
        else:
            self.k_dequant = Nvfp4DequantSm100(use_pdl=True)

    @cute.jit
    def _launch_score(
        self,
        variants: cutlass.Constexpr,
        variant: cutlass.Int32,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mKPacked: cute.Tensor,
        mKScale: cute.Tensor,
        mPageTable: cute.Tensor,
        mTopkScore: cute.Tensor,
        mWork: cute.Tensor,
        mTasks: cute.Tensor,
        mPersistWork: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        num_tasks: cutlass.Int32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        sm_scale: cutlass.Float32,
        k_page_stride: cutlass.Int32,
        scale_page_stride: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.gemm.launch(
            variant,
            mQ,
            mK,
            mTopkScore,
            mWork,
            mTasks,
            mPersistWork,
            num_tasks,
            sm_scale,
            grid_x,
            grid_y,
            mKPacked,
            mKScale,
            mPageTable,
            k_page_stride,
            scale_page_stride,
            mTopkIdx,
            mTopkLength,
            stream,
            variants=variants,
        )

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mKPacked: cute.Tensor,
        mKScale: cute.Tensor,
        mPageTable: cute.Tensor,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        mDecodeWork: cute.Tensor,
        mWork: cute.Tensor,
        mTasks: cute.Tensor,
        mPersistWork: cute.Tensor,
        mKDequantPages: cute.Tensor,
        mKDequantCount: cute.Tensor,
        mRowVisible: cute.Tensor,
        decode_variant: cutlass.Int32,
        decode_grid_x: cutlass.Int32,
        decode_grid_y: cutlass.Int32,
        variant: cutlass.Int32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        num_tasks: cutlass.Int32,
        k_dequant_grid: cutlass.Int32,
        run_topk: cutlass.Int32,
        batch: cutlass.Int32,
        max_seqlen_q: cutlass.Int32,
        num_rows: cutlass.Int32,
        sm_scale: cutlass.Float32,
        total_k_groups: cutlass.Int32,
        k_page_stride: cutlass.Int32,
        scale_page_stride: cutlass.Int32,
        stream: cuda.CUstream = None,
    ):
        # The K dequant stage runs as its own PDL kernel only when a score
        # launch reads the E4M3 copy (``k_dequant_grid`` CTAs; 0 skips it).
        if k_dequant_grid > cutlass.Int32(0):
            if cutlass.const_expr(self.paged):
                self.k_dequant(
                    mKPacked,
                    mKScale,
                    mK,
                    mKDequantPages,
                    mKDequantCount,
                    k_page_stride,
                    scale_page_stride,
                    k_dequant_grid,
                    stream,
                )
            else:
                self.k_dequant(mKPacked, mKScale, mK, total_k_groups, stream)
        if cutlass.const_expr(self.paged):
            # Decode requests of a paged plan: fused-dequant split-KV (or
            # cluster score+select) launches.
            if decode_variant != cutlass.Int32(int(ScoreVariant.NONE)):
                self._launch_score(
                    _DECODE_VARIANTS_FUSED,
                    decode_variant,
                    mQ,
                    mK,
                    mKPacked,
                    mKScale,
                    mPageTable,
                    mTopkScore,
                    mDecodeWork,
                    mTasks,
                    mPersistWork,
                    mTopkIdx,
                    mTopkLength,
                    num_tasks,
                    decode_grid_x,
                    decode_grid_y,
                    sm_scale,
                    k_page_stride,
                    scale_page_stride,
                    stream,
                )
        main_variants = None
        if cutlass.const_expr(not self.gemm.sm103_schedules):
            main_variants = _TILED_VARIANTS
        if variant != cutlass.Int32(int(ScoreVariant.NONE)):
            self._launch_score(
                main_variants,
                variant,
                mQ,
                mK,
                mKPacked,
                mKScale,
                mPageTable,
                mTopkScore,
                mWork,
                mTasks,
                mPersistWork,
                mTopkIdx,
                mTopkLength,
                num_tasks,
                grid_x,
                grid_y,
                sm_scale,
                k_page_stride,
                scale_page_stride,
                stream,
            )
        if run_topk != cutlass.Int32(0):
            if cutlass.const_expr(self.paged):
                # ``num_rows`` flat score rows; row r sees mRowVisible[r]
                # blocks (written by the plan's schedule kernel).
                self.topk.select_rows(
                    mTopkScore,
                    mRowVisible,
                    mTopkIdx,
                    mTopkLength,
                    num_rows,
                    stream,
                )
            else:
                self.topk(
                    mTopkScore,
                    mCuSeqlensQ,
                    mCuSeqlensK,
                    mTopkIdx,
                    mTopkLength,
                    batch,
                    max_seqlen_q,
                    stream,
                )


__all__ = ["InferenceIndexerForwardSm100"]
