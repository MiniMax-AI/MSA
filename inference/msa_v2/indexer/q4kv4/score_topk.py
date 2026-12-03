# ruff: noqa: PLR0402
# Keep the project CuTe imports and explicit DSL control flow.
"""Paged Q4 score launch followed by the shared exact selector, and its
short-KV one-query decode variant."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from inference.msa_v2.indexer.common.topk import (
    SOLO_ONE_ROW_WAVES,
    InferenceIndexerTopkSm100,
)
from inference.msa_v2.indexer.q4kv4.score import _Q4PersistentSm100

# In the TopK stage's SM103 FP32 one-row dispatch of the 65536-block tier
# (1M-token capacity, row-table launches), row-table launches below this many
# rows select every row on one doubled-thread CTA.
TOPK_WIDE_ONE_ROW_MAX_ROWS = 2048

# 65536-block FP32 one-row CTAs of this forward bound rows of at least this
# many ranked 32-block words (16384 blocks, 256K tokens) by their word maxima
# before the radix digits; shorter rows run the radix digits directly, which
# is faster there than the word-maximum pass and bound. Rows of at most the
# CTA's short-row slots never reach the radix chain.
Q4_TOPK_WORD_PREFILTER_MIN_WORDS = 512


class InferenceIndexerQ4ForwardSm100:
    def __init__(
        self,
        *,
        max_kv_blocks=32768,
        score_dtype=cutlass.Float32,
        scale_split=True,
        init_blocks=0,
        local_blocks=1,
        sm103=False,
        task_queries=1,
        q4_options=None,
    ):
        # ``task_queries`` selects the score family (1, 4, 8, 16 or 32
        # queries per task); ``q4_options`` are its keyword overrides.
        self.gemm = _Q4PersistentSm100(
            scale_split=scale_split,
            score_dtype=score_dtype,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            sm103=sm103,
            task_queries=task_queries,
            **(q4_options or {}),
        )
        self.topk = InferenceIndexerTopkSm100(
            use_pdl=True,
            max_kv_blocks=max_kv_blocks,
            threads_per_cta=256 if max_kv_blocks <= 8192 else 512,
            stage_row_in_smem=True,
            few_row_selector=True,
            few_row_bulk_rows=True,
            prefer_staged_radix=True,
            # Decode launches of at most one wave of one CTA per SM take the
            # solo one-row CTAs too: their short rows run the register-resident
            # few-row body (up to 8192 blocks), longer rows the solo radix chain
            # with its deeper load batches. Larger decode launches keep the
            # doubled CTAs, which hold every row of up to two such waves
            # resident: a second solo wave starts its long rows late.
            solo_row_waves=1 if task_queries == 1 else SOLO_ONE_ROW_WAVES,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            wide_one_row_max_rows=TOPK_WIDE_ONE_ROW_MAX_ROWS,
            word_prefilter_min_words=Q4_TOPK_WORD_PREFILTER_MIN_WORDS,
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
        if variant != cutlass.Int32(0):
            self.gemm(
                mQ,
                mKPacked,
                mKScale,
                mPageTable,
                mTopkScore,
                mTasks,
                mPersistWork,
                num_tasks,
                grid_x,
                sm_scale,
                k_page_stride,
                scale_page_stride,
                stream,
            )
        if run_topk != cutlass.Int32(0):
            self.topk.select_rows(
                mTopkScore, mRowVisible, mTopkIdx, mTopkLength, num_rows, stream
            )


class InferenceIndexerQ4ShortDecodeSm100(InferenceIndexerQ4ForwardSm100):
    """Q4KV4 paged indexer forward for one-query decode, tuned for short KV.

    It is the paged Q4KV4 forward above built with ``short_decode`` set: its
    score kernel runs the single-range one-query pipeline, and its exact TopK
    selector is the forward's own. A paged indexer with ``kv_format="q4kv4"``
    (``BatchIndexerWithPagedKVCacheWrapper``) compiles it in place of that
    forward only when its ``q4_options`` set ``short_decode``.

    Same launch ABI, workspace and arithmetic as the persistent Q4 backend.
    This finite codegen family is selected explicitly through q4_options.
    It accepts arbitrary paged KV lengths; short KV is its performance target,
    not an assumption used to omit computation.
    """

    def __init__(self, **kwargs):
        if kwargs.get("task_queries", 1) != 1:
            raise ValueError("short_decode requires at most one query per request")
        options = dict(kwargs.get("q4_options") or {})
        options["short_decode"] = True
        kwargs["q4_options"] = options
        super().__init__(**kwargs)
