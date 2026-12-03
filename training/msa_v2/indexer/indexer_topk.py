# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SM100/SM103 CuTe DSL streaming TopK kernel for MSA indexer scores."""

import enum
import math
from typing import Optional

import cutlass
import cutlass.cute as cute
import cutlass.cute.math as cute_math
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.utils.smem_allocator import SmemAllocator
import cuda.bindings.driver as cuda

from .topk_plan import TopkPlan, select_topk_plan


def _float_as_uint32(value: cutlass.Float32) -> cutlass.Uint32:
    """Return the IEEE-754 bits of an FP32 register."""

    return cutlass.Uint32(llvm.bitcast(cutlass.Uint32.mlir_type, value.ir_value()))


def _uint32_as_float(value: cutlass.Uint32) -> cutlass.Float32:
    """Reinterpret one unsigned register as FP32."""

    return cutlass.Float32(llvm.bitcast(cutlass.Float32.mlir_type, value.ir_value()))


def _half_as_uint16(value: cutlass.Float16) -> cutlass.Uint16:
    """Return the IEEE-754 bits of an FP16 register."""

    return cutlass.Uint16(llvm.bitcast(cutlass.Uint16.mlir_type, value.ir_value()))


@cute.jit
def _warp_max_u32(value: cutlass.Uint32) -> cutlass.Uint32:
    """Reduce an ordered key; all 32 lanes must participate, including padding."""

    return cute.arch.warp_redux_sync(value, "umax", mask_and_clamp=0xFFFFFFFF)


@cute.jit
def _warp_min_u32(value: cutlass.Uint32) -> cutlass.Uint32:
    return cute.arch.warp_redux_sync(value, "umin", mask_and_clamp=0xFFFFFFFF)


@cute.jit
def _any_ge_f16x2(value: cutlass.Uint32, floor_pair: cutlass.Uint32) -> cutlass.Uint32:
    """Nonzero iff either FP16 half of value is >= the matching floor half.

    Ordered comparison: a NaN half never passes, and -0 equals +0.
    """

    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [value.ir_value(), floor_pair.ir_value()],
            "set.ge.u32.f16x2 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@cute.jit
def _ceil_half_bits(value: cutlass.Float32) -> cutlass.Uint16:
    # Round the threshold upward: half >= ceil_half(threshold) is exactly
    # equivalent to float32(half) >= threshold, including signed zeros.
    return cutlass.Uint16(
        llvm.inline_asm(
            cutlass.Uint16.mlir_type,
            [value.ir_value()],
            "cvt.rp.f16.f32 $0, $1;",
            "=h,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@cute.jit
def _pair_survivor_mask(value: cutlass.Uint32, floor: cutlass.Uint32) -> cutlass.Uint32:
    # PTX ordered half2 comparisons reject NaNs; encode the two predicates
    # directly instead of unpacking both halves into FP32 first.
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [value.ir_value(), floor.ir_value()],
            "{ .reg .pred p,q; .reg .b32 lo,hi; "
            "setp.ge.f16x2 p|q, $1, $2; "
            "selp.u32 lo, 1, 0, p; selp.u32 hi, 2, 0, q; "
            "or.b32 $0, lo, hi; }",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@cute.jit
def _descending_pair_u32(
    left: cutlass.Uint32, right: cutlass.Uint32
) -> tuple[cutlass.Uint32, cutlass.Uint32]:
    return (left if left > right else right, right if left > right else left)


@cute.jit
def _warp_scan_inclusive(
    value: cutlass.Int32,
    lane_idx: cutlass.Int32,
    width: cutlass.Constexpr[int],
    unrolled: cutlass.Constexpr[bool] = False,
) -> cutlass.Int32:
    if cutlass.const_expr(unrolled):
        # Compile-time steps with immediate offsets; the shuffle's in-range
        # predicate replaces a per-step lane comparison.  Register-capped
        # register-row paths keep the rolled loop (the unrolled form raised
        # their pressure into local spills).
        for step in cutlass.range_constexpr(int(width).bit_length() - 1):
            value = _shfl_up_add(value, 1 << step)
    else:
        mask = cutlass.const_expr(((1 << width) - 1) & 0xFFFFFFFF)
        iterations = cute.arch.log2_of_pow2_int(cutlass.Int32(width))
        for step in cutlass.range(iterations, unroll_full=True):
            offset = 1 << step
            other = cute.arch.shuffle_sync_up(
                value,
                offset,
                mask=mask,
                mask_and_clamp=0,
            )
            if lane_idx >= offset:
                value = value + other
    return value


@cute.jit
def _shfl_up_add(value: cutlass.Int32, offset: cutlass.Constexpr[int]) -> cutlass.Int32:
    """value + value of lane (lane - offset), or value when out of range."""
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [value.ir_value()],
            "{ .reg .pred p; .reg .b32 t; "
            f"shfl.sync.up.b32 t|p, $1, {offset}, 0, -1; "
            "@!p mov.b32 t, 0; "
            "add.s32 $0, $1, t; }",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


def select_topk_config(
    score_cols: int, num_tasks: int, sm_count: int, half: bool
) -> tuple:
    """Adapt the internal launcher to an immutable length-capacity plan."""
    return (("plan", select_topk_plan(score_cols, half)),)


class TopkStateSm100(enum.IntEnum):
    Found = 0
    CandidateCount = 1
    EqualCount = 2
    CoarseThreshold = 3
    CoarseBinSize = 4
    RadixHigh = 5
    RadixMiddle = 6
    RadixLow = 7
    DynamicNeed = 8
    InitCount = 9
    LocalBegin = 10
    TopkLength = 11
    ActiveChunks = 12
    GvrRetryThreshold = 13


class MsaIndexerTopkSm100:
    """Select one block TopK per query from the K1 score workspace."""

    def __init__(
        self,
        *,
        q_heads: int = 16,
        block_size: int = 16,
        topk: int = 128,
        init_blocks: int = 0,
        local_blocks: int = 9,
        threads_per_cta: int = 512,
        num_bins: int = 2048,
        final_capacity: int = 1024,
        causal: bool = True,
        use_pdl: bool = False,
        fuse_lse: bool = False,
        deterministic: bool = False,
        use_fp16_score: bool = False,
        ignore_local_block: bool = False,
        plan: Optional[TopkPlan] = None,
    ):
        if (q_heads, block_size, topk) != (16, 16, 128):
            raise ValueError("K2 requires Hq=16, block_size=16, TopK=128")
        if (threads_per_cta, num_bins, final_capacity) != (512, 2048, 1024):
            raise ValueError("K2 requires 512 threads, 2048 bins, and capacity 1024")
        if init_blocks < 0 or local_blocks < 1:
            raise ValueError("K2 requires init_blocks>=0 and local_blocks>=1")
        if init_blocks + local_blocks > topk:
            raise ValueError("init_blocks + local_blocks must not exceed TopK")
        if not causal:
            raise NotImplementedError("K2 currently requires causal=True")
        self.plan = plan or select_topk_plan(65536, use_fp16_score)
        self.q_heads = q_heads
        self.block_size = block_size
        self.topk = topk
        self.init_blocks = init_blocks
        self.local_blocks = local_blocks
        self.causal = causal
        self.use_pdl = use_pdl
        self.fuse_lse = fuse_lse
        self.deterministic = deterministic
        self.ignore_local_block = ignore_local_block
        self.use_fp16_score = use_fp16_score
        self.score_dtype = cutlass.Float16 if use_fp16_score else cutlass.Float32
        self.final_value_dtype = cutlass.Uint32 if use_fp16_score else cutlass.Float32
        self.final_idx_capacity = 1 if use_fp16_score else final_capacity
        self.final_capacity = final_capacity
        self.register_capacity = self.plan.register_capacity
        self.threads_per_cta = self.plan.threads
        self.min_blocks_per_mp = self.plan.min_blocks_per_sm
        # Task-table packing is independent of the one-query CTA tile.
        self.q_per_cta = 4 if use_fp16_score else 2
        self.queries_per_block = 1
        self.blocks_per_task = self.q_per_cta
        self.threads_per_q = self.threads_per_cta
        self.num_warps = self.threads_per_cta // cute.arch.WARP_SIZE
        self.num_bins = num_bins
        self.coarse_num_bins = num_bins
        self.summary_bins = 64
        self.histogram_stride = num_bins + self.summary_bins
        self.gvr_num_bins = 256
        self.gvr_direct_rank_limit = 96
        self.redux_max_results = 16
        self.redux_candidates_per_lane = 4
        self.max_kv_blocks = 65536
        self.fast_scan = True

    @cute.jit
    def __call__(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        batch: cutlass.Int32,
        max_seqlen_q: cutlass.Int32,
        mFragmentIndices: Optional[cute.Tensor] = None,
        mBlockLseLog2: Optional[cute.Tensor] = None,
        mTopkLse: Optional[cute.Tensor] = None,
        mTaskBatchIdx: Optional[cute.Tensor] = None,
        mTaskQLocalBegin: Optional[cute.Tensor] = None,
        num_task_slots: cutlass.Int32 = 0,
        stream: cuda.CUstream = None,
        tree: Optional[tuple] = None,
        mScoreRowOffsets: Optional[cute.Tensor] = None,
    ):
        copy_all = cutlass.Boolean(False)
        if cutlass.const_expr(
            self.use_fp16_score
            and not self.fuse_lse
            and tree is None
            and mScoreRowOffsets is None
        ):
            copy_all = cute.size(mTopkScore, mode=[1]) <= self.topk
        if copy_all:
            if cutlass.const_expr(mTaskBatchIdx is None):
                copy_tasks = cute.ceil_div(max_seqlen_q, 4)
                copy_grid = (cute.ceil_div(copy_tasks, 4), batch, 1)
            else:
                copy_tasks = num_task_slots
                copy_grid = (cute.ceil_div(num_task_slots, 4), 1, 1)
            self.copy_all_kernel(
                mCuSeqlensQ,
                mCuSeqlensK,
                mTopkIdx,
                mTopkLength,
                mFragmentIndices,
                mTaskBatchIdx,
                mTaskQLocalBegin,
                copy_tasks,
            ).launch(
                grid=copy_grid,
                block=(128, 1, 1),
                stream=stream,
                min_blocks_per_mp=16,
                use_pdl=self.use_pdl,
            )
        else:
            self._launch_selection(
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
                mTaskBatchIdx,
                mTaskQLocalBegin,
                num_task_slots,
                stream,
                tree,
                mScoreRowOffsets=mScoreRowOffsets,
            )

    @cute.kernel
    def kernel(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        mBlockLseLog2: Optional[cute.Tensor],
        mTopkLse: Optional[cute.Tensor],
        mTaskBatchIdx: Optional[cute.Tensor],
        mTaskQLocalBegin: Optional[cute.Tensor],
        tree: Optional[tuple] = None,
        mScoreRowOffsets: Optional[cute.Tensor] = None,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        task_idx, grid_batch_idx, _ = cute.arch.block_idx()


        smem = SmemAllocator()
        sHistogram = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout(
                (self.queries_per_block, self.histogram_stride),
                stride=(self.histogram_stride, 1),
            ),
            byte_alignment=128,
        )
        sFinalScore = smem.allocate_tensor(
            element_type=self.final_value_dtype,
            layout=cute.make_layout(
                (self.queries_per_block, self.final_capacity),
                stride=(self.final_capacity, 1),
            ),
            byte_alignment=128,
        )
        sFinalIdx = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout(
                (self.queries_per_block, self.final_idx_capacity),
                stride=(self.final_idx_capacity, 1),
            ),
            byte_alignment=128,
        )
        sOutput = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout(
                (self.queries_per_block, self.topk),
                stride=(self.topk, 1),
            ),
            byte_alignment=128,
        )
        sState = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout(
                (self.queries_per_block, len(TopkStateSm100)),
                stride=(len(TopkStateSm100), 1),
            ),
            byte_alignment=128,
        )
        sThreshold = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((self.queries_per_block, 3), stride=(3, 1)),
            byte_alignment=128,
        )
        sWarpSums = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((self.num_warps,)),
            byte_alignment=128,
        )
        sTaskMeta = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((5,)),
            byte_alignment=16,
        )
        sGvrSamples = None
        if cutlass.const_expr(self.register_capacity == 0):
            sGvrSamples = smem.allocate_tensor(
                element_type=cutlass.Float32,
                layout=cute.make_layout((self.threads_per_cta * 2,)),
                byte_alignment=128,
            )

        fast_meta = cutlass.Boolean(False)
        if cutlass.const_expr(mTaskBatchIdx is not None):
            # The thread-0 metadata walk is a three-level dependent global
            # chain (task table -> cu_q/fragment -> cu_kv) of ~2K cycles that
            # every CTA pays before any work.  When the fragment tables fit a
            # two warp-width segments plus their endpoint (F+1 <= 65), warp
            # 0 loads the whole tables and the task scalars concurrently and
            # resolves the chain with low/high register shuffles.  This
            # includes the common 32/64-fragment schedules whose endpoints
            # make F+1 exactly 33/65.
            table_len = cutlass.Int32(cute.size(mCuSeqlensQ, mode=[0]))
            fast_meta = table_len <= cutlass.Int32(2 * cute.arch.WARP_SIZE + 1)
            if fast_meta:
                if tidx < cutlass.Int32(cute.arch.WARP_SIZE):
                    lane = tidx
                    schedule_idx = task_idx // cutlass.Int32(self.blocks_per_task)
                    task_part = task_idx % cutlass.Int32(self.blocks_per_task)
                    batch_idx = mTaskBatchIdx[schedule_idx]
                    q_local_base = mTaskQLocalBegin[
                        schedule_idx
                    ] + task_part * cutlass.Int32(self.queries_per_block)
                    cuq_lane = cutlass.Int32(0)
                    cuk_lane = cutlass.Int32(0)
                    frag_lane = lane
                    high_lane = lane + cutlass.Int32(cute.arch.WARP_SIZE)
                    cuq_high = cutlass.Int32(0)
                    cuk_high = cutlass.Int32(0)
                    frag_high = high_lane
                    cuq_endpoint = cutlass.Int32(0)
                    cuk_endpoint = cutlass.Int32(0)
                    if lane < table_len:
                        cuq_lane = mCuSeqlensQ[lane]
                        cuk_lane = mCuSeqlensK[lane]
                    if high_lane < table_len:
                        cuq_high = mCuSeqlensQ[high_lane]
                        cuk_high = mCuSeqlensK[high_lane]
                    if lane == cutlass.Int32(0) and table_len > cutlass.Int32(
                        2 * cute.arch.WARP_SIZE
                    ):
                        cuq_endpoint = mCuSeqlensQ[2 * cute.arch.WARP_SIZE]
                        cuk_endpoint = mCuSeqlensK[2 * cute.arch.WARP_SIZE]
                    if cutlass.const_expr(mFragmentIndices is not None):
                        if lane + cutlass.Int32(1) < table_len:
                            frag_lane = mFragmentIndices[lane]
                        if high_lane + cutlass.Int32(1) < table_len:
                            frag_high = mFragmentIndices[high_lane]
                    task_valid = batch_idx >= cutlass.Int32(0)
                    task_flag = cutlass.Int32(0)
                    q_start = cutlass.Int32(0)
                    seq_q = cutlass.Int32(0)
                    seq_k = cutlass.Int32(0)
                    src_b = batch_idx
                    if src_b < cutlass.Int32(0):
                        src_b = cutlass.Int32(0)
                    src_lane = src_b & cutlass.Int32(cute.arch.WARP_SIZE - 1)
                    q_start = cute.arch.shuffle_sync(cuq_lane, src_lane)
                    q_start_high = cute.arch.shuffle_sync(cuq_high, src_lane)
                    if src_b >= cutlass.Int32(cute.arch.WARP_SIZE):
                        q_start = q_start_high
                    q_end_idx = src_b + cutlass.Int32(1)
                    q_end_lane = q_end_idx & cutlass.Int32(cute.arch.WARP_SIZE - 1)
                    q_end = cute.arch.shuffle_sync(cuq_lane, q_end_lane)
                    q_end_high = cute.arch.shuffle_sync(cuq_high, q_end_lane)
                    if q_end_idx >= cutlass.Int32(cute.arch.WARP_SIZE):
                        q_end = q_end_high
                    q_end_endpoint = cute.arch.shuffle_sync(cuq_endpoint, 0)
                    if q_end_idx >= cutlass.Int32(2 * cute.arch.WARP_SIZE):
                        q_end = q_end_endpoint
                    k_start_idx = cute.arch.shuffle_sync(frag_lane, src_lane)
                    k_start_idx_high = cute.arch.shuffle_sync(frag_high, src_lane)
                    if src_b >= cutlass.Int32(cute.arch.WARP_SIZE):
                        k_start_idx = k_start_idx_high
                    k_start_lane = k_start_idx & cutlass.Int32(cute.arch.WARP_SIZE - 1)
                    k_start = cute.arch.shuffle_sync(cuk_lane, k_start_lane)
                    k_start_high = cute.arch.shuffle_sync(cuk_high, k_start_lane)
                    if k_start_idx >= cutlass.Int32(cute.arch.WARP_SIZE):
                        k_start = k_start_high
                    k_end = cute.arch.shuffle_sync(cuk_lane, q_end_lane)
                    k_end_high = cute.arch.shuffle_sync(cuk_high, q_end_lane)
                    if q_end_idx >= cutlass.Int32(cute.arch.WARP_SIZE):
                        k_end = k_end_high
                    k_end_endpoint = cute.arch.shuffle_sync(cuk_endpoint, 0)
                    if q_end_idx >= cutlass.Int32(2 * cute.arch.WARP_SIZE):
                        k_end = k_end_endpoint
                    if task_valid:
                        task_flag = cutlass.Int32(1)
                        seq_q = q_end - q_start
                        seq_k = k_end - k_start
                        if cutlass.const_expr(self.use_fp16_score):
                            padded_q = (
                                (seq_q + cutlass.Int32(self.q_per_cta - 1))
                                // cutlass.Int32(self.q_per_cta)
                            ) * cutlass.Int32(self.q_per_cta)
                            q_local_base = (
                                padded_q
                                - cutlass.Int32(self.queries_per_block)
                                - q_local_base
                            )
                    if lane == cutlass.Int32(0):
                        sTaskMeta[0] = task_flag
                        sTaskMeta[1] = q_local_base
                        sTaskMeta[2] = q_start
                        sTaskMeta[3] = seq_q
                        sTaskMeta[4] = seq_k
        if cutlass.const_expr(mTaskBatchIdx is not None and self.use_fp16_score):
            if not fast_meta:
                # Tables past the shuffle window: warp 0 still resolves the
                # chain in two memory rounds whenever the fragment start lies
                # within one warp below the batch (always for the identity
                # fragment map).  Round two loads the batch's cu_q/cu_kv
                # endpoints and fragment index together with cu_kv[b - lane];
                # a fragment start outside that window takes the exact
                # dependent load instead.  FP32 measured slower with the
                # warp-wide loads and keeps the thread-0 walk below.
                if tidx < cutlass.Int32(cute.arch.WARP_SIZE):
                    lane = tidx
                    schedule_idx = task_idx // cutlass.Int32(self.blocks_per_task)
                    task_part = task_idx % cutlass.Int32(self.blocks_per_task)
                    batch_idx = mTaskBatchIdx[schedule_idx]
                    q_local_base = mTaskQLocalBegin[
                        schedule_idx
                    ] + task_part * cutlass.Int32(self.queries_per_block)
                    task_valid = batch_idx >= cutlass.Int32(0)
                    task_flag = cutlass.Int32(0)
                    q_start = cutlass.Int32(0)
                    seq_q = cutlass.Int32(0)
                    seq_k = cutlass.Int32(0)
                    if task_valid:
                        task_flag = cutlass.Int32(1)
                        q_start = mCuSeqlensQ[batch_idx]
                        q_end = mCuSeqlensQ[batch_idx + cutlass.Int32(1)]
                        k_end = mCuSeqlensK[batch_idx + cutlass.Int32(1)]
                        spec_idx = batch_idx - lane
                        if spec_idx < cutlass.Int32(0):
                            spec_idx = cutlass.Int32(0)
                        k_spec = mCuSeqlensK[spec_idx]
                        k_start_idx = batch_idx
                        if cutlass.const_expr(mFragmentIndices is not None):
                            k_start_idx = mFragmentIndices[batch_idx]
                        k_dist = batch_idx - k_start_idx
                        k_start = cute.arch.shuffle_sync(
                            k_spec, k_dist & cutlass.Int32(cute.arch.WARP_SIZE - 1)
                        )
                        if k_dist < cutlass.Int32(0) or k_dist >= cutlass.Int32(
                            cute.arch.WARP_SIZE
                        ):
                            k_start = mCuSeqlensK[k_start_idx]
                        seq_q = q_end - q_start
                        seq_k = k_end - k_start
                        if cutlass.const_expr(self.use_fp16_score):
                            padded_q = (
                                (seq_q + cutlass.Int32(self.q_per_cta - 1))
                                // cutlass.Int32(self.q_per_cta)
                            ) * cutlass.Int32(self.q_per_cta)
                            q_local_base = (
                                padded_q
                                - cutlass.Int32(self.queries_per_block)
                                - q_local_base
                            )
                    if lane == cutlass.Int32(0):
                        sTaskMeta[0] = task_flag
                        sTaskMeta[1] = q_local_base
                        sTaskMeta[2] = q_start
                        sTaskMeta[3] = seq_q
                        sTaskMeta[4] = seq_k
        if cutlass.const_expr(mTaskBatchIdx is None or not self.use_fp16_score):
            if not fast_meta and tidx == cutlass.Int32(0):
                batch_idx = grid_batch_idx
                q_local_base = task_idx * cutlass.Int32(self.queries_per_block)
                if cutlass.const_expr(mTaskBatchIdx is not None):
                    schedule_idx = task_idx // cutlass.Int32(self.blocks_per_task)
                    task_part = task_idx % cutlass.Int32(self.blocks_per_task)
                    batch_idx = mTaskBatchIdx[schedule_idx]
                    q_local_base = mTaskQLocalBegin[
                        schedule_idx
                    ] + task_part * cutlass.Int32(self.queries_per_block)
                task_valid = batch_idx >= cutlass.Int32(0)
                task_flag = cutlass.Int32(0)
                q_start = cutlass.Int32(0)
                seq_q = cutlass.Int32(0)
                seq_k = cutlass.Int32(0)
                if task_valid:
                    task_flag = cutlass.Int32(1)
                    q_start = mCuSeqlensQ[batch_idx]
                    k_start_idx = (
                        batch_idx
                        if cutlass.const_expr(mFragmentIndices is None)
                        else mFragmentIndices[batch_idx]
                    )
                    k_start = mCuSeqlensK[k_start_idx]
                    seq_q = mCuSeqlensQ[batch_idx + cutlass.Int32(1)] - q_start
                    seq_k = mCuSeqlensK[batch_idx + cutlass.Int32(1)] - k_start
                    if cutlass.const_expr(
                        mTaskBatchIdx is not None and self.use_fp16_score
                    ):
                        # Longest-first schedule: causal visibility grows with
                        # the query index, so reversing the per-batch query
                        # order makes the grid's tail CTAs the cheapest rows
                        # and shrinks the final-wave straggle. The map is a
                        # bijection on the padded per-batch query range, so
                        # coverage is unchanged.
                        padded_q = (
                            (seq_q + cutlass.Int32(self.q_per_cta - 1))
                            // cutlass.Int32(self.q_per_cta)
                        ) * cutlass.Int32(self.q_per_cta)
                        q_local_base = (
                            padded_q
                            - cutlass.Int32(self.queries_per_block)
                            - q_local_base
                        )
                sTaskMeta[0] = task_flag
                sTaskMeta[1] = q_local_base
                sTaskMeta[2] = q_start
                sTaskMeta[3] = seq_q
                sTaskMeta[4] = seq_k
        cute.arch.sync_threads()

        task_valid = sTaskMeta[0] != cutlass.Int32(0)
        q_local_base = sTaskMeta[1]
        seq_q = sTaskMeta[3]
        if task_valid and q_local_base < seq_q:
            q_in_pair = cutlass.Int32(0)
            group_tidx = tidx - q_in_pair * cutlass.Int32(self.threads_per_q)
            q_local = q_local_base + q_in_pair
            q_valid = q_local < seq_q
            visible_blocks = cutlass.Int32(0)
            if q_valid:
                visible_blocks = self._visible_blocks(
                    seq_q,
                    sTaskMeta[4],
                    q_local,
                )

            if cutlass.const_expr(tree is not None):
                if q_valid:
                    visible_blocks = tree[0][q_local]

            topk_length = visible_blocks
            if topk_length > cutlass.Int32(self.topk):
                topk_length = cutlass.Int32(self.topk)
            local_begin = visible_blocks - cutlass.Int32(self.local_blocks)
            if local_begin < cutlass.Int32(0):
                local_begin = cutlass.Int32(0)
            init_end = cutlass.Int32(self.init_blocks)
            if init_end > local_begin:
                init_end = local_begin
            local_count = visible_blocks - local_begin
            dynamic_need = topk_length - init_end - local_count
            eligible_count = local_begin - init_end
            selection_need = dynamic_need
            if dynamic_need == eligible_count:
                selection_need = cutlass.Int32(0)

            direct_output = cutlass.Boolean(False)
            if cutlass.const_expr(
                self.use_fp16_score and not self.fuse_lse and tree is None
            ):
                direct_output = selection_need == cutlass.Int32(0)
            if direct_output:
                if q_valid:
                    if group_tidx < cutlass.Int32(self.topk):
                        output_id = cutlass.Int32(-1)
                        if group_tidx < topk_length:
                            output_id = group_tidx
                            local_output_begin = topk_length - local_count
                            if group_tidx >= local_output_begin:
                                output_id = (
                                    local_begin + group_tidx - local_output_begin
                                )
                        mTopkIdx[(sTaskMeta[2] + q_local, group_tidx)] = output_id
                    if group_tidx == cutlass.Int32(0):
                        mTopkLength[sTaskMeta[2] + q_local] = topk_length
            else:
                if group_tidx == cutlass.Int32(0):
                    for state in cutlass.range_constexpr(len(TopkStateSm100)):
                        sState[(q_in_pair, state)] = cutlass.Int32(0)
                    staged_need = selection_need
                    sState[(q_in_pair, int(TopkStateSm100.DynamicNeed))] = staged_need
                    sState[(q_in_pair, int(TopkStateSm100.InitCount))] = init_end
                    sState[(q_in_pair, int(TopkStateSm100.LocalBegin))] = local_begin
                    sState[(q_in_pair, int(TopkStateSm100.TopkLength))] = topk_length

                # Fused staging: the first TopK threads in each query group
                # each own one output slot.  Selection later writes
                # exactly dynamic_need winners into the untouched gap, so no
                # separate -1 prefill pass or extra barrier is needed.
                local_output_begin = topk_length - local_count
                if group_tidx < cutlass.Int32(self.topk):
                    slot_value = cutlass.Int32(-1)
                    write_slot = cutlass.Boolean(True)
                    if group_tidx < topk_length:
                        if group_tidx >= local_output_begin:
                            slot_value = local_begin + group_tidx - local_output_begin
                        elif group_tidx < init_end or (
                            selection_need == cutlass.Int32(0)
                        ):
                            slot_value = group_tidx
                        else:
                            write_slot = cutlass.Boolean(False)
                    if write_slot:
                        sOutput[(q_in_pair, group_tidx)] = slot_value
                # Publish state and output slots. GVR histograms and the
                # full-row radix recovery clear their own bins before use.
                cute.arch.sync_threads()

                has_dynamic_selection = cutlass.Boolean(False)
                for query in cutlass.range_constexpr(self.queries_per_block):
                    has_dynamic_selection = has_dynamic_selection or (
                        sState[(query, int(TopkStateSm100.DynamicNeed))]
                        > cutlass.Int32(0)
                    )
                if has_dynamic_selection:
                    if cutlass.const_expr(self.use_pdl):
                        cute.arch.griddepcontrol_wait()

                    eligible_end = local_begin
                    if selection_need == cutlass.Int32(0):
                        eligible_end = init_end

                    self._gvr_select(
                        mTopkScore,
                        sFinalScore,
                        sFinalIdx,
                        sHistogram,
                        sWarpSums,
                        sThreshold,
                        sOutput,
                        sState,
                        sGvrSamples,
                        sTaskMeta[2] + q_local,
                        init_end,
                        eligible_end,
                        q_in_pair,
                        tidx,
                        mScoreRowOffsets=mScoreRowOffsets,
                    )

                if cutlass.const_expr(self.deterministic):
                    self._sort_output_deterministic(sOutput, tidx)
                self._store_output(
                    sOutput,
                    mTopkIdx,
                    mTopkLength,
                    sTaskMeta[2],
                    sTaskMeta[1],
                    sTaskMeta[3],
                    sState,
                    tidx,
                    tree=tree,
                )
                if cutlass.const_expr(self.fuse_lse):
                    if not has_dynamic_selection:
                        cute.arch.griddepcontrol_wait()
                if cutlass.const_expr(self.fuse_lse):
                    cute.arch.sync_threads()
                    topk_length = sState[(q_in_pair, int(TopkStateSm100.TopkLength))]
                    q_global = sTaskMeta[2] + q_local
                    num_warps = self.threads_per_q // cute.arch.WARP_SIZE
                    slots_per_thread = max(1, self.topk // self.threads_per_q)
                    warp = group_tidx // cutlass.Int32(cute.arch.WARP_SIZE)
                    lane = group_tidx - warp * cutlass.Int32(cute.arch.WARP_SIZE)
                    # K1 stores one head-merged log2 partition function per block.
                    staged_lse = [
                        cutlass.Float32(float("-inf")) for _ in range(slots_per_thread)
                    ]
                    local_max = cutlass.Float32(float("-inf"))
                    if q_valid:
                        for tile in cutlass.range_constexpr(slots_per_thread):
                            slot = group_tidx + cutlass.Int32(tile * self.threads_per_q)
                            if slot < topk_length:
                                block_id = sOutput[(q_in_pair, slot)]
                                include_in_lse = cutlass.Boolean(True)
                                if cutlass.const_expr(self.ignore_local_block):
                                    # Both layouts keep the current block in the last valid slot.
                                    include_in_lse = (
                                        slot + cutlass.Int32(1) < topk_length
                                    )
                                if include_in_lse:
                                    block_lse_offset = self._score_row_base(
                                        mTopkScore, q_global, mScoreRowOffsets
                                    ) + cutlass.Int64(block_id)
                                    staged_lse[tile] = cute.arch.load(
                                        (
                                            mBlockLseLog2.iterator + block_lse_offset
                                        ).llvm_ptr,
                                        cutlass.Float32,
                                        cop="cg",
                                    )
                                    local_max = cute.arch.fmax(
                                        local_max, staged_lse[tile]
                                    )
                    for offset in (16, 8, 4, 2, 1):
                        local_max = cute.arch.fmax(
                            local_max, cute.arch.shuffle_sync_bfly(local_max, offset)
                        )
                    if lane == cutlass.Int32(0):
                        if cutlass.const_expr(self.use_fp16_score):
                            sFinalScore[(q_in_pair, warp)] = _float_as_uint32(local_max)
                        else:
                            sFinalScore[(q_in_pair, warp)] = local_max
                    cute.arch.sync_threads()
                    selected_max = cutlass.Float32(float("-inf"))
                    for w in cutlass.range_constexpr(num_warps):
                        staged_max = sFinalScore[(q_in_pair, w)]
                        if cutlass.const_expr(self.use_fp16_score):
                            staged_max = _uint32_as_float(staged_max)
                        selected_max = cute.arch.fmax(selected_max, staged_max)
                    selected_mass = cutlass.Float32(0.0)
                    if selected_max != cutlass.Float32(float("-inf")):
                        for tile in cutlass.range_constexpr(slots_per_thread):
                            selected_mass += cute_math.exp2(
                                staged_lse[tile] - selected_max, fastmath=True
                            )
                    for offset in (16, 8, 4, 2, 1):
                        selected_mass = selected_mass + cute.arch.shuffle_sync_bfly(
                            selected_mass, offset
                        )
                    if lane == cutlass.Int32(0):
                        if cutlass.const_expr(self.use_fp16_score):
                            sFinalScore[(q_in_pair, num_warps + warp)] = (
                                _float_as_uint32(selected_mass)
                            )
                        else:
                            sFinalScore[(q_in_pair, num_warps + warp)] = selected_mass
                    cute.arch.sync_threads()
                    if q_valid and group_tidx < cutlass.Int32(self.q_heads):
                        total_mass = cutlass.Float32(0.0)
                        for w in cutlass.range_constexpr(num_warps):
                            staged_mass = sFinalScore[(q_in_pair, num_warps + w)]
                            if cutlass.const_expr(self.use_fp16_score):
                                staged_mass = _uint32_as_float(staged_mass)
                            total_mass += staged_mass
                        # ln(sum_h Z_h / H), shared by every index head.
                        selected_lse = selected_max
                        if selected_max != cutlass.Float32(float("-inf")):
                            selected_lse = (
                                selected_max
                                + cute_math.log2(total_mass, fastmath=False)
                                - cutlass.Float32(math.log2(self.q_heads))
                            ) * cutlass.Float32(math.log(2.0))
                        mTopkLse[(q_global, group_tidx)] = selected_lse

    @cute.kernel
    def copy_all_kernel(
        self,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        mTaskBatchIdx: Optional[cute.Tensor],
        mTaskQLocalBegin: Optional[cute.Tensor],
        num_tasks: cutlass.Int32,
    ):
        """Warp-owned identity queries; four tasks per CTA amortize issue.

        The three-level metadata chain (task table -> cu_q/fragment -> cu_kv)
        is software-pipelined across the four tasks: each level's loads for
        all tasks issue together, so the CTA pays the dependent-load latency
        once instead of four times.  Out-of-range and padding tasks clamp to
        row zero for the loads and are masked at the store.
        """
        tidx, _, _ = cute.arch.thread_idx()
        cta, grid_batch, _ = cute.arch.block_idx()
        warp = tidx // cutlass.Int32(32)
        lane = tidx % cutlass.Int32(32)
        task_base = cta * cutlass.Int32(4)
        max_task = num_tasks - cutlass.Int32(1)
        fast_meta = cutlass.Boolean(False)
        if cutlass.const_expr(mTaskBatchIdx is not None):
            # When the cu_q/cu_kv/fragment tables fit one warp (F+1 <= 32,
            # including the terminal offset), each warp loads the
            # whole tables and the CTA's four task rows in ONE concurrent
            # memory round and resolves the dependent chain with register
            # shuffles -- the same fast_meta resolve the selection kernel
            # uses.  This replaces three pipelined dependent-load rounds.
            table_len = cutlass.Int32(cute.size(mCuSeqlensQ, mode=[0]))
            fast_meta = table_len <= cutlass.Int32(cute.arch.WARP_SIZE)
            if fast_meta:
                cuq_lane = cutlass.Int32(0)
                cuk_lane = cutlass.Int32(0)
                frag_lane = lane
                if lane < table_len:
                    cuq_lane = mCuSeqlensQ[lane]
                    cuk_lane = mCuSeqlensK[lane]
                if cutlass.const_expr(mFragmentIndices is not None):
                    if lane + cutlass.Int32(1) < table_len:
                        frag_lane = mFragmentIndices[lane]
                task_b = cutlass.Int32(-1)
                task_qb = cutlass.Int32(0)
                if lane < cutlass.Int32(4):
                    task = task_base + lane
                    if task <= max_task:
                        task_b = mTaskBatchIdx[task]
                        task_qb = mTaskQLocalBegin[task]
                for sub in cutlass.range_constexpr(4):
                    batch_idx = cute.arch.shuffle_sync(task_b, cutlass.Int32(sub))
                    q_base = cute.arch.shuffle_sync(task_qb, cutlass.Int32(sub))
                    valid = batch_idx >= cutlass.Int32(0)
                    src_b = batch_idx
                    if src_b < cutlass.Int32(0):
                        src_b = cutlass.Int32(0)
                    q_start = cute.arch.shuffle_sync(cuq_lane, src_b)
                    q_end = cute.arch.shuffle_sync(cuq_lane, src_b + cutlass.Int32(1))
                    k_start_idx = cute.arch.shuffle_sync(frag_lane, src_b)
                    k_start = cute.arch.shuffle_sync(cuk_lane, k_start_idx)
                    k_end = cute.arch.shuffle_sync(cuk_lane, src_b + cutlass.Int32(1))
                    seq_q = q_end - q_start
                    seq_k = k_end - k_start
                    q_local = q_base + warp
                    if valid and q_local < seq_q:
                        length = self._visible_blocks(seq_q, seq_k, q_local)
                        rOutput = cute.make_rmem_tensor((4,), cutlass.Int32)
                        slot_base = lane * cutlass.Int32(4)
                        for item in cutlass.range_constexpr(4):
                            slot = slot_base + cutlass.Int32(item)
                            value = cutlass.Int32(-1)
                            if slot < length:
                                value = slot
                            rOutput[item] = value
                        offset = cutlass.Int64(q_start + q_local) * cutlass.Int64(
                            self.topk
                        ) + cutlass.Int64(slot_base)
                        cute.arch.store(
                            (mTopkIdx.iterator + offset).llvm_ptr,
                            rOutput.load().ir_value(),
                        )
                        if lane == cutlass.Int32(0):
                            mTopkLength[q_start + q_local] = length
        if not fast_meta:
            batch_rows = []
            q_bases = []
            valids = []
            for sub in cutlass.range_constexpr(4):
                task = task_base + cutlass.Int32(sub)
                safe_task = task
                if safe_task > max_task:
                    safe_task = max_task
                batch_idx = grid_batch
                q_base = safe_task * cutlass.Int32(4)
                if cutlass.const_expr(mTaskBatchIdx is not None):
                    batch_idx = mTaskBatchIdx[safe_task]
                    q_base = mTaskQLocalBegin[safe_task]
                valid = (task <= max_task) and (batch_idx >= cutlass.Int32(0))
                src_b = batch_idx
                if src_b < cutlass.Int32(0):
                    src_b = cutlass.Int32(0)
                batch_rows.append(src_b)
                q_bases.append(q_base)
                valids.append(valid)
            q_starts = []
            seq_qs = []
            k_idxs = []
            for sub in cutlass.range_constexpr(4):
                b = batch_rows[sub]
                q_start = mCuSeqlensQ[b]
                q_end = mCuSeqlensQ[b + cutlass.Int32(1)]
                k_idx = b
                if cutlass.const_expr(mFragmentIndices is not None):
                    k_idx = mFragmentIndices[b]
                q_starts.append(q_start)
                seq_qs.append(q_end - q_start)
                k_idxs.append(k_idx)
            seq_ks = []
            for sub in cutlass.range_constexpr(4):
                b = batch_rows[sub]
                seq_ks.append(
                    mCuSeqlensK[b + cutlass.Int32(1)] - mCuSeqlensK[k_idxs[sub]]
                )
            for sub in cutlass.range_constexpr(4):
                q_local = q_bases[sub] + warp
                if valids[sub] and q_local < seq_qs[sub]:
                    length = self._visible_blocks(seq_qs[sub], seq_ks[sub], q_local)
                    rOutput = cute.make_rmem_tensor((4,), cutlass.Int32)
                    slot_base = lane * cutlass.Int32(4)
                    for item in cutlass.range_constexpr(4):
                        slot = slot_base + cutlass.Int32(item)
                        value = cutlass.Int32(-1)
                        if slot < length:
                            value = slot
                        rOutput[item] = value
                    offset = cutlass.Int64(q_starts[sub] + q_local) * cutlass.Int64(
                        self.topk
                    ) + cutlass.Int64(slot_base)
                    cute.arch.store(
                        (mTopkIdx.iterator + offset).llvm_ptr, rOutput.load().ir_value()
                    )
                    if lane == cutlass.Int32(0):
                        mTopkLength[q_starts[sub] + q_local] = length

    @cute.jit
    def _launch_selection(
        self,
        mTopkScore: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        batch: cutlass.Int32,
        max_seqlen_q: cutlass.Int32,
        mFragmentIndices: Optional[cute.Tensor],
        mBlockLseLog2: Optional[cute.Tensor],
        mTopkLse: Optional[cute.Tensor],
        mTaskBatchIdx: Optional[cute.Tensor],
        mTaskQLocalBegin: Optional[cute.Tensor],
        num_task_slots: cutlass.Int32,
        stream: cuda.CUstream,
        tree: Optional[tuple],
        mScoreRowOffsets: Optional[cute.Tensor] = None,
    ):
        if cutlass.const_expr(mTaskBatchIdx is None):
            grid = (cute.ceil_div(max_seqlen_q, self.queries_per_block), batch, 1)
        else:
            grid = (num_task_slots * self.blocks_per_task, 1, 1)
        self.kernel(
            mTopkScore,
            mCuSeqlensQ,
            mCuSeqlensK,
            mTopkIdx,
            mTopkLength,
            mFragmentIndices,
            mBlockLseLog2,
            mTopkLse,
            mTaskBatchIdx,
            mTaskQLocalBegin,
            tree=tree,
            mScoreRowOffsets=mScoreRowOffsets,
        ).launch(
            grid=grid,
            block=(self.threads_per_cta, 1, 1),
            stream=stream,
            min_blocks_per_mp=self.min_blocks_per_mp,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _score_row_base(self, mTopkScore, q_global, mScoreRowOffsets):
        if cutlass.const_expr(mScoreRowOffsets is None):
            return cutlass.Int64(q_global) * cutlass.Int64(
                cute.size(mTopkScore, mode=[1])
            )
        else:
            # A partial query task can run address setup for padded lanes.
            # Their loops are empty; use the terminal offset for safe setup.
            q_safe = min(q_global, cutlass.Int32(cute.size(mScoreRowOffsets) - 1))
            return mScoreRowOffsets[q_safe]

    @cute.jit
    def _score_element(self, mTopkScore, q_global, block_id, mScoreRowOffsets):
        if cutlass.const_expr(mScoreRowOffsets is None):
            return mTopkScore[(q_global, block_id)]
        else:
            return mTopkScore[mScoreRowOffsets[q_global] + cutlass.Int64(block_id)]

    @cute.jit
    def _gvr_score(self, scores, row, column, offsets):
        score = cutlass.Float32(self._score_element(scores, row, column, offsets))
        if score != score:
            score = cutlass.Float32(float("-inf"))
        return score

    @cute.jit
    def _gvr_bin(self, score, lower, scale):
        value = cute.arch.fmax(score - lower, cutlass.Float32(0.0)) * scale
        value = cute.arch.fmin(value, cutlass.Float32(self.gvr_num_bins - 1))
        return cutlass.Int32(value)

    @cute.jit
    def _gvr_verify_value(self, value, lower, scale, histogram):
        if value >= lower:
            b = self._gvr_bin(value, lower, scale)
            cute.arch.atomic_add(
                (histogram.iterator + self._histogram_bin(b)).llvm_ptr,
                cutlass.Int32(1),
                sem="relaxed",
                scope="cta",
            )

    @cute.jit
    def _gvr_collect_value(
        self, value, idx, lower, scale, crossing, scores, ids, output, state
    ):
        if value >= lower:
            b = self._gvr_bin(value, lower, scale)
            if b > crossing:
                self._append_output(output, state, cutlass.Int32(0), idx)
            elif b == crossing:
                slot = cute.arch.atomic_add(
                    (state.iterator + int(TopkStateSm100.CandidateCount)).llvm_ptr,
                    cutlass.Int32(1),
                    sem="relaxed",
                    scope="cta",
                )
                if cutlass.const_expr(self.use_fp16_score):
                    scores[(0, slot)] = self._pack_fp16_key(cutlass.Float16(value), idx)
                else:
                    scores[(0, slot)] = value
                    ids[(0, slot)] = idx

    @cute.jit
    def _gvr_stage_value(self, value, idx, lower, scale, histogram, scores, ids, state):
        if value >= lower:
            b = self._gvr_bin(value, lower, scale)
            cute.arch.atomic_add(
                (histogram.iterator + self._histogram_bin(b)).llvm_ptr,
                cutlass.Int32(1),
                sem="relaxed",
                scope="cta",
            )
            slot = cute.arch.atomic_add(
                (state.iterator + int(TopkStateSm100.CandidateCount)).llvm_ptr,
                cutlass.Int32(1),
                sem="relaxed",
                scope="cta",
            )
            if slot < cutlass.Int32(self.final_capacity):
                if cutlass.const_expr(self.use_fp16_score):
                    scores[(0, slot)] = (
                        cutlass.Uint32(b) << cutlass.Uint32(16)
                    ) | cutlass.Uint32(idx)
                else:
                    scores[(0, slot)] = value
                    ids[(0, slot)] = idx

    @cute.jit
    def _gvr_collect_staged(
        self,
        lower,
        scale,
        crossing,
        scores,
        ids,
        output,
        state,
        tidx,
        matrix,
        row,
        offsets,
    ):
        if cutlass.const_expr(self.use_fp16_score):
            staged_count = state[(0, int(TopkStateSm100.CandidateCount))]
            staged_bins = cute.make_rmem_tensor(
                (self.final_capacity // self.threads_per_cta,), cutlass.Uint32
            )
            for item in cutlass.range_constexpr(
                self.final_capacity // self.threads_per_cta
            ):
                slot = tidx + cutlass.Int32(item * self.threads_per_cta)
                if slot < staged_count:
                    staged_bins[item] = scores[(0, slot)]
            cute.arch.sync_threads()
            if tidx == cutlass.Int32(0):
                state[(0, int(TopkStateSm100.CandidateCount))] = cutlass.Int32(0)
            cute.arch.sync_threads()
            for item in cutlass.range_constexpr(
                self.final_capacity // self.threads_per_cta
            ):
                slot = tidx + cutlass.Int32(item * self.threads_per_cta)
                if slot < staged_count:
                    bin_and_id = staged_bins[item]
                    idx = cutlass.Int32(bin_and_id & cutlass.Uint32(0xFFFF))
                    bin_idx = cutlass.Int32(bin_and_id >> cutlass.Uint32(16))
                    if bin_idx > crossing:
                        self._append_output(output, state, cutlass.Int32(0), idx)
                    elif bin_idx == crossing:
                        dst = cute.arch.atomic_add(
                            (
                                state.iterator + int(TopkStateSm100.CandidateCount)
                            ).llvm_ptr,
                            cutlass.Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
                        scores[(0, dst)] = self._load_fp16_key(
                            matrix, row, idx, offsets
                        )
        else:
            count = state[(0, int(TopkStateSm100.CandidateCount))]
            values = cute.make_rmem_tensor(
                (self.final_capacity // self.threads_per_cta,), cutlass.Float32
            )
            indices = cute.make_rmem_tensor(
                (self.final_capacity // self.threads_per_cta,), cutlass.Int32
            )
            for item in cutlass.range_constexpr(
                self.final_capacity // self.threads_per_cta
            ):
                slot = tidx + cutlass.Int32(item * self.threads_per_cta)
                if slot < count:
                    if cutlass.const_expr(self.use_fp16_score):
                        key = cutlass.Uint32(scores[(0, slot)])
                        ordered = key >> cutlass.Uint32(16)
                        bits = ordered ^ cutlass.Uint32(0x8000)
                        if ordered < cutlass.Uint32(0x8000):
                            bits = ~ordered
                        half_bits = cutlass.Uint16(bits)
                        half_value = cutlass.Float16(
                            llvm.bitcast(
                                cutlass.Float16.mlir_type, half_bits.ir_value()
                            )
                        )
                        values[item] = cutlass.Float32(half_value)
                        indices[item] = cutlass.Int32((~key) & cutlass.Uint32(0xFFFF))
                    else:
                        values[item] = scores[(0, slot)]
                        indices[item] = ids[(0, slot)]
            # Every source element must be in registers before the shared buffer
            # is reused for the crossing bin, including the shared count itself.
            cute.arch.sync_threads()
            if tidx == cutlass.Int32(0):
                state[(0, int(TopkStateSm100.CandidateCount))] = cutlass.Int32(0)
            cute.arch.sync_threads()
            for item in cutlass.range_constexpr(
                self.final_capacity // self.threads_per_cta
            ):
                slot = tidx + cutlass.Int32(item * self.threads_per_cta)
                if slot < count:
                    self._gvr_collect_value(
                        values[item],
                        indices[item],
                        lower,
                        scale,
                        crossing,
                        scores,
                        ids,
                        output,
                        state,
                    )

    @cute.jit
    def _gvr_stream_value(
        self,
        value,
        idx,
        lower,
        scale,
        crossing,
        histogram,
        scores,
        ids,
        output,
        state,
        collect: cutlass.Constexpr[bool],
    ):
        if value != value:
            value = cutlass.Float32(float("-inf"))
        if cutlass.const_expr(collect):
            self._gvr_collect_value(
                value, idx, lower, scale, crossing, scores, ids, output, state
            )
        else:
            self._gvr_stage_value(
                value, idx, lower, scale, histogram, scores, ids, state
            )

    @cute.jit
    def _gvr_survivor_value(self, words, item):
        word_idx = item >> cutlass.Int32(1)
        bits = words[0]
        for w in cutlass.range_constexpr(1, 4):
            bits = words[w] if word_idx == cutlass.Int32(w) else bits
        half_bits = cutlass.Uint16(
            bits >> cutlass.Uint32((item & cutlass.Int32(1)) * cutlass.Int32(16))
        )
        return cutlass.Float32(
            cutlass.Float16(
                llvm.bitcast(cutlass.Float16.mlir_type, half_bits.ir_value())
            )
        )

    @cute.jit
    def _gvr_emit_reserved(
        self, value, idx, slot, lower, scale, histogram, scores, ids
    ):
        b = self._gvr_bin(value, lower, scale)
        cute.arch.atomic_add(
            (histogram.iterator + self._histogram_bin(b)).llvm_ptr,
            cutlass.Int32(1),
            sem="relaxed",
            scope="cta",
        )
        if slot < cutlass.Int32(self.final_capacity):
            if cutlass.const_expr(self.use_fp16_score):
                scores[(0, slot)] = (
                    cutlass.Uint32(b) << cutlass.Uint32(16)
                ) | cutlass.Uint32(idx)
            else:
                scores[(0, slot)] = value
                ids[(0, slot)] = idx

    @cute.jit
    def _gvr_stream_row(
        self,
        matrix,
        row,
        offsets,
        begin,
        end,
        lower,
        scale,
        crossing,
        histogram,
        scores,
        ids,
        output,
        state,
        tidx,
        collect: cutlass.Constexpr[bool],
    ):
        # Align physical addresses within the padded compact or public 2D row.
        # Scalar head/tail elements preserve arbitrary initial block counts.
        vector_elements = cutlass.const_expr(8 if self.use_fp16_score else 4)
        row_base = self._score_row_base(matrix, row, offsets)
        aligned_begin = cutlass.Int32(
            (
                (row_base + cutlass.Int64(begin) + cutlass.Int64(vector_elements - 1))
                // cutlass.Int64(vector_elements)
            )
            * cutlass.Int64(vector_elements)
            - row_base
        )
        aligned_end = cutlass.Int32(
            ((row_base + cutlass.Int64(end)) // cutlass.Int64(vector_elements))
            * cutlass.Int64(vector_elements)
            - row_base
        )
        head_end = min(aligned_begin, end)
        tail_begin = max(aligned_end, head_end)
        idx = cutlass.Int32(0)
        value = cutlass.Float32(0.0)
        bits = cutlass.Uint32(0)
        half_bits = cutlass.Uint16(0)
        half_value = cutlass.Float16(0.0)
        for idx in range(begin + tidx, head_end, self.threads_per_cta):
            value = self._gvr_score(matrix, row, idx, offsets)
            self._gvr_stream_value(
                value,
                idx,
                lower,
                scale,
                crossing,
                histogram,
                scores,
                ids,
                output,
                state,
                collect,
            )
        floor_pair = cutlass.Uint32(0)
        if cutlass.const_expr(self.use_fp16_score):
            floor_half = cutlass.Uint32(_ceil_half_bits(lower))
            floor_pair = floor_half | (floor_half << cutlass.Uint32(16))
        if cutlass.const_expr(not collect):
            words = cute.make_rmem_tensor((4,), cutlass.Uint32)
            lane = tidx & cutlass.Int32(31)
            b = cutlass.Int32(0)
            base = cutlass.Int32(0)
            mask = cutlass.Uint32(0)
            count = cutlass.Int32(0)
            inclusive = cutlass.Int32(0)
            reserved = cutlass.Int32(0)
            slot = cutlass.Int32(0)
            # All lanes take the same iteration count. FP16 reserves slots
            # once per active thread vector, avoiding per-iteration warp scans.
            # FP32 retains warp-aggregated reservation; neither path reserves
            # one slot at a time for individual survivors.
            for base in range(
                aligned_begin, aligned_end, self.threads_per_cta * vector_elements
            ):
                idx = base + tidx * cutlass.Int32(vector_elements)
                mask = cutlass.Uint32(0)
                if idx < aligned_end:
                    vector = cute.arch.load(
                        (matrix.iterator + row_base + cutlass.Int64(idx)).llvm_ptr,
                        ir.VectorType.get([4], cutlass.Uint32.mlir_type),
                        cop="cg",
                    )
                    for word in cutlass.range_constexpr(4):
                        bits = cutlass.Uint32(
                            llvm.extractelement(vector, cutlass.Int32(word).ir_value())
                        )
                        words[word] = bits
                        if cutlass.const_expr(self.use_fp16_score):
                            mask |= _pair_survivor_mask(
                                bits, floor_pair
                            ) << cutlass.Uint32(word * 2)
                        else:
                            if _uint32_as_float(bits) >= lower:
                                mask |= cutlass.Uint32(1 << word)
                count = cutlass.Int32(cute.arch.popc(mask))
                if cutlass.const_expr(self.use_fp16_score):
                    slot = cutlass.Int32(0)
                    if count > cutlass.Int32(0):
                        slot = cute.arch.atomic_add(
                            (
                                state.iterator + int(TopkStateSm100.CandidateCount)
                            ).llvm_ptr,
                            count,
                            sem="relaxed",
                            scope="cta",
                        )
                else:
                    inclusive = _warp_scan_inclusive(count, lane, 32, unrolled=True)
                    reserved = cutlass.Int32(0)
                    if lane == cutlass.Int32(31) and inclusive > cutlass.Int32(0):
                        reserved = cute.arch.atomic_add(
                            (
                                state.iterator + int(TopkStateSm100.CandidateCount)
                            ).llvm_ptr,
                            inclusive,
                            sem="relaxed",
                            scope="cta",
                        )
                    slot = cute.arch.shuffle_sync(reserved, 31) + inclusive - count
                if cutlass.const_expr(self.use_fp16_score):
                    # GVR2 uses a survivor bit-walk, not eight divergent
                    # position-specific bodies. With one four-word vector,
                    # select the admitted half from registers without a reload.
                    if mask != cutlass.Uint32(0):
                        item = cutlass.Int32(
                            cute.arch.popc(
                                (mask & (cutlass.Uint32(0) - mask)) - cutlass.Uint32(1)
                            )
                        )
                        mask &= mask - cutlass.Uint32(1)
                        selected_idx = idx + item
                        selected_value = self._gvr_survivor_value(words, item)
                        while mask != cutlass.Uint32(0):
                            item = cutlass.Int32(
                                cute.arch.popc(
                                    (mask & (cutlass.Uint32(0) - mask))
                                    - cutlass.Uint32(1)
                                )
                            )
                            mask &= mask - cutlass.Uint32(1)
                            next_idx = idx + item
                            next_value = self._gvr_survivor_value(words, item)
                            self._gvr_emit_reserved(
                                selected_value,
                                selected_idx,
                                slot,
                                lower,
                                scale,
                                histogram,
                                scores,
                                ids,
                            )
                            selected_idx = next_idx
                            selected_value = next_value
                            slot += cutlass.Int32(1)
                        self._gvr_emit_reserved(
                            selected_value,
                            selected_idx,
                            slot,
                            lower,
                            scale,
                            histogram,
                            scores,
                            ids,
                        )
                else:
                    for item in cutlass.range_constexpr(vector_elements):
                        if (mask & cutlass.Uint32(1 << item)) != cutlass.Uint32(0):
                            value = _uint32_as_float(words[item])
                            b = self._gvr_bin(value, lower, scale)
                            cute.arch.atomic_add(
                                (histogram.iterator + self._histogram_bin(b)).llvm_ptr,
                                cutlass.Int32(1),
                                sem="relaxed",
                                scope="cta",
                            )
                            if slot < cutlass.Int32(self.final_capacity):
                                scores[(0, slot)] = value
                                ids[(0, slot)] = idx + cutlass.Int32(item)
                            slot += cutlass.Int32(1)

        else:
            for idx in range(
                aligned_begin + tidx * cutlass.Int32(vector_elements),
                aligned_end,
                self.threads_per_cta * vector_elements,
            ):
                vector = cute.arch.load(
                    (matrix.iterator + row_base + cutlass.Int64(idx)).llvm_ptr,
                    ir.VectorType.get([4], cutlass.Uint32.mlir_type),
                    cop="cg",
                )
                for word in cutlass.range_constexpr(4):
                    bits = cutlass.Uint32(
                        llvm.extractelement(vector, cutlass.Int32(word).ir_value())
                    )
                    if cutlass.const_expr(self.use_fp16_score):
                        # Reject pairs in their stored precision before converting
                        # admitted values to FP32 for adaptive-bin classification.
                        if _any_ge_f16x2(bits, floor_pair) != cutlass.Uint32(0):
                            for part in cutlass.range_constexpr(2):
                                half_bits = cutlass.Uint16(
                                    bits >> cutlass.Uint32(part * 16)
                                )
                                half_value = cutlass.Float16(
                                    llvm.bitcast(
                                        cutlass.Float16.mlir_type, half_bits.ir_value()
                                    )
                                )
                                value = cutlass.Float32(half_value)
                                self._gvr_stream_value(
                                    value,
                                    idx + cutlass.Int32(word * 2 + part),
                                    lower,
                                    scale,
                                    crossing,
                                    histogram,
                                    scores,
                                    ids,
                                    output,
                                    state,
                                    collect,
                                )
                    else:
                        value = _uint32_as_float(bits)
                        self._gvr_stream_value(
                            value,
                            idx + cutlass.Int32(word),
                            lower,
                            scale,
                            crossing,
                            histogram,
                            scores,
                            ids,
                            output,
                            state,
                            collect,
                        )
        for idx in range(tail_begin + tidx, end, self.threads_per_cta):
            value = self._gvr_score(matrix, row, idx, offsets)
            self._gvr_stream_value(
                value,
                idx,
                lower,
                scale,
                crossing,
                histogram,
                scores,
                ids,
                output,
                state,
                collect,
            )

    @cute.jit
    def _gvr_crossing(self, histogram, state, tidx):
        if tidx == cutlass.Int32(0):
            state[(0, int(TopkStateSm100.CoarseThreshold))] = cutlass.Int32(-1)
            state[(0, int(TopkStateSm100.CoarseBinSize))] = cutlass.Int32(0)
        cute.arch.sync_threads()
        if tidx < cutlass.Int32(32):
            counts = [cutlass.Int32(0) for _ in range(self.gvr_num_bins // 32)]
            total = cutlass.Int32(0)
            for item in cutlass.range_constexpr(self.gvr_num_bins // 32):
                b = self.gvr_num_bins - 1 - tidx * (self.gvr_num_bins // 32) - item
                counts[item] = histogram[(0, self._histogram_bin(b))]
                total += counts[item]
            inclusive = _warp_scan_inclusive(total, tidx, 32, unrolled=True)
            running = inclusive - total
            need = state[(0, int(TopkStateSm100.DynamicNeed))]
            for item in cutlass.range_constexpr(self.gvr_num_bins // 32):
                count = counts[item]
                if (
                    count > cutlass.Int32(0)
                    and running < need
                    and running + count >= need
                ):
                    b = self.gvr_num_bins - 1 - tidx * (self.gvr_num_bins // 32) - item
                    state[(0, int(TopkStateSm100.CoarseThreshold))] = b
                    state[(0, int(TopkStateSm100.CoarseBinSize))] = count
                running += count
        cute.arch.sync_threads()

    @cute.jit
    def _gvr_sample_crossing(self, histogram, state, tidx, retry_need):
        if tidx == cutlass.Int32(0):
            state[(0, int(TopkStateSm100.CoarseThreshold))] = cutlass.Int32(-1)
            state[(0, int(TopkStateSm100.CoarseBinSize))] = cutlass.Int32(0)
            state[(0, int(TopkStateSm100.GvrRetryThreshold))] = cutlass.Int32(-1)
        cute.arch.sync_threads()
        if tidx < cutlass.Int32(32):
            counts = [cutlass.Int32(0) for _ in range(self.gvr_num_bins // 32)]
            total = cutlass.Int32(0)
            for item in cutlass.range_constexpr(self.gvr_num_bins // 32):
                b = self.gvr_num_bins - 1 - tidx * (self.gvr_num_bins // 32) - item
                counts[item] = histogram[(0, self._histogram_bin(b))]
                total += counts[item]
            inclusive = _warp_scan_inclusive(total, tidx, 32, unrolled=True)
            running = inclusive - total
            need = state[(0, int(TopkStateSm100.DynamicNeed))]
            for item in cutlass.range_constexpr(self.gvr_num_bins // 32):
                count = counts[item]
                if (
                    count > cutlass.Int32(0)
                    and running < need
                    and running + count >= need
                ):
                    b = self.gvr_num_bins - 1 - tidx * (self.gvr_num_bins // 32) - item
                    state[(0, int(TopkStateSm100.CoarseThreshold))] = b
                    state[(0, int(TopkStateSm100.CoarseBinSize))] = count
                if (
                    count > cutlass.Int32(0)
                    and running < retry_need
                    and running + count >= retry_need
                ):
                    retry_bin = (
                        self.gvr_num_bins - 1 - tidx * (self.gvr_num_bins // 32) - item
                    )
                    state[(0, int(TopkStateSm100.GvrRetryThreshold))] = retry_bin
                running += count
        cute.arch.sync_threads()

    @cute.jit
    def _gvr_refine(
        self, scores, ids, histogram, warp_sums, threshold, output, state, tidx
    ):
        count = state[(0, int(TopkStateSm100.CandidateCount))]
        if count <= cutlass.Int32(self.gvr_direct_rank_limit):
            if cutlass.const_expr(self.use_fp16_score):
                self._select_packed_candidate_insertion(scores, output, state, tidx)
            else:
                self._select_candidate_insertion_deterministic(
                    scores, ids, output, state, tidx
                )
        else:
            if cutlass.const_expr(self.use_fp16_score):
                # An adaptive value bin need not share the fixed high radix
                # prefix expected by the old packed coarse-bin endgame.
                self._build_candidate_histogram(0, scores, histogram, state, tidx)
                for step in cutlass.range_constexpr(3):
                    bins = self.num_bins if cutlass.const_expr(step < 2) else 1024
                    self._record_radix_thresholds(
                        step, histogram, warp_sums, threshold, state, tidx, bins
                    )
                    self._partition_candidate_step(
                        step, scores, ids, histogram, output, state, tidx
                    )
                self._append_equal_packed_candidates(scores, output, state, tidx)
            else:
                self._select_candidate_topk(
                    scores, ids, histogram, warp_sums, threshold, output, state, tidx
                )

    @cute.jit
    def _gvr_select(
        self,
        mTopkScore,
        sFinalScore,
        sFinalIdx,
        sHistogram,
        sWarpSums,
        sThreshold,
        sOutput,
        sState,
        sSamples,
        q_global,
        eligible_begin,
        eligible_end,
        q_in_pair,
        tidx,
        mScoreRowOffsets=None,
    ):
        # GVR2 organization: calibrate from this row, verify exact bin counts,
        # emit bins above the crossing, and refine only the crossing bin.
        # A failed bracket or oversized crossing uses exact full-row selection.
        # Reference: NVIDIA/TensorRT-LLM, 11e4c276e445d53394ebb6b3507475c727ba3a22,
        # gvr_topk_decode_self_sampling.py (Apache-2.0).
        span = eligible_end - eligible_begin
        need = sState[(0, int(TopkStateSm100.DynamicNeed))]
        sample_count = cutlass.Int32(self.threads_per_cta * 2)
        if sample_count > span:
            sample_count = span
        minimum = cutlass.Uint32(0xFFFFFFFF)
        maximum = cutlass.Uint32(0)
        row_values = None
        idx = cutlass.Int32(0)
        value = cutlass.Float32(float("-inf"))
        b = cutlass.Int32(0)
        if cutlass.const_expr(self.register_capacity > 0):
            row_values = cute.make_rmem_tensor(
                (self.register_capacity // self.threads_per_cta,), self.score_dtype
            )
            for item in cutlass.range_constexpr(
                self.register_capacity // self.threads_per_cta
            ):
                idx = eligible_begin + tidx + cutlass.Int32(item * self.threads_per_cta)
                value = cutlass.Float32(float("-inf"))
                if idx < eligible_end:
                    value = self._gvr_score(mTopkScore, q_global, idx, mScoreRowOffsets)
                    key = self._ordered_fp32(value)
                    if key < minimum:
                        minimum = key
                    if key > maximum:
                        maximum = key
                row_values[item] = self.score_dtype(value)
        else:
            for item in cutlass.range_constexpr(2):
                sample_idx = tidx + cutlass.Int32(item * self.threads_per_cta)
                value = cutlass.Float32(float("-inf"))
                if sample_idx < sample_count:
                    idx = eligible_begin + sample_idx
                    if span >= cutlass.Int32(self.threads_per_cta * 2):
                        # Public Indexer/Tree inputs have <=65536 blocks;
                        # this local-column product fits in signed INT32.
                        idx = eligible_begin + (
                            (sample_idx * span)
                            >> cutlass.Int32(
                                (self.threads_per_cta * 2).bit_length() - 1
                            )
                        )
                    value = self._gvr_score(mTopkScore, q_global, idx, mScoreRowOffsets)
                    key = self._ordered_fp32(value)
                    if key < minimum:
                        minimum = key
                    if key > maximum:
                        maximum = key
                sSamples[sample_idx] = value
        minimum = _warp_min_u32(minimum)
        maximum = _warp_max_u32(maximum)
        lane = tidx % cutlass.Int32(32)
        warp = tidx // cutlass.Int32(32)
        if lane == cutlass.Int32(0):
            sHistogram[(0, warp)] = cutlass.Int32(minimum)
            sHistogram[(0, warp + cutlass.Int32(self.num_warps))] = cutlass.Int32(
                maximum
            )
        cute.arch.sync_threads()
        for w in cutlass.range_constexpr(self.num_warps):
            lo = cutlass.Uint32(sHistogram[(0, w)])
            hi = cutlass.Uint32(sHistogram[(0, w + self.num_warps)])
            if lo < minimum:
                minimum = lo
            if hi > maximum:
                maximum = hi
        lo_bits = minimum ^ cutlass.Uint32(0x80000000)
        if minimum < cutlass.Uint32(0x80000000):
            lo_bits = ~minimum
        hi_bits = maximum ^ cutlass.Uint32(0x80000000)
        if maximum < cutlass.Uint32(0x80000000):
            hi_bits = ~maximum
        lower = _uint32_as_float(lo_bits)
        upper = _uint32_as_float(hi_bits)
        cute.arch.sync_threads()
        width = upper - lower
        scale = cutlass.Float32(0.0)
        retry_lower = cutlass.Float32(float("-inf"))
        crossing = cutlass.Int32(-1)
        valid = (width > cutlass.Float32(1.0e-30)) & (
            width < cutlass.Float32(float("inf"))
        )
        if valid:
            if cutlass.const_expr(self.register_capacity == 0):
                # Only a monotone bin mapping is required: exact populations
                # and boundary refinement establish the selected set.
                scale = cutlass.Float32(self.gvr_num_bins - 1) * cute.arch.rcp_approx(
                    width
                )
                self._clear_histogram(sHistogram, tidx, self.gvr_num_bins)
                for item in cutlass.range_constexpr(2):
                    sample_idx = tidx + cutlass.Int32(item * self.threads_per_cta)
                    if sample_idx < sample_count:
                        b = self._gvr_bin(sSamples[sample_idx], lower, scale)
                        cute.arch.atomic_add(
                            (sHistogram.iterator + self._histogram_bin(b)).llvm_ptr,
                            cutlass.Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
                if tidx == cutlass.Int32(0):
                    target = cute.ceil_div(
                        need
                        * sample_count
                        * cutlass.Int32(2 if self.use_fp16_score else 4),
                        span,
                    )
                    if target > sample_count:
                        target = sample_count
                    if target < cutlass.Int32(1):
                        target = cutlass.Int32(1)
                    sState[(0, int(TopkStateSm100.DynamicNeed))] = target
                cute.arch.sync_threads()
                if cutlass.const_expr(self.use_fp16_score):
                    retry_need = min(
                        sample_count,
                        max(
                            cutlass.Int32(1),
                            cute.ceil_div(need * sample_count * cutlass.Int32(4), span),
                        ),
                    )
                    self._gvr_sample_crossing(sHistogram, sState, tidx, retry_need)
                    retry_lower = lower + cutlass.Float32(
                        sState[(0, int(TopkStateSm100.GvrRetryThreshold))]
                    ) * cute.arch.rcp_approx(scale)
                else:
                    self._gvr_crossing(sHistogram, sState, tidx)
                crossing = sState[(0, int(TopkStateSm100.CoarseThreshold))]
                lower = lower + cutlass.Float32(crossing) * cute.arch.rcp_approx(scale)
                if tidx == cutlass.Int32(0):
                    sState[(0, int(TopkStateSm100.DynamicNeed))] = need
                cute.arch.sync_threads()
                width = upper - lower
                valid = (width > cutlass.Float32(1.0e-30)) & (
                    width < cutlass.Float32(float("inf"))
                )
            if valid:
                scale = cutlass.Float32(self.gvr_num_bins - 1) * cute.arch.rcp_approx(
                    width
                )
                self._clear_histogram(sHistogram, tidx, self.gvr_num_bins)
                if cutlass.const_expr(self.register_capacity > 0):
                    for item in cutlass.range_constexpr(
                        self.register_capacity // self.threads_per_cta
                    ):
                        idx = (
                            eligible_begin
                            + tidx
                            + cutlass.Int32(item * self.threads_per_cta)
                        )
                        if idx < eligible_end:
                            self._gvr_verify_value(
                                cutlass.Float32(row_values[item]),
                                lower,
                                scale,
                                sHistogram,
                            )
                else:
                    self._gvr_stream_row(
                        mTopkScore,
                        q_global,
                        mScoreRowOffsets,
                        eligible_begin,
                        eligible_end,
                        lower,
                        scale,
                        crossing,
                        sHistogram,
                        sFinalScore,
                        sFinalIdx,
                        sOutput,
                        sState,
                        tidx,
                        False,
                    )
                cute.arch.sync_threads()
                self._gvr_crossing(sHistogram, sState, tidx)
                crossing = sState[(0, int(TopkStateSm100.CoarseThreshold))]
                population = sState[(0, int(TopkStateSm100.CoarseBinSize))]
                if cutlass.const_expr(
                    self.use_fp16_score and self.register_capacity == 0
                ):
                    # A failed tight bracket retries the same exact verify with
                    # the conservative sample threshold before full radix.
                    # No winners have been emitted at this point.
                    if crossing < cutlass.Int32(0) and retry_lower < lower:
                        lower = retry_lower
                        scale = cutlass.Float32(
                            self.gvr_num_bins - 1
                        ) * cute.arch.rcp_approx(upper - lower)
                        if tidx == cutlass.Int32(0):
                            sState[(0, int(TopkStateSm100.CandidateCount))] = (
                                cutlass.Int32(0)
                            )
                        self._clear_histogram(sHistogram, tidx, self.gvr_num_bins)
                        self._gvr_stream_row(
                            mTopkScore,
                            q_global,
                            mScoreRowOffsets,
                            eligible_begin,
                            eligible_end,
                            lower,
                            scale,
                            crossing,
                            sHistogram,
                            sFinalScore,
                            sFinalIdx,
                            sOutput,
                            sState,
                            tidx,
                            False,
                        )
                        cute.arch.sync_threads()
                        self._gvr_crossing(sHistogram, sState, tidx)
                        crossing = sState[(0, int(TopkStateSm100.CoarseThreshold))]
                        population = sState[(0, int(TopkStateSm100.CoarseBinSize))]
                valid = (crossing >= cutlass.Int32(0)) & (
                    population <= cutlass.Int32(self.final_capacity)
                )
                if valid:
                    # Exact verification above proves that the winner prefix
                    # fits the output and the crossing fits the shared buffer.
                    if cutlass.const_expr(self.register_capacity > 0):
                        for item in cutlass.range_constexpr(
                            self.register_capacity // self.threads_per_cta
                        ):
                            idx = (
                                eligible_begin
                                + tidx
                                + cutlass.Int32(item * self.threads_per_cta)
                            )
                            if idx < eligible_end:
                                self._gvr_collect_value(
                                    cutlass.Float32(row_values[item]),
                                    idx,
                                    lower,
                                    scale,
                                    crossing,
                                    sFinalScore,
                                    sFinalIdx,
                                    sOutput,
                                    sState,
                                )
                    else:
                        staged_count = sState[(0, int(TopkStateSm100.CandidateCount))]
                        if staged_count <= cutlass.Int32(self.final_capacity):
                            self._gvr_collect_staged(
                                lower,
                                scale,
                                crossing,
                                sFinalScore,
                                sFinalIdx,
                                sOutput,
                                sState,
                                tidx,
                                mTopkScore,
                                q_global,
                                mScoreRowOffsets,
                            )
                        else:
                            cute.arch.sync_threads()
                            if tidx == cutlass.Int32(0):
                                sState[(0, int(TopkStateSm100.CandidateCount))] = (
                                    cutlass.Int32(0)
                                )
                            cute.arch.sync_threads()
                            self._gvr_stream_row(
                                mTopkScore,
                                q_global,
                                mScoreRowOffsets,
                                eligible_begin,
                                eligible_end,
                                lower,
                                scale,
                                crossing,
                                sHistogram,
                                sFinalScore,
                                sFinalIdx,
                                sOutput,
                                sState,
                                tidx,
                                True,
                            )
                    cute.arch.sync_threads()
                    self._gvr_refine(
                        sFinalScore,
                        sFinalIdx,
                        sHistogram,
                        sWarpSums,
                        sThreshold,
                        sOutput,
                        sState,
                        tidx,
                    )
        if not valid:
            self._select_full_topk(
                mTopkScore,
                sHistogram,
                sWarpSums,
                sThreshold,
                sOutput,
                sState,
                q_global,
                eligible_begin,
                eligible_end,
                q_in_pair,
                tidx,
                mScoreRowOffsets=mScoreRowOffsets,
            )

    @cute.jit
    def _ordered_fp32(self, value: cutlass.Float32) -> cutlass.Uint32:
        bits = _float_as_uint32(value)
        key = cutlass.Uint32(0)
        if bits & cutlass.Uint32(0x80000000):
            key = bits ^ cutlass.Uint32(0xFFFFFFFF)
        else:
            key = bits | cutlass.Uint32(0x80000000)
        return key

    @cute.jit
    def _pack_fp16_key(
        self,
        value: cutlass.Float16,
        block_id: cutlass.Int32,
    ) -> cutlass.Uint32:
        ordered = self._ordered_stored_fp16(value)
        id_key = (~cutlass.Uint32(block_id)) & cutlass.Uint32(0xFFFF)
        return (cutlass.Uint32(ordered) << cutlass.Uint32(16)) | id_key

    @cute.jit
    def _ordered_stored_fp16(
        self,
        value: cutlass.Float16,
    ) -> cutlass.Uint16:
        """Canonicalize and order an FP16 score without constructing its id key."""

        bits = _half_as_uint16(value)
        magnitude = bits & cutlass.Uint16(0x7FFF)
        ordered = (
            bits ^ cutlass.Uint16(0xFFFF)
            if bits & cutlass.Uint16(0x8000)
            else bits ^ cutlass.Uint16(0x8000)
        )
        if magnitude > cutlass.Uint16(0x7C00):
            # Every NaN canonicalizes to -infinity, whose ordered key is 0x03ff.
            ordered = cutlass.Uint16(0x03FF)
        elif magnitude == cutlass.Uint16(0):
            # Both signed zeros canonicalize to +0 in score ordering.
            ordered = cutlass.Uint16(0x8000)
        return ordered

    @cute.jit
    def _visible_blocks(
        self,
        seq_q: cutlass.Int32,
        seq_k: cutlass.Int32,
        q_local: cutlass.Int32,
    ) -> cutlass.Int32:
        visible_tokens = seq_k - seq_q + q_local + cutlass.Int32(1)
        if visible_tokens < cutlass.Int32(0):
            visible_tokens = cutlass.Int32(0)
        if visible_tokens > seq_k:
            visible_tokens = seq_k
        return cute.ceil_div(visible_tokens, self.block_size)

    @cute.jit
    def _load_topk_score(
        self,
        mTopkScore: cute.Tensor,
        q_global: cutlass.Int32,
        block_id: cutlass.Int32,
        mScoreRowOffsets: Optional[cute.Tensor] = None,
    ) -> cutlass.Float32:
        score = self._score_element(mTopkScore, q_global, block_id, mScoreRowOffsets)
        if score != score:
            score = cutlass.Float32(float("-inf"))
        return score

    @cute.jit
    def _load_fp16_key(
        self,
        mTopkScore: cute.Tensor,
        q_global: cutlass.Int32,
        block_id: cutlass.Int32,
        mScoreRowOffsets: Optional[cute.Tensor] = None,
    ) -> cutlass.Uint32:
        score = self._score_element(mTopkScore, q_global, block_id, mScoreRowOffsets)
        return self._pack_fp16_key(score, block_id)

    @cute.jit
    def _clear_histogram(
        self,
        sHistogram: cute.Tensor,
        tidx: cutlass.Int32,
        num_bins: cutlass.Constexpr[int],
        sync: cutlass.Constexpr[bool] = True,
    ):
        rZero = cute.make_rmem_tensor((4,), cutlass.Int32)
        rZero.fill(cutlass.Int32(0))
        # A full clear also covers the summary tail; partial (radix) clears
        # only touch the fine bins they are about to reuse.
        vectors_per_row = cutlass.const_expr(
            (num_bins + (self.summary_bins if num_bins == self.num_bins else 0)) // 4
        )
        for vector_idx in range(
            tidx, self.queries_per_block * vectors_per_row, self.threads_per_cta
        ):
            query = vector_idx // cutlass.Int32(vectors_per_row)
            in_row = vector_idx % cutlass.Int32(vectors_per_row)
            offset = query * cutlass.Int32(
                self.histogram_stride
            ) + in_row * cutlass.Int32(4)
            sVector = cute.make_tensor(
                sHistogram.iterator + offset, cute.make_layout((4,))
            )
            cute.autovec_copy(rZero, sVector)
        if cutlass.const_expr(sync):
            cute.arch.sync_threads()

    @cute.jit
    def _histogram_bin(self, bin_idx: cutlass.Int32) -> cutlass.Int32:
        return bin_idx

    @cute.jit
    def _selection_barrier(self):
        # Every supported plan uses one query per CTA.
        cute.arch.barrier(barrier_id=1, number_of_threads=self.threads_per_q)

    @cute.jit
    def _q_group_scan_inclusive(
        self,
        value: cutlass.Int32,
        sWarpSums: cute.Tensor,
        q_in_pair: cutlass.Int32,
        group_tidx: cutlass.Int32,
    ) -> cutlass.Int32:
        group_warps = cutlass.const_expr(self.num_warps // self.queries_per_block)
        warp_idx = group_tidx // cutlass.Int32(cute.arch.WARP_SIZE)
        lane_idx = group_tidx % cutlass.Int32(cute.arch.WARP_SIZE)
        value = _warp_scan_inclusive(
            value, lane_idx, cute.arch.WARP_SIZE, unrolled=self.fast_scan
        )
        warp_base = q_in_pair * cutlass.Int32(group_warps)
        if lane_idx == cutlass.Int32(cute.arch.WARP_SIZE - 1):
            sWarpSums[warp_base + warp_idx] = value
        self._selection_barrier()

        for prior in cutlass.range_constexpr(group_warps - 1):
            if warp_idx > cutlass.Int32(prior):
                value = value + sWarpSums[warp_base + cutlass.Int32(prior)]
        return value

    @cute.jit
    def _find_radix_thresholds(
        self,
        sHistogram: cute.Tensor,
        sWarpSums: cute.Tensor,
        sThreshold: cute.Tensor,
        sState: cute.Tensor,
        tidx: cutlass.Int32,
        num_bins: cutlass.Constexpr[int],
    ):
        group_threads = cutlass.const_expr(
            self.threads_per_cta // self.queries_per_block
        )
        items_per_thread = cutlass.const_expr(num_bins // group_threads)
        q_in_pair = cutlass.Int32(0)
        group_tidx = tidx - q_in_pair * cutlass.Int32(group_threads)
        need = (
            sState[(q_in_pair, int(TopkStateSm100.DynamicNeed))]
            - sState[(q_in_pair, int(TopkStateSm100.Found))]
        )
        if need < cutlass.Int32(1):
            need = cutlass.Int32(1)

        if group_tidx == cutlass.Int32(0):
            sThreshold[(q_in_pair, 0)] = cutlass.Int32(-1)
            sThreshold[(q_in_pair, 1)] = cutlass.Int32(0)
            sThreshold[(q_in_pair, 2)] = cutlass.Int32(0)
        self._selection_barrier()

        local_sum = cutlass.Int32(0)
        for item in cutlass.range_constexpr(items_per_thread):
            bin_idx = num_bins - 1 - (group_tidx * items_per_thread + item)
            physical_bin = self._histogram_bin(bin_idx)
            count = sHistogram[(q_in_pair, physical_bin)]
            local_sum = local_sum + count

        inclusive = self._q_group_scan_inclusive(
            local_sum,
            sWarpSums,
            q_in_pair,
            group_tidx,
        )
        running = inclusive - local_sum
        if running < need and inclusive >= need:
            for item in cutlass.range_constexpr(items_per_thread):
                bin_idx = num_bins - 1 - (group_tidx * items_per_thread + item)
                physical_bin = self._histogram_bin(bin_idx)
                count = sHistogram[(q_in_pair, physical_bin)]
                sHistogram[(q_in_pair, physical_bin)] = cutlass.Int32(0)
                if (
                    count > cutlass.Int32(0)
                    and running < need
                    and running + count >= need
                ):
                    sThreshold[(q_in_pair, 0)] = cutlass.Int32(bin_idx)
                    sThreshold[(q_in_pair, 1)] = count
                    sThreshold[(q_in_pair, 2)] = running
                running = running + count
        else:
            for item in cutlass.range_constexpr(items_per_thread):
                bin_idx = num_bins - 1 - (group_tidx * items_per_thread + item)
                sHistogram[(q_in_pair, self._histogram_bin(bin_idx))] = cutlass.Int32(0)
        cute.arch.sync_threads()

    @cute.jit
    def _append_output(
        self,
        sOutput: cute.Tensor,
        sState: cute.Tensor,
        q_in_pair: cutlass.Int32,
        block_id: cutlass.Int32,
    ):
        # Unchecked winner append: every caller appends a population the
        # threshold scan already proved is strictly smaller than the
        # remaining dynamic need (above-threshold bins, or full-prefix
        # matches capped by their own counter), so the slot can never spill
        # past the staged dynamic region.  With init_blocks == 0 the output
        # base folds away at compile time.
        state_offset = q_in_pair * cutlass.Int32(len(TopkStateSm100)) + cutlass.Int32(
            int(TopkStateSm100.Found)
        )
        slot = cute.arch.atomic_add(
            (sState.iterator + state_offset).llvm_ptr,
            cutlass.Int32(1),
            sem="relaxed",
            scope="cta",
        )
        if cutlass.const_expr(self.init_blocks == 0):
            sOutput[(q_in_pair, slot)] = block_id
        else:
            output_slot = sState[(q_in_pair, int(TopkStateSm100.InitCount))] + slot
            sOutput[(q_in_pair, output_slot)] = block_id

    @cute.jit
    def _radix_bin(
        self,
        key: cutlass.Uint32,
        step: cutlass.Constexpr[int],
    ) -> cutlass.Int32:
        if cutlass.const_expr(step == 0):
            return cutlass.Int32((key >> 21) & cutlass.Uint32(0x7FF))
        if cutlass.const_expr(step == 1):
            return cutlass.Int32((key >> 10) & cutlass.Uint32(0x7FF))
        return cutlass.Int32(key & cutlass.Uint32(0x3FF))

    @cute.jit
    def _matches_radix_prefix(
        self,
        key: cutlass.Uint32,
        sState: cute.Tensor,
        q_in_pair: cutlass.Int32,
        step: cutlass.Constexpr[int],
    ) -> cutlass.Boolean:
        matches = cutlass.Boolean(True)
        if cutlass.const_expr(step >= 1):
            high = cutlass.Int32((key >> 21) & cutlass.Uint32(0x7FF))
            matches = high == sState[(q_in_pair, int(TopkStateSm100.RadixHigh))]
        if cutlass.const_expr(step >= 2):
            middle = cutlass.Int32((key >> 10) & cutlass.Uint32(0x7FF))
            matches = matches and (
                middle == sState[(q_in_pair, int(TopkStateSm100.RadixMiddle))]
            )
        return matches

    @cute.jit
    def _build_candidate_histogram(
        self,
        step: cutlass.Constexpr[int],
        sFinalScore: cute.Tensor,
        sHistogram: cute.Tensor,
        sState: cute.Tensor,
        tidx: cutlass.Int32,
    ):
        num_bins = self.num_bins if cutlass.const_expr(step < 2) else 1024
        self._clear_histogram(sHistogram, tidx, num_bins)
        q_in_pair = cutlass.Int32(0)
        candidate_lane = tidx - q_in_pair * cutlass.Int32(self.threads_per_q)
        candidate_count = sState[(q_in_pair, int(TopkStateSm100.CandidateCount))]
        for candidate_idx in range(
            candidate_lane,
            candidate_count,
            self.threads_per_q,
        ):
            key = (
                sFinalScore[(q_in_pair, candidate_idx)]
                if cutlass.const_expr(self.use_fp16_score)
                else self._ordered_fp32(sFinalScore[(q_in_pair, candidate_idx)])
            )
            if self._matches_radix_prefix(key, sState, q_in_pair, step):
                bin_idx = self._radix_bin(key, step)
                cute.arch.atomic_add(
                    (
                        sHistogram.iterator
                        + q_in_pair * cutlass.Int32(self.histogram_stride)
                        + self._histogram_bin(bin_idx)
                    ).llvm_ptr,
                    cutlass.Int32(1),
                    sem="relaxed",
                    scope="cta",
                )
        cute.arch.sync_threads()

    @cute.jit
    def _partition_candidate_step(
        self,
        step: cutlass.Constexpr[int],
        sFinalScore: cute.Tensor,
        sFinalIdx: cute.Tensor,
        sHistogram: cute.Tensor,
        sOutput: cute.Tensor,
        sState: cute.Tensor,
        tidx: cutlass.Int32,
    ):
        q_in_pair = cutlass.Int32(0)
        candidate_lane = tidx - q_in_pair * cutlass.Int32(self.threads_per_q)
        candidate_count = sState[(q_in_pair, int(TopkStateSm100.CandidateCount))]
        if cutlass.const_expr(step == 0):
            threshold = sState[(q_in_pair, int(TopkStateSm100.RadixHigh))]
        elif cutlass.const_expr(step == 1):
            threshold = sState[(q_in_pair, int(TopkStateSm100.RadixMiddle))]
        else:
            threshold = sState[(q_in_pair, int(TopkStateSm100.RadixLow))]
        for candidate_idx in range(
            candidate_lane,
            candidate_count,
            self.threads_per_q,
        ):
            key = (
                sFinalScore[(q_in_pair, candidate_idx)]
                if cutlass.const_expr(self.use_fp16_score)
                else self._ordered_fp32(sFinalScore[(q_in_pair, candidate_idx)])
            )
            block_id = (
                cutlass.Int32((~key) & cutlass.Uint32(0xFFFF))
                if cutlass.const_expr(self.use_fp16_score)
                else sFinalIdx[(q_in_pair, candidate_idx)]
            )
            if self._matches_radix_prefix(key, sState, q_in_pair, step):
                bin_idx = self._radix_bin(key, step)
                if bin_idx > threshold:
                    self._append_output(
                        sOutput,
                        sState,
                        q_in_pair,
                        block_id,
                    )
                elif cutlass.const_expr(step < 2):
                    if bin_idx == threshold:
                        next_bin = self._radix_bin(key, step + 1)
                        cute.arch.atomic_add(
                            (
                                sHistogram.iterator
                                + q_in_pair * cutlass.Int32(self.histogram_stride)
                                + self._histogram_bin(next_bin)
                            ).llvm_ptr,
                            cutlass.Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
        cute.arch.sync_threads()

    @cute.jit
    def _append_equal_packed_candidates(
        self,
        sFinalKey: cute.Tensor,
        sOutput: cute.Tensor,
        sState: cute.Tensor,
        tidx: cutlass.Int32,
    ):
        q_in_pair = cutlass.Int32(0)
        candidate_lane = tidx - q_in_pair * cutlass.Int32(self.threads_per_q)
        candidate_count = sState[(q_in_pair, int(TopkStateSm100.CandidateCount))]
        for candidate_idx in range(
            candidate_lane,
            candidate_count,
            self.threads_per_q,
        ):
            key = sFinalKey[(q_in_pair, candidate_idx)]
            if self._matches_radix_prefix(key, sState, q_in_pair, 2):
                low = self._radix_bin(key, 2)
                if low == sState[(q_in_pair, int(TopkStateSm100.RadixLow))]:
                    block_id = cutlass.Int32((~key) & cutlass.Uint32(0xFFFF))
                    self._append_output(sOutput, sState, q_in_pair, block_id)
        cute.arch.sync_threads()

    @cute.jit
    def _append_equal_candidates(
        self,
        sFinalScore: cute.Tensor,
        sFinalIdx: cute.Tensor,
        sOutput: cute.Tensor,
        sState: cute.Tensor,
        tidx: cutlass.Int32,
    ):
        if tidx < cutlass.Int32(self.queries_per_block):
            sState[(tidx, int(TopkStateSm100.EqualCount))] = cutlass.Int32(0)

        q_in_pair = cutlass.Int32(0)
        candidate_lane = tidx - q_in_pair * cutlass.Int32(self.threads_per_q)
        candidate_count = sState[(q_in_pair, int(TopkStateSm100.CandidateCount))]
        needed = (
            sState[(q_in_pair, int(TopkStateSm100.DynamicNeed))]
            - sState[(q_in_pair, int(TopkStateSm100.Found))]
        )
        # Snapshot Found in every thread before any tie append increments it.
        # This barrier also publishes the EqualCount reset above.
        cute.arch.sync_threads()
        for candidate_idx in range(
            candidate_lane,
            candidate_count,
            self.threads_per_q,
        ):
            score = sFinalScore[(q_in_pair, candidate_idx)]
            key = self._ordered_fp32(score)
            if self._matches_radix_prefix(key, sState, q_in_pair, 2):
                low = self._radix_bin(key, 2)
                if low == sState[(q_in_pair, int(TopkStateSm100.RadixLow))]:
                    equal_offset = q_in_pair * cutlass.Int32(
                        len(TopkStateSm100)
                    ) + cutlass.Int32(int(TopkStateSm100.EqualCount))
                    equal_slot = cute.arch.atomic_add(
                        (sState.iterator + equal_offset).llvm_ptr,
                        cutlass.Int32(1),
                        sem="relaxed",
                        scope="cta",
                    )
                    if equal_slot < needed:
                        self._append_output(
                            sOutput,
                            sState,
                            q_in_pair,
                            sFinalIdx[(q_in_pair, candidate_idx)],
                        )
        cute.arch.sync_threads()

    @cute.jit
    def _tie_min_insert(
        self,
        sOutput: cute.Tensor,
        q_in_pair: cutlass.Int32,
        tie_base: cutlass.Int32,
        count: cutlass.Int32,
        block_id: cutlass.Int32,
    ):
        """Insert a block id into the running set of smallest exact ties."""

        carry = block_id
        tie_slot = cutlass.Int32(0)
        row_offset = q_in_pair * cutlass.Int32(self.topk) + tie_base
        while tie_slot < count:
            previous = cute.arch.atomic_min(
                sOutput.iterator + row_offset + tie_slot,
                carry,
                sem="relaxed",
                scope="cta",
            )
            if previous > carry:
                carry = previous
            tie_slot = tie_slot + cutlass.Int32(1)

    @cute.jit
    def _append_equal_candidates_deterministic(
        self,
        sFinalScore: cute.Tensor,
        sFinalIdx: cute.Tensor,
        sOutput: cute.Tensor,
        sState: cute.Tensor,
        tidx: cutlass.Int32,
    ):
        q_in_pair = cutlass.Int32(0)
        group_tidx = tidx - q_in_pair * cutlass.Int32(self.threads_per_q)
        candidate_count = sState[(q_in_pair, int(TopkStateSm100.CandidateCount))]
        found = sState[(q_in_pair, int(TopkStateSm100.Found))]
        dynamic_need = sState[(q_in_pair, int(TopkStateSm100.DynamicNeed))]
        needed = dynamic_need - found
        tie_base = sState[(q_in_pair, int(TopkStateSm100.InitCount))] + found

        for tie_slot in range(group_tidx, needed, self.threads_per_q):
            sOutput[(q_in_pair, tie_base + tie_slot)] = cutlass.Int32(0x7FFFFFFF)
        cute.arch.sync_threads()

        for candidate_idx in range(
            group_tidx,
            candidate_count,
            self.threads_per_q,
        ):
            score = sFinalScore[(q_in_pair, candidate_idx)]
            key = self._ordered_fp32(score)
            if self._matches_radix_prefix(key, sState, q_in_pair, 2):
                low = self._radix_bin(key, 2)
                if low == sState[(q_in_pair, int(TopkStateSm100.RadixLow))]:
                    self._tie_min_insert(
                        sOutput,
                        q_in_pair,
                        tie_base,
                        needed,
                        sFinalIdx[(q_in_pair, candidate_idx)],
                    )
        cute.arch.sync_threads()

        if group_tidx == cutlass.Int32(0):
            sState[(q_in_pair, int(TopkStateSm100.Found))] = dynamic_need
        cute.arch.sync_threads()

    @cute.jit
    def _build_full_histogram(
        self,
        step: cutlass.Constexpr[int],
        mTopkScore: cute.Tensor,
        sHistogram: cute.Tensor,
        sState: cute.Tensor,
        q_global: cutlass.Int32,
        eligible_begin: cutlass.Int32,
        eligible_end: cutlass.Int32,
        q_in_pair: cutlass.Int32,
        tidx: cutlass.Int32,
        mScoreRowOffsets: Optional[cute.Tensor] = None,
    ):
        num_bins = self.num_bins if cutlass.const_expr(step < 2) else 1024
        self._clear_histogram(sHistogram, tidx, num_bins)
        group_tidx = tidx - q_in_pair * cutlass.Int32(self.threads_per_q)
        for block_id in range(
            eligible_begin + group_tidx,
            eligible_end,
            self.threads_per_q,
        ):
            key = (
                self._load_fp16_key(
                    mTopkScore, q_global, block_id, mScoreRowOffsets=mScoreRowOffsets
                )
                if cutlass.const_expr(self.use_fp16_score)
                else self._ordered_fp32(
                    self._load_topk_score(
                        mTopkScore,
                        q_global,
                        block_id,
                        mScoreRowOffsets=mScoreRowOffsets,
                    )
                )
            )
            if self._matches_radix_prefix(key, sState, q_in_pair, step):
                bin_idx = self._radix_bin(key, step)
                cute.arch.atomic_add(
                    (
                        sHistogram.iterator
                        + q_in_pair * cutlass.Int32(self.histogram_stride)
                        + self._histogram_bin(bin_idx)
                    ).llvm_ptr,
                    cutlass.Int32(1),
                    sem="relaxed",
                    scope="cta",
                )
        cute.arch.sync_threads()

    @cute.jit
    def _partition_full_step(
        self,
        step: cutlass.Constexpr[int],
        mTopkScore: cute.Tensor,
        sHistogram: cute.Tensor,
        sOutput: cute.Tensor,
        sState: cute.Tensor,
        q_global: cutlass.Int32,
        eligible_begin: cutlass.Int32,
        eligible_end: cutlass.Int32,
        q_in_pair: cutlass.Int32,
        tidx: cutlass.Int32,
        mScoreRowOffsets: Optional[cute.Tensor] = None,
    ):
        if cutlass.const_expr(step == 0):
            threshold = sState[(q_in_pair, int(TopkStateSm100.RadixHigh))]
        elif cutlass.const_expr(step == 1):
            threshold = sState[(q_in_pair, int(TopkStateSm100.RadixMiddle))]
        else:
            threshold = sState[(q_in_pair, int(TopkStateSm100.RadixLow))]

        group_tidx = tidx - q_in_pair * cutlass.Int32(self.threads_per_q)
        for block_id in range(
            eligible_begin + group_tidx,
            eligible_end,
            self.threads_per_q,
        ):
            key = (
                self._load_fp16_key(
                    mTopkScore, q_global, block_id, mScoreRowOffsets=mScoreRowOffsets
                )
                if cutlass.const_expr(self.use_fp16_score)
                else self._ordered_fp32(
                    self._load_topk_score(
                        mTopkScore,
                        q_global,
                        block_id,
                        mScoreRowOffsets=mScoreRowOffsets,
                    )
                )
            )
            if self._matches_radix_prefix(key, sState, q_in_pair, step):
                bin_idx = self._radix_bin(key, step)
                if bin_idx > threshold:
                    self._append_output(
                        sOutput,
                        sState,
                        q_in_pair,
                        block_id,
                    )
                elif cutlass.const_expr(step < 2):
                    if bin_idx == threshold:
                        next_bin = self._radix_bin(key, step + 1)
                        cute.arch.atomic_add(
                            (
                                sHistogram.iterator
                                + q_in_pair * cutlass.Int32(self.histogram_stride)
                                + self._histogram_bin(next_bin)
                            ).llvm_ptr,
                            cutlass.Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
        cute.arch.sync_threads()

    @cute.jit
    def _append_equal_packed_full(
        self,
        mTopkScore: cute.Tensor,
        sOutput: cute.Tensor,
        sState: cute.Tensor,
        q_global: cutlass.Int32,
        eligible_begin: cutlass.Int32,
        eligible_end: cutlass.Int32,
        q_in_pair: cutlass.Int32,
        tidx: cutlass.Int32,
        mScoreRowOffsets: Optional[cute.Tensor] = None,
    ):
        group_tidx = tidx - q_in_pair * cutlass.Int32(self.threads_per_q)
        for block_id in range(
            eligible_begin + group_tidx,
            eligible_end,
            self.threads_per_q,
        ):
            key = self._load_fp16_key(
                mTopkScore, q_global, block_id, mScoreRowOffsets=mScoreRowOffsets
            )
            if self._matches_radix_prefix(key, sState, q_in_pair, 2):
                low = self._radix_bin(key, 2)
                if low == sState[(q_in_pair, int(TopkStateSm100.RadixLow))]:
                    self._append_output(sOutput, sState, q_in_pair, block_id)
        cute.arch.sync_threads()

    @cute.jit
    def _append_equal_full(
        self,
        mTopkScore: cute.Tensor,
        sOutput: cute.Tensor,
        sState: cute.Tensor,
        q_global: cutlass.Int32,
        eligible_begin: cutlass.Int32,
        eligible_end: cutlass.Int32,
        q_in_pair: cutlass.Int32,
        tidx: cutlass.Int32,
        mScoreRowOffsets: Optional[cute.Tensor] = None,
    ):
        if tidx < cutlass.Int32(self.queries_per_block):
            sState[(tidx, int(TopkStateSm100.EqualCount))] = cutlass.Int32(0)

        needed = (
            sState[(q_in_pair, int(TopkStateSm100.DynamicNeed))]
            - sState[(q_in_pair, int(TopkStateSm100.Found))]
        )
        # Snapshot Found in every thread before any tie append increments it.
        # This barrier also publishes the EqualCount reset above.
        cute.arch.sync_threads()
        group_tidx = tidx - q_in_pair * cutlass.Int32(self.threads_per_q)
        for block_id in range(
            eligible_begin + group_tidx,
            eligible_end,
            self.threads_per_q,
        ):
            score = self._load_topk_score(
                mTopkScore, q_global, block_id, mScoreRowOffsets=mScoreRowOffsets
            )
            key = self._ordered_fp32(score)
            if self._matches_radix_prefix(key, sState, q_in_pair, 2):
                low = self._radix_bin(key, 2)
                if low == sState[(q_in_pair, int(TopkStateSm100.RadixLow))]:
                    equal_offset = q_in_pair * cutlass.Int32(
                        len(TopkStateSm100)
                    ) + cutlass.Int32(int(TopkStateSm100.EqualCount))
                    equal_slot = cute.arch.atomic_add(
                        (sState.iterator + equal_offset).llvm_ptr,
                        cutlass.Int32(1),
                        sem="relaxed",
                        scope="cta",
                    )
                    if equal_slot < needed:
                        self._append_output(
                            sOutput,
                            sState,
                            q_in_pair,
                            block_id,
                        )
        cute.arch.sync_threads()

    @cute.jit
    def _append_equal_full_deterministic(
        self,
        mTopkScore: cute.Tensor,
        sOutput: cute.Tensor,
        sState: cute.Tensor,
        q_global: cutlass.Int32,
        eligible_begin: cutlass.Int32,
        eligible_end: cutlass.Int32,
        q_in_pair: cutlass.Int32,
        tidx: cutlass.Int32,
        mScoreRowOffsets: Optional[cute.Tensor] = None,
    ):
        group_tidx = tidx - q_in_pair * cutlass.Int32(self.threads_per_q)
        found = sState[(q_in_pair, int(TopkStateSm100.Found))]
        dynamic_need = sState[(q_in_pair, int(TopkStateSm100.DynamicNeed))]
        needed = dynamic_need - found
        tie_base = sState[(q_in_pair, int(TopkStateSm100.InitCount))] + found

        for tie_slot in range(group_tidx, needed, self.threads_per_q):
            sOutput[(q_in_pair, tie_base + tie_slot)] = cutlass.Int32(0x7FFFFFFF)
        cute.arch.sync_threads()

        for block_id in range(
            eligible_begin + group_tidx,
            eligible_end,
            self.threads_per_q,
        ):
            score = self._load_topk_score(
                mTopkScore, q_global, block_id, mScoreRowOffsets=mScoreRowOffsets
            )
            key = self._ordered_fp32(score)
            if self._matches_radix_prefix(key, sState, q_in_pair, 2):
                low = self._radix_bin(key, 2)
                if low == sState[(q_in_pair, int(TopkStateSm100.RadixLow))]:
                    self._tie_min_insert(
                        sOutput,
                        q_in_pair,
                        tie_base,
                        needed,
                        block_id,
                    )
        cute.arch.sync_threads()

        if group_tidx == cutlass.Int32(0):
            sState[(q_in_pair, int(TopkStateSm100.Found))] = dynamic_need
        cute.arch.sync_threads()

    @cute.jit
    def _record_radix_thresholds(
        self,
        step: cutlass.Constexpr[int],
        sHistogram: cute.Tensor,
        sWarpSums: cute.Tensor,
        sThreshold: cute.Tensor,
        sState: cute.Tensor,
        tidx: cutlass.Int32,
        num_bins: cutlass.Constexpr[int],
    ):
        self._find_radix_thresholds(
            sHistogram,
            sWarpSums,
            sThreshold,
            sState,
            tidx,
            num_bins,
        )
        if tidx < cutlass.Int32(self.queries_per_block):
            threshold = sThreshold[(tidx, 0)]
            if cutlass.const_expr(step == 0):
                sState[(tidx, int(TopkStateSm100.RadixHigh))] = threshold
            elif cutlass.const_expr(step == 1):
                sState[(tidx, int(TopkStateSm100.RadixMiddle))] = threshold
            else:
                sState[(tidx, int(TopkStateSm100.RadixLow))] = threshold
        cute.arch.sync_threads()

    @cute.jit
    def _select_packed_candidate_redux(
        self,
        sKeys: cute.Tensor,
        sOutput: cute.Tensor,
        q_in_pair: cutlass.Int32,
        candidate_count: cutlass.Int32,
        needed: cutlass.Int32,
        output_base: cutlass.Int32,
        lane_idx: cutlass.Int32,
    ):
        # Ordered value/index keys and warp max selection follow the approach in
        # TensorRT-LLM's TopKRedType (moeTopKFuncs.cuh, commit 84926bcb6f14).
        # Keep the boundary bucket in registers: only the winning lane advances.
        rKeys = cute.make_rmem_tensor((self.redux_candidates_per_lane,), cutlass.Uint32)
        rKeys.fill(cutlass.Uint32(0))
        for item in cutlass.range_constexpr(self.redux_candidates_per_lane):
            candidate_idx = lane_idx + cutlass.Int32(item * cute.arch.WARP_SIZE)
            if candidate_idx < candidate_count:
                rKeys[item] = cutlass.Uint32(sKeys[(q_in_pair, candidate_idx)])

        rKeys[0], rKeys[1] = _descending_pair_u32(rKeys[0], rKeys[1])
        rKeys[2], rKeys[3] = _descending_pair_u32(rKeys[2], rKeys[3])
        rKeys[0], rKeys[2] = _descending_pair_u32(rKeys[0], rKeys[2])
        rKeys[1], rKeys[3] = _descending_pair_u32(rKeys[1], rKeys[3])
        rKeys[1], rKeys[2] = _descending_pair_u32(rKeys[1], rKeys[2])

        # Zero is below every canonical FP16 key, even (-inf, block_id=65535).
        # No lane may exit early: the full warp participates in every reduction.
        for rank in range(needed):
            winner = _warp_max_u32(rKeys[0])
            if lane_idx == cutlass.Int32(0):
                sOutput[(q_in_pair, output_base + rank)] = cutlass.Int32(
                    (~winner) & cutlass.Uint32(0xFFFF)
                )
            if rKeys[0] == winner:
                for item in cutlass.range_constexpr(self.redux_candidates_per_lane - 1):
                    rKeys[item] = rKeys[item + 1]
                rKeys[self.redux_candidates_per_lane - 1] = cutlass.Uint32(0)

    @cute.jit
    def _select_packed_candidate_redux_two(
        self,
        sKeys: cute.Tensor,
        sOutput: cute.Tensor,
        q_in_pair: cutlass.Int32,
        candidate_count: cutlass.Int32,
        needed: cutlass.Int32,
        output_base: cutlass.Int32,
        lane_idx: cutlass.Int32,
    ):
        """Lower-instruction queue for boundary buckets of at most 64 keys."""
        rKeys = cute.make_rmem_tensor((2,), cutlass.Uint32)
        rKeys.fill(cutlass.Uint32(0))
        for item in cutlass.range_constexpr(2):
            candidate_idx = lane_idx + cutlass.Int32(item * cute.arch.WARP_SIZE)
            if candidate_idx < candidate_count:
                rKeys[item] = cutlass.Uint32(sKeys[(q_in_pair, candidate_idx)])
        rKeys[0], rKeys[1] = _descending_pair_u32(rKeys[0], rKeys[1])

        for rank in range(needed):
            winner = _warp_max_u32(rKeys[0])
            if lane_idx == cutlass.Int32(0):
                sOutput[(q_in_pair, output_base + rank)] = cutlass.Int32(
                    (~winner) & cutlass.Uint32(0xFFFF)
                )
            if rKeys[0] == winner:
                rKeys[0] = rKeys[1]
                rKeys[1] = cutlass.Uint32(0)

    @cute.jit
    def _select_packed_candidate_bitonic_two(
        self,
        sKeys: cute.Tensor,
        sOutput: cute.Tensor,
        q_in_pair: cutlass.Int32,
        candidate_count: cutlass.Int32,
        needed: cutlass.Int32,
        output_base: cutlass.Int32,
        lane_idx: cutlass.Int32,
    ):
        """Sort up to 64 packed keys within one full warp's registers."""

        rKeys = cute.make_rmem_tensor((2,), cutlass.Uint32)
        rKeys.fill(cutlass.Uint32(0))
        for item in cutlass.range_constexpr(2):
            candidate_idx = lane_idx + cutlass.Int32(item * cute.arch.WARP_SIZE)
            if candidate_idx < candidate_count:
                rKeys[item] = cutlass.Uint32(sKeys[(q_in_pair, candidate_idx)])

        # Index bits 0..4 name the lane and bit 5 names the register.
        for merge_log in cutlass.range_constexpr(1, 7):
            merge_size = 1 << merge_log
            for stage in cutlass.range_constexpr(merge_log):
                distance = 1 << (merge_log - stage - 1)
                if cutlass.const_expr(distance < cute.arch.WARP_SIZE):
                    for item in cutlass.range_constexpr(2):
                        key = rKeys[item]
                        other = cutlass.Uint32(
                            cute.arch.shuffle_sync_bfly(
                                key, distance, mask=0xFFFFFFFF, mask_and_clamp=31
                            )
                        )
                        key_idx = lane_idx + cutlass.Int32(item * cute.arch.WARP_SIZE)
                        descending = (
                            key_idx & cutlass.Int32(merge_size)
                        ) == cutlass.Int32(0)
                        lower = (lane_idx & cutlass.Int32(distance)) == cutlass.Int32(0)
                        take_max = descending == lower
                        swap = (other > key) == take_max
                        rKeys[item] = other if swap else key
                else:
                    hi, lo = _descending_pair_u32(rKeys[0], rKeys[1])
                    rKeys[0], rKeys[1] = hi, lo

        for item in cutlass.range_constexpr(2):
            rank = lane_idx + cutlass.Int32(item * cute.arch.WARP_SIZE)
            if rank < needed:
                sOutput[(q_in_pair, output_base + rank)] = cutlass.Int32(
                    (~rKeys[item]) & cutlass.Uint32(0xFFFF)
                )

    @cute.jit
    def _select_packed_candidate_bitonic(
        self,
        sKeys: cute.Tensor,
        sOutput: cute.Tensor,
        q_in_pair: cutlass.Int32,
        candidate_count: cutlass.Int32,
        needed: cutlass.Int32,
        output_base: cutlass.Int32,
        lane_idx: cutlass.Int32,
    ):
        """Sort up to 128 packed keys within one full warp's registers."""
        rKeys = cute.make_rmem_tensor((4,), cutlass.Uint32)
        rKeys.fill(cutlass.Uint32(0))
        for item in cutlass.range_constexpr(4):
            candidate_idx = lane_idx + cutlass.Int32(item * cute.arch.WARP_SIZE)
            if candidate_idx < candidate_count:
                rKeys[item] = cutlass.Uint32(sKeys[(q_in_pair, candidate_idx)])

        # Index bits 0..4 name the lane; bits 5..6 name its register.
        # Every lane executes every shuffle, including zero-padded lanes.
        for merge_log in cutlass.range_constexpr(1, 8):
            merge_size = 1 << merge_log
            for stage in cutlass.range_constexpr(merge_log):
                distance = 1 << (merge_log - stage - 1)
                if cutlass.const_expr(distance < cute.arch.WARP_SIZE):
                    for item in cutlass.range_constexpr(4):
                        key = rKeys[item]
                        other = cutlass.Uint32(
                            cute.arch.shuffle_sync_bfly(
                                key, distance, mask=0xFFFFFFFF, mask_and_clamp=31
                            )
                        )
                        key_idx = lane_idx + cutlass.Int32(item * cute.arch.WARP_SIZE)
                        descending = (
                            key_idx & cutlass.Int32(merge_size)
                        ) == cutlass.Int32(0)
                        lower = (lane_idx & cutlass.Int32(distance)) == cutlass.Int32(0)
                        take_max = descending == lower
                        swap = (other > key) == take_max
                        rKeys[item] = other if swap else key
                else:
                    for item in cutlass.range_constexpr(4):
                        partner = item ^ (distance // cute.arch.WARP_SIZE)
                        if cutlass.const_expr(item < partner):
                            hi, lo = _descending_pair_u32(rKeys[item], rKeys[partner])
                            if cutlass.const_expr(
                                (item * cute.arch.WARP_SIZE) & merge_size == 0
                            ):
                                rKeys[item], rKeys[partner] = hi, lo
                            else:
                                rKeys[item], rKeys[partner] = lo, hi

        # Canonical valid keys are nonzero, so padding cannot reach these ranks.
        for item in cutlass.range_constexpr(4):
            rank = lane_idx + cutlass.Int32(item * cute.arch.WARP_SIZE)
            if rank < needed:
                sOutput[(q_in_pair, output_base + rank)] = cutlass.Int32(
                    (~rKeys[item]) & cutlass.Uint32(0xFFFF)
                )

    @cute.jit
    def _select_candidate_topk(
        self,
        sFinalScore: cute.Tensor,
        sFinalIdx: cute.Tensor,
        sHistogram: cute.Tensor,
        sWarpSums: cute.Tensor,
        sThreshold: cute.Tensor,
        sOutput: cute.Tensor,
        sState: cute.Tensor,
        tidx: cutlass.Int32,
    ):
        self._build_candidate_histogram(0, sFinalScore, sHistogram, sState, tidx)
        for step in cutlass.range_constexpr(3):
            bins = self.num_bins if cutlass.const_expr(step < 2) else 1024
            self._record_radix_thresholds(
                step, sHistogram, sWarpSums, sThreshold, sState, tidx, bins
            )
            self._partition_candidate_step(
                step, sFinalScore, sFinalIdx, sHistogram, sOutput, sState, tidx
            )
        if cutlass.const_expr(self.deterministic):
            self._append_equal_candidates_deterministic(
                sFinalScore, sFinalIdx, sOutput, sState, tidx
            )
        else:
            self._append_equal_candidates(sFinalScore, sFinalIdx, sOutput, sState, tidx)

    @cute.jit
    def _select_packed_candidate_insertion(
        self,
        sFinalKey: cute.Tensor,
        sOutput: cute.Tensor,
        sState: cute.Tensor,
        tidx: cutlass.Int32,
    ):
        group_threads = cutlass.const_expr(
            self.threads_per_cta // self.queries_per_block
        )
        q_in_pair = cutlass.Int32(0)
        candidate_idx = tidx - q_in_pair * cutlass.Int32(group_threads)
        candidate_count = sState[(q_in_pair, int(TopkStateSm100.CandidateCount))]
        found = sState[(q_in_pair, int(TopkStateSm100.Found))]
        needed = sState[(q_in_pair, int(TopkStateSm100.DynamicNeed))] - found
        output_base = sState[(q_in_pair, int(TopkStateSm100.InitCount))] + found
        if needed > cutlass.Int32(0) and needed == candidate_count:
            # When every candidate survives, preserve the set with a direct
            # parallel copy instead of ranking keys that cannot be rejected.
            if candidate_idx < candidate_count:
                key = cutlass.Uint32(sFinalKey[(q_in_pair, candidate_idx)])
                sOutput[(q_in_pair, output_base + candidate_idx)] = cutlass.Int32(
                    (~key) & cutlass.Uint32(0xFFFF)
                )
        elif (
            needed > cutlass.Int32(0)
            and needed <= cutlass.Int32(self.redux_max_results)
            and candidate_count
            <= cutlass.Int32(self.redux_candidates_per_lane * cute.arch.WARP_SIZE)
        ):
            if candidate_idx < cutlass.Int32(cute.arch.WARP_SIZE):
                if candidate_count <= cutlass.Int32(2 * cute.arch.WARP_SIZE):
                    self._select_packed_candidate_redux_two(
                        sFinalKey,
                        sOutput,
                        q_in_pair,
                        candidate_count,
                        needed,
                        output_base,
                        candidate_idx,
                    )
                else:
                    self._select_packed_candidate_redux(
                        sFinalKey,
                        sOutput,
                        q_in_pair,
                        candidate_count,
                        needed,
                        output_base,
                        candidate_idx,
                    )
        elif needed > cutlass.Int32(0) and candidate_count <= cutlass.Int32(
            2 * cute.arch.WARP_SIZE
        ):
            if candidate_idx < cutlass.Int32(cute.arch.WARP_SIZE):
                self._select_packed_candidate_bitonic_two(
                    sFinalKey,
                    sOutput,
                    q_in_pair,
                    candidate_count,
                    needed,
                    output_base,
                    candidate_idx,
                )
        elif (
            needed > cutlass.Int32(0)
            and candidate_count > cutlass.Int32(2 * cute.arch.WARP_SIZE)
            and candidate_count <= cutlass.Int32(4 * cute.arch.WARP_SIZE)
        ):
            if candidate_idx < cutlass.Int32(cute.arch.WARP_SIZE):
                self._select_packed_candidate_bitonic(
                    sFinalKey,
                    sOutput,
                    q_in_pair,
                    candidate_count,
                    needed,
                    output_base,
                    candidate_idx,
                )
        elif needed > cutlass.Int32(0) and candidate_idx < candidate_count:
            key = sFinalKey[(q_in_pair, candidate_idx)]
            rank = cutlass.Int32(0)
            aligned_count = candidate_count & cutlass.Int32(-4)
            for other_base in range(0, aligned_count, 4):
                other_vector = cute.arch.load(
                    (
                        sFinalKey.iterator
                        + q_in_pair * cutlass.Int32(self.final_capacity)
                        + other_base
                    ).llvm_ptr,
                    ir.VectorType.get([4], cutlass.Uint32.mlir_type),
                    ss="cta",
                )
                for item in cutlass.range_constexpr(4):
                    other = cutlass.Uint32(
                        llvm.extractelement(
                            other_vector,
                            cutlass.Int32(item).ir_value(),
                        )
                    )
                    if other > key:
                        rank = rank + cutlass.Int32(1)
            for other_idx in range(aligned_count, candidate_count):
                if sFinalKey[(q_in_pair, other_idx)] > key:
                    rank = rank + cutlass.Int32(1)
            if rank < needed:
                block_id = cutlass.Int32((~key) & cutlass.Uint32(0xFFFF))
                sOutput[(q_in_pair, output_base + rank)] = block_id
        cute.arch.sync_threads()

    @cute.jit
    def _select_candidate_insertion_deterministic(
        self,
        sFinalScore: cute.Tensor,
        sFinalIdx: cute.Tensor,
        sOutput: cute.Tensor,
        sState: cute.Tensor,
        tidx: cutlass.Int32,
    ):
        group_threads = cutlass.const_expr(
            self.threads_per_cta // self.queries_per_block
        )
        q_in_pair = cutlass.Int32(0)
        candidate_idx = tidx - q_in_pair * cutlass.Int32(group_threads)
        candidate_count = sState[(q_in_pair, int(TopkStateSm100.CandidateCount))]
        found = sState[(q_in_pair, int(TopkStateSm100.Found))]
        needed = sState[(q_in_pair, int(TopkStateSm100.DynamicNeed))] - found
        output_base = sState[(q_in_pair, int(TopkStateSm100.InitCount))] + found
        if candidate_idx < candidate_count:
            score = sFinalScore[(q_in_pair, candidate_idx)]
            key = self._ordered_fp32(score)
            block_id = sFinalIdx[(q_in_pair, candidate_idx)]
            rank = cutlass.Int32(0)
            aligned_count = candidate_count & cutlass.Int32(-4)
            for other_base in range(0, aligned_count, 4):
                other_scores = cute.arch.load(
                    (
                        sFinalScore.iterator
                        + q_in_pair * cutlass.Int32(self.final_capacity)
                        + other_base
                    ).llvm_ptr,
                    ir.VectorType.get([4], cutlass.Float32.mlir_type),
                    ss="cta",
                )
                other_ids = cute.arch.load(
                    (
                        sFinalIdx.iterator
                        + q_in_pair * cutlass.Int32(self.final_capacity)
                        + other_base
                    ).llvm_ptr,
                    ir.VectorType.get([4], cutlass.Int32.mlir_type),
                    ss="cta",
                )
                for item in cutlass.range_constexpr(4):
                    other_score = cutlass.Float32(
                        llvm.extractelement(
                            other_scores,
                            cutlass.Int32(item).ir_value(),
                        )
                    )
                    other_id = cutlass.Int32(
                        llvm.extractelement(
                            other_ids,
                            cutlass.Int32(item).ir_value(),
                        )
                    )
                    other_key = self._ordered_fp32(other_score)
                    if other_key > key or (other_key == key and other_id < block_id):
                        rank = rank + cutlass.Int32(1)
            for other_idx in range(aligned_count, candidate_count):
                other_score = sFinalScore[(q_in_pair, other_idx)]
                other_key = self._ordered_fp32(other_score)
                other_id = sFinalIdx[(q_in_pair, other_idx)]
                if other_key > key or (other_key == key and other_id < block_id):
                    rank = rank + cutlass.Int32(1)
            if rank < needed:
                sOutput[(q_in_pair, output_base + rank)] = block_id
        cute.arch.sync_threads()

    @cute.jit
    def _select_full_topk(
        self,
        mTopkScore: cute.Tensor,
        sHistogram: cute.Tensor,
        sWarpSums: cute.Tensor,
        sThreshold: cute.Tensor,
        sOutput: cute.Tensor,
        sState: cute.Tensor,
        q_global: cutlass.Int32,
        eligible_begin: cutlass.Int32,
        eligible_end: cutlass.Int32,
        q_in_pair: cutlass.Int32,
        tidx: cutlass.Int32,
        mScoreRowOffsets: Optional[cute.Tensor] = None,
    ):
        if tidx < cutlass.Int32(self.queries_per_block):
            sState[(tidx, int(TopkStateSm100.Found))] = cutlass.Int32(0)
            sState[(tidx, int(TopkStateSm100.EqualCount))] = cutlass.Int32(0)
        cute.arch.sync_threads()

        self._build_full_histogram(
            0,
            mTopkScore,
            sHistogram,
            sState,
            q_global,
            eligible_begin,
            eligible_end,
            q_in_pair,
            tidx,
            mScoreRowOffsets=mScoreRowOffsets,
        )
        self._record_radix_thresholds(
            0,
            sHistogram,
            sWarpSums,
            sThreshold,
            sState,
            tidx,
            self.num_bins,
        )
        self._partition_full_step(
            0,
            mTopkScore,
            sHistogram,
            sOutput,
            sState,
            q_global,
            eligible_begin,
            eligible_end,
            q_in_pair,
            tidx,
            mScoreRowOffsets=mScoreRowOffsets,
        )
        self._record_radix_thresholds(
            1,
            sHistogram,
            sWarpSums,
            sThreshold,
            sState,
            tidx,
            self.num_bins,
        )
        self._partition_full_step(
            1,
            mTopkScore,
            sHistogram,
            sOutput,
            sState,
            q_global,
            eligible_begin,
            eligible_end,
            q_in_pair,
            tidx,
            mScoreRowOffsets=mScoreRowOffsets,
        )
        self._record_radix_thresholds(
            2,
            sHistogram,
            sWarpSums,
            sThreshold,
            sState,
            tidx,
            1024,
        )
        self._partition_full_step(
            2,
            mTopkScore,
            sHistogram,
            sOutput,
            sState,
            q_global,
            eligible_begin,
            eligible_end,
            q_in_pair,
            tidx,
            mScoreRowOffsets=mScoreRowOffsets,
        )
        if cutlass.const_expr(self.use_fp16_score):
            self._append_equal_packed_full(
                mTopkScore,
                sOutput,
                sState,
                q_global,
                eligible_begin,
                eligible_end,
                q_in_pair,
                tidx,
                mScoreRowOffsets=mScoreRowOffsets,
            )
        elif cutlass.const_expr(self.deterministic):
            self._append_equal_full_deterministic(
                mTopkScore,
                sOutput,
                sState,
                q_global,
                eligible_begin,
                eligible_end,
                q_in_pair,
                tidx,
                mScoreRowOffsets=mScoreRowOffsets,
            )
        else:
            self._append_equal_full(
                mTopkScore,
                sOutput,
                sState,
                q_global,
                eligible_begin,
                eligible_end,
                q_in_pair,
                tidx,
                mScoreRowOffsets=mScoreRowOffsets,
            )

    @cute.jit
    def _sort_output_deterministic(
        self,
        sOutput: cute.Tensor,
        tidx: cutlass.Int32,
    ):
        q_in_pair = cutlass.Int32(0)
        group_tidx = tidx - q_in_pair * cutlass.Int32(self.threads_per_q)
        for merge_log in cutlass.range_constexpr(1, 8):
            merge_size = 1 << merge_log
            for stage in cutlass.range_constexpr(merge_log):
                distance = 1 << (merge_log - stage - 1)
                if group_tidx < cutlass.Int32(self.topk):
                    partner = group_tidx ^ cutlass.Int32(distance)
                    if group_tidx < partner:
                        value = sOutput[(q_in_pair, group_tidx)]
                        partner_value = sOutput[(q_in_pair, partner)]
                        key = value
                        partner_key = partner_value
                        if key < cutlass.Int32(0):
                            key = cutlass.Int32(0x7FFFFFFF)
                        if partner_key < cutlass.Int32(0):
                            partner_key = cutlass.Int32(0x7FFFFFFF)
                        ascending = (
                            group_tidx & cutlass.Int32(merge_size)
                        ) == cutlass.Int32(0)
                        swap = (ascending and key > partner_key) or (
                            not ascending and key < partner_key
                        )
                        if swap:
                            sOutput[(q_in_pair, group_tidx)] = partner_value
                            sOutput[(q_in_pair, partner)] = value
                # All query groups execute the same fixed sorting network, so a
                # CTA barrier is safe here and provides the shared-memory ordering
                # required before the next compare/exchange stage.
                cute.arch.sync_threads()

    @cute.jit
    def _store_output(
        self,
        sOutput: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        q_start: cutlass.Int32,
        q_local_base: cutlass.Int32,
        seq_q: cutlass.Int32,
        sState: cute.Tensor,
        tidx: cutlass.Int32,
        tree: Optional[tuple] = None,
    ):
        warp_idx = tidx // cutlass.Int32(cute.arch.WARP_SIZE)
        lane_idx = tidx % cutlass.Int32(cute.arch.WARP_SIZE)
        if warp_idx < cutlass.Int32(self.queries_per_block):
            q_local = q_local_base + warp_idx
            if q_local < seq_q:
                q_global = q_start + q_local
                rOutput = cute.make_rmem_tensor((4,), cutlass.Int32)
                slot_base = lane_idx * cutlass.Int32(4)
                for item in cutlass.range_constexpr(4):
                    block_id = sOutput[(warp_idx, slot_base + item)]
                    if cutlass.const_expr(tree is not None):
                        if block_id >= 0:
                            if cutlass.const_expr(tree[1] is not None):
                                block_id = tree[1][(q_global, block_id)]
                            if cutlass.const_expr(tree[2] is not None):
                                block_id = block_id - tree[2][q_global]
                    rOutput[item] = block_id
                output_offset = cutlass.Int64(q_global) * cutlass.Int64(
                    self.topk
                ) + cutlass.Int64(slot_base)
                cute.arch.store(
                    (mTopkIdx.iterator + output_offset).llvm_ptr,
                    rOutput.load().ir_value(),
                )
                if lane_idx == cutlass.Int32(0):
                    mTopkLength[q_global] = sState[
                        (warp_idx, int(TopkStateSm100.TopkLength))
                    ]
