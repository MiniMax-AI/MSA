"""Host orchestration for native-FP8 probability backward."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, const_expr
import cuda.bindings.driver as cuda

from msa_v2._common.aot_cache import compile_or_load
from msa_v2._common.cute_dsl_utils import (
    ParamsBase,
    assume_tensor_aligned,
    torch2cute_dtype_map,
)
from msa_v2._common.seqlen_info import SeqlenInfo, SeqlenInfoQK
from msa_v2._common.tile_scheduler import (
    SingleTileVarlenScheduler,
    TileSchedulerArguments,
)
from msa_v2._common.utils import cvt_fp8x4_e4m3_f32


HEAD_DIM = 256
QHEAD_PER_KV = 128
M_BLOCK_SIZE_BWD = 128
N_BLOCK_SIZE_BWD = 64

# Keep these values bit-for-bit aligned with SparseAttentionForwardSm100Fp8.
FP8_P_REBASE_LOG2_MARGIN = 4.6
FP8_P_LOG2_BIAS = 4.0


class SparseAttentionQatBackwardMixin:
    """Probability-QAT helpers for the SM100 Pro BF16 backward kernel."""

    @cute.jit
    def reconstruct_attention_ste_probabilities(
        self,
        tTR_cS: cute.Tensor,
        tTR_rS: cute.Tensor,
        sLSE: cute.Tensor,
        mPStats: cute.Tensor,
        lse_stage: Int32,
        softmax_scale_log2: Float32,
        packed_total_q: Int64,
        global_q: Int32,
        head_idx: Int32,
        n_iter: Int32,
    ) -> cute.Tensor:
        """Rebuild the native-FP8 forward probability grid in registers.

        The native MSA v2 forward quantizes
        ``2**4 * exp2(scale_log2 * (S - lazy_max))`` once per physical
        128-column step. ``tTR_rS`` receives logical global P, while the
        returned BF16 fragment contains that E4M3 numerator rescaled by
        ``exp2(scale_log2 * lazy_max - LSE_log2 - 4)`` for the dV MMA.
        """
        assert self.sparse_block_size == 16
        assert cute.size(tTR_rS) == 32
        assert tTR_rS.element_type is Float32

        fragment_size = 4
        tTR_rP_quant = cute.make_rmem_tensor(tTR_rS.shape, self.q_dtype)
        tTR_rS_fragments = cute.logical_divide(
            tTR_rS,
            cute.make_layout(fragment_size),
        )
        tTR_rP_quant_fragments = cute.logical_divide(
            tTR_rP_quant,
            cute.make_layout(fragment_size),
        )
        row_idx = cute.get(tTR_cS[0], mode=[0])
        global_lse_log2 = sLSE[row_idx, lse_stage]
        packed_idx = (
            Int64(global_q) * Int64(self.qhead_per_kvhead)
            + Int64(row_idx)
        )
        source_step = n_iter // Int32(2)
        stats_idx = (
            (Int64(source_step) + Int64(1)) * packed_total_q
            + packed_idx
        )
        step_row_max_log2 = mPStats[stats_idx, head_idx]
        p_log2_bias = Float32(FP8_P_LOG2_BIAS)
        valid_scale = (
            step_row_max_log2 > -Float32.inf
            and step_row_max_log2 < Float32.inf
            and step_row_max_log2 == step_row_max_log2
            and global_lse_log2 < Float32.inf
            and global_lse_log2 == global_lse_log2
        )
        row_scale = Float32(0.0)
        if valid_scale:
            row_scale = cute.math.exp2(
                step_row_max_log2 - global_lse_log2 - p_log2_bias,
                fastmath=True,
            )

        for fragment_idx in cutlass.range_constexpr(
            cute.size(tTR_rS_fragments, mode=[1])
        ):
            for value_idx in cutlass.range_constexpr(0, fragment_size, 2):
                p0, p1 = cute.arch.fma_packed_f32x2(
                    (
                        tTR_rS_fragments[value_idx, fragment_idx],
                        tTR_rS_fragments[value_idx + 1, fragment_idx],
                    ),
                    (softmax_scale_log2, softmax_scale_log2),
                    (
                        p_log2_bias - step_row_max_log2,
                        p_log2_bias - step_row_max_log2,
                    ),
                )
                tTR_rS_fragments[value_idx, fragment_idx] = cute.math.exp2(
                    p0,
                    fastmath=True,
                )
                tTR_rS_fragments[value_idx + 1, fragment_idx] = cute.math.exp2(
                    p1,
                    fastmath=True,
                )

            # Match forward's packed RN/satfinite E4M3 conversion exactly.
            tP_quant_fp8 = cute.make_rmem_tensor(
                fragment_size,
                cutlass.Float8E4M3FN,
            )
            tP_quant_word = cute.recast_tensor(tP_quant_fp8, Int32)
            tP_quant_word[0] = cvt_fp8x4_e4m3_f32(
                tTR_rS_fragments[0, fragment_idx],
                tTR_rS_fragments[1, fragment_idx],
                tTR_rS_fragments[2, fragment_idx],
                tTR_rS_fragments[3, fragment_idx],
            )
            tP_quant = cute.make_rmem_tensor(fragment_size, Float32)
            tP_quant.store(tP_quant_fp8.load().to(Float32))
            for value_idx in cutlass.range_constexpr(0, fragment_size, 2):
                p0, p1 = cute.arch.mul_packed_f32x2(
                    (
                        tTR_rS_fragments[value_idx, fragment_idx],
                        tTR_rS_fragments[value_idx + 1, fragment_idx],
                    ),
                    (row_scale, row_scale),
                )
                tTR_rS_fragments[value_idx, fragment_idx] = p0
                tTR_rS_fragments[value_idx + 1, fragment_idx] = p1
                tP_quant[value_idx], tP_quant[value_idx + 1] = (
                    cute.arch.mul_packed_f32x2(
                        (tP_quant[value_idx], tP_quant[value_idx + 1]),
                        (row_scale, row_scale),
                    )
                )
            tTR_rP_quant_fragments[None, fragment_idx].store(
                tP_quant.load().to(tTR_rP_quant.element_type)
            )

        return tTR_rP_quant


class SparseAttentionBackwardLsePreprocessSm100:
    """Convert natural-log LSE to the packed log2 layout used by backward."""

    def __init__(
        self,
        *,
        tile_m: int = 256,
        qhead_per_kvhead: int = 128,
        num_threads: int = 256,
    ):
        if tile_m != num_threads:
            raise ValueError("LSE preprocess requires one thread per query row")
        if num_threads % cute.arch.WARP_SIZE != 0:
            raise ValueError("num_threads must be a multiple of warp size")
        self.tile_m = tile_m
        self.qhead_per_kvhead = qhead_per_kvhead
        self.num_threads = num_threads

    @cute.jit
    def __call__(
        self,
        mLSE: cute.Tensor,
        mLSElog2: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        stream: cuda.CUstream = None,
    ):
        if const_expr(mLSE.element_type != Float32):
            raise TypeError("mLSE must be fp32")
        if const_expr(mLSElog2.element_type != Float32):
            raise TypeError("mLSElog2 must be fp32")

        mLSE, mLSElog2 = [
            assume_tensor_aligned(t) for t in (mLSE, mLSElog2)
        ]
        tile_sched_args = TileSchedulerArguments(
            num_block=cute.ceil_div(mLSE.shape[0], self.tile_m),
            num_head=mLSE.shape[1],
            num_batch=mCuSeqlensQ.shape[0] - 1,
            num_splits=1,
            seqlen_k=0,
            headdim=0,
            headdim_v=0,
            total_q=mLSE.shape[0],
            tile_shape_mn=(self.tile_m, 1),
            mCuSeqlensQ=mCuSeqlensQ,
        )
        tile_sched_params = SingleTileVarlenScheduler.to_underlying_arguments(
            tile_sched_args
        )
        grid = SingleTileVarlenScheduler.get_grid_shape(tile_sched_params)
        self.kernel(
            mLSE,
            mLSElog2,
            mCuSeqlensQ,
            tile_sched_params,
        ).launch(
            grid=grid,
            block=[self.num_threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mLSE: cute.Tensor,
        mLSElog2: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        tile_sched_params: ParamsBase,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tile_scheduler = SingleTileVarlenScheduler.create(tile_sched_params)
        work_tile = tile_scheduler.initial_work_tile_info()
        m_block, head_idx, batch_idx, _ = work_tile.tile_idx

        if work_tile.is_valid_tile:
            seqlen = SeqlenInfo.create(
                batch_idx,
                mLSE.shape[0],
                cu_seqlens=mCuSeqlensQ,
                tile=self.tile_m,
            )
            q_local = m_block * Int32(self.tile_m) + tidx
            if q_local < seqlen.seqlen:
                global_q = seqlen.offset + q_local
                head_kv = head_idx // Int32(self.qhead_per_kvhead)
                head_in_group = (
                    head_idx - head_kv * Int32(self.qhead_per_kvhead)
                )
                packed_idx = (
                    Int64(global_q) * Int64(self.qhead_per_kvhead)
                    + Int64(head_in_group)
                )
                lse = mLSE[global_q, head_idx]
                mLSElog2[head_kv, packed_idx] = (
                    lse * Float32(math.log2(math.e))
                    if lse != -Float32.inf
                    else Float32(0.0)
                )


class SparseAttentionBackwardPStatsSm100:
    """Replay the native-FP8 issued-order lazy row-max chain."""

    def __init__(
        self,
        *,
        topk_capacity: int,
        sparse_block_size: int = 16,
        qhead_per_kvhead: int = 128,
        is_causal: bool = True,
    ):
        if sparse_block_size != 16:
            raise NotImplementedError(
                "SM100 Pro FP8 probability stats require sparse_block_size=16"
            )
        if qhead_per_kvhead != 128:
            raise NotImplementedError(
                "SM100 Pro FP8 probability stats require GQA128"
            )
        if topk_capacity <= 0:
            raise ValueError("topk_capacity must be positive")
        self.sparse_block_size = sparse_block_size
        self.qhead_per_kvhead = qhead_per_kvhead
        self.forward_tile_n = 128
        self.blocks_per_step = self.forward_tile_n // sparse_block_size
        self.max_forward_steps = (
            topk_capacity + self.blocks_per_step - 1
        ) // self.blocks_per_step
        if self.max_forward_steps > cute.arch.WARP_SIZE:
            raise NotImplementedError(
                "SM100 Pro FP8 probability stats support at most 32 forward steps"
            )
        self.reorder_masked_steps = topk_capacity == 128
        self.is_causal = is_causal
        self.num_threads = qhead_per_kvhead

    @cute.jit
    def __call__(
        self,
        mPStats: cute.Tensor,
        mQ2KIndices: cute.Tensor,
        mTopkLength: cute.Tensor,
        softmax_scale: Float32,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor] = None,
        stream: cuda.CUstream = None,
    ):
        if const_expr(mPStats.element_type != Float32):
            raise TypeError("SM100 Pro probability stats must be FP32")
        if const_expr(
            mQ2KIndices.element_type != Int32
            or mTopkLength.element_type != Int32
        ):
            raise TypeError("SM100 Pro sparse metadata must be Int32")
        if const_expr(mCuSeqlensQ is None or mCuSeqlensK is None):
            raise TypeError("SM100 Pro probability stats require varlen metadata")

        mPStats = assume_tensor_aligned(mPStats)

        @cute.struct
        class SharedStorage:
            sStepOrder: cute.struct.Align[
                cute.struct.MemRange[Int32, self.max_forward_steps],
                128,
            ]

        self.shared_storage = SharedStorage
        tile_sched_args = TileSchedulerArguments(
            num_block=mTopkLength.shape[1],
            num_head=mTopkLength.shape[0],
            num_batch=mCuSeqlensQ.shape[0] - 1,
            num_splits=1,
            seqlen_k=0,
            headdim=0,
            headdim_v=0,
            total_q=mTopkLength.shape[1],
            tile_shape_mn=(1, 1),
            mCuSeqlensQ=mCuSeqlensQ,
            use_global_q_direct=True,
        )
        tile_sched_params = SingleTileVarlenScheduler.to_underlying_arguments(
            tile_sched_args
        )
        grid_dim = SingleTileVarlenScheduler.get_grid_shape(tile_sched_params)
        self.kernel(
            mPStats,
            mQ2KIndices,
            mTopkLength,
            softmax_scale,
            mCuSeqlensQ,
            mCuSeqlensK,
            mFragmentIndices,
            tile_sched_params,
        ).launch(
            grid=grid_dim,
            block=(self.num_threads, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mPStats: cute.Tensor,
        mQ2KIndices: cute.Tensor,
        mTopkLength: cute.Tensor,
        softmax_scale: Float32,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        tile_sched_params: ParamsBase,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tile_scheduler = SingleTileVarlenScheduler.create(tile_sched_params)
        work_tile = tile_scheduler.initial_work_tile_info()
        q_local, head_idx, batch_idx, _ = work_tile.tile_idx

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sStepOrder = storage.sStepOrder.get_tensor(
            cute.make_layout((self.max_forward_steps,), stride=(1,))
        )

        if work_tile.is_valid_tile:
            seqlen = SeqlenInfoQK.create(
                batch_idx,
                mTopkLength.shape[1],
                mQ2KIndices.shape[1],
                mCuSeqlensQ=mCuSeqlensQ,
                mCuSeqlensK=mCuSeqlensK,
                mFragmentIndices=mFragmentIndices,
                tile_m=1,
                tile_n=self.forward_tile_n,
            )
            global_q = seqlen.offset_q + q_local
            topk_len = mTopkLength[head_idx, global_q]
            # Empty TopK has no source-step maxima: zero steps also avoids
            # reading unwritten row-max regions of the logical-D workspace.
            n_block_steps = (
                topk_len + Int32(self.blocks_per_step) - Int32(1)
            ) // Int32(self.blocks_per_step)

            if tidx < Int32(cute.arch.WARP_SIZE) and topk_len > Int32(0):
                source_step = tidx
                in_steps = source_step < n_block_steps
                attention_limit = seqlen.seqlen_k
                if const_expr(self.is_causal):
                    causal_limit = (
                        q_local
                        + seqlen.seqlen_k
                        - seqlen.seqlen_q
                        + Int32(1)
                    )
                    attention_limit = cutlass.min(attention_limit, causal_limit)

                is_full = in_steps
                for segment in cutlass.range_constexpr(self.blocks_per_step):
                    sparse_entry = (
                        source_step * Int32(self.blocks_per_step)
                        + Int32(segment)
                    )
                    kv_block = Int32(-1)
                    if sparse_entry < topk_len:
                        kv_block = mQ2KIndices[
                            head_idx,
                            global_q,
                            sparse_entry,
                        ]
                    block_end = (
                        kv_block * Int32(self.sparse_block_size)
                        + Int32(self.sparse_block_size)
                    )
                    is_full = (
                        is_full
                        & (kv_block >= Int32(0))
                        & (block_end <= attention_limit)
                    )

                if const_expr(self.reorder_masked_steps):
                    is_masked = in_steps & (is_full == False)  # noqa: E712
                    masked_mask = Uint32(cute.arch.vote_ballot_sync(is_masked))
                    full_mask = Uint32(cute.arch.vote_ballot_sync(is_full))
                    if masked_mask == Uint32(0):
                        if full_mask != Uint32(0):
                            first_full = full_mask & (Uint32(0) - full_mask)
                            masked_mask = first_full
                            full_mask = full_mask ^ first_full
                        else:
                            masked_mask = Uint32(1)

                    lane_bit = Uint32(1) << source_step
                    lower_lanes = lane_bit - Uint32(1)
                    masked_steps = Int32(cute.arch.popc(masked_mask))
                    should_store = (
                        (masked_mask | full_mask) & lane_bit
                    ) != Uint32(0)
                    issued_step = Int32(0)
                    if (masked_mask & lane_bit) != Uint32(0):
                        issued_step = Int32(
                            cute.arch.popc(masked_mask & lower_lanes)
                        )
                    elif (full_mask & lane_bit) != Uint32(0):
                        issued_step = masked_steps + Int32(
                            cute.arch.popc(full_mask & lower_lanes)
                        )
                    if should_store:
                        sStepOrder[issued_step] = source_step
                else:
                    if in_steps:
                        sStepOrder[source_step] = source_step

                cute.arch.sync_warp()

            cute.arch.fence_view_async_shared()
            cute.arch.sync_threads()

            packed_total_q = (
                Int64(mTopkLength.shape[1])
                * Int64(self.qhead_per_kvhead)
            )
            packed_idx = (
                Int64(global_q) * Int64(self.qhead_per_kvhead)
                + Int64(tidx)
            )
            softmax_scale_log2 = softmax_scale * Float32(math.log2(math.e))
            margin_score = (
                Float32(FP8_P_REBASE_LOG2_MARGIN) / softmax_scale_log2
            )
            running_row_max = Float32(-3.4028234663852886e38)
            for issued_step in cutlass.range(n_block_steps, unroll=1):
                source_step = sStepOrder[issued_step]
                stats_idx = (
                    (Int64(source_step) + Int64(1)) * packed_total_q
                    + packed_idx
                )
                source_row_max = mPStats[head_idx, stats_idx]
                running_row_max = (
                    source_row_max
                    if source_row_max > running_row_max + margin_score
                    else running_row_max
                )
                mPStats[head_idx, stats_idx] = (
                    running_row_max * softmax_scale_log2
                )


_DPSUM_COMPILE_CACHE: dict[tuple, object] = {}
_LSE_PREPROCESS_COMPILE_CACHE: dict[tuple, object] = {}
_P_STATS_COMPILE_CACHE: dict[tuple, object] = {}


def get_workspace_regions(topk_capacity: int) -> int:
    """Return the logical-D region plus one row-max region per FP8 step."""

    return 1 + (int(topk_capacity) + 7) // 8


def _make_fake_tensor(dtype, shape, *, stride_order, assumed_align: int = 16):
    return cute.runtime.make_fake_compact_tensor(
        dtype,
        shape,
        stride_order=stride_order,
        assumed_align=assumed_align,
    )


def _compile_lse_preprocess(*, device: torch.device):
    device_capability = torch.cuda.get_device_capability(device)
    key = (
        "msa_v2_bwd_lse_preprocess_fp8_p_v1",
        QHEAD_PER_KV,
        device_capability,
    )
    if key not in _LSE_PREPROCESS_COMPILE_CACHE:

        def _do_compile():
            total_q = cute.sym_int64()
            packed_total_q = cute.sym_int64()
            h_q = cute.sym_int64()
            h_kv = cute.sym_int64()
            batch_plus_one = cute.sym_int64()
            kernel = SparseAttentionBackwardLsePreprocessSm100(
                qhead_per_kvhead=QHEAD_PER_KV,
            )
            fake_lse = _make_fake_tensor(
                Float32,
                (total_q, h_q),
                stride_order=(1, 0),
                assumed_align=4,
            )
            fake_lse_log2 = _make_fake_tensor(
                Float32,
                (h_kv, packed_total_q),
                stride_order=(1, 0),
                assumed_align=4,
            )
            fake_cu_q = _make_fake_tensor(
                Int32,
                (batch_plus_one,),
                stride_order=(0,),
                assumed_align=4,
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                kernel,
                fake_lse,
                fake_lse_log2,
                fake_cu_q,
                stream,
                options="--enable-tvm-ffi",
            )

        _LSE_PREPROCESS_COMPILE_CACHE[key] = compile_or_load(
            key,
            _do_compile,
            log_prefix="msa_v2_bwd_lse_preprocess_fp8_p",
        )
    return _LSE_PREPROCESS_COMPILE_CACHE[key]


def _compile_dpsum(
    *,
    q_fp8: torch.Tensor,
    kv_fp8: torch.Tensor,
    kv: torch.Tensor,
    dout: torch.Tensor,
    topk_indices: torch.Tensor,
    sparse_block_size: int,
    fragment_indices: Optional[torch.Tensor],
):
    # Imported lazily because the logical-D kernel subclasses the main
    # backward kernel, which in turn consumes the QAT mixin in this module.
    from msa_v2.attention.bwd.dpsum_fp8 import (
        SparseAttentionBackwardDpsumFp8Sm100,
    )

    q_dtype = torch2cute_dtype_map[q_fp8.dtype]
    kv_dtype = torch2cute_dtype_map[kv_fp8.dtype]
    v_dtype = torch2cute_dtype_map[kv.dtype]
    head_dim_v = int(dout.shape[-1])
    topk_capacity = int(topk_indices.shape[-1])
    workspace_regions = get_workspace_regions(topk_capacity)
    device_capability = torch.cuda.get_device_capability(q_fp8.device)
    key = (
        "msa_v2_bwd_logical_dpsum_fp8_qk_raw_stats_v1",
        q_dtype,
        kv_dtype,
        v_dtype,
        head_dim_v,
        sparse_block_size,
        topk_capacity,
        fragment_indices is not None,
        device_capability,
    )
    if key not in _DPSUM_COMPILE_CACHE:

        def _do_compile():
            total_q = cute.sym_int64()
            packed_total_q = cute.sym_int64()
            total_k = cute.sym_int64()
            h_q = cute.sym_int64()
            h_kv = cute.sym_int64()
            batch = cute.sym_int64()
            batch_plus_one = cute.sym_int64()
            kernel = SparseAttentionBackwardDpsumFp8Sm100(
                head_dim=HEAD_DIM,
                head_dim_v=head_dim_v,
                tile_m=M_BLOCK_SIZE_BWD,
                tile_n=N_BLOCK_SIZE_BWD,
                qhead_per_kvhead=QHEAD_PER_KV,
                sparse_block_size=sparse_block_size,
                is_causal=True,
            )
            fake_q_fp8 = _make_fake_tensor(
                q_dtype,
                (total_q, h_q, HEAD_DIM),
                stride_order=(2, 1, 0),
            )
            fake_kv_fp8 = _make_fake_tensor(
                kv_dtype,
                (total_k, h_kv, HEAD_DIM),
                stride_order=(2, 1, 0),
            )
            fake_kv = _make_fake_tensor(
                v_dtype,
                (total_k, h_kv, HEAD_DIM),
                stride_order=(2, 1, 0),
            )
            fake_dout = _make_fake_tensor(
                v_dtype,
                (total_q, h_q, head_dim_v),
                stride_order=(2, 1, 0),
            )
            fake_lse_log2 = _make_fake_tensor(
                Float32,
                (h_kv, packed_total_q),
                stride_order=(1, 0),
                assumed_align=4,
            )
            fake_dpsum = _make_fake_tensor(
                Float32,
                (h_kv, packed_total_q * workspace_regions),
                stride_order=(1, 0),
                assumed_align=4,
            )
            fake_topk_indices = _make_fake_tensor(
                Int32,
                (h_kv, total_q, topk_capacity),
                stride_order=(2, 1, 0),
                assumed_align=4,
            )
            fake_topk_length = _make_fake_tensor(
                Int32,
                (h_kv, total_q),
                stride_order=(1, 0),
                assumed_align=4,
            )
            fake_cu = _make_fake_tensor(
                Int32,
                (batch_plus_one,),
                stride_order=(0,),
                assumed_align=4,
            )
            fake_fragment_indices = (
                _make_fake_tensor(
                    Int32,
                    (batch,),
                    stride_order=(0,),
                    assumed_align=4,
                )
                if fragment_indices is not None
                else None
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                kernel,
                fake_q_fp8,
                fake_kv_fp8,
                fake_kv,
                fake_dout,
                fake_lse_log2,
                fake_dpsum,
                fake_topk_indices,
                fake_topk_length,
                Float32(1.0),
                fake_cu,
                fake_cu,
                fake_fragment_indices,
                stream,
                options="--enable-tvm-ffi",
            )

        _DPSUM_COMPILE_CACHE[key] = compile_or_load(
            key,
            _do_compile,
            log_prefix="msa_v2_bwd_logical_dpsum_fp8_qk_gqa128_m128n64",
        )
    return _DPSUM_COMPILE_CACHE[key]


def _compile_p_stats(
    *,
    topk_indices: torch.Tensor,
    fragment_indices: Optional[torch.Tensor],
    sparse_block_size: int,
):
    topk_capacity = int(topk_indices.shape[-1])
    workspace_regions = get_workspace_regions(topk_capacity)
    device_capability = torch.cuda.get_device_capability(topk_indices.device)
    key = (
        "msa_v2_bwd_p_stats_lazy_rebase_v1",
        topk_capacity,
        sparse_block_size,
        fragment_indices is not None,
        device_capability,
    )
    if key not in _P_STATS_COMPILE_CACHE:

        def _do_compile():
            total_q = cute.sym_int64()
            packed_total_q = cute.sym_int64()
            h_kv = cute.sym_int64()
            batch = cute.sym_int64()
            batch_plus_one = cute.sym_int64()
            kernel = SparseAttentionBackwardPStatsSm100(
                topk_capacity=topk_capacity,
                sparse_block_size=sparse_block_size,
                qhead_per_kvhead=QHEAD_PER_KV,
                is_causal=True,
            )
            fake_p_stats = _make_fake_tensor(
                Float32,
                (h_kv, packed_total_q * workspace_regions),
                stride_order=(1, 0),
                assumed_align=4,
            )
            fake_topk_indices = _make_fake_tensor(
                Int32,
                (h_kv, total_q, topk_capacity),
                stride_order=(2, 1, 0),
                assumed_align=4,
            )
            fake_topk_length = _make_fake_tensor(
                Int32,
                (h_kv, total_q),
                stride_order=(1, 0),
                assumed_align=4,
            )
            fake_cu = _make_fake_tensor(
                Int32,
                (batch_plus_one,),
                stride_order=(0,),
                assumed_align=4,
            )
            fake_fragment_indices = (
                _make_fake_tensor(
                    Int32,
                    (batch,),
                    stride_order=(0,),
                    assumed_align=4,
                )
                if fragment_indices is not None
                else None
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                kernel,
                fake_p_stats,
                fake_topk_indices,
                fake_topk_length,
                Float32(1.0),
                fake_cu,
                fake_cu,
                fake_fragment_indices,
                stream,
                options="--enable-tvm-ffi",
            )

        _P_STATS_COMPILE_CACHE[key] = compile_or_load(
            key,
            _do_compile,
            log_prefix="msa_v2_bwd_p_stats_lazy_rebase",
        )
    return _P_STATS_COMPILE_CACHE[key]


@dataclass(frozen=True)
class Fp8ProbabilityBackwardPlan:
    """Compiled preprocess kernels and their per-call FP32 workspace."""

    lse_log2: torch.Tensor
    dpsum: torch.Tensor
    lse_preprocess: object
    logical_dpsum: object
    p_stats: object

    def run(
        self,
        *,
        q_fp8: torch.Tensor,
        kv_fp8: torch.Tensor,
        kv: torch.Tensor,
        dout: torch.Tensor,
        lse: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_length: torch.Tensor,
        softmax_scale: float,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        fragment_indices: Optional[torch.Tensor],
        nvtx_prefix: str,
    ) -> None:
        with torch.cuda.nvtx.range(f"{nvtx_prefix}_Preprocess"):
            self.lse_preprocess(lse, self.lse_log2, cu_seqlens_q)
        with torch.cuda.nvtx.range(f"{nvtx_prefix}_LogicalDpsum"):
            self.logical_dpsum(
                q_fp8,
                kv_fp8,
                kv,
                dout,
                self.lse_log2,
                self.dpsum,
                topk_indices,
                topk_length,
                softmax_scale,
                cu_seqlens_q,
                cu_seqlens_k,
                fragment_indices,
            )
        with torch.cuda.nvtx.range(f"{nvtx_prefix}_PStats"):
            self.p_stats(
                self.dpsum,
                topk_indices,
                topk_length,
                softmax_scale,
                cu_seqlens_q,
                cu_seqlens_k,
                fragment_indices,
            )


def prepare(
    *,
    q_fp8: torch.Tensor,
    kv_fp8: torch.Tensor,
    kv: torch.Tensor,
    dout: torch.Tensor,
    topk_indices: torch.Tensor,
    sparse_block_size: int,
    fragment_indices: Optional[torch.Tensor],
) -> Fp8ProbabilityBackwardPlan:
    """Allocate workspace and compile the native-forward replay kernels."""

    packed_total_q = int(q_fp8.shape[0]) * QHEAD_PER_KV
    head_kv = int(kv.shape[1])
    workspace_regions = get_workspace_regions(topk_indices.shape[-1])
    lse_log2 = torch.empty(
        (head_kv, packed_total_q),
        dtype=torch.float32,
        device=q_fp8.device,
    )
    dpsum = torch.empty(
        (head_kv, packed_total_q * workspace_regions),
        dtype=torch.float32,
        device=q_fp8.device,
    )
    return Fp8ProbabilityBackwardPlan(
        lse_log2=lse_log2,
        dpsum=dpsum,
        lse_preprocess=_compile_lse_preprocess(device=q_fp8.device),
        logical_dpsum=_compile_dpsum(
            q_fp8=q_fp8,
            kv_fp8=kv_fp8,
            kv=kv,
            dout=dout,
            topk_indices=topk_indices,
            sparse_block_size=sparse_block_size,
            fragment_indices=fragment_indices,
        ),
        p_stats=_compile_p_stats(
            topk_indices=topk_indices,
            fragment_indices=fragment_indices,
            sparse_block_size=sparse_block_size,
        ),
    )


__all__ = [
    "FP8_P_LOG2_BIAS",
    "FP8_P_REBASE_LOG2_MARGIN",
    "Fp8ProbabilityBackwardPlan",
    "SparseAttentionQatBackwardMixin",
    "get_workspace_regions",
    "prepare",
]
