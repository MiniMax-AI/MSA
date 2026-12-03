"""FP8 QK logical-D recomputation for SM100 Pro probability-QAT backward."""

from __future__ import annotations

import math
from functools import partial
from typing import Callable, Optional

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import PipelineAsync
import cutlass.utils.blackwell_helpers as sm100_utils_basic
import cuda.bindings.driver as cuda

from msa_v2._common import copy_utils, layout_utils, pipeline, utils
from msa_v2._common.barrier import named_barrier_sync_unaligned
from msa_v2._common.blackwell_helpers import gemm_ptx_w_idx, gemm_w_idx
from msa_v2._common.cute_dsl_utils import ParamsBase, assume_tensor_aligned
from msa_v2._common.named_barrier import NamedBarrierBwdSm100
from msa_v2._common.pack_gqa import pack_gqa_layout
from msa_v2._common.seqlen_info import SeqlenInfoQK
from msa_v2._common.tile_scheduler import (
    SingleTileVarlenScheduler,
    TileSchedulerArguments,
)
from msa_v2.attention.bwd.atten_bwd_sm100 import (
    SparseAttentionBackwardSm100,
    split_wg_dkdv,
)


class SparseAttentionBackwardDpsumFp8Sm100(SparseAttentionBackwardSm100):
    """Recompute logical D with the E4M3 Q/K payload used by forward."""

    def __init__(
        self,
        *,
        head_dim: int = 256,
        head_dim_v: int = 192,
        tile_m: int = 128,
        tile_n: int = 64,
        qhead_per_kvhead: int = 128,
        sparse_block_size: int = 16,
        is_causal: bool = True,
    ):
        super().__init__(
            head_dim=head_dim,
            head_dim_v=head_dim_v,
            tile_m=tile_m,
            tile_n=tile_n,
            qhead_per_kvhead=qhead_per_kvhead,
            sparse_block_size=sparse_block_size,
            is_causal=is_causal,
            deterministic=False,
            sparse_attn_p_mode=True,
        )
        if qhead_per_kvhead != tile_m:
            raise NotImplementedError(
                "SM100 Pro logical-D recomputation requires one GQA128 token per CTA"
            )
        # Eight consumer warps cover the two 128-thread TMEM partitions. The
        # UMMA warp also owns TMEM allocation because this pass has no gradient
        # MMA role competing with score production. Separate load warps issue
        # K and V TMA traffic concurrently.
        self.compute_warp_ids = tuple(range(8))
        self.mma_warp_id = 8
        self.k_load_warp_id = 9
        self.v_load_warp_id = 10
        self.load_warp_ids = (self.k_load_warp_id, self.v_load_warp_id)
        self.threads_per_cta = 11 * cute.arch.WARP_SIZE
        self.score_stage = 1
        self.qk_smem_k_tile = 128
        self.qk_smem_subtiles = self.tile_hdim // self.qk_smem_k_tile
        self.K_stage = 3
        self.V_stage = 3
        self.tmem_score_stage_stride = self.tile_n
        self.tmem_S_offset = 0
        self.tmem_dP_offset = self.score_stage * self.tmem_score_stage_stride
        self.tmem_alloc_cols = 128
        self.num_regs_compute = 128
        self.num_regs_mma = 104
        self.num_regs_load = 104
        self.compute_sync_barrier = cutlass.pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierBwdSm100.Compute),
            num_threads=len(self.compute_warp_ids) * cute.arch.WARP_SIZE,
        )

    def _setup_dpsum_mma(self) -> None:
        self.tiled_mma_S = sm100_utils_basic.make_trivial_tiled_mma(
            self.q_dtype,
            self.k_dtype,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_qk[:2],
        )
        self.tiled_mma_dP = sm100_utils_basic.make_trivial_tiled_mma(
            self.do_dtype,
            self.v_dtype,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_dov[:2],
        )

    def _setup_dpsum_smem_layout(self) -> None:
        self.sQ_layout = sm100_utils_basic.make_smem_layout_a(
            self.tiled_mma_S,
            self.mma_tiler_qk,
            self.q_dtype,
            self.Q_stage,
        )
        self.sK_layout = sm100_utils_basic.make_smem_layout_b(
            self.tiled_mma_S,
            self.mma_tiler_qk,
            self.k_dtype,
            self.K_stage,
        )
        self.sK_sparse_load_layout = cute.make_composed_layout(
            self.sK_layout.inner,
            0,
            cute.make_layout(
                (
                    self.tma_sparse_block_size,
                    self.qk_smem_k_tile,
                    (
                        self.K_stage,
                        self.qk_smem_subtiles,
                        self.gather_blocks_per_tile,
                    ),
                ),
                stride=(
                    self.qk_smem_k_tile,
                    1,
                    (
                        self.tile_n * self.tile_hdim,
                        self.tile_n * self.qk_smem_k_tile,
                        self.tma_sparse_block_size * self.qk_smem_k_tile,
                    ),
                ),
            ),
        )
        self.sdO_layout = sm100_utils_basic.make_smem_layout_a(
            self.tiled_mma_dP,
            self.mma_tiler_dov,
            self.do_dtype,
            self.dO_stage,
        )
        self.sV_layout = sm100_utils_basic.make_smem_layout_b(
            self.tiled_mma_dP,
            self.mma_tiler_dov,
            self.v_dtype,
            self.V_stage,
        )
        self.v_subtiles_dP = self.tile_hdimv // self.k_tile
        self.sV_sparse_load_layout = cute.make_composed_layout(
            self.sV_layout.inner,
            0,
            cute.make_layout(
                (
                    self.tma_sparse_block_size,
                    self.k_tile,
                    (
                        self.V_stage,
                        self.v_subtiles_dP,
                        self.gather_blocks_per_tile,
                    ),
                ),
                stride=(
                    self.k_tile,
                    1,
                    (
                        self.tile_n * self.tile_hdimv,
                        self.tile_n * self.k_tile,
                        self.tma_sparse_block_size * self.k_tile,
                    ),
                ),
            ),
        )
        self.sLSE_layout = cute.make_layout(
            shape=(self.tile_m, self.Q_stage),
            stride=(1, cute.round_up(self.tile_m, 64)),
        )

    @cute.jit
    def __call__(
        self,
        mQFp8: cute.Tensor,
        mKFp8: cute.Tensor,
        mV: cute.Tensor,
        mdO: cute.Tensor,
        mLSE: cute.Tensor,
        mdPsum: cute.Tensor,
        mQ2KIndices: cute.Tensor,
        mTopkLength: cute.Tensor,
        softmax_scale: Float32,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor] = None,
        stream: cuda.CUstream = None,
    ):
        if const_expr(mCuSeqlensQ is None or mCuSeqlensK is None):
            raise TypeError(
                "SM100 Pro logical-D recomputation requires varlen metadata"
            )
        if const_expr(
            mQFp8.element_type != cutlass.Float8E4M3FN
            or mKFp8.element_type != cutlass.Float8E4M3FN
            or mV.element_type != cutlass.BFloat16
            or mdO.element_type != cutlass.BFloat16
        ):
            raise TypeError(
                "SM100 Pro FP8 logical-D requires E4M3 Q/K and BF16 V/dO"
            )
        if const_expr(
            mLSE.element_type != Float32
            or mdPsum.element_type != Float32
        ):
            raise TypeError("SM100 Pro logical-D recomputation requires FP32 stats")

        mQFp8, mKFp8, mV, mdO, mLSE, mdPsum = [
            assume_tensor_aligned(t)
            for t in (mQFp8, mKFp8, mV, mdO, mLSE, mdPsum)
        ]
        self.q_dtype = mQFp8.element_type
        self.k_dtype = mKFp8.element_type
        self.v_dtype = mV.element_type
        self.do_dtype = mdO.element_type
        self.lse_dtype = mLSE.element_type
        self.dpsum_dtype = mdPsum.element_type
        self.ds_dtype = self.q_dtype

        # (total, h, d) -> (total, d, h); stats become (packed_total, hkv).
        nheads_kv = mKFp8.shape[1]
        v_layout = cute.make_layout(
            (mV.shape[0], self.tile_hdimv, nheads_kv),
            stride=(
                Int64(self.tile_hdim) * Int64(nheads_kv),
                1,
                self.tile_hdim,
            ),
        )
        mV = cute.make_tensor(
            mV.iterator + Int64(self.tile_hdim - self.tile_hdimv),
            v_layout,
        )
        mQFp8, mKFp8, mdO = [
            layout_utils.select(t, mode=[0, 2, 1])
            for t in (mQFp8, mKFp8, mdO)
        ]
        mLSE, mdPsum = [
            layout_utils.select(t, mode=[1, 0]) for t in (mLSE, mdPsum)
        ]
        mQFp8 = pack_gqa_layout(
            mQFp8,
            self.qhead_per_kvhead,
            nheads_kv,
            head_idx=2,
        )
        mdO = pack_gqa_layout(
            mdO,
            self.qhead_per_kvhead,
            nheads_kv,
            head_idx=2,
        )

        self._setup_attributes()
        self._setup_dpsum_mma()
        self._setup_dpsum_smem_layout()

        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)),
            (self.tiled_mma_S.thr_id.shape,),
        )
        tma_load_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
        tma_atom_Q, tma_tensor_Q = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op,
            mQFp8,
            cute.select(self.sQ_layout, mode=[0, 1, 2]),
            self.mma_tiler_qk,
            self.tiled_mma_S,
            cluster_layout_vmnk.shape,
        )
        tma_atom_K_sparse, tma_tensor_K_sparse = cpasync.make_tiled_tma_atom(
            tma_load_op,
            mKFp8,
            self.sK_sparse_load_layout,
            (self.tma_sparse_block_size, self.qk_smem_k_tile),
        )
        tma_atom_V_sparse, tma_tensor_V_sparse = cpasync.make_tiled_tma_atom(
            tma_load_op,
            mV,
            self.sV_sparse_load_layout,
            (self.tma_sparse_block_size, self.k_tile),
        )
        tma_atom_dO, tma_tensor_dO = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op,
            mdO,
            cute.select(self.sdO_layout, mode=[0, 1, 2]),
            self.mma_tiler_dov,
            self.tiled_mma_dP,
            cluster_layout_vmnk.shape,
        )

        self.tma_copy_bytes = {
            "Q": cute.size_in_bytes(
                self.q_dtype,
                cute.select(self.sQ_layout, mode=[0, 1, 2]),
            ),
            "K": cute.size_in_bytes(
                self.k_dtype,
                cute.select(self.sK_layout, mode=[0, 1, 2]),
            ),
            "V": cute.size_in_bytes(
                self.v_dtype,
                cute.select(self.sV_layout, mode=[0, 1, 2]),
            ),
            "dO": cute.size_in_bytes(
                self.do_dtype,
                cute.select(self.sdO_layout, mode=[0, 1, 2]),
            ),
            "LSE": self.tile_m * Float32.width // 8,
        }
        self.sQ_storage_elems = cute.cosize(self.sQ_layout)
        self.sK_storage_elems = max(
            cute.cosize(self.sK_layout),
            cute.cosize(self.sK_sparse_load_layout),
        )
        self.sV_storage_elems = max(
            cute.cosize(self.sV_layout),
            cute.cosize(self.sV_sparse_load_layout),
        )
        self.sdO_storage_elems = cute.cosize(self.sdO_layout)

        @cute.struct
        class SharedStorage:
            Q_mbar_ptr: cute.struct.MemRange[Int64, 2 * self.Q_stage]
            K_mbar_ptr: cute.struct.MemRange[Int64, 2 * self.K_stage]
            V_mbar_ptr: cute.struct.MemRange[Int64, 2 * self.V_stage]
            dO_mbar_ptr: cute.struct.MemRange[Int64, 2 * self.dO_stage]
            LSE_mbar_ptr: cute.struct.MemRange[Int64, 2 * self.Q_stage]
            S_mbar_ptr: cute.struct.MemRange[Int64, 2 * self.score_stage]
            dP_mbar_ptr: cute.struct.MemRange[Int64, 2 * self.score_stage]
            tmem_holding_buf: Int32
            tmem_dealloc_mbar_ptr: Int64
            sQ: cute.struct.Align[
                cute.struct.MemRange[self.q_dtype, self.sQ_storage_elems],
                self.buffer_align_bytes,
            ]
            sK: cute.struct.Align[
                cute.struct.MemRange[self.k_dtype, self.sK_storage_elems],
                self.buffer_align_bytes,
            ]
            sV: cute.struct.Align[
                cute.struct.MemRange[self.v_dtype, self.sV_storage_elems],
                self.buffer_align_bytes,
            ]
            sdO: cute.struct.Align[
                cute.struct.MemRange[self.do_dtype, self.sdO_storage_elems],
                self.buffer_align_bytes,
            ]
            sLSE: cute.struct.Align[
                cute.struct.MemRange[self.lse_dtype, cute.cosize(self.sLSE_layout)],
                128,
            ]
            sSparseKvMeta: cute.struct.Align[
                cute.struct.MemRange[Int32, self.gather_blocks_per_tile],
                128,
            ]
            sDpsumPartial: cute.struct.Align[
                cute.struct.MemRange[Float32, 2 * self.tile_m],
                128,
            ]

        self.shared_storage = SharedStorage
        softmax_scale_log2 = softmax_scale * Float32(math.log2(math.e))
        tile_sched_args = TileSchedulerArguments(
            cute.ceil_div(cute.size(mQFp8.shape[0]), self.tile_m),
            cute.size(mQFp8.shape[2]),
            cute.size(mCuSeqlensQ.shape[0] - 1),
            1,
            cute.size(mKFp8.shape[0]),
            mQFp8.shape[1],
            mKFp8.shape[1],
            total_q=cute.size(mTopkLength.shape[1]),
            tile_shape_mn=self.cta_tiler[:2],
            mCuSeqlensQ=mCuSeqlensQ,
            qhead_per_kvhead_packgqa=self.qhead_per_kvhead,
            element_size=self.k_dtype.width // 8,
            use_global_q_direct=True,
        )
        tile_sched_params = SingleTileVarlenScheduler.to_underlying_arguments(
            tile_sched_args
        )
        grid_dim = SingleTileVarlenScheduler.get_grid_shape(tile_sched_params)

        self.kernel(
            tma_tensor_Q,
            tma_tensor_K_sparse,
            tma_tensor_V_sparse,
            tma_tensor_dO,
            mLSE,
            mdPsum,
            mQ2KIndices,
            mTopkLength,
            tma_atom_Q,
            tma_atom_K_sparse,
            tma_atom_V_sparse,
            tma_atom_dO,
            self.sQ_layout,
            self.sK_layout,
            self.sK_sparse_load_layout,
            self.sV_layout,
            self.sV_sparse_load_layout,
            self.sLSE_layout,
            self.sdO_layout,
            self.tiled_mma_S,
            self.tiled_mma_dP,
            softmax_scale_log2,
            mCuSeqlensQ,
            mCuSeqlensK,
            mFragmentIndices,
            tile_sched_params,
            SingleTileVarlenScheduler,
        ).launch(
            grid=grid_dim,
            block=[self.threads_per_cta, 1, 1],
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mKSparse: cute.Tensor,
        mVSparse: cute.Tensor,
        mdO: cute.Tensor,
        mLSE: cute.Tensor,
        mdPsum: cute.Tensor,
        mQ2KIndices: cute.Tensor,
        mTopkLength: cute.Tensor,
        tma_atom_Q: cute.CopyAtom,
        tma_atom_K_sparse: cute.CopyAtom,
        tma_atom_V_sparse: cute.CopyAtom,
        tma_atom_dO: cute.CopyAtom,
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        sK_sparse_load_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        sV_sparse_load_layout: cute.ComposedLayout,
        sLSE_layout: cute.Layout,
        sdO_layout: cute.ComposedLayout,
        tiled_mma_S: cute.TiledMma,
        tiled_mma_dP: cute.TiledMma,
        softmax_scale_log2: Float32,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        tile_sched_params: ParamsBase,
        TileScheduler: cutlass.Constexpr[Callable],
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tile_scheduler = TileScheduler.create(tile_sched_params)
        work_tile = tile_scheduler.initial_work_tile_info()
        m_block, head_idx, batch_idx, _ = work_tile.tile_idx
        is_valid_tile = work_tile.is_valid_tile
        if not is_valid_tile:
            m_block = Int32(0)
            head_idx = Int32(0)
            batch_idx = Int32(0)

        SeqlenInfoCls = partial(
            SeqlenInfoQK.create,
            seqlen_q_static=mQ.shape[0][1],
            seqlen_k_static=mKSparse.shape[0],
            mCuSeqlensQ=mCuSeqlensQ,
            mCuSeqlensK=mCuSeqlensK,
            mFragmentIndices=mFragmentIndices,
            tile_m=self.tile_m,
            tile_n=self.tile_n,
        )
        seqlen = SeqlenInfoCls(batch_idx)
        global_q = seqlen.offset_q + m_block
        topk_len = self._get_topk_len(
            mTopkLength,
            head_idx,
            global_q,
        )
        num_n_blocks = self._get_sparse_num_n_blocks_causal(
            mQ2KIndices,
            topk_len,
            head_idx,
            global_q,
            seqlen,
        )
        has_work = is_valid_tile and num_n_blocks > Int32(0)

        if (
            has_work
            and warp_idx >= self.load_warp_ids[0]
            and warp_idx <= self.load_warp_ids[-1]
        ):
            with cute.arch.elect_one():
                cpasync.prefetch_descriptor(tma_atom_Q)
                cpasync.prefetch_descriptor(tma_atom_K_sparse)
                cpasync.prefetch_descriptor(tma_atom_V_sparse)
                cpasync.prefetch_descriptor(tma_atom_dO)

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sSparseKvMeta = storage.sSparseKvMeta.get_tensor(
            cute.make_layout((self.gather_blocks_per_tile,))
        )
        sDpsumPartial = storage.sDpsumPartial.get_tensor(
            cute.make_layout((2, self.tile_m), stride=(self.tile_m, 1))
        )
        # The MMA and compute roles sync this barrier at their own PCs, so they
        # call named_barrier_sync_unaligned instead of tmem.wait_for_alloc() (an
        # aligned bar.sync); the end-of-kernel arrives plus the allocator warp's
        # single sync stay aligned.
        tmem_alloc_barrier = cutlass.pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierBwdSm100.TmemPtr),
            num_threads=(len(self.compute_warp_ids) + 1) * cute.arch.WARP_SIZE,
        )
        tmem = cutlass.utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.mma_warp_id,
            is_two_cta=False,
        )

        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)),
            (tiled_mma_S.thr_id.shape,),
        )
        producer_group_tma = cutlass.pipeline.CooperativeGroup(
            cutlass.pipeline.Agent.Thread, 1
        )
        consumer_group_mma = cutlass.pipeline.CooperativeGroup(
            cutlass.pipeline.Agent.Thread, 1
        )
        consumer_group_compute = cutlass.pipeline.CooperativeGroup(
            cutlass.pipeline.Agent.Thread,
            len(self.compute_warp_ids),
        )
        pipeline_Q = cutlass.pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.Q_mbar_ptr.data_ptr(),
            num_stages=self.Q_stage,
            producer_group=producer_group_tma,
            consumer_group=consumer_group_mma,
            tx_count=self.tma_copy_bytes["Q"],
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        pipeline_K = cutlass.pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.K_mbar_ptr.data_ptr(),
            num_stages=self.K_stage,
            producer_group=producer_group_tma,
            consumer_group=consumer_group_mma,
            tx_count=self.tma_copy_bytes["K"],
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        pipeline_V = cutlass.pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.V_mbar_ptr.data_ptr(),
            num_stages=self.V_stage,
            producer_group=producer_group_tma,
            consumer_group=consumer_group_mma,
            tx_count=self.tma_copy_bytes["V"],
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        pipeline_dO = cutlass.pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.dO_mbar_ptr.data_ptr(),
            num_stages=self.dO_stage,
            producer_group=producer_group_tma,
            consumer_group=consumer_group_mma,
            tx_count=self.tma_copy_bytes["dO"],
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        pipeline_LSE = cutlass.pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.LSE_mbar_ptr.data_ptr(),
            num_stages=self.Q_stage,
            producer_group=producer_group_tma,
            consumer_group=consumer_group_compute,
            tx_count=self.tma_copy_bytes["LSE"],
            defer_sync=True,
        )
        pipeline_S = cutlass.pipeline.PipelineUmmaAsync.create(
            num_stages=self.score_stage,
            producer_group=consumer_group_mma,
            consumer_group=consumer_group_compute,
            barrier_storage=storage.S_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        pipeline_dP = cutlass.pipeline.PipelineUmmaAsync.create(
            num_stages=self.score_stage,
            producer_group=consumer_group_mma,
            consumer_group=consumer_group_compute,
            barrier_storage=storage.dP_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
        )

        sQ = storage.sQ.get_tensor(
            sQ_layout.outer,
            swizzle=sQ_layout.inner,
            dtype=self.q_dtype,
        )
        sK = storage.sK.get_tensor(
            sK_layout.outer,
            swizzle=sK_layout.inner,
            dtype=self.k_dtype,
        )
        sK_sparse_load = cute.make_tensor(
            sK.iterator,
            sK_sparse_load_layout.outer,
        )
        sV = storage.sV.get_tensor(
            sV_layout.outer,
            swizzle=sV_layout.inner,
            dtype=self.v_dtype,
        )
        sV_sparse_load = cute.make_tensor(
            sV.iterator,
            sV_sparse_load_layout.outer,
        )
        sdO = storage.sdO.get_tensor(
            sdO_layout.outer,
            swizzle=sdO_layout.inner,
            dtype=self.do_dtype,
        )
        sLSE = storage.sLSE.get_tensor(sLSE_layout)

        tmem_ptr = cute.make_ptr(
            Float32,
            0,
            mem_space=cute.AddressSpace.tmem,
            assumed_align=16,
        )
        thr_mma_S = tiled_mma_S.get_slice(0)
        tStS = cute.make_tensor(
            tmem_ptr + self.tmem_S_offset,
            thr_mma_S.make_fragment_C(
                thr_mma_S.partition_shape_C(self.mma_tiler_qk[:2])
            ).layout,
        )
        thr_mma_dP = tiled_mma_dP.get_slice(0)
        tdPtdP = cute.make_tensor(
            tmem_ptr + self.tmem_dP_offset,
            thr_mma_dP.make_fragment_C(
                thr_mma_dP.partition_shape_C(self.mma_tiler_dov[:2])
            ).layout,
        )

        if (
            is_valid_tile
            and num_n_blocks == Int32(0)
            and warp_idx < self.dq_reduce_warp_count
        ):
            tidx = cute.arch.thread_idx()[0]
            if tidx < Int32(self.qhead_per_kvhead):
                packed_idx = Int64(global_q) * Int64(self.qhead_per_kvhead) + Int64(tidx)
                mdPsum[packed_idx, head_idx] = Float32(0.0)

        if has_work and warp_idx == self.k_load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_load)
            self.load_dpsum(
                thr_mma_S,
                thr_mma_dP,
                mQ,
                mKSparse,
                mVSparse,
                mdO,
                mLSE,
                sQ,
                sK,
                sK_sparse_load,
                sV,
                sV_sparse_load,
                sdO,
                sLSE,
                tma_atom_Q,
                tma_atom_K_sparse,
                tma_atom_V_sparse,
                tma_atom_dO,
                pipeline_Q,
                pipeline_K,
                pipeline_V,
                pipeline_dO,
                pipeline_LSE,
                cluster_layout_vmnk,
                seqlen,
                m_block,
                mQ2KIndices,
                global_q,
                topk_len,
                head_idx,
                batch_idx,
                num_n_blocks,
                load_k=True,
                load_v=False,
            )

        if has_work and warp_idx == self.v_load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_load)
            self.load_dpsum(
                thr_mma_S,
                thr_mma_dP,
                mQ,
                mKSparse,
                mVSparse,
                mdO,
                mLSE,
                sQ,
                sK,
                sK_sparse_load,
                sV,
                sV_sparse_load,
                sdO,
                sLSE,
                tma_atom_Q,
                tma_atom_K_sparse,
                tma_atom_V_sparse,
                tma_atom_dO,
                pipeline_Q,
                pipeline_K,
                pipeline_V,
                pipeline_dO,
                pipeline_LSE,
                cluster_layout_vmnk,
                seqlen,
                m_block,
                mQ2KIndices,
                global_q,
                topk_len,
                head_idx,
                batch_idx,
                num_n_blocks,
                load_k=False,
                load_v=True,
            )

        if has_work and warp_idx == self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_mma)
            tmem.allocate(self.tmem_alloc_cols)
            named_barrier_sync_unaligned(
                tmem_alloc_barrier.barrier_id, tmem_alloc_barrier.num_threads
            )
            tmem_ptr_alloc = tmem.retrieve_ptr(Float32)
            self.mma_dpsum(
                tiled_mma_S,
                tiled_mma_dP,
                sQ,
                sK,
                sV,
                sdO,
                tStS,
                tdPtdP,
                pipeline_Q,
                pipeline_K,
                pipeline_V,
                pipeline_dO,
                pipeline_S,
                pipeline_dP,
                num_n_blocks,
            )
            tmem.relinquish_alloc_permit()
            tmem_alloc_barrier.arrive_and_wait()
            tmem.free(tmem_ptr_alloc)

        if (
            has_work
            and warp_idx >= self.compute_warp_ids[0]
            and warp_idx <= self.compute_warp_ids[-1]
        ):
            cute.arch.setmaxregister_increase(self.num_regs_compute)
            named_barrier_sync_unaligned(
                tmem_alloc_barrier.barrier_id, tmem_alloc_barrier.num_threads
            )
            self.reduce_dpsum(
                tStS,
                tdPtdP,
                sLSE,
                sSparseKvMeta,
                sDpsumPartial,
                mdPsum,
                pipeline_LSE,
                pipeline_S,
                pipeline_dP,
                softmax_scale_log2,
                m_block,
                mQ2KIndices,
                global_q,
                topk_len,
                head_idx,
                seqlen.seqlen_k,
                seqlen.seqlen_q,
                num_n_blocks,
                Int64(mTopkLength.shape[1])
                * Int64(self.qhead_per_kvhead),
            )
            tmem_alloc_barrier.arrive()

    @cute.jit
    def load_dpsum(
        self,
        thr_mma_S: cute.ThrMma,
        thr_mma_dP: cute.ThrMma,
        mQ: cute.Tensor,
        mKSparse: cute.Tensor,
        mVSparse: cute.Tensor,
        mdO: cute.Tensor,
        mLSE: cute.Tensor,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sK_sparse_load: cute.Tensor,
        sV: cute.Tensor,
        sV_sparse_load: cute.Tensor,
        sdO: cute.Tensor,
        sLSE: cute.Tensor,
        tma_atom_Q: cute.CopyAtom,
        tma_atom_K_sparse: cute.CopyAtom,
        tma_atom_V_sparse: cute.CopyAtom,
        tma_atom_dO: cute.CopyAtom,
        pipeline_Q: PipelineAsync,
        pipeline_K: PipelineAsync,
        pipeline_V: PipelineAsync,
        pipeline_dO: PipelineAsync,
        pipeline_LSE: PipelineAsync,
        cluster_layout_vmnk: cute.Layout,
        seqlen: SeqlenInfoQK,
        m_block: Int32,
        mQ2KIndices: cute.Tensor,
        global_q: Int32,
        topk_len: Int32,
        head_idx: Int32,
        batch_idx: Int32,
        num_n_blocks: Int32,
        load_k: cutlass.Constexpr[bool],
        load_v: cutlass.Constexpr[bool],
    ):
        if cutlass.const_expr(load_k):
            producer_state_Q = pipeline.make_pipeline_state(
                cutlass.pipeline.PipelineUserType.Producer,
                self.Q_stage,
            )
            producer_state_K = pipeline.make_pipeline_state(
                cutlass.pipeline.PipelineUserType.Producer,
                self.K_stage,
            )
            producer_state_LSE = pipeline.make_pipeline_state(
                cutlass.pipeline.PipelineUserType.Producer,
                self.Q_stage,
            )
        if cutlass.const_expr(load_v):
            producer_state_V = pipeline.make_pipeline_state(
                cutlass.pipeline.PipelineUserType.Producer,
                self.V_stage,
            )
            producer_state_dO = pipeline.make_pipeline_state(
                cutlass.pipeline.PipelineUserType.Producer,
                self.dO_stage,
            )
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(Int32(0))
        cta_layout = cute.make_layout(1)

        if cutlass.const_expr(load_k):
            mQ_cur = seqlen.offset_batch_Q(mQ, batch_idx, dim=3)[
                None, None, head_idx
            ]
            mKSparse_cur = seqlen.offset_batch_K(mKSparse, batch_idx, dim=3)[
                None, None, head_idx
            ]
            stats_offset = Int64(seqlen.offset_q) * Int64(
                self.qhead_per_kvhead
            )
            mLSE_cur = cute.domain_offset((stats_offset,), mLSE[None, head_idx])
            gLSE = cute.local_tile(mLSE_cur, (self.tile_m,), (None,))
            gQ = cute.local_tile(
                mQ_cur,
                cute.select(self.mma_tiler_qk, mode=[0, 2]),
                (None, 0),
            )
            tSgQ = thr_mma_S.partition_A(gQ)
            load_Q, _, _ = copy_utils.tma_get_copy_fn(
                tma_atom_Q,
                block_in_cluster_coord_vmnk[1],
                cta_layout,
                tSgQ,
                sQ,
            )
            load_Q = copy_utils.tma_producer_copy_fn(load_Q, pipeline_Q)
            gKSparse = cute.flat_divide(
                mKSparse_cur,
                (self.tma_sparse_block_size, self.qk_smem_k_tile),
            )
            tKsK, tKgK = cpasync.tma_partition(
                tma_atom_K_sparse,
                block_in_cluster_coord_vmnk[2],
                cta_layout,
                cute.group_modes(sK_sparse_load, 0, 2),
                cute.group_modes(gKSparse, 0, 2),
            )
            copy_atom_stats = cute.make_copy_atom(
                cpasync.CopyBulkG2SOp(), Float32
            )
            pipeline_Q.producer_acquire(producer_state_Q)
            load_Q(Int64(m_block), producer_state=producer_state_Q)
            pipeline_Q.producer_commit(producer_state_Q)
            self.load_stats(
                copy_atom_stats,
                gLSE,
                sLSE,
                pipeline_LSE,
                producer_state_LSE,
                Int64(m_block),
            )

        if cutlass.const_expr(load_v):
            mVSparse_cur = seqlen.offset_batch_K(mVSparse, batch_idx, dim=3)[
                None, None, head_idx
            ]
            mdO_cur = seqlen.offset_batch_Q(mdO, batch_idx, dim=3)[
                None, None, head_idx
            ]
            gVSparse = cute.flat_divide(
                mVSparse_cur,
                (self.tma_sparse_block_size, self.k_tile),
            )
            tVsV, tVgV = cpasync.tma_partition(
                tma_atom_V_sparse,
                block_in_cluster_coord_vmnk[2],
                cta_layout,
                cute.group_modes(sV_sparse_load, 0, 2),
                cute.group_modes(gVSparse, 0, 2),
            )
            gdO = cute.local_tile(
                mdO_cur,
                cute.select(self.mma_tiler_dov, mode=[0, 2]),
                (None, 0),
            )
            tdPgdO = thr_mma_dP.partition_A(gdO)
            load_dO, _, _ = copy_utils.tma_get_copy_fn(
                tma_atom_dO,
                block_in_cluster_coord_vmnk[1],
                cta_layout,
                tdPgdO,
                sdO,
            )
            load_dO = copy_utils.tma_producer_copy_fn(load_dO, pipeline_dO)
            pipeline_dO.producer_acquire(producer_state_dO)
            load_dO(Int64(m_block), producer_state=producer_state_dO)
            pipeline_dO.producer_commit(producer_state_dO)

        for loop_iter in cutlass.range(num_n_blocks, unroll=1):
            n_iter = num_n_blocks - Int32(1) - loop_iter
            if cutlass.const_expr(load_k):
                pipeline_K.producer_acquire(producer_state_K)
                k_mbar_ptr = pipeline_K.producer_get_barrier(producer_state_K)
            if cutlass.const_expr(load_v):
                pipeline_V.producer_acquire(producer_state_V)
                v_mbar_ptr = pipeline_V.producer_get_barrier(producer_state_V)
            for segment in cutlass.range_constexpr(self.gather_blocks_per_tile):
                sparse_entry = (
                    n_iter * Int32(self.gather_blocks_per_tile) + Int32(segment)
                )
                kv_block = Int32(0)
                if sparse_entry < topk_len:
                    kv_block = mQ2KIndices[head_idx, global_q, sparse_entry]
                if cutlass.const_expr(load_k):
                    for ks in cutlass.range_constexpr(self.qk_smem_subtiles):
                        cute.copy(
                            tma_atom_K_sparse,
                            tKgK[None, kv_block, Int32(ks)],
                            tKsK[
                                None,
                                (
                                    producer_state_K.index,
                                    Int32(ks),
                                    Int32(segment),
                                ),
                            ],
                            tma_bar_ptr=k_mbar_ptr,
                        )
                if cutlass.const_expr(load_v):
                    for vs in cutlass.range_constexpr(self.v_subtiles_dP):
                        cute.copy(
                            tma_atom_V_sparse,
                            tVgV[None, kv_block, Int32(vs)],
                            tVsV[
                                None,
                                (
                                    producer_state_V.index,
                                    Int32(vs),
                                    Int32(segment),
                                ),
                            ],
                            tma_bar_ptr=v_mbar_ptr,
                        )
            if cutlass.const_expr(load_k):
                pipeline_K.producer_commit(producer_state_K)
                producer_state_K.advance()
            if cutlass.const_expr(load_v):
                pipeline_V.producer_commit(producer_state_V)
                producer_state_V.advance()

    @cute.jit
    def mma_dpsum(
        self,
        tiled_mma_S: cute.TiledMma,
        tiled_mma_dP: cute.TiledMma,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sV: cute.Tensor,
        sdO: cute.Tensor,
        tStS: cute.Tensor,
        tdPtdP: cute.Tensor,
        pipeline_Q: PipelineAsync,
        pipeline_K: PipelineAsync,
        pipeline_V: PipelineAsync,
        pipeline_dO: PipelineAsync,
        pipeline_S: PipelineAsync,
        pipeline_dP: PipelineAsync,
        num_n_blocks: Int32,
    ):
        tSrQ = tiled_mma_S.make_fragment_A(sQ)
        tSrK = tiled_mma_S.make_fragment_B(sK)
        tdPrdO = tiled_mma_dP.make_fragment_A(sdO)
        tdPrV = tiled_mma_dP.make_fragment_B(sV)
        consumer_state_Q = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer,
            self.Q_stage,
        )
        consumer_state_K = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer,
            self.K_stage,
        )
        consumer_state_V = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer,
            self.V_stage,
        )
        consumer_state_dO = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer,
            self.dO_stage,
        )
        producer_state_S = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer,
            self.score_stage,
        )
        producer_state_dP = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer,
            self.score_stage,
        )

        pipeline_Q.consumer_wait(consumer_state_Q)
        pipeline_dO.consumer_wait(consumer_state_dO)
        for _ in cutlass.range(num_n_blocks, unroll=1):
            pipeline_K.consumer_wait(consumer_state_K)
            pipeline_V.consumer_wait(consumer_state_V)
            pipeline_S.producer_acquire(producer_state_S)
            gemm_w_idx(
                tiled_mma_S,
                tStS,
                tSrQ,
                tSrK,
                A_idx=consumer_state_Q.index,
                B_idx=consumer_state_K.index,
                zero_init=True,
            )
            cute.arch.fence_view_async_tmem_store()
            pipeline_S.producer_commit(producer_state_S)
            producer_state_S.advance()

            pipeline_dP.producer_acquire(producer_state_dP)
            gemm_ptx_w_idx(
                tiled_mma_dP,
                tdPtdP,
                tdPrdO,
                tdPrV,
                sA=sdO,
                sB=sV,
                A_idx=consumer_state_dO.index,
                B_idx=consumer_state_V.index,
                zero_init=True,
            )
            cute.arch.fence_view_async_tmem_store()
            pipeline_dP.producer_commit(producer_state_dP)
            producer_state_dP.advance()
            pipeline_K.consumer_release(consumer_state_K)
            pipeline_V.consumer_release(consumer_state_V)
            consumer_state_K.advance()
            consumer_state_V.advance()

        pipeline_Q.consumer_release(consumer_state_Q)
        pipeline_dO.consumer_release(consumer_state_dO)

    @cute.jit
    def reduce_dpsum(
        self,
        tStS: cute.Tensor,
        tdPtdP: cute.Tensor,
        sLSE: cute.Tensor,
        sSparseKvMeta: cute.Tensor,
        sDpsumPartial: cute.Tensor,
        mdPsum: cute.Tensor,
        pipeline_LSE: PipelineAsync,
        pipeline_S: PipelineAsync,
        pipeline_dP: PipelineAsync,
        softmax_scale_log2: Float32,
        m_block: Int32,
        mQ2KIndices: cute.Tensor,
        global_q: Int32,
        topk_len: Int32,
        head_idx: Int32,
        seqlen_k: Int32,
        seqlen_q: Int32,
        num_n_blocks: Int32,
        packed_total_q: Int64,
    ):
        tidx = cute.arch.thread_idx()[0]
        dp_idx = tidx % Int32(128)
        wg_idx = tidx // Int32(128)
        consumer_state_S = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer,
            self.score_stage,
        )
        consumer_state_dP = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer,
            self.score_stage,
        )
        consumer_state_LSE = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer,
            self.Q_stage,
        )
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(16)),
            Float32,
        )
        tST = tStS[(None, None), 0, 0]
        tdPT = tdPtdP[(None, None), 0, 0]
        cST = cute.make_identity_tensor(
            cute.select(self.cta_tiler, mode=[0, 1])
        )
        tiled_t2r = tcgen05.make_tmem_copy(tmem_load_atom, tST)
        thr_t2r = tiled_t2r.get_slice(dp_idx)
        num_wg = len(self.compute_warp_ids) // 4
        tTR_cST = split_wg_dkdv(
            thr_t2r.partition_D(cST),
            num_wg,
            wg_idx,
        )
        tTR_tST = split_wg_dkdv(
            thr_t2r.partition_S(tST),
            num_wg,
            wg_idx,
        )
        tTR_tdPT = split_wg_dkdv(
            thr_t2r.partition_S(tdPT),
            num_wg,
            wg_idx,
        )
        if num_n_blocks > Int32(0):
            if tidx < Int32(self.gather_blocks_per_tile):
                sparse_entry = (
                    (num_n_blocks - Int32(1))
                    * Int32(self.gather_blocks_per_tile)
                    + tidx
                )
                kv_block = Int32(0)
                if sparse_entry < topk_len:
                    kv_block = mQ2KIndices[head_idx, global_q, sparse_entry]
                sSparseKvMeta[tidx] = kv_block
            cute.arch.fence_view_async_shared()
            self.compute_sync_barrier.arrive_and_wait()

        pipeline_LSE.consumer_wait(consumer_state_LSE)
        dpsum = Float32(0.0)
        source_step_row_max = Float32(-3.4028234663852886e38)
        for loop_iter in cutlass.range(num_n_blocks, unroll=1):
            n_iter = num_n_blocks - Int32(1) - loop_iter
            pipeline_S.consumer_wait(consumer_state_S)
            tTR_rP = cute.make_rmem_tensor(tTR_cST.shape, Float32)
            tTR_rdP = cute.make_rmem_tensor(tTR_cST.shape, Float32)
            cute.copy(tiled_t2r, tTR_tST, tTR_rP)
            cute.arch.fence_view_async_tmem_load()
            with cute.arch.elect_one():
                pipeline_S.consumer_release(consumer_state_S)
            consumer_state_S.advance()

            if loop_iter == Int32(0):
                for i in cutlass.range(cute.size(tTR_rP), unroll_full=True):
                    row_idx = m_block
                    n_local = cute.get(tTR_cST[i], mode=[1])
                    sparse_entry, _ = self._get_sparse_entry_for_col(
                        n_iter,
                        n_local,
                    )
                    k_idx = self._get_sparse_k_idx_from_meta_unchecked(
                        sSparseKvMeta,
                        n_iter,
                        n_local,
                    )
                    valid = (sparse_entry < topk_len) & (k_idx < seqlen_k)
                    if const_expr(self.is_causal):
                        causal_limit = row_idx + seqlen_k - seqlen_q
                        valid = valid & (k_idx <= causal_limit)
                    tTR_rP[i] = tTR_rP[i] if valid else -Float32.inf

            tile_row_max = utils.fmax_reduce(tTR_rP.load(), arch=100)
            source_step_row_max = cute.arch.fmax(
                source_step_row_max,
                tile_row_max,
            )
            if n_iter % Int32(2) == Int32(0):
                row_idx = cute.get(tTR_cST[0], mode=[0])
                sDpsumPartial[wg_idx, row_idx] = source_step_row_max
                cute.arch.fence_view_async_shared()
                self.compute_sync_barrier.arrive_and_wait()
                if wg_idx == Int32(0):
                    packed_idx = (
                        Int64(global_q) * Int64(self.qhead_per_kvhead)
                        + Int64(row_idx)
                    )
                    source_step = n_iter // Int32(2)
                    stats_idx = (
                        (Int64(source_step) + Int64(1)) * packed_total_q
                        + packed_idx
                    )
                    mdPsum[stats_idx, head_idx] = cute.arch.fmax(
                        sDpsumPartial[Int32(0), row_idx],
                        sDpsumPartial[Int32(1), row_idx],
                    )
                source_step_row_max = Float32(-3.4028234663852886e38)

            pipeline_dP.consumer_wait(consumer_state_dP)
            cute.copy(tiled_t2r, tTR_tdPT, tTR_rdP)
            cute.arch.fence_view_async_tmem_load()
            with cute.arch.elect_one():
                pipeline_dP.consumer_release(consumer_state_dP)
            consumer_state_dP.advance()

            for i in cutlass.range(0, cute.size(tTR_rP), 2, unroll_full=True):
                lse = (
                    -sLSE[cute.get(tTR_cST[i], mode=[0]), consumer_state_LSE.index],
                    -sLSE[
                        cute.get(tTR_cST[i + 1], mode=[0]),
                        consumer_state_LSE.index,
                    ],
                )
                tTR_rP[i], tTR_rP[i + 1] = cute.arch.fma_packed_f32x2(
                    (tTR_rP[i], tTR_rP[i + 1]),
                    (softmax_scale_log2, softmax_scale_log2),
                    lse,
                )
                tTR_rP[i] = cute.math.exp2(tTR_rP[i], fastmath=True)
                tTR_rP[i + 1] = cute.math.exp2(
                    tTR_rP[i + 1],
                    fastmath=True,
                )

            for i in cutlass.range(0, cute.size(tTR_rP), 2, unroll_full=True):
                pdp0, pdp1 = cute.arch.mul_packed_f32x2(
                    (tTR_rP[i], tTR_rP[i + 1]),
                    (tTR_rdP[i], tTR_rdP[i + 1]),
                )
                dpsum += pdp0 + pdp1

            if n_iter % Int32(2) == Int32(0):
                # Let the elected warpgroup store this step's row maximum while
                # both warpgroups reconstruct P and accumulate logical D.
                self.compute_sync_barrier.arrive_and_wait()

        pipeline_LSE.consumer_release(consumer_state_LSE)
        row_idx = cute.get(tTR_cST[0], mode=[0])
        sDpsumPartial[wg_idx, row_idx] = dpsum
        cute.arch.fence_view_async_shared()
        self.compute_sync_barrier.arrive_and_wait()
        if wg_idx == Int32(0):
            packed_idx = (
                Int64(global_q) * Int64(self.qhead_per_kvhead)
                + Int64(row_idx)
            )
            mdPsum[packed_idx, head_idx] = (
                sDpsumPartial[Int32(0), row_idx]
                + sDpsumPartial[Int32(1), row_idx]
            )


__all__ = ["SparseAttentionBackwardDpsumFp8Sm100"]
