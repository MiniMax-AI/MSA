import math
from typing import Optional

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, const_expr
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm
from cutlass.utils import ClcDynamicPersistentTileScheduler
import cutlass.utils.blackwell_helpers as sm100_utils
from cuda.bindings import driver as cuda

from msa_v2._common import copy_utils, layout_utils, pipeline, utils
from msa_v2._common.barrier import ld_acquire, named_barrier_sync_unaligned, red_release
from msa_v2._common.blackwell_helpers import gemm_ptx_w_idx
from msa_v2._common.cute_dsl_utils import ParamsBase, assume_tensor_aligned
from msa_v2._common.tile_scheduler import (
    ClcState,
    SchedulingMode,
    SingleTileLPTScheduler,
    TileSchedulerArguments,
    TileSchedulerProtocol,
)


@dsl_user_op
def _atomic_add_fp32x4_if(
    predicate: Int32,
    value_0: Float32,
    value_1: Float32,
    value_2: Float32,
    value_3: Float32,
    gmem_ptr: cute.Pointer,
    *,
    loc=None,
    ip=None,
) -> None:
    llvm.inline_asm(
        None,
        [
            gmem_ptr.toint(loc=loc, ip=ip).ir_value(),
            Float32(value_0).ir_value(loc=loc, ip=ip),
            Float32(value_1).ir_value(loc=loc, ip=ip),
            Float32(value_2).ir_value(loc=loc, ip=ip),
            Float32(value_3).ir_value(loc=loc, ip=ip),
            Int32(predicate).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t"
        ".reg .pred p;\n\t"
        ".reg .v4 .f32 abcd;\n\t"
        "setp.ne.b32 p, $5, 0;\n\t"
        "mov.f32 abcd.x, $1;\n\t"
        "mov.f32 abcd.y, $2;\n\t"
        "mov.f32 abcd.z, $3;\n\t"
        "mov.f32 abcd.w, $4;\n\t"
        "@p red.global.add.v4.f32 [$0], abcd;\n\t"
        "}\n",
        "l,f,f,f,f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _pace_remote_atomic_issue(*, loc=None, ip=None) -> None:
    """Keep branch-free remote REDs from oversubscribing the atomic queue."""
    llvm.inline_asm(
        None,
        [],
        "nanosleep.u32 4;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class SparseKlLossBackwardSm100:
    """Fused varlen sparse KL backward kernel for the M4 shape."""

    def __init__(
        self,
        dtype: type[cutlass.Numeric],
        acc_dtype: type[cutlass.Numeric],
        block_size: int = 16,
        topk_capacity: int = 128,
        deterministic: bool = False,
        ignore_local_block: bool = False,
    ):
        self.dtype = dtype
        self.acc_dtype = acc_dtype
        self.block_size = block_size
        self.topk_capacity = topk_capacity
        self.deterministic = deterministic
        self.ignore_local_block = ignore_local_block
        self.local_blocks = 8
        assert dtype == cutlass.BFloat16
        assert acc_dtype == Float32
        assert block_size == 16
        assert topk_capacity == 128

        self.teacher_heads = 128
        self.index_heads = 16
        self.teacher_heads_per_index = 8
        self.teacher_dim = 256
        self.index_dim = 128
        self.tile_k = 128
        self.k_chunk = 64
        self.blocks_per_round = self.tile_k // self.block_size
        self.k_chunks = self.teacher_dim // self.k_chunk

        self.q_stage = self.k_chunks
        self.k_stage = 3
        self.ki_stage = 3
        self.score_stage = 2
        self.ds_stage = 2
        self.dki_stage = 2
        self.cta_group = tcgen05.CtaGroup.ONE
        self.cluster_shape_mnk = (1, 1, 1)
        self.buffer_align_bytes = 1024
        self.tmem_alloc_cols = 512
        self.tmem_teacher_offset = 0
        self.tmem_student_offset = self.score_stage * self.teacher_heads
        self.tmem_ds_offset = (
            self.tmem_student_offset + self.score_stage * self.index_heads
        )
        self.tmem_ds_cols_per_stage = self.index_heads // 2
        tmem_ds_end = self.tmem_ds_offset + self.ds_stage * self.tmem_ds_cols_per_stage
        dqi_alignment = 32
        self.tmem_dqi_offset = (
            (tmem_ds_end + dqi_alignment - 1) // dqi_alignment * dqi_alignment
        )
        self.tmem_dki_offset = self.tmem_dqi_offset + self.index_heads
        self.qi_half_elems = self.index_heads * (self.index_dim // 2)
        assert tmem_ds_end <= self.tmem_dqi_offset
        assert self.tmem_dqi_offset + self.index_heads <= self.tmem_dki_offset
        assert (
            self.tmem_dki_offset + self.dki_stage * (self.index_dim // 2)
            <= self.tmem_alloc_cols
        )

        self.reduce_warp_ids = (0, 1, 2, 3)
        self.compute_warp_ids = (4, 5, 6, 7, 8, 9, 10, 11)
        self.mma_warp_id = 12
        self.load_warp_id = 13
        self.metadata_warp_id = 14
        self.clc_scheduler_warp_id = 15
        self.metadata_stage = 2
        self.clc_stage = 1
        self.work_meta_elems = 3
        self.threads_per_cta = 16 * cute.arch.WARP_SIZE
        self.num_regs_compute = 128
        self.num_regs_reduce = 136
        self.num_regs_load = 80
        self.num_regs_mma = 80
        self.num_regs_metadata = 24
        self.compute_sync_barrier = cutlass.pipeline.NamedBarrier(
            barrier_id=12,
            num_threads=len(self.compute_warp_ids) * cute.arch.WARP_SIZE,
        )

    def _setup_mma(self) -> None:
        self.teacher_tiler = (self.tile_k, self.teacher_heads, self.k_chunk)
        self.student_tiler = (self.tile_k, self.index_heads, self.index_dim)
        self.dqi_tiler = (self.index_dim, self.index_heads, self.tile_k)
        self.dki_tiler = (self.tile_k, self.index_dim // 2, self.index_heads)
        self.tiled_mma_teacher = sm100_utils.make_trivial_tiled_mma(
            self.dtype,
            self.dtype,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            self.acc_dtype,
            self.cta_group,
            self.teacher_tiler[:2],
        )
        self.tiled_mma_student = sm100_utils.make_trivial_tiled_mma(
            self.dtype,
            self.dtype,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            self.acc_dtype,
            self.cta_group,
            self.student_tiler[:2],
        )
        self.tiled_mma_dqi = sm100_utils.make_trivial_tiled_mma(
            self.dtype,
            self.dtype,
            cute.nvgpu.OperandMajorMode.MN,
            cute.nvgpu.OperandMajorMode.MN,
            self.acc_dtype,
            self.cta_group,
            self.dqi_tiler[:2],
        )
        self.tiled_mma_dki = sm100_utils.make_trivial_tiled_mma(
            self.dtype,
            self.dtype,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.MN,
            self.acc_dtype,
            self.cta_group,
            self.dki_tiler[:2],
            a_source=tcgen05.OperandSource.TMEM,
        )
        self.tiled_mma_teacher_chunk = sm100_utils.make_trivial_tiled_mma(
            self.dtype,
            self.dtype,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            self.acc_dtype,
            self.cta_group,
            (self.tile_k, 8),
        )
        self.tiled_mma_student_chunk = sm100_utils.make_trivial_tiled_mma(
            self.dtype,
            self.dtype,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            self.acc_dtype,
            self.cta_group,
            (self.tile_k, 8),
        )

    def _setup_smem_layouts(self) -> None:
        self.sK_layout = sm100_utils.make_smem_layout_a(
            self.tiled_mma_teacher,
            self.teacher_tiler,
            self.dtype,
            self.k_stage,
        )
        self.sQ_layout = sm100_utils.make_smem_layout_b(
            self.tiled_mma_teacher,
            self.teacher_tiler,
            self.dtype,
            self.q_stage,
        )
        self.sKI_layout = sm100_utils.make_smem_layout_a(
            self.tiled_mma_student,
            self.student_tiler,
            self.dtype,
            self.ki_stage,
        )
        self.sQI_layout = sm100_utils.make_smem_layout_b(
            self.tiled_mma_student,
            self.student_tiler,
            self.dtype,
            1,
        )
        self.sKIt_layout = sm100_utils.make_smem_layout_a(
            self.tiled_mma_dqi,
            self.dqi_tiler,
            self.dtype,
            self.ki_stage,
        )
        self.sdS_layout = sm100_utils.make_smem_layout_b(
            self.tiled_mma_dqi,
            self.dqi_tiler,
            self.dtype,
            self.ds_stage,
        )
        self.tdS_layout = sm100_utils.make_smem_layout_a(
            self.tiled_mma_dki,
            self.dki_tiler,
            self.dtype,
            self.ds_stage,
        )
        self.sQIt_layout = sm100_utils.make_smem_layout_b(
            self.tiled_mma_dki,
            self.dki_tiler,
            self.dtype,
            1,
        )
        self.sK_sparse_layout = cute.make_composed_layout(
            self.sK_layout.inner,
            0,
            cute.make_layout(
                (self.block_size, self.k_chunk, (self.k_stage, self.blocks_per_round)),
                stride=(
                    self.k_chunk,
                    1,
                    (self.tile_k * self.k_chunk, self.block_size * self.k_chunk),
                ),
            ),
        )
        self.sKI_sparse_layout = cute.make_composed_layout(
            self.sKI_layout.inner,
            0,
            cute.make_layout(
                (
                    self.block_size,
                    (64, self.index_dim // 64),
                    (self.ki_stage, self.blocks_per_round),
                ),
                stride=(
                    64,
                    (1, self.tile_k * 64),
                    (self.tile_k * self.index_dim, self.block_size * 64),
                ),
            ),
        )

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mLSE: cute.Tensor,
        mQI: cute.Tensor,
        mKI: cute.Tensor,
        mLSEI: cute.Tensor,
        mTopKIdx: cute.Tensor,
        mTopKLength: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        mDQI: cute.Tensor,
        mDKI: cute.Tensor,
        mWriterRank: Optional[cute.Tensor],
        mDkiSemaphore: Optional[cute.Tensor],
        sm_scale: Float32,
        sm_scale_i: Float32,
        grad_scale: Float32,
        stream: cuda.CUstream,
    ):
        """Build TMA descriptors and launch the persistent kernel."""
        if const_expr(mCuSeqlensQ is None or mCuSeqlensK is None):
            raise TypeError("SM100 KL backward requires varlen cu_seqlens")
        if const_expr(
            not (
                mQ.element_type
                == mK.element_type
                == mQI.element_type
                == mKI.element_type
                == self.dtype
            )
        ):
            raise TypeError("Q, K, QI, and KI must be BF16")
        if const_expr(
            not (
                mLSE.element_type
                == mLSEI.element_type
                == mDQI.element_type
                == mDKI.element_type
                == Float32
            )
        ):
            raise TypeError("LSE, LSEI, dQI, and dKI must be FP32")
        if const_expr(
            not (
                mTopKIdx.element_type
                == mTopKLength.element_type
                == mCuSeqlensQ.element_type
                == mCuSeqlensK.element_type
                == Int32
            )
        ):
            raise TypeError("Sparse metadata must be INT32")
        if const_expr(
            mFragmentIndices is not None
            and mFragmentIndices.element_type != Int32
        ):
            raise TypeError("Fragment indices must be INT32")
        if const_expr(self.deterministic):
            if const_expr(mWriterRank is None or mDkiSemaphore is None):
                raise TypeError(
                    "deterministic KL backward requires writer-rank and semaphore tensors"
                )
            if const_expr(
                mWriterRank.element_type != Int32
                or mDkiSemaphore.element_type != Int32
            ):
                raise TypeError("writer-rank and semaphore tensors must be INT32")

        mDQI, mDKI = [assume_tensor_aligned(t) for t in (mDQI, mDKI)]
        self._setup_mma()
        self._setup_smem_layouts()

        # Put the two matrix modes first; trailing modes identify token/head.
        mQ_tma = layout_utils.select(mQ, mode=[2, 3, 0, 1])
        mK_tma = layout_utils.select(mK, mode=[0, 2, 1])
        mQI_tma = layout_utils.select(mQI, mode=[2, 3, 0, 1])
        mKI_tma = layout_utils.select(mKI, mode=[0, 2, 1])
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (self.tiled_mma_teacher.thr_id.shape,),
        )
        tma_load_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
        tma_atom_Q, tma_tensor_Q = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op,
            mQ_tma,
            cute.select(self.sQ_layout, mode=[0, 1, 2]),
            self.teacher_tiler,
            self.tiled_mma_teacher,
            cluster_layout_vmnk.shape,
        )
        tma_atom_QI, tma_tensor_QI = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op,
            mQI_tma,
            cute.select(self.sQI_layout, mode=[0, 1, 2]),
            self.student_tiler,
            self.tiled_mma_student,
            cluster_layout_vmnk.shape,
        )
        tma_atom_K, tma_tensor_K = cpasync.make_tiled_tma_atom(
            tma_load_op,
            mK_tma,
            self.sK_sparse_layout,
            (self.block_size, self.k_chunk),
        )
        tma_atom_KI, tma_tensor_KI = cpasync.make_tiled_tma_atom(
            tma_load_op,
            mKI_tma,
            self.sKI_sparse_layout,
            (self.block_size, self.index_dim),
        )

        self.tma_copy_bytes_q = (
            self.teacher_heads * self.k_chunk * self.dtype.width // 8
        )
        self.tma_copy_bytes_qi = (
            self.index_heads * self.index_dim * self.dtype.width // 8
        )
        self.tma_copy_bytes_k = self.tile_k * self.k_chunk * self.dtype.width // 8
        self.tma_copy_bytes_ki = self.tile_k * self.index_dim * self.dtype.width // 8

        self.sQ_storage_elems = cute.cosize(self.sQ_layout)
        self.sK_storage_elems = max(
            cute.cosize(self.sK_layout), cute.cosize(self.sK_sparse_layout)
        )
        self.sQI_storage_elems = max(
            cute.cosize(self.sQI_layout), cute.cosize(self.sQIt_layout)
        )
        self.sKI_storage_elems = max(
            cute.cosize(self.sKI_layout),
            cute.cosize(self.sKIt_layout),
            cute.cosize(self.sKI_sparse_layout),
        )
        self.sdS_storage_elems = cute.cosize(self.sdS_layout)

        @cute.struct
        class SharedStorage:
            Q_mbar_ptr: cute.struct.MemRange[Int64, 2 * self.q_stage]
            K_mbar_ptr: cute.struct.MemRange[Int64, 2 * self.k_stage]
            QI_mbar_ptr: cute.struct.MemRange[Int64, 2]
            KI_mbar_ptr: cute.struct.MemRange[Int64, 2 * self.ki_stage]
            teacher_mbar_ptr: cute.struct.MemRange[Int64, 2 * self.score_stage]
            student_mbar_ptr: cute.struct.MemRange[Int64, 2 * self.score_stage]
            dS_mbar_ptr: cute.struct.MemRange[Int64, 2 * self.ds_stage]
            dKI_mbar_ptr: cute.struct.MemRange[Int64, 2 * self.dki_stage]
            dQI_mbar_ptr: cute.struct.MemRange[Int64, 2]
            metadata_mbar_ptr: cute.struct.MemRange[Int64, 2 * self.metadata_stage]
            clc_mbar_ptr: cute.struct.MemRange[Int64, 2 * self.clc_stage]
            clc_response: cute.struct.MemRange[Int32, 4 * self.clc_stage]
            tmem_holding_buf: Int32
            tmem_dealloc_mbar_ptr: Int64
            sQ: cute.struct.Align[
                cute.struct.MemRange[self.dtype, self.sQ_storage_elems],
                self.buffer_align_bytes,
            ]
            sK: cute.struct.Align[
                cute.struct.MemRange[self.dtype, self.sK_storage_elems],
                self.buffer_align_bytes,
            ]
            sQI: cute.struct.Align[
                cute.struct.MemRange[self.dtype, self.sQI_storage_elems],
                self.buffer_align_bytes,
            ]
            sKI: cute.struct.Align[
                cute.struct.MemRange[self.dtype, self.sKI_storage_elems],
                self.buffer_align_bytes,
            ]
            sdS: cute.struct.Align[
                cute.struct.MemRange[self.dtype, self.sdS_storage_elems], 128
            ]
            sLSE: cute.struct.Align[
                cute.struct.MemRange[Float32, self.teacher_heads * self.metadata_stage],
                128,
            ]
            sLSEI: cute.struct.Align[
                cute.struct.MemRange[Float32, self.index_heads * self.metadata_stage],
                64,
            ]
            sTopK: cute.struct.Align[
                cute.struct.MemRange[Int32, self.topk_capacity * self.metadata_stage],
                128,
            ]
            sValidRows: cute.struct.Align[
                cute.struct.MemRange[Int32, self.topk_capacity * self.metadata_stage],
                128,
            ]
            sWorkMeta: cute.struct.Align[
                cute.struct.MemRange[Int32, self.work_meta_elems * self.metadata_stage],
                16,
            ]

        self.shared_storage = SharedStorage
        assert SharedStorage.size_in_bytes() <= 232448

        total_q = cute.size(mQ.shape[0])
        tile_sched_args = TileSchedulerArguments(
            num_block=total_q,
            num_head=Int32(1),
            num_batch=Int32(1),
            num_splits=Int32(1),
            seqlen_k=cute.size(mK.shape[0]),
            headdim=Int32(self.teacher_dim),
            headdim_v=Int32(self.index_dim),
            total_q=total_q,
            tile_shape_mn=(1, 1),
            cluster_shape_mn=(1, 1),
            element_size=self.dtype.width // 8,
            is_persistent=True,
            lpt=not self.deterministic,
            use_cluster_idx=True,
        )
        if const_expr(self.deterministic):
            tile_sched_params = SingleTileLPTScheduler.to_underlying_arguments(
                tile_sched_args,
                scheduling_mode=SchedulingMode.STATIC,
            )
            grid_dim = SingleTileLPTScheduler.get_grid_shape(tile_sched_params)
        else:
            tile_sched_params = SingleTileLPTScheduler.to_underlying_arguments(
                tile_sched_args,
                scheduling_mode=SchedulingMode.CLC,
            )
            grid_dim = SingleTileLPTScheduler.get_grid_shape(tile_sched_params)
        log2_e = Float32(math.log2(math.e))

        self.kernel(
            tma_tensor_Q,
            tma_tensor_K,
            tma_tensor_QI,
            tma_tensor_KI,
            mLSE,
            mLSEI,
            mTopKIdx,
            mTopKLength,
            mCuSeqlensQ,
            mCuSeqlensK,
            mFragmentIndices,
            mDQI,
            mDKI,
            mWriterRank,
            mDkiSemaphore,
            tma_atom_Q,
            tma_atom_K,
            tma_atom_QI,
            tma_atom_KI,
            self.sQ_layout,
            self.sK_layout,
            self.sK_sparse_layout,
            self.sQI_layout,
            self.sQIt_layout,
            self.sKI_layout,
            self.sKI_sparse_layout,
            self.sKIt_layout,
            self.sdS_layout,
            self.tdS_layout,
            self.tiled_mma_teacher,
            self.tiled_mma_student,
            self.tiled_mma_dqi,
            self.tiled_mma_dki,
            self.tiled_mma_teacher_chunk,
            self.tiled_mma_student_chunk,
            tile_sched_params,
            SharedStorage,
            sm_scale * log2_e,
            sm_scale_i * log2_e,
            grad_scale,
        ).launch(
            grid=grid_dim,
            block=[self.threads_per_cta, 1, 1],
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mQI: cute.Tensor,
        mKI: cute.Tensor,
        mLSE: cute.Tensor,
        mLSEI: cute.Tensor,
        mTopKIdx: cute.Tensor,
        mTopKLength: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        mDQI: cute.Tensor,
        mDKI: cute.Tensor,
        mWriterRank: Optional[cute.Tensor],
        mDkiSemaphore: Optional[cute.Tensor],
        tma_atom_Q: cute.CopyAtom,
        tma_atom_K: cute.CopyAtom,
        tma_atom_QI: cute.CopyAtom,
        tma_atom_KI: cute.CopyAtom,
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        sK_sparse_layout: cute.ComposedLayout,
        sQI_layout: cute.ComposedLayout,
        sQIt_layout: cute.ComposedLayout,
        sKI_layout: cute.ComposedLayout,
        sKI_sparse_layout: cute.ComposedLayout,
        sKIt_layout: cute.ComposedLayout,
        sdS_layout: cute.ComposedLayout,
        tdS_layout: cute.ComposedLayout,
        tiled_mma_teacher: cute.TiledMma,
        tiled_mma_student: cute.TiledMma,
        tiled_mma_dqi: cute.TiledMma,
        tiled_mma_dki: cute.TiledMma,
        tiled_mma_teacher_chunk: cute.TiledMma,
        tiled_mma_student_chunk: cute.TiledMma,
        tile_sched_params: ParamsBase,
        SharedStorage: cutlass.Constexpr,
        sm_scale_log2: Float32,
        sm_scale_i_log2: Float32,
        grad_scale: Float32,
    ):
        """Run score, probability, dQI, and dKI in one kernel launch."""
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)

        # The MMA, compute and reduce roles sync this barrier at their own PCs,
        # so they call named_barrier_sync_unaligned instead of
        # tmem.wait_for_alloc() (an aligned bar.sync); the end-of-kernel arrives
        # plus the allocator warp's single sync stay aligned.
        tmem_alloc_barrier = cutlass.pipeline.NamedBarrier(
            barrier_id=14,
            num_threads=cute.arch.WARP_SIZE
            * (len(self.compute_warp_ids) + len(self.reduce_warp_ids) + 1),
        )
        tmem = cutlass.utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.mma_warp_id,
            is_two_cta=False,
        )

        producer_group_tma = cutlass.pipeline.CooperativeGroup(
            cutlass.pipeline.Agent.Thread, 1
        )
        consumer_group_mma = cutlass.pipeline.CooperativeGroup(
            cutlass.pipeline.Agent.Thread, 1
        )
        consumer_group_compute = cutlass.pipeline.CooperativeGroup(
            cutlass.pipeline.Agent.Thread, len(self.compute_warp_ids)
        )
        consumer_group_reduce = cutlass.pipeline.CooperativeGroup(
            cutlass.pipeline.Agent.Thread, len(self.reduce_warp_ids)
        )
        consumer_group_dqi = cutlass.pipeline.CooperativeGroup(
            cutlass.pipeline.Agent.Thread, 2 * 4
        )
        producer_group_metadata = cutlass.pipeline.CooperativeGroup(
            cutlass.pipeline.Agent.Thread, cute.arch.WARP_SIZE
        )
        consumer_group_metadata = cutlass.pipeline.CooperativeGroup(
            cutlass.pipeline.Agent.Thread,
            self.metadata_warp_id * cute.arch.WARP_SIZE,
        )
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (tiled_mma_teacher.thr_id.shape,),
        )

        if const_expr(self.deterministic):
            tile_scheduler = SingleTileLPTScheduler.create(tile_sched_params)
        else:
            clc = ClcState.create(
                hw_scheduler=ClcDynamicPersistentTileScheduler.create(
                    SingleTileLPTScheduler.clc_problem_shape(tile_sched_params),
                    cute.arch.block_idx(),
                    cute.arch.grid_dim(),
                    storage.clc_response.data_ptr(),
                ),
                pipeline=cutlass.pipeline.PipelineClcFetchAsync.create(
                    barrier_storage=storage.clc_mbar_ptr.data_ptr(),
                    num_stages=self.clc_stage,
                    producer_group=cutlass.pipeline.CooperativeGroup(
                        cutlass.pipeline.Agent.Thread
                    ),
                    consumer_group=cutlass.pipeline.CooperativeGroup(
                        cutlass.pipeline.Agent.Thread, self.threads_per_cta
                    ),
                    tx_count=16,
                    cta_layout_vmnk=cluster_layout_vmnk,
                ),
                consumer_state=cutlass.pipeline.make_pipeline_state(
                    cutlass.pipeline.PipelineUserType.Consumer, self.clc_stage
                ),
                producer_state=cutlass.pipeline.make_pipeline_state(
                    cutlass.pipeline.PipelineUserType.Producer, self.clc_stage
                ),
            )
            tile_scheduler = SingleTileLPTScheduler.create(tile_sched_params, clc=clc)
        assert isinstance(tile_scheduler, TileSchedulerProtocol)

        pipeline_Q = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.Q_mbar_ptr.data_ptr(),
            num_stages=self.q_stage,
            producer_group=producer_group_tma,
            consumer_group=consumer_group_mma,
            tx_count=self.tma_copy_bytes_q,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        pipeline_K = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.K_mbar_ptr.data_ptr(),
            num_stages=self.k_stage,
            producer_group=producer_group_tma,
            consumer_group=consumer_group_mma,
            tx_count=self.tma_copy_bytes_k,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        pipeline_QI = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.QI_mbar_ptr.data_ptr(),
            num_stages=1,
            producer_group=producer_group_tma,
            consumer_group=consumer_group_mma,
            tx_count=self.tma_copy_bytes_qi,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        pipeline_KI = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.KI_mbar_ptr.data_ptr(),
            num_stages=self.ki_stage,
            producer_group=producer_group_tma,
            consumer_group=consumer_group_mma,
            tx_count=self.tma_copy_bytes_ki,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        pipeline_teacher = cutlass.pipeline.PipelineUmmaAsync.create(
            num_stages=self.score_stage,
            producer_group=consumer_group_mma,
            consumer_group=consumer_group_compute,
            barrier_storage=storage.teacher_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        pipeline_student = cutlass.pipeline.PipelineUmmaAsync.create(
            num_stages=self.score_stage,
            producer_group=consumer_group_mma,
            consumer_group=consumer_group_compute,
            barrier_storage=storage.student_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        pipeline_dS = cutlass.pipeline.PipelineAsyncUmma.create(
            num_stages=self.ds_stage,
            producer_group=consumer_group_compute,
            consumer_group=consumer_group_mma,
            barrier_storage=storage.dS_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        pipeline_dKI = cutlass.pipeline.PipelineUmmaAsync.create(
            num_stages=self.dki_stage,
            producer_group=consumer_group_mma,
            consumer_group=consumer_group_reduce,
            barrier_storage=storage.dKI_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        pipeline_dQI = cutlass.pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=consumer_group_mma,
            consumer_group=consumer_group_dqi,
            barrier_storage=storage.dQI_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        pipeline_metadata = pipeline.PipelineAsync.create(
            barrier_storage=storage.metadata_mbar_ptr.data_ptr(),
            num_stages=self.metadata_stage,
            producer_group=producer_group_metadata,
            consumer_group=consumer_group_metadata,
        )

        sQ = storage.sQ.get_tensor(
            sQ_layout.outer, swizzle=sQ_layout.inner, dtype=self.dtype
        )
        sK = storage.sK.get_tensor(
            sK_layout.outer, swizzle=sK_layout.inner, dtype=self.dtype
        )
        sK_sparse = cute.make_tensor(sK.iterator, sK_sparse_layout.outer)
        sQI = storage.sQI.get_tensor(
            sQI_layout.outer, swizzle=sQI_layout.inner, dtype=self.dtype
        )
        sQIt = cute.make_tensor(
            cute.recast_ptr(
                storage.sQI.data_ptr(), sQIt_layout.inner, dtype=self.dtype
            ),
            sQIt_layout.outer,
        )
        sQIt_hi = cute.make_tensor(
            cute.recast_ptr(
                storage.sQI.data_ptr() + self.qi_half_elems,
                sQIt_layout.inner,
                dtype=self.dtype,
            ),
            sQIt_layout.outer,
        )
        sKI = storage.sKI.get_tensor(
            sKI_layout.outer, swizzle=sKI_layout.inner, dtype=self.dtype
        )
        sKI_sparse = cute.make_tensor(sKI.iterator, sKI_sparse_layout.outer)
        sKIt = cute.make_tensor(
            cute.recast_ptr(
                storage.sKI.data_ptr(), sKIt_layout.inner, dtype=self.dtype
            ),
            sKIt_layout.outer,
        )
        sdS = storage.sdS.get_tensor(
            sdS_layout.outer, swizzle=sdS_layout.inner, dtype=self.dtype
        )
        sLSE = storage.sLSE.get_tensor(
            cute.make_layout((self.teacher_heads, self.metadata_stage))
        )
        sLSEI = storage.sLSEI.get_tensor(
            cute.make_layout((self.index_heads, self.metadata_stage))
        )
        sTopK = storage.sTopK.get_tensor(
            cute.make_layout((self.topk_capacity, self.metadata_stage))
        )
        sValidRows = storage.sValidRows.get_tensor(
            cute.make_layout((self.topk_capacity, self.metadata_stage))
        )
        sWorkMeta = storage.sWorkMeta.get_tensor(
            cute.make_layout((self.work_meta_elems, self.metadata_stage))
        )

        tmem_ptr = cute.make_ptr(
            Float32, 0, mem_space=cute.AddressSpace.tmem, assumed_align=16
        )
        thr_mma_teacher = tiled_mma_teacher.get_slice(0)
        teacher_shape = thr_mma_teacher.partition_shape_C(self.teacher_tiler[:2])
        tTeacher = thr_mma_teacher.make_fragment_C(
            cute.append(teacher_shape, self.score_stage)
        )
        tTeacher = cute.make_tensor(
            tmem_ptr + self.tmem_teacher_offset, tTeacher.layout
        )
        thr_mma_student = tiled_mma_student.get_slice(0)
        student_shape = thr_mma_student.partition_shape_C(self.student_tiler[:2])
        tStudent = thr_mma_student.make_fragment_C(
            cute.append(student_shape, self.score_stage)
        )
        tStudent = cute.make_tensor(
            tmem_ptr + self.tmem_student_offset, tStudent.layout
        )
        tdS = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + self.tmem_ds_offset, dtype=self.dtype),
            tdS_layout.outer,
        )
        thr_mma_dqi = tiled_mma_dqi.get_slice(0)
        dqi_shape = thr_mma_dqi.partition_shape_C(self.dqi_tiler[:2])
        tdQI = thr_mma_dqi.make_fragment_C(dqi_shape)
        tdQI = cute.make_tensor(tmem_ptr + self.tmem_dqi_offset, tdQI.layout)
        thr_mma_dki = tiled_mma_dki.get_slice(0)
        dki_shape = thr_mma_dki.partition_shape_C(self.dki_tiler[:2])
        tdKI = thr_mma_dki.make_fragment_C(cute.append(dki_shape, self.dki_stage))
        tdKI = cute.make_tensor(tmem_ptr + self.tmem_dki_offset, tdKI.layout)

        # CLC SCHEDULER
        # (15)
        if warp_idx == self.clc_scheduler_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_metadata)
            if const_expr(not self.deterministic):
                self.schedule(tile_scheduler)

        # METADATA
        # (14)
        if warp_idx == self.metadata_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_metadata)
            self.load_metadata(
                mLSE,
                mLSEI,
                mTopKIdx,
                mTopKLength,
                mCuSeqlensQ,
                mCuSeqlensK,
                mFragmentIndices,
                sLSE,
                sLSEI,
                sTopK,
                sValidRows,
                sWorkMeta,
                pipeline_metadata,
                tile_scheduler,
            )

        # LOAD
        # (13)
        if warp_idx == self.load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_load)
            self.load(
                mQ,
                mK,
                mQI,
                mKI,
                sQ,
                sK_sparse,
                sQI,
                sKI_sparse,
                sTopK,
                sWorkMeta,
                tma_atom_Q,
                tma_atom_K,
                tma_atom_QI,
                tma_atom_KI,
                pipeline_Q,
                pipeline_K,
                pipeline_QI,
                pipeline_KI,
                pipeline_metadata,
                tile_scheduler,
            )

        # MMA
        # (12)
        if warp_idx == self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_mma)
            tmem.allocate(self.tmem_alloc_cols)
            named_barrier_sync_unaligned(
                tmem_alloc_barrier.barrier_id, tmem_alloc_barrier.num_threads
            )
            self.mma(
                tiled_mma_teacher,
                tiled_mma_student,
                tiled_mma_dqi,
                tiled_mma_dki,
                sQ,
                sK,
                sQI,
                sQIt,
                sQIt_hi,
                sKI,
                sKIt,
                sdS,
                tdS,
                tTeacher,
                tStudent,
                tdQI,
                tdKI,
                sWorkMeta,
                pipeline_Q,
                pipeline_K,
                pipeline_QI,
                pipeline_KI,
                pipeline_teacher,
                pipeline_student,
                pipeline_dS,
                pipeline_dQI,
                pipeline_dKI,
                pipeline_metadata,
                tile_scheduler,
            )
            tmem.relinquish_alloc_permit()
            tmem_alloc_barrier.arrive_and_wait()
            allocated_tmem_ptr = tmem.retrieve_ptr(Float32)
            cute.arch.dealloc_tmem(
                allocated_tmem_ptr,
                self.tmem_alloc_cols,
                is_two_cta=False,
            )

        # COMPUTE
        # (4, 5, 6, 7, 8, 9, 10, 11)
        if (
            warp_idx >= self.compute_warp_ids[0]
            and warp_idx <= self.compute_warp_ids[-1]
        ):
            cute.arch.setmaxregister_increase(self.num_regs_compute)
            named_barrier_sync_unaligned(
                tmem_alloc_barrier.barrier_id, tmem_alloc_barrier.num_threads
            )
            self.compute_loop(
                tiled_mma_student,
                tiled_mma_teacher_chunk,
                tiled_mma_student_chunk,
                tStudent,
                tmem_ptr,
                sdS,
                sLSE,
                sLSEI,
                sValidRows,
                sWorkMeta,
                mDQI,
                pipeline_teacher,
                pipeline_student,
                pipeline_dS,
                pipeline_dQI,
                pipeline_metadata,
                tile_scheduler,
                sm_scale_log2,
                sm_scale_i_log2,
                grad_scale,
            )
            tmem_alloc_barrier.arrive()

        # REDUCE dKI
        # (0, 1, 2, 3)
        if warp_idx >= self.reduce_warp_ids[0] and warp_idx <= self.reduce_warp_ids[-1]:
            cute.arch.setmaxregister_increase(self.num_regs_reduce)
            named_barrier_sync_unaligned(
                tmem_alloc_barrier.barrier_id, tmem_alloc_barrier.num_threads
            )
            self.reduce_dki(
                tiled_mma_dki,
                tdKI,
                sTopK,
                sValidRows,
                sWorkMeta,
                mDKI,
                mWriterRank,
                mDkiSemaphore,
                pipeline_dKI,
                pipeline_metadata,
                tile_scheduler,
            )
            tmem_alloc_barrier.arrive()

        return

    @cute.jit
    def schedule(self, tile_scheduler) -> None:
        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            tile_scheduler.prefetch_next_work()
            work_tile = tile_scheduler.advance_to_next_work()
        tile_scheduler.producer_tail()

    @cute.jit
    def load_metadata(
        self,
        mLSE: cute.Tensor,
        mLSEI: cute.Tensor,
        mTopKIdx: cute.Tensor,
        mTopKLength: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        sLSE: cute.Tensor,
        sLSEI: cute.Tensor,
        sTopK: cute.Tensor,
        sValidRows: cute.Tensor,
        sWorkMeta: cute.Tensor,
        pipeline_metadata,
        tile_scheduler,
    ) -> None:
        head_idx = Int32(0)
        producer_state_metadata = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer,
            self.metadata_stage,
        )
        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            global_q = work_tile.tile_idx[0]
            pipeline_metadata.producer_acquire(producer_state_metadata)
            metadata_idx = producer_state_metadata.index
            sLSE_cur = sLSE[(None, metadata_idx)]
            sLSEI_cur = sLSEI[(None, metadata_idx)]
            sTopK_cur = sTopK[(None, metadata_idx)]
            sValidRows_cur = sValidRows[(None, metadata_idx)]
            sWorkMeta_cur = sWorkMeta[(None, metadata_idx)]
            self._prepare_work_metadata(
                mLSE,
                mLSEI,
                mTopKIdx,
                mTopKLength,
                mCuSeqlensQ,
                mCuSeqlensK,
                mFragmentIndices,
                sLSE_cur,
                sLSEI_cur,
                sTopK_cur,
                sValidRows_cur,
                sWorkMeta_cur,
                global_q,
                head_idx,
            )
            pipeline_metadata.producer_commit(producer_state_metadata)
            producer_state_metadata.advance()
            work_tile = tile_scheduler.advance_to_next_work()

    @cute.jit
    def load(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mQI: cute.Tensor,
        mKI: cute.Tensor,
        sQ: cute.Tensor,
        sK_sparse: cute.Tensor,
        sQI: cute.Tensor,
        sKI_sparse: cute.Tensor,
        sTopK: cute.Tensor,
        sWorkMeta: cute.Tensor,
        tma_atom_Q: cute.CopyAtom,
        tma_atom_K: cute.CopyAtom,
        tma_atom_QI: cute.CopyAtom,
        tma_atom_KI: cute.CopyAtom,
        pipeline_Q,
        pipeline_K,
        pipeline_QI,
        pipeline_KI,
        pipeline_metadata,
        tile_scheduler,
    ) -> None:
        head_idx = Int32(0)
        producer_state_Q = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer, self.q_stage
        )
        producer_state_K = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer, self.k_stage
        )
        producer_state_QI = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer, 1
        )
        producer_state_KI = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer, self.ki_stage
        )
        consumer_state_metadata = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer,
            self.metadata_stage,
        )
        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            global_q = work_tile.tile_idx[0]
            pipeline_metadata.consumer_wait(consumer_state_metadata)
            metadata_idx = consumer_state_metadata.index
            sTopK_cur = sTopK[(None, metadata_idx)]
            sWorkMeta_cur = sWorkMeta[(None, metadata_idx)]
            offset_k = sWorkMeta_cur[0]
            topk_len = sWorkMeta_cur[1]
            num_rounds = sWorkMeta_cur[2]
            (
                producer_state_Q,
                producer_state_K,
                producer_state_QI,
                producer_state_KI,
            ) = self._load_work(
                mQ,
                mK,
                mQI,
                mKI,
                sQ,
                sK_sparse,
                sQI,
                sKI_sparse,
                sTopK_cur,
                tma_atom_Q,
                tma_atom_K,
                tma_atom_QI,
                tma_atom_KI,
                pipeline_Q,
                pipeline_K,
                pipeline_QI,
                pipeline_KI,
                producer_state_Q,
                producer_state_K,
                producer_state_QI,
                producer_state_KI,
                global_q,
                head_idx,
                offset_k,
                topk_len,
                num_rounds,
            )
            pipeline_metadata.consumer_release(consumer_state_metadata)
            consumer_state_metadata.advance()
            work_tile = tile_scheduler.advance_to_next_work()
        pipeline_Q.producer_tail(producer_state_Q.clone())
        pipeline_QI.producer_tail(producer_state_QI.clone())
        pipeline_K.producer_tail(producer_state_K.clone())
        pipeline_KI.producer_tail(producer_state_KI.clone())

    @cute.jit
    def mma(
        self,
        tiled_mma_teacher: cute.TiledMma,
        tiled_mma_student: cute.TiledMma,
        tiled_mma_dqi: cute.TiledMma,
        tiled_mma_dki: cute.TiledMma,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sQI: cute.Tensor,
        sQIt: cute.Tensor,
        sQIt_hi: cute.Tensor,
        sKI: cute.Tensor,
        sKIt: cute.Tensor,
        sdS: cute.Tensor,
        tdS: cute.Tensor,
        tTeacher: cute.Tensor,
        tStudent: cute.Tensor,
        tdQI: cute.Tensor,
        tdKI: cute.Tensor,
        sWorkMeta: cute.Tensor,
        pipeline_Q,
        pipeline_K,
        pipeline_QI,
        pipeline_KI,
        pipeline_teacher,
        pipeline_student,
        pipeline_dS,
        pipeline_dQI,
        pipeline_dKI,
        pipeline_metadata,
        tile_scheduler,
    ) -> None:
        consumer_state_Q = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer, self.q_stage
        )
        consumer_state_K = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer, self.k_stage
        )
        consumer_state_QI = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer, 1
        )
        consumer_state_KI = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer, self.ki_stage
        )
        release_state_KI = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer, self.ki_stage
        )
        producer_state_teacher = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer, self.score_stage
        )
        producer_state_student = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer, self.score_stage
        )
        consumer_state_dS = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer, self.ds_stage
        )
        producer_state_dQI = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer, 1
        )
        producer_state_dKI = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer, self.dki_stage
        )
        consumer_state_metadata = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer,
            self.metadata_stage,
        )
        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            pipeline_metadata.consumer_wait(consumer_state_metadata)
            metadata_idx = consumer_state_metadata.index
            sWorkMeta_cur = sWorkMeta[(None, metadata_idx)]
            num_rounds = sWorkMeta_cur[2]
            (
                consumer_state_Q,
                consumer_state_K,
                consumer_state_QI,
                consumer_state_KI,
                release_state_KI,
                producer_state_teacher,
                producer_state_student,
                consumer_state_dS,
                producer_state_dQI,
                producer_state_dKI,
            ) = self._mma_work(
                tiled_mma_teacher,
                tiled_mma_student,
                tiled_mma_dqi,
                tiled_mma_dki,
                sQ,
                sK,
                sQI,
                sQIt,
                sQIt_hi,
                sKI,
                sKIt,
                sdS,
                tdS,
                tTeacher,
                tStudent,
                tdQI,
                tdKI,
                pipeline_Q,
                pipeline_K,
                pipeline_QI,
                pipeline_KI,
                pipeline_teacher,
                pipeline_student,
                pipeline_dS,
                pipeline_dQI,
                pipeline_dKI,
                consumer_state_Q,
                consumer_state_K,
                consumer_state_QI,
                consumer_state_KI,
                release_state_KI,
                producer_state_teacher,
                producer_state_student,
                consumer_state_dS,
                producer_state_dQI,
                producer_state_dKI,
                num_rounds,
            )
            pipeline_metadata.consumer_release(consumer_state_metadata)
            consumer_state_metadata.advance()
            work_tile = tile_scheduler.advance_to_next_work()

    @cute.jit
    def compute_loop(
        self,
        tiled_mma_student: cute.TiledMma,
        tiled_mma_teacher_chunk: cute.TiledMma,
        tiled_mma_student_chunk: cute.TiledMma,
        tStudent: cute.Tensor,
        tmem_ptr: cute.Pointer,
        sdS: cute.Tensor,
        sLSE: cute.Tensor,
        sLSEI: cute.Tensor,
        sValidRows: cute.Tensor,
        sWorkMeta: cute.Tensor,
        mDQI: cute.Tensor,
        pipeline_teacher,
        pipeline_student,
        pipeline_dS,
        pipeline_dQI,
        pipeline_metadata,
        tile_scheduler,
        sm_scale_log2: Float32,
        sm_scale_i_log2: Float32,
        grad_scale: Float32,
    ) -> None:
        head_idx = Int32(0)
        consumer_state_teacher = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer, self.score_stage
        )
        consumer_state_student = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer, self.score_stage
        )
        producer_state_dS = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Producer, self.ds_stage
        )
        consumer_state_dQI = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer, 1
        )
        consumer_state_metadata = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer,
            self.metadata_stage,
        )
        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            global_q = work_tile.tile_idx[0]
            pipeline_metadata.consumer_wait(consumer_state_metadata)
            metadata_idx = consumer_state_metadata.index
            sLSE_cur = sLSE[(None, metadata_idx)]
            sLSEI_cur = sLSEI[(None, metadata_idx)]
            sValidRows_cur = sValidRows[(None, metadata_idx)]
            sWorkMeta_cur = sWorkMeta[(None, metadata_idx)]
            topk_len = sWorkMeta_cur[1]
            num_rounds = sWorkMeta_cur[2]
            if num_rounds > Int32(0):
                (
                    consumer_state_teacher,
                    consumer_state_student,
                    producer_state_dS,
                ) = self._compute_work(
                    tiled_mma_student,
                    tiled_mma_teacher_chunk,
                    tiled_mma_student_chunk,
                    tStudent,
                    tmem_ptr,
                    sdS,
                    sLSE_cur,
                    sLSEI_cur,
                    sValidRows_cur,
                    pipeline_teacher,
                    pipeline_student,
                    pipeline_dS,
                    consumer_state_teacher,
                    consumer_state_student,
                    producer_state_dS,
                    sm_scale_log2,
                    sm_scale_i_log2,
                    topk_len,
                    num_rounds,
                )
                consumer_state_dQI = self._epilogue_dqi_work(
                    tiled_mma_student_chunk,
                    tmem_ptr,
                    mDQI,
                    pipeline_dQI,
                    consumer_state_dQI,
                    global_q,
                    head_idx,
                    grad_scale,
                )
            else:
                self._store_zero_dqi(mDQI, global_q, head_idx)
            pipeline_metadata.consumer_release(consumer_state_metadata)
            consumer_state_metadata.advance()
            work_tile = tile_scheduler.advance_to_next_work()

    @cute.jit
    def reduce_dki(
        self,
        tiled_mma_dki: cute.TiledMma,
        tdKI: cute.Tensor,
        sTopK: cute.Tensor,
        sValidRows: cute.Tensor,
        sWorkMeta: cute.Tensor,
        mDKI: cute.Tensor,
        mWriterRank: Optional[cute.Tensor],
        mDkiSemaphore: Optional[cute.Tensor],
        pipeline_dKI,
        pipeline_metadata,
        tile_scheduler,
    ) -> None:
        head_idx = Int32(0)
        consumer_state_dKI = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer, self.dki_stage
        )
        consumer_state_metadata = pipeline.make_pipeline_state(
            cutlass.pipeline.PipelineUserType.Consumer,
            self.metadata_stage,
        )
        work_tile = tile_scheduler.initial_work_tile_info()
        while work_tile.is_valid_tile:
            global_q = work_tile.tile_idx[0]
            pipeline_metadata.consumer_wait(consumer_state_metadata)
            metadata_idx = consumer_state_metadata.index
            sTopK_cur = sTopK[(None, metadata_idx)]
            sValidRows_cur = sValidRows[(None, metadata_idx)]
            sWorkMeta_cur = sWorkMeta[(None, metadata_idx)]
            offset_k = sWorkMeta_cur[0]
            topk_len = sWorkMeta_cur[1]
            num_rounds = sWorkMeta_cur[2]
            if num_rounds > Int32(0):
                consumer_state_dKI = self._reduce_dki_work(
                    tiled_mma_dki,
                    tdKI,
                    sTopK_cur,
                    sValidRows_cur,
                    mDKI,
                    mWriterRank,
                    mDkiSemaphore,
                    pipeline_dKI,
                    consumer_state_dKI,
                    head_idx,
                    global_q,
                    offset_k,
                    topk_len,
                    num_rounds,
                )
            pipeline_metadata.consumer_release(consumer_state_metadata)
            consumer_state_metadata.advance()
            work_tile = tile_scheduler.advance_to_next_work()

    @cute.jit
    def _prepare_work_metadata(
        self,
        mLSE: cute.Tensor,
        mLSEI: cute.Tensor,
        mTopKIdx: cute.Tensor,
        mTopKLength: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        sLSE: cute.Tensor,
        sLSEI: cute.Tensor,
        sTopK: cute.Tensor,
        sValidRows: cute.Tensor,
        sWorkMeta: cute.Tensor,
        global_q: Int32,
        head_idx: Int32,
    ):
        tidx = cute.arch.thread_idx()[0]
        metadata_tidx = tidx - Int32(self.metadata_warp_id * cute.arch.WARP_SIZE)
        num_batch = Int32(mCuSeqlensQ.shape[0] - 1)
        batch_idx = Int32(0)
        while (
            batch_idx + Int32(1) < num_batch
            and global_q >= mCuSeqlensQ[batch_idx + Int32(1)]
        ):
            batch_idx += Int32(1)
        offset_q = mCuSeqlensQ[batch_idx]
        k_start_idx = (
            batch_idx
            if const_expr(mFragmentIndices is None)
            else mFragmentIndices[batch_idx]
        )
        offset_k = mCuSeqlensK[k_start_idx]
        seqlen_q = mCuSeqlensQ[batch_idx + Int32(1)] - offset_q
        seqlen_k = mCuSeqlensK[batch_idx + Int32(1)] - offset_k
        q_local = global_q - offset_q
        q_logical = seqlen_k - seqlen_q + q_local
        topk_len = mTopKLength[head_idx, global_q]
        if const_expr(self.ignore_local_block):
            # Every consumer reads the length published below, so the KL set
            # and the deterministic writer ranks drop the same entry.
            topk_len = utils.exclude_local_block(
                mTopKIdx, head_idx, global_q, topk_len, q_logical, self.block_size
            )
        num_rounds = cute.ceil_div(topk_len, self.blocks_per_round)

        for metadata_pass in cutlass.range_constexpr(4):
            metadata_idx = metadata_tidx + Int32(metadata_pass * cute.arch.WARP_SIZE)
            sLSE[metadata_idx] = mLSE[global_q, head_idx, metadata_idx] * Float32(
                math.log2(math.e)
            )
            picked = Int32(0)
            if metadata_idx < topk_len:
                picked = mTopKIdx[head_idx, global_q, metadata_idx]
            sTopK[metadata_idx] = picked
            valid_rows = Int32(0)
            if metadata_idx < topk_len:
                block_start = picked * Int32(self.block_size)
                valid_rows = min(
                    Int32(self.block_size),
                    max(Int32(0), seqlen_k - block_start),
                )
                valid_rows = min(
                    valid_rows,
                    max(Int32(0), q_logical - block_start + Int32(1)),
                )
            sValidRows[metadata_idx] = valid_rows
        if metadata_tidx < Int32(self.index_heads):
            sLSEI[metadata_tidx] = mLSEI[global_q, head_idx, metadata_tidx] * Float32(
                math.log2(math.e)
            )
        if metadata_tidx == Int32(0):
            sWorkMeta[0] = offset_k
            sWorkMeta[1] = topk_len
            sWorkMeta[2] = num_rounds
        cute.arch.fence_view_async_shared()

    @cute.jit
    def _load_work(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mQI: cute.Tensor,
        mKI: cute.Tensor,
        sQ: cute.Tensor,
        sK_sparse: cute.Tensor,
        sQI: cute.Tensor,
        sKI_sparse: cute.Tensor,
        sTopK: cute.Tensor,
        tma_atom_Q: cute.CopyAtom,
        tma_atom_K: cute.CopyAtom,
        tma_atom_QI: cute.CopyAtom,
        tma_atom_KI: cute.CopyAtom,
        pipeline_Q,
        pipeline_K,
        pipeline_QI,
        pipeline_KI,
        producer_state_Q,
        producer_state_K,
        producer_state_QI,
        producer_state_KI,
        global_q: Int32,
        head_idx: Int32,
        offset_k: Int32,
        topk_len: Int32,
        num_rounds: Int32,
    ):
        cta_layout = cute.make_layout(1)
        gQ_cur = mQ[None, None, global_q, head_idx]
        gQ_tiles = cute.flat_divide(gQ_cur, (self.teacher_heads, self.k_chunk))
        tQsQ, tQgQ = cpasync.tma_partition(
            tma_atom_Q,
            0,
            cta_layout,
            cute.group_modes(sQ, 0, 3),
            cute.group_modes(gQ_tiles, 0, 2),
        )
        gQI_cur = mQI[None, None, global_q, head_idx]
        gQI_tiles = cute.flat_divide(gQI_cur, (self.index_heads, self.index_dim))
        tQIsQI, tQIgQI = cpasync.tma_partition(
            tma_atom_QI,
            0,
            cta_layout,
            cute.group_modes(sQI, 0, 3),
            cute.group_modes(gQI_tiles, 0, 2),
        )
        mK_cur = cute.domain_offset((offset_k, 0), mK[None, None, head_idx])
        gK_tiles = cute.flat_divide(mK_cur, (self.block_size, self.k_chunk))
        tKsK, tKgK = cpasync.tma_partition(
            tma_atom_K,
            0,
            cta_layout,
            cute.group_modes(sK_sparse, 0, 2),
            cute.group_modes(gK_tiles, 0, 2),
        )
        mKI_cur = cute.domain_offset((offset_k, 0), mKI[None, None, head_idx])
        gKI_tiles = cute.flat_divide(mKI_cur, (self.block_size, self.index_dim))
        tKIsKI, tKIgKI = cpasync.tma_partition(
            tma_atom_KI,
            0,
            cta_layout,
            cute.group_modes(sKI_sparse, 0, 2),
            cute.group_modes(gKI_tiles, 0, 2),
        )

        for k_chunk in cutlass.range_constexpr(self.k_chunks):
            pipeline_Q.producer_acquire(producer_state_Q)
            cute.copy(
                tma_atom_Q,
                tQgQ[None, Int32(0), Int32(k_chunk)],
                tQsQ[None, producer_state_Q.index],
                tma_bar_ptr=pipeline_Q.producer_get_barrier(producer_state_Q),
            )
            pipeline_Q.producer_commit(producer_state_Q)
            producer_state_Q.advance()

        pipeline_QI.producer_acquire(producer_state_QI)
        cute.copy(
            tma_atom_QI,
            tQIgQI[None, Int32(0), Int32(0)],
            tQIsQI[None, producer_state_QI.index],
            tma_bar_ptr=pipeline_QI.producer_get_barrier(producer_state_QI),
        )
        pipeline_QI.producer_commit(producer_state_QI)
        producer_state_QI.advance()

        for round_idx in cutlass.range(num_rounds, unroll=1):
            meta_base = round_idx * Int32(self.blocks_per_round)
            pipeline_KI.producer_acquire(producer_state_KI)
            ki_mbar_ptr = pipeline_KI.producer_get_barrier(producer_state_KI)
            for segment in cutlass.range_constexpr(self.blocks_per_round):
                meta_slot = meta_base + Int32(segment)
                picked = Int32(0)
                if meta_slot < topk_len:
                    picked = sTopK[meta_slot]
                cute.copy(
                    tma_atom_KI,
                    tKIgKI[None, picked, Int32(0)],
                    tKIsKI[None, (producer_state_KI.index, Int32(segment))],
                    tma_bar_ptr=ki_mbar_ptr,
                )
            pipeline_KI.producer_commit(producer_state_KI)
            producer_state_KI.advance()

            for k_chunk in cutlass.range_constexpr(self.k_chunks):
                pipeline_K.producer_acquire(producer_state_K)
                k_mbar_ptr = pipeline_K.producer_get_barrier(producer_state_K)
                for segment in cutlass.range_constexpr(self.blocks_per_round):
                    meta_slot = meta_base + Int32(segment)
                    picked = Int32(0)
                    if meta_slot < topk_len:
                        picked = sTopK[meta_slot]
                    cute.copy(
                        tma_atom_K,
                        tKgK[None, picked, Int32(k_chunk)],
                        tKsK[None, (producer_state_K.index, Int32(segment))],
                        tma_bar_ptr=k_mbar_ptr,
                    )
                pipeline_K.producer_commit(producer_state_K)
                producer_state_K.advance()

        return (
            producer_state_Q,
            producer_state_K,
            producer_state_QI,
            producer_state_KI,
        )

    @cute.jit
    def _mma_work(
        self,
        tiled_mma_teacher: cute.TiledMma,
        tiled_mma_student: cute.TiledMma,
        tiled_mma_dqi: cute.TiledMma,
        tiled_mma_dki: cute.TiledMma,
        sQ: cute.Tensor,
        sK: cute.Tensor,
        sQI: cute.Tensor,
        sQIt: cute.Tensor,
        sQIt_hi: cute.Tensor,
        sKI: cute.Tensor,
        sKIt: cute.Tensor,
        sdS: cute.Tensor,
        tdS: cute.Tensor,
        tTeacher: cute.Tensor,
        tStudent: cute.Tensor,
        tdQI: cute.Tensor,
        tdKI: cute.Tensor,
        pipeline_Q,
        pipeline_K,
        pipeline_QI,
        pipeline_KI,
        pipeline_teacher,
        pipeline_student,
        pipeline_dS,
        pipeline_dQI,
        pipeline_dKI,
        consumer_state_Q,
        consumer_state_K,
        consumer_state_QI,
        consumer_state_KI,
        release_state_KI,
        producer_state_teacher,
        producer_state_student,
        consumer_state_dS,
        producer_state_dQI,
        producer_state_dKI,
        num_rounds: Int32,
    ):
        tTrK = tiled_mma_teacher.make_fragment_A(sK)
        tTrQ = tiled_mma_teacher.make_fragment_B(sQ)
        tSrKI = tiled_mma_student.make_fragment_A(sKI)
        tSrQI = tiled_mma_student.make_fragment_B(sQI)
        tdQIrKI = tiled_mma_dqi.make_fragment_A(sKIt)
        tdQIrdS = tiled_mma_dqi.make_fragment_B(sdS)
        tdKIrdS = tiled_mma_dki.make_fragment_A(tdS)
        tdKIrQI_lo = tiled_mma_dki.make_fragment_B(sQIt)
        tdKIrQI_hi = tiled_mma_dki.make_fragment_B(sQIt_hi)

        q_release_states = []
        for _ in cutlass.range_constexpr(self.k_chunks):
            pipeline_Q.consumer_wait(consumer_state_Q)
            q_release_states.append(consumer_state_Q.clone())
            consumer_state_Q.advance()
        pipeline_QI.consumer_wait(consumer_state_QI)
        qi_release_state = consumer_state_QI.clone()
        consumer_state_QI.advance()
        # A zero-length topK query has no dQI UMMA and the compute role writes
        # zeros directly. Keep the single-stage dQI pipeline state unchanged
        # so the next non-empty query cannot wait on an unconsumed stage.
        if num_rounds > Int32(0):
            pipeline_dQI.producer_acquire(producer_state_dQI)

        # Run scores one iteration ahead of their gradient GEMMs. This lets
        # score UMMA overlap the previous round's probability/SFU work.
        for step in cutlass.range(num_rounds + Int32(1), unroll=1):
            if step < num_rounds:
                pipeline_teacher.producer_acquire(producer_state_teacher)
                tTeacher_cur = tTeacher[
                    (None, None, None, producer_state_teacher.index)
                ]
                for k_chunk in cutlass.range_constexpr(self.k_chunks):
                    pipeline_K.consumer_wait(consumer_state_K)
                    k_release_state = consumer_state_K.clone()
                    gemm_ptx_w_idx(
                        tiled_mma_teacher,
                        tTeacher_cur,
                        tTrK,
                        tTrQ,
                        sA=sK,
                        sB=sQ,
                        A_idx=consumer_state_K.index,
                        B_idx=q_release_states[k_chunk].index,
                        zero_init=k_chunk == 0,
                        cta_group=1,
                    )
                    pipeline_K.consumer_release(k_release_state)
                    consumer_state_K.advance()
                cute.arch.fence_view_async_tmem_store()
                pipeline_teacher.producer_commit(producer_state_teacher)
                producer_state_teacher.advance()

                pipeline_KI.consumer_wait(consumer_state_KI)
                pipeline_student.producer_acquire(producer_state_student)
                tStudent_cur = tStudent[
                    (None, None, None, producer_state_student.index)
                ]
                gemm_ptx_w_idx(
                    tiled_mma_student,
                    tStudent_cur,
                    tSrKI,
                    tSrQI,
                    sA=sKI,
                    sB=sQI,
                    A_idx=consumer_state_KI.index,
                    B_idx=qi_release_state.index,
                    zero_init=True,
                    cta_group=1,
                )
                cute.arch.fence_view_async_tmem_store()
                pipeline_student.producer_commit(producer_state_student)
                producer_state_student.advance()
                consumer_state_KI.advance()

                if step == num_rounds - Int32(1):
                    # Teacher Q is dead after the last score UMMA, so release
                    # its TMA stages while gradient UMMAs are still running.
                    for release_state in q_release_states:
                        pipeline_Q.consumer_release(release_state)
            elif num_rounds == Int32(0):
                for release_state in q_release_states:
                    pipeline_Q.consumer_release(release_state)

            if step > Int32(0):
                grad_round = step - Int32(1)
                pipeline_dS.consumer_wait(consumer_state_dS)
                ds_release_state = consumer_state_dS.clone()

                pipeline_dKI.producer_acquire(producer_state_dKI)
                tdKI_cur = tdKI[(None, None, None, producer_state_dKI.index)]
                gemm_ptx_w_idx(
                    tiled_mma_dki,
                    tdKI_cur,
                    tdKIrdS,
                    tdKIrQI_lo,
                    sA=None,
                    sB=sQIt,
                    A_idx=consumer_state_dS.index,
                    B_idx=Int32(0),
                    zero_init=True,
                    tA_addr=(
                        self.tmem_ds_offset
                        + consumer_state_dS.index * Int32(self.index_heads // 2)
                    ),
                    cta_group=1,
                )
                cute.arch.fence_view_async_tmem_store()
                pipeline_dKI.producer_commit(producer_state_dKI)
                producer_state_dKI.advance()

                gemm_ptx_w_idx(
                    tiled_mma_dqi,
                    tdQI,
                    tdQIrKI,
                    tdQIrdS,
                    sA=sKIt,
                    sB=sdS,
                    A_idx=release_state_KI.index,
                    B_idx=consumer_state_dS.index,
                    zero_init=grad_round == Int32(0),
                    cta_group=1,
                )
                pipeline_KI.consumer_release(release_state_KI.clone())
                release_state_KI.advance()

                pipeline_dKI.producer_acquire(producer_state_dKI)
                tdKI_cur = tdKI[(None, None, None, producer_state_dKI.index)]
                gemm_ptx_w_idx(
                    tiled_mma_dki,
                    tdKI_cur,
                    tdKIrdS,
                    tdKIrQI_hi,
                    sA=None,
                    sB=sQIt_hi,
                    A_idx=consumer_state_dS.index,
                    B_idx=Int32(0),
                    zero_init=True,
                    tA_addr=(
                        self.tmem_ds_offset
                        + consumer_state_dS.index * Int32(self.index_heads // 2)
                    ),
                    cta_group=1,
                )
                cute.arch.fence_view_async_tmem_store()
                pipeline_dKI.producer_commit(producer_state_dKI)
                producer_state_dKI.advance()

                pipeline_dS.consumer_release(ds_release_state)
                consumer_state_dS.advance()

        if num_rounds > Int32(0):
            cute.arch.fence_view_async_tmem_store()
            pipeline_dQI.producer_commit(producer_state_dQI)
            producer_state_dQI.advance()
        pipeline_QI.consumer_release(qi_release_state)
        return (
            consumer_state_Q,
            consumer_state_K,
            consumer_state_QI,
            consumer_state_KI,
            release_state_KI,
            producer_state_teacher,
            producer_state_student,
            consumer_state_dS,
            producer_state_dQI,
            producer_state_dKI,
        )

    @cute.jit
    def _mask_ds_rows(
        self,
        tTR_rdS: cute.Tensor,
        key_in_block: Int32,
        valid_rows: Int32,
        mask_rows: cutlass.Constexpr[bool],
    ) -> None:
        if const_expr(mask_rows):
            row_is_valid = key_in_block < valid_rows
            zero = Float32(0.0).to(self.dtype)
            for i in cutlass.range_constexpr(cute.size(tTR_rdS)):
                tTR_rdS[i] = tTR_rdS[i] if row_is_valid else zero

    @cute.jit
    def _compute_work(
        self,
        tiled_mma_student: cute.TiledMma,
        tiled_mma_teacher_chunk: cute.TiledMma,
        tiled_mma_student_chunk: cute.TiledMma,
        tStudent: cute.Tensor,
        tmem_ptr: cute.Pointer,
        sdS: cute.Tensor,
        sLSE: cute.Tensor,
        sLSEI: cute.Tensor,
        sValidRows: cute.Tensor,
        pipeline_teacher,
        pipeline_student,
        pipeline_dS,
        consumer_state_teacher,
        consumer_state_student,
        producer_state_dS,
        sm_scale_log2: Float32,
        sm_scale_i_log2: Float32,
        topk_len: Int32,
        num_rounds: Int32,
    ):
        tidx = cute.arch.thread_idx()[0] - Int32(
            self.compute_warp_ids[0] * cute.arch.WARP_SIZE
        )
        wg_idx = tidx // Int32(128)
        dp_idx = tidx - wg_idx * Int32(128)

        thr_teacher_chunk = tiled_mma_teacher_chunk.get_slice(0)
        teacher_shape = thr_teacher_chunk.partition_shape_C((self.tile_k, 8))
        tTeacherChunk = thr_teacher_chunk.make_fragment_C(teacher_shape)
        tTeacherChunk = cute.make_tensor(
            tmem_ptr + self.tmem_teacher_offset + wg_idx * Int32(64),
            tTeacherChunk.layout,
        )
        cTeacher = cute.make_identity_tensor((self.tile_k, 8))
        tTcTeacher = thr_teacher_chunk.partition_C(cTeacher)

        thr_student_chunk = tiled_mma_student_chunk.get_slice(0)
        student_shape = thr_student_chunk.partition_shape_C((self.tile_k, 8))
        tStudentChunk = thr_student_chunk.make_fragment_C(student_shape)
        tStudentChunk = cute.make_tensor(
            tmem_ptr + self.tmem_student_offset + wg_idx * Int32(8),
            tStudentChunk.layout,
        )
        cStudent = cute.make_identity_tensor((self.tile_k, 4))
        tScStudent = thr_student_chunk.partition_C(cStudent)

        tStudent_base = tStudent[(None, None, None, 0)]
        tDsPacked = cute.composition(
            tStudent_base,
            (
                cute.make_layout((self.tile_k, self.index_heads // 2)),
                1,
                1,
            ),
        )
        tDsPacked = cute.make_tensor(
            tmem_ptr + self.tmem_ds_offset,
            tDsPacked.layout,
        )
        thr_student = tiled_mma_student.get_slice(0)
        cStudentFull = cute.make_identity_tensor((self.tile_k, self.index_heads))
        tScStudentFull = thr_student.partition_C(cStudentFull)
        cDsPacked = cute.composition(
            tScStudentFull,
            (
                cute.make_layout((self.tile_k, self.index_heads // 2)),
                1,
                1,
            ),
        )
        sdS_logical = cute.composition(
            sdS,
            cute.make_ordered_layout(
                (self.index_heads, self.tile_k, self.ds_stage), order=(0, 1, 2)
            ),
        )
        local_begin = max(topk_len - Int32(self.local_blocks), Int32(0))

        for round_idx in cutlass.range(num_rounds, unroll=1):
            pipeline_teacher.consumer_wait(consumer_state_teacher)
            teacher_release_state = consumer_state_teacher.clone()
            pipeline_student.consumer_wait(consumer_state_student)
            student_release_state = consumer_state_student.clone()
            pipeline_dS.producer_acquire(producer_state_dS)

            for micro_chunk in cutlass.range(Int32(2), unroll=1):
                tTeacher_stage = cute.make_tensor(
                    tTeacherChunk.iterator
                    + consumer_state_teacher.index * Int32(self.teacher_heads)
                    + micro_chunk * Int32(32),
                    tTeacherChunk.layout,
                )
                tStudent_cur = cute.make_tensor(
                    tStudentChunk.iterator
                    + consumer_state_student.index * Int32(self.index_heads)
                    + micro_chunk * Int32(4),
                    tStudentChunk.layout,
                )
                teacher_load_atom = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition.x8), Float32
                )
                teacher_tiled_copy = tcgen05.make_tmem_copy(
                    teacher_load_atom, tTeacherChunk
                )
                teacher_thr_copy = teacher_tiled_copy.get_slice(dp_idx)
                tTR_cTeacher = teacher_thr_copy.partition_D(tTcTeacher)
                student_load_atom = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition.x4), Float32
                )
                student_tiled_copy = tcgen05.make_tmem_copy(
                    student_load_atom, tStudentChunk
                )
                student_thr_copy = student_tiled_copy.get_slice(dp_idx)
                tTR_cStudent = student_thr_copy.partition_D(tScStudent)
                ds_store_atom = cute.make_copy_atom(
                    tcgen05.St32x32bOp(tcgen05.Repetition.x2), Float32
                )
                ds_tiled_store = copy_utils.make_tmem_copy(ds_store_atom, 4)
                tTR_tStudent = student_thr_copy.partition_S(tStudent_cur)
                tTR_rStudent = cute.make_rmem_tensor(tTR_cStudent.shape, Float32)
                cute.copy(student_tiled_copy, tTR_tStudent, tTR_rStudent)
                cute.arch.fence_view_async_tmem_load()

                key_idx = cute.get(tTR_cStudent[0], mode=[0])
                block_local = key_idx // Int32(self.block_size)
                key_in_block = key_idx - block_local * Int32(self.block_size)
                meta_slot = round_idx * Int32(self.blocks_per_round) + block_local
                tTR_rdS = cute.make_rmem_tensor(tTR_cStudent.shape, self.dtype)
                for subgroup in cutlass.range_constexpr(4):
                    tTeacher_group = cute.make_tensor(
                        tTeacher_stage.iterator + Int32(subgroup * 8),
                        tTeacherChunk.layout,
                    )
                    tTR_tTeacher = teacher_thr_copy.partition_S(tTeacher_group)
                    tTR_rTeacher = cute.make_rmem_tensor(tTR_cTeacher.shape, Float32)
                    cute.copy(teacher_tiled_copy, tTR_tTeacher, tTR_rTeacher)
                    cute.arch.fence_view_async_tmem_load()
                    p_teacher_even = Float32(0.0)
                    p_teacher_odd = Float32(0.0)
                    for h_pair in cutlass.range_constexpr(
                        self.teacher_heads_per_index // 2
                    ):
                        teacher_head_even = (
                            wg_idx * Int32(64)
                            + micro_chunk * Int32(32)
                            + Int32(
                                subgroup * self.teacher_heads_per_index + 2 * h_pair
                            )
                        )
                        teacher_head_odd = teacher_head_even + Int32(1)
                        p_teacher_even += cute.math.exp2(
                            tTR_rTeacher[2 * h_pair] * sm_scale_log2
                            - sLSE[teacher_head_even],
                            fastmath=True,
                        )
                        p_teacher_odd += cute.math.exp2(
                            tTR_rTeacher[2 * h_pair + 1] * sm_scale_log2
                            - sLSE[teacher_head_odd],
                            fastmath=True,
                        )
                    p_teacher = p_teacher_even + p_teacher_odd
                    index_head = (
                        wg_idx * Int32(8) + micro_chunk * Int32(4) + Int32(subgroup)
                    )
                    p_student = cute.math.exp2(
                        tTR_rStudent[subgroup] * sm_scale_i_log2 - sLSEI[index_head],
                        fastmath=True,
                    )
                    ds = p_student - p_teacher * Float32(
                        1.0 / self.teacher_heads_per_index
                    )
                    tTR_rdS[subgroup] = ds.to(self.dtype)
                    # Publish the branch-free remote value on the hot path.
                    sdS_logical[index_head, key_idx, producer_state_dS.index] = tTR_rdS[
                        subgroup
                    ]

                if meta_slot >= local_begin:
                    self._mask_ds_rows(
                        tTR_rdS,
                        key_in_block,
                        sValidRows[meta_slot],
                        True,
                    )
                    for subgroup in cutlass.range_constexpr(4):
                        index_head = (
                            wg_idx * Int32(8) + micro_chunk * Int32(4) + Int32(subgroup)
                        )
                        sdS_logical[
                            index_head,
                            key_idx,
                            producer_state_dS.index,
                        ] = tTR_rdS[subgroup]

                virtual_store_tidx = (wg_idx * Int32(2) + micro_chunk) * Int32(
                    128
                ) + dp_idx
                ds_thr_store = ds_tiled_store.get_slice(virtual_store_tidx)
                tRS_cDs = ds_thr_store.partition_S(cDsPacked)
                tDs_cur = cute.make_tensor(
                    tDsPacked.iterator + producer_state_dS.index * Int32(8),
                    tDsPacked.layout,
                )
                tRT_tDs = ds_thr_store.partition_D(tDs_cur)
                tTR_rdS_packed = cute.recast_tensor(tTR_rdS, Float32)
                tTR_rdS_r2t = cute.make_tensor(tTR_rdS_packed.iterator, tRS_cDs.shape)
                cute.copy(ds_tiled_store, tTR_rdS_r2t, tRT_tDs)

            cute.arch.fence_view_async_tmem_store()
            cute.arch.fence_view_async_shared()
            self.compute_sync_barrier.arrive_and_wait()
            with cute.arch.elect_one():
                pipeline_teacher.consumer_release(teacher_release_state)
                pipeline_student.consumer_release(student_release_state)
                pipeline_dS.producer_commit(producer_state_dS)
            consumer_state_teacher.advance()
            consumer_state_student.advance()
            producer_state_dS.advance()

        return (
            consumer_state_teacher,
            consumer_state_student,
            producer_state_dS,
        )

    @cute.jit
    def _atomic_add_dki_block(
        self,
        tdKIrDKI: cute.Tensor,
        mDKI: cute.Tensor,
        global_row_base: Int32,
        head_idx: Int32,
        dim_half: Int32,
        lane_in_warp: Int32,
        valid_rows: Int32,
        block_in_warp: cutlass.Constexpr[int],
        mask_rows: cutlass.Constexpr[bool],
    ) -> None:
        memspace = mDKI.iterator.memspace
        lane_in_group = lane_in_warp % Int32(4)
        lane_quad = (lane_in_warp // Int32(4)) % Int32(4)
        low_half = lane_in_warp < Int32(16)
        half_warp = lane_in_warp // Int32(16)
        dim_group = half_warp * Int32(16)
        opposite_dim_group = Int32(16) - dim_group

        for row_phase in cutlass.range_constexpr(2):
            register_row = 2 * row_phase
            for row_pair in cutlass.range_constexpr(2):
                row_in_block = lane_quad + Int32(4 * row_pair + 8 * row_phase)
                global_row = global_row_base + row_in_block
                output_dim_group = (
                    dim_group if const_expr(row_pair == 0) else opposite_dim_group
                )
                for dim_chunk in cutlass.range_constexpr(2):
                    register_base = block_in_warp * 16 + dim_chunk * 32 + register_row
                    even_0 = tdKIrDKI[register_base]
                    even_1 = tdKIrDKI[register_base + 1]
                    even_2 = tdKIrDKI[register_base + 4]
                    even_3 = tdKIrDKI[register_base + 5]
                    odd_0 = tdKIrDKI[register_base + 8]
                    odd_1 = tdKIrDKI[register_base + 9]
                    odd_2 = tdKIrDKI[register_base + 12]
                    odd_3 = tdKIrDKI[register_base + 13]
                    if const_expr(row_pair == 0):
                        value_0 = even_0 if low_half else odd_0
                        value_1 = even_1 if low_half else odd_1
                        value_2 = even_2 if low_half else odd_2
                        value_3 = even_3 if low_half else odd_3
                    else:
                        value_0 = odd_0 if low_half else even_0
                        value_1 = odd_1 if low_half else even_1
                        value_2 = odd_2 if low_half else even_2
                        value_3 = odd_3 if low_half else even_3
                    fake_dim = (
                        dim_half * Int32(self.index_dim // 2)
                        + output_dim_group
                        + lane_in_group * Int32(4)
                        + Int32(dim_chunk * 32)
                    )
                    element_offset = Int64(
                        mDKI.layout((global_row, head_idx, fake_dim))
                    )
                    ptr = cute.make_ptr(
                        Float32,
                        mDKI.iterator.toint() + element_offset * Int64(4),
                        mem_space=memspace,
                        assumed_align=16,
                    )
                    if const_expr(mask_rows):
                        _atomic_add_fp32x4_if(
                            Int32(row_in_block < valid_rows),
                            value_0,
                            value_1,
                            value_2,
                            value_3,
                            ptr,
                        )
                    else:
                        copy_utils.atomic_add_fp32x4(
                            value_0,
                            value_1,
                            value_2,
                            value_3,
                            ptr,
                        )
                        _pace_remote_atomic_issue()

    @cute.jit
    def _reduce_dki_work(
        self,
        tiled_mma_dki: cute.TiledMma,
        tdKI: cute.Tensor,
        sTopK: cute.Tensor,
        sValidRows: cute.Tensor,
        mDKI: cute.Tensor,
        mWriterRank: Optional[cute.Tensor],
        mDkiSemaphore: Optional[cute.Tensor],
        pipeline_dKI,
        consumer_state_dKI,
        head_idx: Int32,
        global_q: Int32,
        offset_k: Int32,
        topk_len: Int32,
        num_rounds: Int32,
    ):
        tidx = cute.arch.thread_idx()[0]
        warp_idx = tidx // Int32(cute.arch.WARP_SIZE)
        thr_mma_dki = tiled_mma_dki.get_slice(0)
        cdKI = cute.make_identity_tensor(self.dki_tiler[:2])
        tdKIcdKI = thr_mma_dki.partition_C(cdKI)
        lane_in_warp = tidx - warp_idx * Int32(cute.arch.WARP_SIZE)
        local_begin = max(topk_len - Int32(self.local_blocks), Int32(0))

        for half_iter in cutlass.range(num_rounds * Int32(2), unroll=1):
            round_idx = half_iter // Int32(2)
            dim_half = half_iter % Int32(2)
            pipeline_dKI.consumer_wait(consumer_state_dKI)
            tdKI_cur = tdKI[(None, None, None, consumer_state_dKI.index)]
            tmem_load_atom = cute.make_copy_atom(
                tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(4)), Float32
            )
            tiled_t2r = tcgen05.make_tmem_copy(tmem_load_atom, tdKI_cur)
            thr_t2r = tiled_t2r.get_slice(tidx)
            tdKIcdKI_t2r = thr_t2r.partition_D(tdKIcdKI)
            tdKIrDKI = cute.make_fragment_like(tdKIcdKI_t2r, Float32)
            tdKItdKI_t2r = thr_t2r.partition_S(tdKI_cur)
            cute.copy(tiled_t2r, tdKItdKI_t2r, tdKIrDKI)
            cute.arch.fence_view_async_tmem_load()
            cute.arch.sync_warp()
            if lane_in_warp == Int32(0):
                pipeline_dKI.consumer_release(consumer_state_dKI)
            consumer_state_dKI.advance()

            # Exchange odd 16-float groups with lane ^ 16. This makes every
            # warp RED cover four rows by one complete 128-byte cache line.
            for register_group in cutlass.range_constexpr(4):
                register_base = register_group * 16 + 8
                for register_offset in cutlass.range_constexpr(8):
                    register_idx = register_base + register_offset
                    tdKIrDKI[register_idx] = cute.arch.shuffle_sync_bfly(
                        tdKIrDKI[register_idx], offset=16
                    )

            meta_base = round_idx * Int32(self.blocks_per_round) + warp_idx * Int32(2)
            for block_order in cutlass.range_constexpr(2):
                block_in_warp = 1 - block_order
                meta_slot = meta_base + Int32(block_in_warp)
                valid_rows = Int32(0)
                if meta_slot < topk_len:
                    valid_rows = sValidRows[meta_slot]
                has_work = meta_slot < topk_len and valid_rows > Int32(0)
                global_row_base = Int32(0)
                if has_work:
                    global_row_base = offset_k + sTopK[meta_slot] * Int32(
                        self.block_size
                    )

                if const_expr(self.deterministic):
                    if lane_in_warp == Int32(0) and has_work:
                        writer_rank = mWriterRank[head_idx, global_q, meta_slot]
                        lock_ptr = (
                            mDkiSemaphore[global_row_base, None].iterator + dim_half
                        )
                        observed_rank = Int32(-1)
                        while observed_rank != writer_rank:
                            observed_rank = ld_acquire(lock_ptr)
                    cute.arch.sync_warp()

                if has_work and meta_slot < local_begin:
                    self._atomic_add_dki_block(
                        tdKIrDKI,
                        mDKI,
                        global_row_base,
                        head_idx,
                        dim_half,
                        lane_in_warp,
                        Int32(self.block_size),
                        block_in_warp,
                        False,
                    )
                elif has_work:
                    self._atomic_add_dki_block(
                        tdKIrDKI,
                        mDKI,
                        global_row_base,
                        head_idx,
                        dim_half,
                        lane_in_warp,
                        valid_rows,
                        block_in_warp,
                        True,
                    )

                if const_expr(self.deterministic):
                    cute.arch.sync_warp()
                    if lane_in_warp == Int32(0) and has_work:
                        lock_ptr = (
                            mDkiSemaphore[global_row_base, None].iterator + dim_half
                        )
                        red_release(lock_ptr, 1)

        return consumer_state_dKI

    @cute.jit
    def _epilogue_dqi_work(
        self,
        tiled_mma_student_chunk: cute.TiledMma,
        tmem_ptr: cute.Pointer,
        mDQI: cute.Tensor,
        pipeline_dQI,
        consumer_state_dQI,
        global_q: Int32,
        head_idx: Int32,
        grad_scale: Float32,
    ):
        tidx = cute.arch.thread_idx()[0] - Int32(
            self.compute_warp_ids[0] * cute.arch.WARP_SIZE
        )
        wg_idx = tidx // Int32(128)
        dp_idx = tidx - wg_idx * Int32(128)
        thr_chunk = tiled_mma_student_chunk.get_slice(0)
        chunk_shape = thr_chunk.partition_shape_C((self.index_dim, 8))
        tdQIChunk = thr_chunk.make_fragment_C(chunk_shape)
        tdQIChunk = cute.make_tensor(
            tmem_ptr + self.tmem_dqi_offset + wg_idx * Int32(8),
            tdQIChunk.layout,
        )
        load_atom = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition.x8), Float32
        )
        tiled_copy = tcgen05.make_tmem_copy(load_atom, tdQIChunk)
        thr_copy = tiled_copy.get_slice(dp_idx)
        cDQI = cute.make_identity_tensor((self.index_dim, 8))
        tDcDQI = thr_chunk.partition_C(cDQI)
        tTR_tDQI = thr_copy.partition_S(tdQIChunk)
        tTR_cDQI = thr_copy.partition_D(tDcDQI)

        pipeline_dQI.consumer_wait(consumer_state_dQI)
        release_state = consumer_state_dQI.clone()
        tTR_rDQI = cute.make_rmem_tensor(tTR_cDQI.shape, Float32)
        cute.copy(tiled_copy, tTR_tDQI, tTR_rDQI)
        cute.arch.fence_view_async_tmem_load()
        tTR_rDQI.store(tTR_rDQI.load() * grad_scale)
        dim_idx = cute.get(tTR_cDQI[0], mode=[0])
        gDQI = mDQI[global_q, head_idx, None, dim_idx]
        gDQI = cute.zipped_divide(gDQI, (8,))[None, wg_idx]
        tTR_gDQI = cute.composition(gDQI, tTR_rDQI.layout)
        cute.autovec_copy(tTR_rDQI, tTR_gDQI)
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            pipeline_dQI.consumer_release(release_state)
        consumer_state_dQI.advance()
        return consumer_state_dQI

    @cute.jit
    def _store_zero_dqi(
        self,
        mDQI: cute.Tensor,
        global_q: Int32,
        head_idx: Int32,
    ) -> None:
        tidx = cute.arch.thread_idx()[0] - Int32(
            self.compute_warp_ids[0] * cute.arch.WARP_SIZE
        )
        num_threads = len(self.compute_warp_ids) * cute.arch.WARP_SIZE
        tiled_copy_r2g = copy_utils.tiled_copy_2d(
            Float32,
            self.index_dim,
            num_threads,
        )
        thr_copy_r2g = tiled_copy_r2g.get_slice(tidx)
        gDQI = mDQI[global_q, head_idx, None, None]
        tRG_gDQI = thr_copy_r2g.partition_D(gDQI)
        tRG_rDQI = cute.make_rmem_tensor_like(tRG_gDQI[None, 0, None])
        tRG_rDQI.fill(Float32(0.0))
        for index_head_tile in cutlass.range_constexpr(tRG_gDQI.shape[1]):
            cute.copy(
                tiled_copy_r2g,
                tRG_rDQI,
                tRG_gDQI[None, index_head_tile, None],
            )


__all__ = ["SparseKlLossBackwardSm100"]
