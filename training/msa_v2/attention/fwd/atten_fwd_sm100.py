"""TP1 BF16 sparse-attention forward kernel for SM100/SM103.

Implements variable-length GQA-128 with Dqk=256 and Dv=192.
"""

import math
from typing import Callable, Optional, Tuple

import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.tcgen05 as tcgen05
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Uint32
from cutlass.cute.typing import Float32, Int32, Int64
import cuda.bindings.driver as cuda

from msa_v2._common import copy_utils
from msa_v2._common.barrier import named_barrier_sync_unaligned
from msa_v2._common.mask import mask_r2p_lambda, r2p_bitmask_above, r2p_bitmask_below
from msa_v2._common.named_barrier import NamedBarrierFwdSm100
from msa_v2._common.tile_scheduler import (
    SM100_TMEM_CAPACITY_COLUMNS,
    ClcState,
    SchedulingMode,
    SingleTileVarlenScheduler,
    TileSchedulerArguments,
    make_sm100_thread_cooperative_group as make_thread_cooperative_group,
)
from msa_v2._common.utils import (
    exclude_local_block,
    fadd_reduce,
    fmax,
    fmax_reduce,
    lse_from_stats,
)


class SparseAttentionForwardSm100:
    def __init__(
        self,
        head_dim: int,
        head_dim_v: Optional[int] = None,
        qhead_per_kvhead: int = 1,
        n_block_size: int = 128,
        sparse_block_size: int = 128,
        use_clc_scheduler: bool = False,
        use_causal_lpt: bool = False,
        use_tmem_load_reduce: bool = False,
    ):
        head_dim_v = 192 if head_dim_v is None else head_dim_v
        assert head_dim == 256 and head_dim_v == 192, (
            "SM100 dedicated kernel requires head_dim=256 and head_dim_v=192"
        )
        assert n_block_size == 128, "SM100 pro forward requires tile_n=128"
        assert sparse_block_size in (16, 32, 64, 128), (
            "SM100 pro forward supports sparse kv block in {16, 32, 64, 128}"
        )
        assert n_block_size % sparse_block_size == 0, (
            "sparse kv block must divide physical tile_n"
        )
        qk_acc_dtype = cutlass.Float32
        pv_acc_dtype = cutlass.Float32
        mma_tiler = (128, n_block_size, head_dim)
        self.qk_acc_dtype = qk_acc_dtype
        self.pv_acc_dtype = pv_acc_dtype
        assert qhead_per_kvhead == 128, (
            "SM100 sparse forward kernel requires qhead_per_kvhead=128"
        )
        self.qhead_per_kvhead = qhead_per_kvhead
        self.n_block_size = n_block_size
        self.sparse_block_size = sparse_block_size
        self.enable_clc_scheduler = use_clc_scheduler
        self.enable_causal_lpt = use_causal_lpt
        self.use_tmem_load_reduce = use_tmem_load_reduce
        self.sparse_blocks_per_tile = n_block_size // sparse_block_size
        # Sparse gather packs multiple logical q2k entries into one physical
        # N=128 MMA tile. Each entry owns sparse_block_size columns.
        self.gather_block_size = sparse_block_size
        self.gather_blocks_per_tile = n_block_size // self.gather_block_size
        # Keep the public/topK sparse block size separate from the TMA copy
        # granularity. kv_blk=128 is still one q2k entry, but two 64-token TMA
        # segments let both load warps participate without changing semantics.
        self.tma_sparse_block_size = min(sparse_block_size, 64)
        self.tma_blocks_per_sparse_block = (
            sparse_block_size // self.tma_sparse_block_size
        )
        self.tma_blocks_per_tile = n_block_size // self.tma_sparse_block_size
        self.k_tile = 128
        self.head_dim = head_dim
        self.head_dim_v = head_dim_v
        assert mma_tiler[0] == 128, "Only tile_m=128 is supported"
        assert mma_tiler[2] == 256, "Only head_dim=256 is supported"
        self.cta_tiler = (
            mma_tiler[0],
            mma_tiler[1],
            mma_tiler[2],
        )
        self.mma_tiler_qk = (
            mma_tiler[0],
            mma_tiler[1],
            self.k_tile,
        )
        self.mma_tiler_pv = (mma_tiler[0], head_dim_v, mma_tiler[1])
        self.block_tiler_pv = self.mma_tiler_pv
        self.iterations_qk = self.cta_tiler[2] // self.mma_tiler_qk[2]
        self.iterations_pv = 1
        self.v_smem_major_elems = 64 if head_dim_v % 64 == 0 else 32
        self.cluster_shape_mn = (1, 1)
        self.tmem_warp_shape_mn = (4, 1)
        self.v_major_mode = cute.nvgpu.OperandMajorMode.MN
        self.softmax_warp_ids = (0, 1, 2, 3)
        self.correction_warp_ids = (4, 5, 6, 7)
        if sparse_block_size == 16:
            # kv16 requires four producer warps so each warp owns exactly two
            # sparse segments in the cached metadata path.
            self.load_warp_ids = (8, 9, 10, 11)
            self.mma_warp_id = 12
            self.empty_warp_id = (13, 14, 15)
        else:
            self.mma_warp_id = 8
            self.load_warp_ids = (9, 10)
            self.empty_warp_id = (11,)
        self.load_warp_id = self.load_warp_ids[0]
        self.clc_scheduler_warp_id = self.empty_warp_id[-1]
        self.sched_stages = 1
        self.tmem_alloc_cols = SM100_TMEM_CAPACITY_COLUMNS

        self.threads_per_warp = 32
        self.threads_per_cta = self.threads_per_warp * len(
            (
                *self.softmax_warp_ids,  # this is to get a round num threads
                *self.correction_warp_ids,
                self.mma_warp_id,
                *self.load_warp_ids,
                *self.empty_warp_id,
            )
        )

        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierFwdSm100.TmemPtr),
            num_threads=self.threads_per_warp
            * (1 + len(self.softmax_warp_ids) + len(self.correction_warp_ids)),
        )

        self.tmem_s_offset = 0
        self.tmem_o_offset = 256

        self.num_regs_softmax = 240
        self.num_regs_correction = 128
        self.num_regs_other = 72

        self.sparse_mask_chunks = n_block_size // 32

    def _setup_attributes(self):
        self.use_kv16_topk_prefetch = (
            self.sparse_block_size == 16 and self.topk_capacity == 128
        )
        if self.use_clc_scheduler and not self.use_kv16_topk_prefetch:
            raise RuntimeError(
                "CLC forward requires the register-prefetched sparse KV path"
            )
        self.q_stage = self.iterations_qk
        # Each selected KV row is loaded from global memory once. In SMEM a
        # 128-token tile is stored as 64-column chunks of 128-byte rows; the
        # K-major QK operand and the MN-major PV operand use the same SW128
        # byte placement, so PV reads V directly from the K chunks.
        # - K head ring: columns [0, head_dim - head_dim_v), QK only, released
        #   after the first QK k-tile.
        # - KV ring: columns [head_dim - head_dim_v, head_dim), read by QK as
        #   K and by PV as V. Three tiles let tile i+1 load while PV still
        #   reads tile i-1; the last tile of a work item also stages O for its
        #   TMA store before it is released.
        self.k_head_dim = self.head_dim - self.head_dim_v
        assert self.k_head_dim == 64, "K head ring holds one 64-column chunk"
        # 64-column chunks per KV-ring stage (columns [64, 256)).
        self.kv_chunks = self.head_dim_v // self.k_head_dim
        self.k_head_stage = 1
        self.v_stage = 3
        self.qk_acc_stage = 2
        self.mma_corr_stage = 1
        self.max_sparse_steps = (
            self.topk_capacity + self.gather_blocks_per_tile - 1
        ) // self.gather_blocks_per_tile
        # Version complete work rings by the maximum load-to-softmax lead.
        # This keeps persistent roles asynchronous without reusing metadata
        # that a prior softmax work can still be reading.
        self.sparse_metadata_work_stages = (
            max(self.qk_acc_stage + self.k_head_stage, self.v_stage) + 1
        )
        self.sparse_mask_meta_stages = self.max_sparse_steps * (
            self.sparse_metadata_work_stages if self.use_clc_scheduler else 1
        )
        self.sparse_kv_meta_stages = self.max_sparse_steps

    @cute.jit
    def _get_k_start_and_seqlen(
        self,
        mCuSeqlensK: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        batch_idx: Int32,
    ) -> Tuple[Int32, Int32]:
        k_start_idx = (
            batch_idx
            if cutlass.const_expr(mFragmentIndices is None)
            else mFragmentIndices[batch_idx]
        )
        k_start = mCuSeqlensK[k_start_idx]
        return k_start, mCuSeqlensK[batch_idx + Int32(1)] - k_start

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mKV: cute.Tensor,
        mQ2KIndices: cute.Tensor,
        mTopkLength: cute.Tensor,
        mO: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        mNonlocalLSE: Optional[cute.Tensor],
        softmax_scale: Float32,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor] = None,
        stream: cuda.CUstream = None,
    ):
        q_tensor, k_tensor, o_tensor = mQ, mKV, mO
        lse_tensor = mLSE
        cum_seqlen_q = mCuSeqlensQ
        cum_seqlen_k = mCuSeqlensK

        q_rank = len(mQ.shape)
        k_rank = len(mKV.shape)
        if cutlass.const_expr(q_rank == 3):
            d = mQ.shape[2]
        else:
            raise RuntimeError(
                f"SM100 hd256 forward varlen expects q rank 3, got rank {q_rank}"
            )

        if cutlass.const_expr(k_rank == 3):
            h_k = mKV.shape[1]
        else:
            raise RuntimeError(f"pro flat KV expects kv rank 3, got rank {k_rank}")
        b = mCuSeqlensQ.shape[0] - 1

        scale_softmax = softmax_scale
        scale_softmax_log2 = softmax_scale * math.log2(math.exp(1.0))
        scale_output = 1.0
        h_r = self.qhead_per_kvhead
        # Host wrapper validates Hq == Hkv * 128; Hkv is dynamic in fake tensors.
        d64 = cute.assume(Int64(d), divby=128)
        d_v = mO.shape[2]
        d_v64 = cute.assume(Int64(d_v), divby=16)
        h_r64 = Int64(h_r)
        h_k64 = Int64(h_k)
        s_q_total = q_tensor.shape[0]
        s_k_total = k_tensor.shape[0]

        # Q is [total_q, Hkv * 128, 256].  Reinterpret it as
        # (q_head_in_group, d, ((global_q, h_k), b)) so the MMA M dimension is
        # the 128 Q heads belonging to one KV head and one query token.
        q_layout = cute.make_layout(
            (h_r, d, ((s_q_total, h_k), b)),
            stride=(d64, 1, ((d64 * h_r64 * h_k64, d64 * h_r64), 0)),
        )
        q = cute.make_tensor(q_tensor.iterator, q_layout)
        # Flat shared-KV input contract: [total_k, Hkv, D]. K uses the full
        # 256-wide QK dimension, while V uses the suffix head_dim_v columns.
        k_layout = cute.make_layout(
            (s_k_total, d, (h_k, b)),
            stride=(d64 * h_k64, 1, (d64, 0)),
        )
        k = cute.make_tensor(k_tensor.iterator, k_layout)
        v_dim_offset = self.head_dim - self.head_dim_v
        v_iterator = k_tensor.iterator + Int64(v_dim_offset)
        v_layout = cute.make_layout(
            (self.head_dim_v, s_k_total, (h_k, b)),
            stride=(1, d64 * h_k64, (d64, 0)),
        )
        v = cute.make_tensor(v_iterator, v_layout)
        # O has the same logical heads as Q, but the V/O dimension may be
        # smaller than the QK storage dimension.
        o_layout = cute.make_layout(
            (h_r, d_v, ((s_q_total, h_k), b)),
            stride=(d_v64, 1, ((d_v64 * h_r64 * h_k64, d_v64 * h_r64), 0)),
        )
        o = cute.make_tensor(o_tensor.iterator, o_layout)
        o_tma_layout = cute.make_layout(
            ((h_r, s_q_total), d_v, h_k),
            stride=((d_v64, d_v64 * h_r64 * h_k64), 1, d_v64 * h_r64),
        )
        o_tma = cute.make_tensor(o_tensor.iterator, o_tma_layout)
        if cutlass.const_expr(lse_tensor is not None):
            lse_layout = cute.make_layout(
                (h_r, ((s_q_total, h_k), b)),
                stride=(1, ((h_r64 * h_k64, h_r64), 0)),
            )
            lse = cute.make_tensor(lse_tensor.iterator, lse_layout)
        else:
            lse = None
        nonlocal_lse = None
        if cutlass.const_expr(mNonlocalLSE is not None):
            if cutlass.const_expr(lse_tensor is None):
                raise RuntimeError("nonlocal LSE requires the full LSE output")
            nonlocal_lse = cute.make_tensor(mNonlocalLSE.iterator, lse_layout)
        self.has_nonlocal_lse = mNonlocalLSE is not None

        # setup static attributes before smem/grid/tma computation
        self.q_dtype = q.element_type
        self.k_dtype = k.element_type
        self.v_dtype = v.element_type
        self.o_dtype = o.element_type
        self.topk_capacity = mQ2KIndices.shape[2]
        target_scheduler_config = (
            self.sparse_block_size == 16 and self.topk_capacity == 128
        )
        self.use_clc_scheduler = (
            self.enable_clc_scheduler and target_scheduler_config
        )
        self.use_causal_lpt = self.enable_causal_lpt and target_scheduler_config
        self.scheduling_mode = (
            SchedulingMode.CLC
            if self.use_clc_scheduler
            else SchedulingMode.STATIC
        )
        if cutlass.const_expr(d != self.head_dim):
            raise RuntimeError("SM100 pro forward requires QK head_dim=256")
        if cutlass.const_expr(d_v != self.head_dim_v):
            raise RuntimeError(
                "SM100 pro forward O head_dim_v does not match kernel config"
            )
        self.tile_p_like_fp32 = (
            self.mma_tiler_qk[1] // Float32.width * self.q_dtype.width
        )
        tile_sched_args = TileSchedulerArguments(
            Int32(1),
            Int32(h_k),
            Int32(b),
            Int32(1),
            Int32(s_k_total),
            Int32(d),
            Int32(d_v),
            total_q=Int32(s_q_total),
            tile_shape_mn=self.cta_tiler[:2],
            mCuSeqlensQ=cum_seqlen_q,
            qhead_per_kvhead_packgqa=self.qhead_per_kvhead,
            element_size=self.k_dtype.width // 8,
            is_persistent=self.use_clc_scheduler,
            lpt=self.use_causal_lpt,
            cluster_shape_mn=self.cluster_shape_mn,
            use_global_q_direct=True,
            clc_sync_after_work=False,
        )
        self.tile_sched_params = SingleTileVarlenScheduler.to_underlying_arguments(
            tile_sched_args, scheduling_mode=self.scheduling_mode
        )
        grid = SingleTileVarlenScheduler.get_grid_shape(self.tile_sched_params)

        self.q_major_mode = utils.LayoutEnum.from_tensor(q).mma_major_mode()
        self.k_major_mode = utils.LayoutEnum.from_tensor(k).mma_major_mode()
        self.o_layout = utils.LayoutEnum.from_tensor(o)

        if cutlass.const_expr(self.q_major_mode != cute.nvgpu.OperandMajorMode.K):
            raise RuntimeError("The layout of q is not supported")
        if cutlass.const_expr(self.k_major_mode != cute.nvgpu.OperandMajorMode.K):
            raise RuntimeError("The layout of k is not supported")
        # check type consistency
        if cutlass.const_expr(self.q_dtype != self.k_dtype):
            raise TypeError(f"Type mismatch: {self.q_dtype} != {self.k_dtype}")
        if cutlass.const_expr(self.q_dtype != self.v_dtype):
            raise TypeError(f"Type mismatch: {self.q_dtype} != {self.v_dtype}")
        self._setup_attributes()

        cta_group = tcgen05.CtaGroup.ONE
        q_source = tcgen05.OperandSource.SMEM
        # the intermediate tensor p is from tmem & k-major
        p_source = tcgen05.OperandSource.TMEM
        p_major_mode = cute.nvgpu.OperandMajorMode.K
        tiled_mma_qk = sm100_utils.make_trivial_tiled_mma(
            self.q_dtype,
            self.k_dtype,
            self.q_major_mode,
            self.k_major_mode,
            self.qk_acc_dtype,
            cta_group,
            self.mma_tiler_qk[:2],
            q_source,
        )
        tiled_mma_pv = sm100_utils.make_trivial_tiled_mma(
            self.q_dtype,
            self.v_dtype,
            p_major_mode,
            self.v_major_mode,
            self.pv_acc_dtype,
            cta_group,
            self.mma_tiler_pv[:2],
            p_source,
        )

        self.cluster_shape_mnk = (*self.cluster_shape_mn, 1)
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (tiled_mma_qk.thr_id.shape,),
        )

        self.epi_tile = self.block_tiler_pv[:2]
        self.o_tma_tile = (self.block_tiler_pv[0], self.head_dim_v)

        sQ_layout = sm100_utils.make_smem_layout_a(
            tiled_mma_qk,
            self.mma_tiler_qk,
            self.q_dtype,
            self.q_stage,
        )
        # QK B operand view of one 64-column chunk of a 128-token tile: four
        # MMA k-blocks, 128-byte token rows, SW128. One chunk is 16 KB.
        sK_chunk_layout = sm100_utils.make_smem_layout_b(
            tiled_mma_qk,
            (self.mma_tiler_qk[0], self.mma_tiler_qk[1], self.k_head_dim),
            self.k_dtype,
            1,
        )
        k_chunk_elems = self.n_block_size * self.k_head_dim
        kv_stage_elems = self.n_block_size * self.head_dim_v
        if cutlass.const_expr(cute.cosize(sK_chunk_layout.outer) != k_chunk_elems):
            raise RuntimeError("unexpected QK B chunk layout")
        sK_chunk_one_stage = cute.select(sK_chunk_layout.outer, mode=[0, 1, 2])
        # K head ring: QK view of columns [0, 64).
        sK_head_layout = cute.make_composed_layout(
            sK_chunk_layout.inner,
            0,
            cute.append(
                sK_chunk_one_stage,
                cute.make_layout(self.k_head_stage, stride=k_chunk_elems),
            ),
        )
        # KV ring: QK view of one 64-column chunk per stage. The chunks for
        # columns [64, 128), [128, 192) and [192, 256) start at stage offsets
        # 0, k_chunk_elems and 2 * k_chunk_elems.
        sKV_k_layout = cute.make_composed_layout(
            sK_chunk_layout.inner,
            0,
            cute.append(
                sK_chunk_one_stage,
                cute.make_layout(self.v_stage, stride=kv_stage_elems),
            ),
        )
        sK_sparse_load_layout = cute.make_composed_layout(
            sK_chunk_layout.inner,
            0,
            cute.make_layout(
                (
                    self.tma_sparse_block_size,
                    self.k_head_dim,
                    (self.k_head_stage, self.tma_blocks_per_tile),
                ),
                stride=(
                    self.k_head_dim,
                    1,
                    (k_chunk_elems, self.tma_sparse_block_size * self.k_head_dim),
                ),
            ),
        )
        tP_layout = sm100_utils.make_smem_layout_a(
            tiled_mma_pv,
            self.mma_tiler_pv,
            self.q_dtype,
            self.qk_acc_stage,
        )
        tP_layout_one_stage = cute.select(tP_layout, mode=[0, 1, 2])
        sV_layout = sm100_utils.make_smem_layout_b(
            tiled_mma_pv,
            self.mma_tiler_pv,
            self.v_dtype,
            self.v_stage,
        )
        sV_sparse_load_layout = cute.make_composed_layout(
            sV_layout.inner,
            0,
            cute.make_layout(
                (
                    (
                        self.v_smem_major_elems,
                        self.head_dim_v // self.v_smem_major_elems,
                    ),
                    self.tma_sparse_block_size,
                    (self.v_stage, self.tma_blocks_per_tile),
                ),
                stride=(
                    (1, self.n_block_size * self.v_smem_major_elems),
                    self.v_smem_major_elems,
                    (
                        self.n_block_size * self.head_dim_v,
                        self.tma_sparse_block_size * self.v_smem_major_elems,
                    ),
                ),
            ),
        )
        if cutlass.const_expr(
            cute.cosize(sV_layout.outer) != self.v_stage * kv_stage_elems
        ):
            raise RuntimeError("unexpected PV B layout")
        # O staging for the TMA store reuses the KV ring stage of the last
        # tile of a work item, after PV has consumed it.
        sO_one_stage = sm100_utils.make_smem_layout_epi(
            self.o_dtype,
            self.o_layout,
            self.o_tma_tile,
            1,
        )
        if cutlass.const_expr(
            cute.cosize(cute.select(sO_one_stage.outer, mode=[0, 1]))
            * self.o_dtype.width
            > kv_stage_elems * self.v_dtype.width
        ):
            raise RuntimeError("O staging tile does not fit in one KV stage")
        sO_layout = cute.make_composed_layout(
            sO_one_stage.inner,
            0,
            cute.append(
                cute.select(sO_one_stage.outer, mode=[0, 1]),
                cute.make_layout(
                    self.v_stage,
                    stride=kv_stage_elems * self.v_dtype.width // self.o_dtype.width,
                ),
            ),
        )
        # TMA load for Q
        tma_load_op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(cta_group)
        tma_store_op = cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp()

        sQ_layout_one_stage = cute.select(sQ_layout, mode=[0, 1, 2])
        tma_atom_Q, tma_tensor_Q = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op,
            q,
            sQ_layout_one_stage,
            self.mma_tiler_qk,
            tiled_mma_qk,
            self.cluster_layout_vmnk.shape,
        )

        # Sparse TMA loads for the K head and the KV ring. All sparse block
        # sizes use the segment path below; kv_blk=128 is one logical TopK
        # block split into two 64-token TMA segments.
        tma_atom_K_sparse, tma_tensor_K_sparse = cute.nvgpu.cpasync.make_tiled_tma_atom(
            tma_load_op,
            k,
            sK_sparse_load_layout,
            (self.tma_sparse_block_size, self.k_head_dim),
        )
        sV_layout_one_stage = cute.select(sV_layout, mode=[0, 1, 2])
        tma_atom_V_sparse, tma_tensor_V_sparse = cute.nvgpu.cpasync.make_tiled_tma_atom(
            tma_load_op,
            v,
            sV_sparse_load_layout,
            (self.head_dim_v, self.tma_sparse_block_size),
        )
        tma_atom_O, tma_tensor_O = cute.nvgpu.cpasync.make_tiled_tma_atom(
            tma_store_op,
            o_tma,
            cute.select(sO_layout, mode=[0, 1]),
            self.o_tma_tile,
        )
        q_copy_size = cute.size_in_bytes(self.q_dtype, sQ_layout_one_stage)
        k_copy_size = k_chunk_elems * self.k_dtype.width // 8
        v_copy_size = cute.size_in_bytes(self.v_dtype, sV_layout_one_stage)
        self.tma_copy_q_bytes = q_copy_size * cute.size(tiled_mma_qk.thr_id.shape)
        self.tma_copy_k_bytes = k_copy_size * cute.size(tiled_mma_qk.thr_id.shape)
        self.tma_copy_v_bytes = v_copy_size * cute.size(tiled_mma_pv.thr_id.shape)
        self.tma_copy_k_bytes_per_producer = self.tma_copy_k_bytes // len(
            self.load_warp_ids
        )
        self.tma_copy_v_bytes_per_producer = self.tma_copy_v_bytes // len(
            self.load_warp_ids
        )
        self.k_smem_alloc_bytes = max(
            cute.cosize(sK_head_layout.outer) * self.k_dtype.width // 8,
            cute.cosize(sK_sparse_load_layout.outer) * self.k_dtype.width // 8,
        )
        self.v_smem_alloc_bytes = max(
            cute.cosize(sV_layout.outer) * self.v_dtype.width // 8,
            cute.cosize(sV_sparse_load_layout.outer) * self.v_dtype.width // 8,
            (cute.cosize(sKV_k_layout.outer) + (self.kv_chunks - 1) * k_chunk_elems)
            * self.k_dtype.width
            // 8,
            cute.cosize(sO_layout.outer) * self.o_dtype.width // 8,
        )
        self.k_chunk_bytes = k_chunk_elems * self.k_dtype.width // 8

        @cute.struct
        class SharedStorage:
            # TMA G2S load barriers: LOAD warp (producer) -> MMA warp (consumer)
            load_q_mbar_ptr: cute.struct.MemRange[
                Int64, self.q_stage * 2
            ]  # load_q_{producer,consumer}
            load_k_mbar_ptr: cute.struct.MemRange[
                Int64, self.k_head_stage * 2
            ]  # load_k_{producer,consumer}
            load_v_mbar_ptr: cute.struct.MemRange[
                Int64, self.v_stage * 2
            ]  # load_v_{producer,consumer}
            mma_s_mbar_ptr: cute.struct.MemRange[Int64, self.qk_acc_stage * 2]
            p_mma_mbar_ptr: cute.struct.MemRange[Int64, self.qk_acc_stage * 2]
            # Softmax -> Correction signaling barriers (row_max/row_sum vec ready)
            s_corr_mbar_ptr: cute.struct.MemRange[
                Int64, self.qk_acc_stage * 2
            ]  # s_corr_{producer,consumer}
            sum_mbar_ptr: cute.struct.MemRange[Int64, 2]
            # MMA -> Correction ownership barriers for O_partial tokens (online rescale/finalize)
            mma_corr_mbar_ptr: cute.struct.MemRange[
                Int64, self.mma_corr_stage * 2
            ]  # mma_corr_{producer,consumer}
            mma_final_mbar_ptr: cute.struct.MemRange[Int64, 2]
            # Tmem holding buffer
            tmem_holding_buf: Int32
            # Sparse q2k block-id metadata ring. Load warps publish one logical
            # 128-column gather tile per step; K/V loads and softmax masks reuse it.
            sSparseKvMeta: cute.struct.MemRange[
                Int32, self.sparse_kv_meta_stages * self.gather_blocks_per_tile
            ]
            # Per-step sparse score masks. Load warps precompute one 32-column
            # bitmask per chunk so softmax does not re-decode sparse metadata.
            sSparseMaskMeta: cute.struct.MemRange[
                Uint32, self.sparse_mask_meta_stages * self.sparse_mask_chunks
            ]
            sSparseFullMeta: cute.struct.MemRange[
                Uint32, self.sparse_mask_meta_stages
            ]
            if cutlass.const_expr(self.use_clc_scheduler):
                clc_mbar_ptr: cute.struct.Align[
                    cute.struct.MemRange[Int64, self.sched_stages * 2], 16
                ]
                clc_response: cute.struct.Align[
                    cute.struct.MemRange[Int32, self.sched_stages * 4], 16
                ]

        self.shared_storage = SharedStorage

        grid = cute.round_up(grid, self.cluster_shape_mnk)
        # Launch the kernel synchronously
        self.kernel(
            tiled_mma_qk,
            tiled_mma_pv,
            tma_atom_Q,
            tma_tensor_Q,
            tma_atom_K_sparse,
            tma_tensor_K_sparse,
            tma_atom_V_sparse,
            tma_tensor_V_sparse,
            Int32(s_k_total),
            tma_atom_O,
            tma_tensor_O,
            mQ2KIndices,
            mTopkLength,
            o,
            cum_seqlen_q,
            cum_seqlen_k,
            mFragmentIndices,
            lse,
            nonlocal_lse,
            scale_softmax_log2,
            scale_softmax,
            scale_output,
            self.cluster_layout_vmnk,
            sQ_layout,
            sK_head_layout,
            sKV_k_layout,
            tP_layout_one_stage,
            sV_layout,
            sK_sparse_load_layout,
            sV_sparse_load_layout,
            sO_layout,
            self.tile_sched_params,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=None,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def _get_topk_len(
        self,
        mTopkLength: cute.Tensor,
        head_kv_coord: Int32,
        global_q: Int32,
    ) -> Int32:
        return mTopkLength[head_kv_coord, global_q]

    @cute.jit
    def _get_n_block_steps(self, topk_len: Int32) -> Int32:
        sparse_per_tile = Int32(self.gather_blocks_per_tile)
        loop_steps = (topk_len + sparse_per_tile - Int32(1)) // sparse_per_tile
        return cutlass.max(loop_steps, Int32(1))

    @cute.jit
    def _get_kv_block(
        self,
        mQ2KIndices: cute.Tensor,
        topk_len: Int32,
        head_kv_coord: Int32,
        global_q: Int32,
        seqlen_k: Int32,
        step: Int32,
    ) -> Tuple[Int32, cutlass.Boolean]:
        sparse_step = step * Int32(self.sparse_blocks_per_tile)
        length_valid = sparse_step < topk_len
        kv_block = Int32(0)
        if length_valid:
            kv_block = mQ2KIndices[head_kv_coord, global_q, sparse_step]
        block_start = kv_block * Int32(self.sparse_block_size)
        valid = length_valid & (kv_block >= Int32(0)) & (block_start < seqlen_k)
        physical_block = block_start // Int32(self.n_block_size)
        safe_block = physical_block if valid else Int32(0)
        return safe_block, valid

    @cute.jit
    def _sparse_meta_slot(self, stage: Int32, segment: Int32) -> Int32:
        return stage * Int32(
            self.gather_blocks_per_tile
        ) + segment

    @cute.jit
    def _sparse_mask_slot(self, stage: Int32, chunk: Int32) -> Int32:
        return stage * Int32(self.sparse_mask_chunks) + chunk

    @cute.jit
    def _sparse_step_full_slot(self, stage: Int32) -> Int32:
        return stage

    @cute.jit
    def _sparse_score_bitmask_from_gmem(
        self,
        mQ2KIndices: cute.Tensor,
        topk_len: Int32,
        q_local: Int32,
        seqlen_q: Int32,
        seqlen_k: Int32,
        head_kv_coord: Int32,
        global_q: Int32,
        step: Int32,
        chunk: int,
    ) -> Uint32:
        first_segment: cutlass.Constexpr[int] = (chunk * 32) // self.sparse_block_size
        last_segment: cutlass.Constexpr[int] = (
            chunk * 32 + 31
        ) // self.sparse_block_size
        mask = Uint32(0)
        for segment in cutlass.range_constexpr(first_segment, last_segment + 1):
            sparse_entry = step * Int32(self.gather_blocks_per_tile) + Int32(segment)
            kv_block = Int32(-1)
            if sparse_entry < topk_len:
                kv_block = mQ2KIndices[head_kv_coord, global_q, sparse_entry]
            in_topk = (kv_block >= Int32(0)) & (sparse_entry < topk_len)

            block_start = kv_block * Int32(self.sparse_block_size)
            valid_count = seqlen_k - block_start
            valid_count = cutlass.max(
                Int32(0), cutlass.min(valid_count, Int32(self.sparse_block_size))
            )
            causal_limit = q_local + seqlen_k - seqlen_q + Int32(1)
            causal_count = causal_limit - block_start
            valid_count = cutlass.min(valid_count, cutlass.max(Int32(0), causal_count))

            valid_begin = Int32(segment * self.sparse_block_size)
            valid_end = valid_begin + valid_count
            segment_mask = r2p_bitmask_below(valid_end, chunk) & r2p_bitmask_above(
                valid_begin, chunk
            )
            mask = mask | (segment_mask if in_topk else Uint32(0))
        return mask

    @cute.jit
    def _store_sparse_meta_stage(
        self,
        sSparseKvMeta: cute.Tensor,
        mQ2KIndices: cute.Tensor,
        topk_len: Int32,
        head_kv_coord: Int32,
        global_q: Int32,
        step: Int32,
        load_warp_rank: Int32,
    ) -> None:
        if cutlass.const_expr(self.tma_blocks_per_sparse_block > 1):
            self._store_sparse_meta_stage_all(
                sSparseKvMeta,
                mQ2KIndices,
                topk_len,
                head_kv_coord,
                global_q,
                step,
            )
        elif cutlass.const_expr(self.sparse_block_size == 16):
            if load_warp_rank == Int32(0):
                self._store_sparse_meta_stage_segments(
                    sSparseKvMeta,
                    mQ2KIndices,
                    topk_len,
                    head_kv_coord,
                    global_q,
                    step,
                    0,
                )
            else:
                if load_warp_rank == Int32(1):
                    self._store_sparse_meta_stage_segments(
                        sSparseKvMeta,
                        mQ2KIndices,
                        topk_len,
                        head_kv_coord,
                        global_q,
                        step,
                        1,
                    )
                else:
                    if load_warp_rank == Int32(2):
                        self._store_sparse_meta_stage_segments(
                            sSparseKvMeta,
                            mQ2KIndices,
                            topk_len,
                            head_kv_coord,
                            global_q,
                            step,
                            2,
                        )
                    else:
                        self._store_sparse_meta_stage_segments(
                            sSparseKvMeta,
                            mQ2KIndices,
                            topk_len,
                            head_kv_coord,
                            global_q,
                            step,
                            3,
                        )
        else:
            if load_warp_rank == Int32(0):
                self._store_sparse_meta_stage_segments(
                    sSparseKvMeta,
                    mQ2KIndices,
                    topk_len,
                    head_kv_coord,
                    global_q,
                    step,
                    0,
                )
            else:
                self._store_sparse_meta_stage_segments(
                    sSparseKvMeta,
                    mQ2KIndices,
                    topk_len,
                    head_kv_coord,
                    global_q,
                    step,
                    1,
                )

    @cute.jit
    def _store_sparse_meta_stage_segments(
        self,
        sSparseKvMeta: cute.Tensor,
        mQ2KIndices: cute.Tensor,
        topk_len: Int32,
        head_kv_coord: Int32,
        global_q: Int32,
        step: Int32,
        owner_rank: cutlass.Constexpr[int],
    ) -> None:
        with cute.arch.elect_one():
            for segment in cutlass.range_constexpr(
                owner_rank, self.gather_blocks_per_tile, len(self.load_warp_ids)
            ):
                sparse_entry = step * Int32(self.gather_blocks_per_tile) + Int32(
                    segment
                )
                kv_block = Int32(-1)
                if sparse_entry < topk_len:
                    kv_block = mQ2KIndices[head_kv_coord, global_q, sparse_entry]
                sSparseKvMeta[self._sparse_meta_slot(step, Int32(segment))] = kv_block

    @cute.jit
    def _store_sparse_meta_stage_all(
        self,
        sSparseKvMeta: cute.Tensor,
        mQ2KIndices: cute.Tensor,
        topk_len: Int32,
        head_kv_coord: Int32,
        global_q: Int32,
        step: Int32,
    ) -> None:
        with cute.arch.elect_one():
            for segment in cutlass.range_constexpr(self.gather_blocks_per_tile):
                sparse_entry = step * Int32(self.gather_blocks_per_tile) + Int32(
                    segment
                )
                kv_block = Int32(-1)
                if sparse_entry < topk_len:
                    kv_block = mQ2KIndices[head_kv_coord, global_q, sparse_entry]
                sSparseKvMeta[self._sparse_meta_slot(step, Int32(segment))] = kv_block

    @cute.jit
    def _store_sparse_full_mask_stage(
        self,
        sSparseFullMeta: cute.Tensor,
        sSparseMaskMeta: cute.Tensor,
        mQ2KIndices: cute.Tensor,
        topk_len: Int32,
        q_local: Int32,
        seqlen_q: Int32,
        seqlen_k: Int32,
        head_kv_coord: Int32,
        global_q: Int32,
        step: Int32,
        metadata_stage: Int32,
        load_warp_rank: Int32,
    ) -> None:
        with cute.arch.elect_one():
            if load_warp_rank == Int32(0):
                causal_limit = q_local + seqlen_k - seqlen_q + Int32(1)
                full_limit = cutlass.min(seqlen_k, causal_limit)
                full_sparse_blocks = cutlass.max(Int32(0), full_limit) // Int32(
                    self.sparse_block_size
                )
                last_sparse_entry = step * Int32(
                    self.gather_blocks_per_tile
                ) + Int32(self.gather_blocks_per_tile - 1)
                last_kv_block = Int32(-1)
                if last_sparse_entry < topk_len:
                    last_kv_block = mQ2KIndices[
                        head_kv_coord, global_q, last_sparse_entry
                    ]
                full = (last_kv_block >= Int32(0)) & (
                    last_kv_block < full_sparse_blocks
                )
                sSparseFullMeta[self._sparse_step_full_slot(metadata_stage)] = (
                    Uint32(1) if full else Uint32(0)
                )
                if not full:
                    for chunk in cutlass.range_constexpr(self.sparse_mask_chunks):
                        sSparseMaskMeta[
                            self._sparse_mask_slot(metadata_stage, Int32(chunk))
                        ] = self._sparse_score_bitmask_from_gmem(
                            mQ2KIndices,
                            topk_len,
                            q_local,
                            seqlen_q,
                            seqlen_k,
                            head_kv_coord,
                            global_q,
                            step,
                            chunk,
                        )

    @cute.jit
    def _get_cached_sparse_kv_block(
        self,
        sSparseKvMeta: cute.Tensor,
        seqlen_k: Int32,
        step: Int32,
        segment: Int32,
    ) -> Tuple[Int32, cutlass.Boolean]:
        kv_block = sSparseKvMeta[self._sparse_meta_slot(step, segment)]
        if cutlass.const_expr(self.sparse_block_size == 64):
            valid = kv_block >= Int32(0)
            safe_block = kv_block if valid else Int32(0)
            return safe_block, valid
        block_start = kv_block * Int32(self.sparse_block_size)
        valid = (kv_block >= Int32(0)) & (block_start < seqlen_k)
        safe_block = kv_block if valid else Int32(0)
        return safe_block, valid

    @cute.jit
    def _get_sparse_kv_blocks_for_load_rank(
        self,
        sSparseKvMeta: cute.Tensor,
        seqlen_k: Int32,
        step: Int32,
        load_warp_rank: Int32,
    ) -> Tuple[Int32, Int32]:
        segment0 = load_warp_rank // Int32(self.tma_blocks_per_sparse_block)
        kv_block0, _ = self._get_cached_sparse_kv_block(
            sSparseKvMeta,
            seqlen_k,
            step,
            segment0,
        )
        kv_block1 = Int32(0)
        if cutlass.const_expr(self.tma_blocks_per_tile > len(self.load_warp_ids)):
            segment1 = (load_warp_rank + Int32(len(self.load_warp_ids))) // Int32(
                self.tma_blocks_per_sparse_block
            )
            kv_block1, _ = self._get_cached_sparse_kv_block(
                sSparseKvMeta,
                seqlen_k,
                step,
                segment1,
            )
        return kv_block0, kv_block1

    @cute.jit
    def _get_prefetched_sparse_kv_blocks(
        self,
        prefetched_kv_block: Int32,
        seqlen_k: Int32,
        step: Int32,
    ) -> Tuple[Int32, Int32]:
        source_lane = step * Int32(2)
        kv_block0 = cute.arch.shuffle_sync(prefetched_kv_block, source_lane)
        kv_block1 = cute.arch.shuffle_sync(
            prefetched_kv_block, source_lane + Int32(1)
        )
        block_start0 = kv_block0 * Int32(self.sparse_block_size)
        block_start1 = kv_block1 * Int32(self.sparse_block_size)
        valid0 = (kv_block0 >= Int32(0)) & (block_start0 < seqlen_k)
        valid1 = (kv_block1 >= Int32(0)) & (block_start1 < seqlen_k)
        return (
            kv_block0 if valid0 else Int32(0),
            kv_block1 if valid1 else Int32(0),
        )

    @cute.jit
    def _sparse_score_bitmask(
        self,
        sSparseMaskMeta: cute.Tensor,
        step: Int32,
        chunk: int,
    ) -> Uint32:
        return sSparseMaskMeta[self._sparse_mask_slot(step, Int32(chunk))]

    @cute.jit
    def _load_sparse_k_stage_cached(
        self,
        tma_atom_K_sparse: cute.CopyAtom,
        tKgK: cute.Tensor,
        tKsK: cute.Tensor,
        kv_block0: Int32,
        kv_block1: Int32,
        stage_index: Int32,
        tma_bar_ptr,
        load_warp_rank: Int32,
    ) -> None:
        if load_warp_rank == Int32(0):
            self._load_sparse_k_stage_cached_segments(
                tma_atom_K_sparse,
                tKgK,
                tKsK,
                kv_block0,
                kv_block1,
                stage_index,
                tma_bar_ptr,
                0,
            )
        else:
            if load_warp_rank == Int32(1):
                self._load_sparse_k_stage_cached_segments(
                    tma_atom_K_sparse,
                    tKgK,
                    tKsK,
                    kv_block0,
                    kv_block1,
                    stage_index,
                    tma_bar_ptr,
                    1,
                )
            else:
                if load_warp_rank == Int32(2):
                    self._load_sparse_k_stage_cached_segments(
                        tma_atom_K_sparse,
                        tKgK,
                        tKsK,
                        kv_block0,
                        kv_block1,
                        stage_index,
                        tma_bar_ptr,
                        2,
                    )
                else:
                    self._load_sparse_k_stage_cached_segments(
                        tma_atom_K_sparse,
                        tKgK,
                        tKsK,
                        kv_block0,
                        kv_block1,
                        stage_index,
                        tma_bar_ptr,
                        3,
                    )

    @cute.jit
    def _load_sparse_k_stage_cached_segments(
        self,
        tma_atom_K_sparse: cute.CopyAtom,
        tKgK: cute.Tensor,
        tKsK: cute.Tensor,
        kv_block0: Int32,
        kv_block1: Int32,
        stage_index: Int32,
        tma_bar_ptr,
        owner_rank: cutlass.Constexpr[int],
    ) -> None:
        for tma_segment in cutlass.range_constexpr(
            owner_rank, self.tma_blocks_per_tile, len(self.load_warp_ids)
        ):
            if cutlass.const_expr(tma_segment == owner_rank):
                kv_block = kv_block0
            else:
                kv_block = kv_block1
            tma_inner_segment: cutlass.Constexpr[int] = (
                tma_segment % self.tma_blocks_per_sparse_block
            )
            tma_kv_block = kv_block * Int32(self.tma_blocks_per_sparse_block) + Int32(
                tma_inner_segment
            )
            tma_kv_block = cute.arch.make_warp_uniform(tma_kv_block)
            # gK is tiled by k_head_dim columns; column tile 0 is the K head.
            cute.copy(
                tma_atom_K_sparse,
                tKgK[None, tma_kv_block, 0],
                tKsK[None, (stage_index, Int32(tma_segment))],
                tma_bar_ptr=tma_bar_ptr,
            )

    @cute.jit
    def _load_sparse_v_stage_cached(
        self,
        tma_atom_V_sparse: cute.CopyAtom,
        tVgV: cute.Tensor,
        tVsV: cute.Tensor,
        kv_block0: Int32,
        kv_block1: Int32,
        iter_pv: Int32,
        stage_index: Int32,
        tma_bar_ptr,
        load_warp_rank: Int32,
    ) -> None:
        if load_warp_rank == Int32(0):
            self._load_sparse_v_stage_cached_segments(
                tma_atom_V_sparse,
                tVgV,
                tVsV,
                kv_block0,
                kv_block1,
                iter_pv,
                stage_index,
                tma_bar_ptr,
                0,
            )
        else:
            if load_warp_rank == Int32(1):
                self._load_sparse_v_stage_cached_segments(
                    tma_atom_V_sparse,
                    tVgV,
                    tVsV,
                    kv_block0,
                    kv_block1,
                    iter_pv,
                    stage_index,
                    tma_bar_ptr,
                    1,
                )
            else:
                if load_warp_rank == Int32(2):
                    self._load_sparse_v_stage_cached_segments(
                        tma_atom_V_sparse,
                        tVgV,
                        tVsV,
                        kv_block0,
                        kv_block1,
                        iter_pv,
                        stage_index,
                        tma_bar_ptr,
                        2,
                    )
                else:
                    self._load_sparse_v_stage_cached_segments(
                        tma_atom_V_sparse,
                        tVgV,
                        tVsV,
                        kv_block0,
                        kv_block1,
                        iter_pv,
                        stage_index,
                        tma_bar_ptr,
                        3,
                    )

    @cute.jit
    def _load_sparse_v_stage_cached_segments(
        self,
        tma_atom_V_sparse: cute.CopyAtom,
        tVgV: cute.Tensor,
        tVsV: cute.Tensor,
        kv_block0: Int32,
        kv_block1: Int32,
        iter_pv: Int32,
        stage_index: Int32,
        tma_bar_ptr,
        owner_rank: cutlass.Constexpr[int],
    ) -> None:
        for tma_segment in cutlass.range_constexpr(
            owner_rank, self.tma_blocks_per_tile, len(self.load_warp_ids)
        ):
            if cutlass.const_expr(tma_segment == owner_rank):
                kv_block = kv_block0
            else:
                kv_block = kv_block1
            tma_inner_segment: cutlass.Constexpr[int] = (
                tma_segment % self.tma_blocks_per_sparse_block
            )
            tma_kv_block = kv_block * Int32(self.tma_blocks_per_sparse_block) + Int32(
                tma_inner_segment
            )
            tma_kv_block = cute.arch.make_warp_uniform(tma_kv_block)
            cute.copy(
                tma_atom_V_sparse,
                tVgV[None, iter_pv, tma_kv_block],
                tVsV[None, (stage_index, Int32(tma_segment))],
                tma_bar_ptr=tma_bar_ptr,
            )

    @cute.jit
    def _column_limit_for_step(
        self,
        kv_block: Int32,
        step_valid: cutlass.Boolean,
        q_local: Int32,
        seqlen_q: Int32,
        seqlen_k: Int32,
        topk_len: Int32,
        step: Int32,
    ) -> Int32:
        block_n = Int32(self.n_block_size)
        sparse_step = step * Int32(self.sparse_blocks_per_tile)
        block_start = kv_block * block_n
        tail_limit = seqlen_k - block_start
        causal_limit = q_local + seqlen_k - seqlen_q - block_start + Int32(1)
        remaining_sparse_entries = topk_len - sparse_step
        remaining_sparse_entries = cutlass.max(
            Int32(0),
            cutlass.min(remaining_sparse_entries, Int32(self.sparse_blocks_per_tile)),
        )
        topk_limit = remaining_sparse_entries * Int32(self.sparse_block_size)
        col_limit = cutlass.min(cutlass.min(tail_limit, causal_limit), topk_limit)
        col_limit = cutlass.max(Int32(0), cutlass.min(col_limit, block_n))
        return col_limit if step_valid else Int32(0)

    @cute.jit
    def _mma_qk_tile(
        self,
        tiled_mma_qk: cute.TiledMma,
        tStS_slice: cute.Tensor,
        tSrQ: cute.Tensor,
        tSrK_head: cute.Tensor,
        tSrKV: list,
        load_q_consumer: pipeline.PipelineConsumer,
        load_k_consumer: pipeline.PipelineConsumer,
        load_v_consumer: pipeline.PipelineConsumer,
        wait_q: cutlass.Constexpr[bool],
    ):
        """Issue S = Q K^T for one 128-token tile.

        The first 128-column k-tile reads columns [0, 64) from the K head
        ring and [64, 128) from the KV ring; the second reads [128, 256) from
        the KV ring, so each k-tile issues the same MMAs over the same bytes as
        one contiguous 256-column K tile. The K head stage is released here;
        the KV-ring stage stays live because PV reads V from it.
        """
        tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, False)
        kv_index = load_v_consumer.wait_and_advance().index
        for iter_qk in cutlass.range_constexpr(self.iterations_qk):
            if cutlass.const_expr(wait_q):
                load_q_consumer.wait_and_advance()
            tQ_operand = tSrQ[None, None, None, iter_qk]
            if cutlass.const_expr(iter_qk == 0):
                k_handle = load_k_consumer.wait_and_advance()
                chunks = (
                    tSrK_head[None, None, None, k_handle.index],
                    tSrKV[0][None, None, None, kv_index],
                )
            else:
                chunks = (
                    tSrKV[1][None, None, None, kv_index],
                    tSrKV[2][None, None, None, kv_index],
                )
            kphases_per_chunk = cute.size(chunks[0], mode=[2])
            for kphase_idx in cutlass.range_constexpr(cute.size(tQ_operand, mode=[2])):
                cute.gemm(
                    tiled_mma_qk,
                    tStS_slice,
                    tQ_operand[None, None, kphase_idx],
                    chunks[kphase_idx // kphases_per_chunk][
                        None, None, kphase_idx % kphases_per_chunk
                    ],
                    tStS_slice,
                )
                tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, True)
            if cutlass.const_expr(iter_qk == 0):
                k_handle.release()
        return tiled_mma_qk, load_q_consumer, load_k_consumer, load_v_consumer

    @cute.jit
    def _mma_work_header(
        self,
        work_tile,
        cum_seqlen_q: cute.Tensor,
        mTopkLength: cute.Tensor,
    ) -> Tuple[cutlass.Boolean, Int32]:
        """Return whether the MMA warp skips a work item and its QK/PV step count."""
        skip_work = cutlass.Boolean(True)
        n_block_steps = Int32(0)
        if work_tile.is_valid_tile:
            q_local = work_tile.tile_idx[0]
            head_kv_coord = work_tile.tile_idx[1]
            batch_coord = work_tile.tile_idx[2]
            cuseqlen_q = cum_seqlen_q[batch_coord]
            skip_work = q_local >= cum_seqlen_q[batch_coord + 1] - cuseqlen_q
            if not skip_work:
                n_block_steps = self._get_n_block_steps(
                    self._get_topk_len(mTopkLength, head_kv_coord, cuseqlen_q + q_local)
                )
        return skip_work, n_block_steps

    @cute.jit
    def _kv_ring_last_stage(
        self,
        kv_ring_pos: Int32,
        n_block_steps: Int32,
    ) -> Tuple[Int32, Int32]:
        """Return the KV-ring stage of a work item's last tile and the next position.

        Load, MMA, softmax and correction roles walk the same tiles in the same
        order, so the epilogue derives the stage it borrows for O from its own
        tile count instead of receiving it from the MMA warp.
        """
        last_stage = (kv_ring_pos + n_block_steps - Int32(1)) % Int32(self.v_stage)
        next_pos = (kv_ring_pos + n_block_steps) % Int32(self.v_stage)
        return last_stage, next_pos

    @cute.jit
    def clc_scheduler_warp(
        self,
        tile_sched,
    ) -> None:
        work_tile = tile_sched.initial_work_tile_info()
        while work_tile.is_valid_tile:
            tile_sched.prefetch_next_work()
            work_tile = tile_sched.advance_to_next_work()
        tile_sched.producer_tail()

    @cute.jit
    def empty_warp(self, tile_sched) -> None:
        work_tile = tile_sched.initial_work_tile_info()
        while work_tile.is_valid_tile:
            work_tile = tile_sched.advance_to_next_work()

    @cute.jit
    def make_tile_scheduler(
        self,
        tile_sched_params,
        hw_scheduler,
        clc_pipeline,
    ):
        if cutlass.const_expr(self.use_clc_scheduler):
            clc = ClcState.create(
                hw_scheduler=hw_scheduler,
                pipeline=clc_pipeline,
                consumer_state=pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer,
                    self.sched_stages,
                ),
                producer_state=pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer,
                    self.sched_stages,
                ),
            )
            return SingleTileVarlenScheduler.create(
                tile_sched_params,
                clc=clc,
            )
        return SingleTileVarlenScheduler.create(tile_sched_params)

    #  GPU device kernel
    @cute.kernel
    def kernel(
        self,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        tma_atom_Q: cute.CopyAtom,
        mQ_qdl: cute.Tensor,
        tma_atom_K_sparse: cute.CopyAtom,
        mKSparse_kdl: cute.Tensor,
        tma_atom_V_sparse: cute.CopyAtom,
        mVSparse_dkl: cute.Tensor,
        total_seqlen_k: Int32,
        tma_atom_O: cute.CopyAtom,
        mO_tma: cute.Tensor,
        mQ2KIndices: cute.Tensor,
        mTopkLength: cute.Tensor,
        mO_qdl: cute.Tensor,
        cum_seqlen_q: cute.Tensor,
        cum_seqlen_k: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        mLSE: Optional[cute.Tensor],
        mNonlocalLSE: Optional[cute.Tensor],
        scale_softmax_log2: Float32,
        scale_softmax: Float32,
        scale_output: Float32,
        cluster_layout_vmnk: cute.Layout,
        sQ_layout: cute.ComposedLayout,
        sK_head_layout: cute.ComposedLayout,
        sKV_k_layout: cute.ComposedLayout,
        tP_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        sK_sparse_load_layout: cute.ComposedLayout,
        sV_sparse_load_layout: cute.ComposedLayout,
        sO_layout: cute.ComposedLayout,
        tile_sched_params: SingleTileVarlenScheduler.Params,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        #
        # Prefetch tma desc
        #
        if warp_idx >= self.load_warp_ids[0] and warp_idx <= self.load_warp_ids[-1]:
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_Q)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_K_sparse)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_V_sparse)
            cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_O)

        mma_tile_coord_v = Int32(0)
        cta_rank_in_cluster = Int32(0)
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(
            cta_rank_in_cluster
        )

        # Alloc
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        hw_scheduler = None
        clc_pipeline = None
        if cutlass.const_expr(self.use_clc_scheduler):
            clc_response_ptr = storage.clc_response.data_ptr()
            full_mbarrier_ptr = storage.clc_mbar_ptr.data_ptr()
            hw_scheduler = utils.ClcDynamicPersistentTileScheduler.create(
                SingleTileVarlenScheduler.clc_problem_shape(tile_sched_params),
                cute.arch.block_idx(),
                cute.arch.grid_dim(),
                clc_response_ptr,
            )
            clc_pipeline = pipeline.PipelineClcFetchAsync.create(
                barrier_storage=full_mbarrier_ptr,
                num_stages=self.sched_stages,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
                consumer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    self.threads_per_cta,
                ),
                tx_count=16,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )

        load_q_producer, load_q_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.q_stage,
            producer_group=make_thread_cooperative_group(len([self.load_warp_id])),
            consumer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            tx_count=self.tma_copy_q_bytes,
            barrier_storage=storage.load_q_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        load_k_producer, load_k_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.k_head_stage,
            producer_group=make_thread_cooperative_group(len(self.load_warp_ids)),
            consumer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            tx_count=self.tma_copy_k_bytes_per_producer,
            barrier_storage=storage.load_k_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        load_v_producer, load_v_consumer = pipeline.PipelineTmaUmma.create(
            num_stages=self.v_stage,
            producer_group=make_thread_cooperative_group(len(self.load_warp_ids)),
            consumer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            tx_count=self.tma_copy_v_bytes_per_producer,
            barrier_storage=storage.load_v_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        # KV-ring empty barriers follow the full barriers. The O epilogue
        # arrives here for the stage it borrowed (one arrival, as the MMA
        # warp's release would).
        kv_empty_mbar_ptr = storage.load_v_mbar_ptr.data_ptr() + self.v_stage
        mma_s_producer, mma_s_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=self.qk_acc_stage,
            producer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            consumer_group=make_thread_cooperative_group(
                len(self.softmax_warp_ids)
                * self.threads_per_warp
                * self.cluster_shape_mnk[0],
            ),
            barrier_storage=storage.mma_s_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        p_mma_producer, p_mma_consumer = pipeline.PipelineAsyncUmma.create(
            num_stages=self.qk_acc_stage,
            producer_group=make_thread_cooperative_group(
                len(self.softmax_warp_ids)
                * self.threads_per_warp
                * self.cluster_shape_mnk[0],
            ),
            consumer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            barrier_storage=storage.p_mma_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        s_corr_producer, s_corr_consumer = pipeline.PipelineAsync.create(
            num_stages=self.qk_acc_stage,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.softmax_warp_ids)
            ),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.correction_warp_ids)
            ),
            barrier_storage=storage.s_corr_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        sum_producer, sum_consumer = pipeline.PipelineAsync.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.softmax_warp_ids)
            ),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.correction_warp_ids)
            ),
            barrier_storage=storage.sum_mbar_ptr.data_ptr(),
            defer_sync=True,
        ).make_participants()
        mma_corr_producer, mma_corr_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=self.mma_corr_stage,
            producer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            consumer_group=make_thread_cooperative_group(
                len(self.correction_warp_ids)
                * self.threads_per_warp
                * self.cluster_shape_mnk[0],
            ),
            barrier_storage=storage.mma_corr_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        # Final output is cooperatively consumed by both softmax and correction warps,
        # so it needs a barrier distinct from correction-only intermediate PV steps.
        mma_final_producer, mma_final_consumer = pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=make_thread_cooperative_group(len([self.mma_warp_id])),
            consumer_group=make_thread_cooperative_group(
                (
                    len(self.softmax_warp_ids) + len(self.correction_warp_ids)
                )
                * self.threads_per_warp
                * self.cluster_shape_mnk[0],
            ),
            barrier_storage=storage.mma_final_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        # Tensor memory dealloc barrier init
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.mma_warp_id,
            is_two_cta=False,
        )
        # Publish pipeline barrier initialization before participating warps proceed.
        pipeline.pipeline_init_arrive(
            cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True
        )

        sQ = smem.allocate_tensor(
            element_type=self.q_dtype,
            layout=sQ_layout.outer,
            swizzle=sQ_layout.inner,
            byte_alignment=128,
        )
        sK_storage = smem.allocate(self.k_smem_alloc_bytes, byte_alignment=128)
        sV_storage = smem.allocate(self.v_smem_alloc_bytes, byte_alignment=128)
        sK_head = cute.make_tensor(
            cute.recast_ptr(sK_storage, sK_head_layout.inner, dtype=self.k_dtype),
            sK_head_layout.outer,
        )
        # QK views of the KV-ring chunks for columns [64, 128), [128, 192)
        # and [192, 256). PV reads the same bytes through sV.
        sKV_k = [
            cute.make_tensor(
                cute.recast_ptr(
                    sV_storage + chunk * self.k_chunk_bytes,
                    sKV_k_layout.inner,
                    dtype=self.k_dtype,
                ),
                sKV_k_layout.outer,
            )
            for chunk in range(self.kv_chunks)
        ]
        sV = cute.make_tensor(
            cute.recast_ptr(sV_storage, sV_layout.inner, dtype=self.v_dtype),
            sV_layout.outer,
        )
        sK_sparse_load = cute.make_tensor(
            cute.recast_ptr(
                sK_storage, sK_sparse_load_layout.inner, dtype=self.k_dtype
            ),
            sK_sparse_load_layout.outer,
        )
        sV_sparse_load = cute.make_tensor(
            cute.recast_ptr(
                sV_storage, sV_sparse_load_layout.inner, dtype=self.v_dtype
            ),
            sV_sparse_load_layout.outer,
        )
        sO = cute.make_tensor(
            cute.recast_ptr(sV_storage, sO_layout.inner, dtype=self.o_dtype),
            sO_layout.outer,
        )
        sSparseKvMeta = storage.sSparseKvMeta.get_tensor(
            cute.make_layout(
                (self.sparse_kv_meta_stages * self.gather_blocks_per_tile,)
            )
        )
        sSparseMaskMeta = storage.sSparseMaskMeta.get_tensor(
            cute.make_layout(
                (self.sparse_mask_meta_stages * self.sparse_mask_chunks,)
            )
        )
        sSparseFullMeta = storage.sSparseFullMeta.get_tensor(
            cute.make_layout((self.sparse_mask_meta_stages,))
        )
        sSum = smem.allocate_tensor(
            element_type=self.qk_acc_dtype,
            layout=cute.make_layout(len(self.softmax_warp_ids) * self.threads_per_warp),
            byte_alignment=128,
        )
        thr_mma_qk = tiled_mma_qk.get_slice(mma_tile_coord_v)  # default 1sm
        thr_mma_pv = tiled_mma_pv.get_slice(mma_tile_coord_v)  # default 1sm
        tSrQ = thr_mma_qk.make_fragment_A(sQ)
        tSrK_head = thr_mma_qk.make_fragment_B(sK_head)
        tSrKV = [thr_mma_qk.make_fragment_B(view) for view in sKV_k]
        tOrV = thr_mma_pv.make_fragment_B(sV)
        qk_acc_shape = thr_mma_qk.partition_shape_C(
            (self.mma_tiler_qk[0], self.mma_tiler_qk[1])
        )
        tStS = thr_mma_qk.make_fragment_C(cute.append(qk_acc_shape, self.qk_acc_stage))
        pv_acc_shape = thr_mma_pv.partition_shape_C(
            (self.mma_tiler_pv[0], self.mma_tiler_pv[1])
        )
        tOtO = thr_mma_pv.make_fragment_C(pv_acc_shape)
        tOtO_layout = cute.append(
            tOtO.layout,
            cute.make_layout(
                self.iterations_pv,
                stride=self.mma_tiler_pv[1] // self.tmem_warp_shape_mn[1],
            ),
        )
        tStS = cute.make_tensor(tStS.iterator + self.tmem_s_offset, tStS.layout)
        tOtO_staged = cute.make_tensor(tOtO.iterator + self.tmem_o_offset, tOtO_layout)

        # ///////////////////////////////////////////////////////////////////////////////
        #  EMPTY
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx >= self.empty_warp_id[0] and warp_idx <= self.empty_warp_id[-1]:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
        if cutlass.const_expr(self.sparse_block_size == 16):
            if warp_idx >= self.load_warp_ids[0] and warp_idx <= self.load_warp_ids[-1]:
                cute.arch.setmaxregister_decrease(self.num_regs_other)
            if warp_idx == self.mma_warp_id:
                cute.arch.setmaxregister_decrease(self.num_regs_other)
            cute.arch.barrier()

        # Cluster wait
        pipeline.pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)

        # ///////////////////////////////////////////////////////////////////////////////
        #  EMPTY / CLC SCHEDULER
        # ///////////////////////////////////////////////////////////////////////////////
        if cutlass.const_expr(self.use_clc_scheduler):
            if warp_idx == self.clc_scheduler_warp_id:
                self.clc_scheduler_warp(
                    self.make_tile_scheduler(
                        tile_sched_params,
                        hw_scheduler,
                        clc_pipeline,
                    )
                )
            for empty_warp_id in cutlass.range_constexpr(len(self.empty_warp_id)):
                if (
                    warp_idx == self.empty_warp_id[empty_warp_id]
                    and warp_idx != self.clc_scheduler_warp_id
                ):
                    self.empty_warp(
                        self.make_tile_scheduler(
                            tile_sched_params,
                            hw_scheduler,
                            clc_pipeline,
                        )
                    )

        # ///////////////////////////////////////////////////////////////////////////////
        #  LOAD
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx >= self.load_warp_ids[0] and warp_idx <= self.load_warp_ids[-1]:
            self.load_loop(
                warp_idx,
                self.make_tile_scheduler(
                    tile_sched_params,
                    hw_scheduler,
                    clc_pipeline,
                ),
                thr_mma_qk,
                tma_atom_Q,
                tma_atom_K_sparse,
                tma_atom_V_sparse,
                mQ2KIndices,
                mTopkLength,
                mQ_qdl,
                total_seqlen_k,
                mKSparse_kdl,
                mVSparse_dkl,
                cum_seqlen_q,
                cum_seqlen_k,
                mFragmentIndices,
                sQ,
                sK_sparse_load,
                sV_sparse_load,
                sSparseKvMeta,
                sSparseMaskMeta,
                sSparseFullMeta,
                load_q_producer,
                load_k_producer,
                load_v_producer,
                block_in_cluster_coord_vmnk,
                cluster_layout_vmnk,
            )

        # ///////////////////////////////////////////////////////////////////////////////
        #  MMA
        # ///////////////////////////////////////////////////////////////////////////////
        if warp_idx == self.mma_warp_id:
            if cutlass.const_expr(self.sparse_block_size != 16):
                cute.arch.setmaxregister_decrease(self.num_regs_other)
            tmem.allocate(self.tmem_alloc_cols)
            named_barrier_sync_unaligned(
                self.tmem_alloc_barrier.barrier_id,
                self.tmem_alloc_barrier.num_threads,
            )
            tmem_ptr = tmem.retrieve_ptr(self.qk_acc_dtype)

            tile_sched = self.make_tile_scheduler(
                tile_sched_params,
                hw_scheduler,
                clc_pipeline,
            )
            work_tile = tile_sched.initial_work_tile_info()
            # QK waits on a KV-ring stage through load_v_consumer; PV of the
            # same tile runs one step later and releases it through this
            # trailing cursor.
            load_v_releaser = load_v_consumer.clone()
            skip_work, n_block_steps = self._mma_work_header(
                work_tile, cum_seqlen_q, mTopkLength
            )

            while work_tile.is_valid_tile:
                if not skip_work:
                    load_q_releaser = load_q_consumer.clone()
                    tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, False)
                    # QK0.
                    s_handle = mma_s_producer.acquire_and_advance()
                    tStS_slice = tStS[None, None, None, s_handle.index]
                    (
                        tiled_mma_qk,
                        load_q_consumer,
                        load_k_consumer,
                        load_v_consumer,
                    ) = self._mma_qk_tile(
                        tiled_mma_qk,
                        tStS_slice,
                        tSrQ,
                        tSrK_head,
                        tSrKV,
                        load_q_consumer,
                        load_k_consumer,
                        load_v_consumer,
                        True,
                    )
                    s_handle.commit()

                    for _step in cutlass.range(1, n_block_steps, 1, unroll=1):
                        # QKi.
                        s_handle = mma_s_producer.acquire_and_advance()
                        tStS_slice = tStS[None, None, None, s_handle.index]
                        (
                            tiled_mma_qk,
                            load_q_consumer,
                            load_k_consumer,
                            load_v_consumer,
                        ) = self._mma_qk_tile(
                            tiled_mma_qk,
                            tStS_slice,
                            tSrQ,
                            tSrK_head,
                            tSrKV,
                            load_q_consumer,
                            load_k_consumer,
                            load_v_consumer,
                            False,
                        )
                        s_handle.commit()

                        # PVi-1.
                        p_handle = p_mma_consumer.wait_and_advance()
                        # Do not overwrite O until the previous tile's epilogue
                        # releases it.
                        mma_final_producer.acquire()
                        o_handle = mma_corr_producer.acquire_and_advance()
                        pv_whether_acc = tiled_mma_pv.get(tcgen05.Field.ACCUMULATE)
                        tStS_slice = tStS[None, None, None, p_handle.index]
                        tP = cute.make_tensor(tStS_slice.iterator, tP_layout.outer)
                        tOrP = thr_mma_pv.make_fragment_A(tP)
                        tOrP_slice = cute.make_tensor(
                            cute.recast_ptr(tStS_slice.iterator, dtype=self.q_dtype),
                            tOrP.layout,
                        )
                        for iter_pv in cutlass.range(self.iterations_pv, unroll=1):
                            # V is the KV-ring stage QK already waited on.
                            v_handle = load_v_releaser.current_handle()
                            tiled_mma_pv.set(
                                tcgen05.Field.ACCUMULATE, pv_whether_acc
                            )
                            tOtO_slice = tOtO_staged[None, None, None, iter_pv]
                            tOrV_slice = tOrV[None, None, None, v_handle.index]
                            num_kphases = cute.size(tOrV_slice, mode=[2])
                            for kphase_idx in cutlass.range(
                                num_kphases, unroll_full=True
                            ):
                                kphase_coord = (None, None, kphase_idx)
                                cute.gemm(
                                    tiled_mma_pv,
                                    tOtO_slice,
                                    tOrP_slice[kphase_coord],
                                    tOrV_slice[kphase_coord],
                                    tOtO_slice,
                                )
                                tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                            v_handle.release()
                            load_v_releaser.advance()
                        o_handle.commit()
                        p_handle.release()

                    for _iter in cutlass.range(self.iterations_qk, unroll=1):
                        load_q_releaser.release()
                        load_q_releaser.advance()

                    # Read the next work item's header while PVend waits for
                    # the last softmax, so its QK0 issues right after PVend.
                    work_tile = tile_sched.advance_to_next_work()
                    next_skip_work, next_n_block_steps = self._mma_work_header(
                        work_tile, cum_seqlen_q, mTopkLength
                    )

                    # PVend.
                    p_handle = p_mma_consumer.wait_and_advance()
                    # Wait for the last online-rescale RMW before accumulating PVend.
                    mma_corr_producer.acquire()
                    o_handle = mma_final_producer.acquire_and_advance()
                    pv_whether_acc = tiled_mma_pv.get(tcgen05.Field.ACCUMULATE)
                    tStS_slice = tStS[None, None, None, p_handle.index]
                    tP = cute.make_tensor(tStS_slice.iterator, tP_layout.outer)
                    tOrP = thr_mma_pv.make_fragment_A(tP)
                    tOrP_slice = cute.make_tensor(
                        cute.recast_ptr(tStS_slice.iterator, dtype=self.q_dtype),
                        tOrP.layout,
                    )
                    for iter_pv in cutlass.range(self.iterations_pv, unroll=1):
                        v_handle = load_v_releaser.current_handle()
                        tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, pv_whether_acc)
                        tOtO_slice = tOtO_staged[None, None, None, iter_pv]
                        tOrV_slice = tOrV[None, None, None, v_handle.index]
                        num_kphases = cute.size(tOrV_slice, mode=[2])
                        for kphase_idx in cutlass.range(
                            num_kphases, unroll_full=True
                        ):
                            kphase_coord = (None, None, kphase_idx)
                            cute.gemm(
                                tiled_mma_pv,
                                tOtO_slice,
                                tOrP_slice[kphase_coord],
                                tOrV_slice[kphase_coord],
                                tOtO_slice,
                            )
                            tiled_mma_pv.set(tcgen05.Field.ACCUMULATE, True)
                        # The epilogue stages O in this KV-ring stage and
                        # releases it after the O TMA store has read it.
                        load_v_releaser.advance()
                    o_handle.commit()
                    p_handle.release()
                    skip_work = next_skip_work
                    n_block_steps = next_n_block_steps
                else:
                    work_tile = tile_sched.advance_to_next_work()
                    skip_work, n_block_steps = self._mma_work_header(
                        work_tile, cum_seqlen_q, mTopkLength
                    )
            # End of persistent scheduler loop
            mma_s_producer.tail()
            mma_corr_producer.tail()
            mma_final_producer.tail()
            tmem.relinquish_alloc_permit()
            self.tmem_alloc_barrier.arrive_and_wait()
            tmem.free(tmem_ptr)

        if (
            warp_idx >= self.softmax_warp_ids[0]
            and warp_idx <= self.softmax_warp_ids[-1]
        ):
            # increase register after decreasing
            cute.arch.setmaxregister_increase(self.num_regs_softmax)
            named_barrier_sync_unaligned(
                self.tmem_alloc_barrier.barrier_id,
                self.tmem_alloc_barrier.num_threads,
            )
            tmem_ptr = tmem.retrieve_ptr(self.qk_acc_dtype)
            tile_sched = self.make_tile_scheduler(
                tile_sched_params,
                hw_scheduler,
                clc_pipeline,
            )
            sparse_metadata_work_stage = Int32(0)
            kv_ring_pos = Int32(0)
            work_tile = tile_sched.initial_work_tile_info()

            while work_tile.is_valid_tile:
                curr_block_coord = work_tile.tile_idx
                continue_cond = False
                q_local = curr_block_coord[0]
                head_kv_coord = curr_block_coord[1]
                batch_coord = curr_block_coord[2]
                seqlen_k = total_seqlen_k
                cuseqlen_q = cum_seqlen_q[batch_coord]
                seqlen_q = cum_seqlen_q[batch_coord + 1] - cuseqlen_q
                continue_cond = q_local >= seqlen_q
                if not continue_cond:
                    _, seqlen_k = self._get_k_start_and_seqlen(
                        cum_seqlen_k,
                        mFragmentIndices,
                        batch_coord,
                    )
                    global_q = cuseqlen_q + q_local

                    row_max = -Float32.inf
                    row_max_prev = -Float32.inf
                    row_sum = 0.0

                    topk_len = self._get_topk_len(mTopkLength, head_kv_coord, global_q)
                    n_block_steps = self._get_n_block_steps(topk_len)
                    # The current block, when selected, is the last valid
                    # top-k entry, so only the last step mixes nonlocal and
                    # local columns: its leading nonlocal_segments segments
                    # are nonlocal. Segments past topk_len are masked.
                    local_step = n_block_steps - Int32(1)
                    nonlocal_segments = Int32(0)
                    nonlocal_ref = Float32(0.0)
                    nonlocal_sum = Float32(0.0)
                    if cutlass.const_expr(self.has_nonlocal_lse):
                        nonlocal_segments = exclude_local_block(
                            mQ2KIndices,
                            head_kv_coord,
                            global_q,
                            topk_len,
                            q_local + seqlen_k - seqlen_q,
                            self.sparse_block_size,
                        ) - local_step * Int32(self.gather_blocks_per_tile)
                    cS = cute.make_identity_tensor(
                        (self.mma_tiler_qk[0], self.mma_tiler_qk[1])
                    )
                    tScS = thr_mma_qk.partition_C(cS)

                    for step in cutlass.range(0, n_block_steps, 1, unroll=1):
                        col_limit = Int32(self.n_block_size)
                        if cutlass.const_expr(
                            self.sparse_block_size == self.n_block_size
                        ):
                            kv_block, step_valid = self._get_kv_block(
                                mQ2KIndices,
                                topk_len,
                                head_kv_coord,
                                global_q,
                                seqlen_k,
                                step,
                            )
                            col_limit = self._column_limit_for_step(
                                kv_block,
                                step_valid,
                                q_local,
                                seqlen_q,
                                seqlen_k,
                                topk_len,
                                step,
                            )
                        (
                            row_max,
                            row_sum,
                            mma_s_consumer,
                            p_mma_producer,
                            s_corr_producer,
                            nonlocal_ref,
                            nonlocal_sum,
                        ) = self.softmax_step(
                            (
                                col_limit,
                                row_max_prev,
                                row_sum,
                                scale_softmax_log2,
                                step,
                                sparse_metadata_work_stage,
                                topk_len,
                                q_local,
                                seqlen_q,
                                seqlen_k,
                                head_kv_coord,
                                global_q,
                            ),
                            (
                                tStS,
                                tScS,
                                sSparseKvMeta,
                                sSparseMaskMeta,
                                sSparseFullMeta,
                            ),
                            (
                                mma_s_consumer,
                                p_mma_producer,
                                s_corr_producer,
                            ),
                            (
                                nonlocal_ref,
                                nonlocal_sum,
                                nonlocal_segments,
                                local_step,
                            ),
                        )
                        row_max_prev = row_max
                    sum_producer = self.store_sum_max(
                        row_max,
                        mLSE,
                        row_sum,
                        sSum,
                        sum_producer,
                        head_kv_coord,
                        global_q,
                        scale_softmax,
                        mNonlocalLSE,
                        nonlocal_ref,
                        nonlocal_sum,
                    )
                    gO_tma = cute.local_tile(
                        mO_tma[None, None, head_kv_coord],
                        self.o_tma_tile,
                        (None, 0),
                    )
                    o_stage, kv_ring_pos = self._kv_ring_last_stage(
                        kv_ring_pos, n_block_steps
                    )
                    mma_final_consumer, sum_consumer = self.correction_epilog(
                        scale_output,
                        (sum_consumer, sSum, row_sum),
                        (
                            mma_final_consumer,
                            gO_tma,
                            global_q,
                            sO,
                            o_stage,
                            kv_empty_mbar_ptr,
                            tma_atom_O,
                            tOtO_staged,
                            tiled_mma_pv,
                        ),
                    )
                if cutlass.const_expr(self.use_clc_scheduler):
                    sparse_metadata_work_stage = (
                        sparse_metadata_work_stage + Int32(1)
                    ) % Int32(self.sparse_metadata_work_stages)
                work_tile = tile_sched.advance_to_next_work()
            p_mma_producer.tail()
            s_corr_producer.tail()
            self.tmem_alloc_barrier.arrive()

        # ///////////////////////////////////////////////////////////////////////////////
        #  Correction
        # ///////////////////////////////////////////////////////////////////////////////
        if (
            warp_idx >= self.correction_warp_ids[0]
            and warp_idx <= self.correction_warp_ids[-1]
        ):
            if cutlass.const_expr(self.sparse_block_size == 16):
                cute.arch.setmaxregister_increase(self.num_regs_correction)
            else:
                cute.arch.setmaxregister_decrease(self.num_regs_correction)
            named_barrier_sync_unaligned(
                self.tmem_alloc_barrier.barrier_id,
                self.tmem_alloc_barrier.num_threads,
            )
            tmem_ptr = tmem.retrieve_ptr(self.qk_acc_dtype)
            tile_sched = self.make_tile_scheduler(
                tile_sched_params,
                hw_scheduler,
                clc_pipeline,
            )
            kv_ring_pos = Int32(0)
            work_tile = tile_sched.initial_work_tile_info()

            while work_tile.is_valid_tile:
                curr_block_coord = work_tile.tile_idx
                q_local = curr_block_coord[0]
                head_kv_coord = curr_block_coord[1]
                batch_coord = curr_block_coord[2]
                seqlen_k = total_seqlen_k
                continue_cond = False
                cuseqlen_q = cum_seqlen_q[batch_coord]
                seqlen_q = cum_seqlen_q[batch_coord + 1] - cuseqlen_q
                continue_cond = q_local >= seqlen_q

                if not continue_cond:
                    _, seqlen_k = self._get_k_start_and_seqlen(
                        cum_seqlen_k,
                        mFragmentIndices,
                        batch_coord,
                    )
                    global_q = cuseqlen_q + q_local

                    # (bM, bN, loopM, loopN, loopL)
                    cO_qdl = cute.flat_divide(
                        cute.make_identity_tensor(mO_qdl.shape),
                        cute.select(self.block_tiler_pv, mode=[0, 1]),
                    )

                    topk_len = self._get_topk_len(mTopkLength, head_kv_coord, global_q)
                    n_block_steps = self._get_n_block_steps(topk_len)
                    gO_tma = cute.local_tile(
                        mO_tma[None, None, head_kv_coord],
                        self.o_tma_tile,
                        (None, 0),
                    )
                    cO_staged = cO_qdl[
                        None,
                        None,
                        Int32(0),
                        None,
                        ((global_q, head_kv_coord), Int32(0)),
                    ]
                    cS = cute.make_identity_tensor(
                        (self.mma_tiler_qk[0], self.mma_tiler_qk[1])
                    )
                    tScS = thr_mma_qk.partition_C(cS)
                    # The first step does not need output correction, but it
                    # still publishes a stats slot to keep stages aligned.
                    stats_handle = s_corr_consumer.wait_and_advance()
                    stats_handle.release()
                    for step in cutlass.range(1, n_block_steps, 1, unroll=1):
                        (
                            mma_corr_consumer,
                            s_corr_consumer,
                        ) = self.correction_rescale(
                            (s_corr_consumer, tStS, tScS),
                            (
                                mma_corr_consumer,
                                tOtO_staged,
                                cO_staged,
                            ),
                            self.epi_tile,
                        )
                    # O_partial -> O_final
                    o_stage, kv_ring_pos = self._kv_ring_last_stage(
                        kv_ring_pos, n_block_steps
                    )
                    mma_final_consumer, sum_consumer = self.correction_epilog(
                        scale_output,
                        (sum_consumer, sSum, None),
                        (
                            mma_final_consumer,
                            gO_tma,
                            global_q,
                            sO,
                            o_stage,
                            kv_empty_mbar_ptr,
                            tma_atom_O,
                            tOtO_staged,
                            tiled_mma_pv,
                        ),
                    )
                work_tile = tile_sched.advance_to_next_work()
            # NOTE: tmem.free() is delayed until all warp roles finish using TMEM.
            self.tmem_alloc_barrier.arrive()

        return

    @cute.jit
    def load_loop(
        self,
        warp_idx: Int32,
        tile_sched,
        thr_mma_qk,
        tma_atom_Q,
        tma_atom_K_sparse,
        tma_atom_V_sparse,
        mQ2KIndices,
        mTopkLength,
        mQ_qdl,
        total_seqlen_k,
        mKSparse_kdl,
        mVSparse_dkl,
        cum_seqlen_q,
        cum_seqlen_k,
        mFragmentIndices,
        sQ,
        sK_sparse_load,
        sV_sparse_load,
        sSparseKvMeta,
        sSparseMaskMeta,
        sSparseFullMeta,
        load_q_producer,
        load_k_producer,
        load_v_producer,
        block_in_cluster_coord_vmnk,
        cluster_layout_vmnk,
    ):
        if cutlass.const_expr(self.sparse_block_size != 16):
            cute.arch.setmaxregister_decrease(self.num_regs_other)
        load_warp_rank = warp_idx - Int32(self.load_warp_ids[0])
        sparse_metadata_work_stage = Int32(0)
        work_tile = tile_sched.initial_work_tile_info()
        while work_tile.is_valid_tile:
            curr_block_coord = work_tile.tile_idx  # (q_local, h_kv, batch_idx, split)
            continue_cond = False
            q_local = curr_block_coord[0]
            head_kv_coord = curr_block_coord[1]
            batch_coord = curr_block_coord[2]
            seqlen_k = total_seqlen_k
            cuseqlen_q = cum_seqlen_q[batch_coord]
            cuseqlen_k, seqlen_k = self._get_k_start_and_seqlen(
                cum_seqlen_k,
                mFragmentIndices,
                batch_coord,
            )
            seqlen_q = cum_seqlen_q[batch_coord + 1] - cuseqlen_q
            continue_cond = q_local >= seqlen_q
            if not continue_cond:
                global_q = cuseqlen_q + q_local
                kv_cta_layout = cute.make_layout(
                    cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
                )

                topk_len = self._get_topk_len(mTopkLength, head_kv_coord, global_q)
                n_block_steps = self._get_n_block_steps(topk_len)
                prefetched_kv_block = Int32(-1)
                if cutlass.const_expr(self.use_kv16_topk_prefetch):
                    lane_idx = cute.arch.lane_idx()
                    # Each load warp owns one residue modulo four. Lanes cache
                    # 32 entries and shuffle the two entries consumed per step.
                    sparse_entry = (
                        lane_idx * Int32(len(self.load_warp_ids)) + load_warp_rank
                    )
                    kv_block = Int32(-1)
                    if sparse_entry < topk_len:
                        kv_block = mQ2KIndices[
                            head_kv_coord,
                            global_q,
                            sparse_entry,
                        ]
                    prefetched_kv_block = kv_block
                # Q
                if warp_idx == self.load_warp_id:
                    q_cta_layout = cute.make_layout(
                        cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
                    )
                    # (bM, bK, loopM, loopK, loopL)
                    gQ_qdl = cute.flat_divide(
                        mQ_qdl, cute.select(self.mma_tiler_qk, mode=[0, 2])
                    )
                    tSgQ_qdl = thr_mma_qk.partition_A(gQ_qdl)
                    tQsQ, tQgQ_qdl = cute.nvgpu.cpasync.tma_partition(
                        tma_atom_Q,
                        block_in_cluster_coord_vmnk[2],
                        q_cta_layout,
                        cute.group_modes(sQ, 0, 3),
                        cute.group_modes(tSgQ_qdl, 0, 3),
                    )
                    # ((atom_v, rest_v), RestK)
                    tQgQ = tQgQ_qdl[
                        None,
                        Int32(0),
                        None,
                        ((global_q, head_kv_coord), Int32(0)),
                    ]
                    for iter in cutlass.range(self.iterations_qk, unroll=1):
                        q_handle = load_q_producer.acquire_and_advance()
                        cute.copy(
                            tma_atom_Q,
                            tQgQ[None, iter],
                            tQsQ[None, q_handle.index],
                            tma_bar_ptr=q_handle.barrier,
                            cache_policy=Int64(copy_utils.L2_EVICT_FIRST),
                        )

                mK_cur = cute.domain_offset(
                    (cuseqlen_k, Int32(0)),
                    mKSparse_kdl[None, None, (head_kv_coord, batch_coord)],
                )
                gK = cute.flat_divide(
                    mK_cur,
                    (self.tma_sparse_block_size, self.k_head_dim),
                )
                tKsK, tKgK = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_K_sparse,
                    block_in_cluster_coord_vmnk[1],
                    kv_cta_layout,
                    cute.group_modes(sK_sparse_load, 0, 2),
                    cute.group_modes(gK, 0, 2),
                )
                mV_cur = cute.domain_offset(
                    (Int32(0), cuseqlen_k),
                    mVSparse_dkl[None, None, (head_kv_coord, batch_coord)],
                )
                gV = cute.flat_divide(
                    mV_cur,
                    (self.head_dim_v, self.tma_sparse_block_size),
                )
                tVsV, tVgV = cute.nvgpu.cpasync.tma_partition(
                    tma_atom_V_sparse,
                    block_in_cluster_coord_vmnk[1],
                    kv_cta_layout,
                    cute.group_modes(sV_sparse_load, 0, 2),
                    cute.group_modes(gV, 0, 2),
                )
                for step in cutlass.range(0, n_block_steps, 1, unroll=1):
                    if cutlass.const_expr(not self.use_kv16_topk_prefetch):
                        self._store_sparse_meta_stage(
                            sSparseKvMeta,
                            mQ2KIndices,
                            topk_len,
                            head_kv_coord,
                            global_q,
                            step,
                            load_warp_rank,
                        )
                    if cutlass.const_expr(self.use_kv16_topk_prefetch):
                        curr_kv_block0, curr_kv_block1 = (
                            self._get_prefetched_sparse_kv_blocks(
                                prefetched_kv_block,
                                seqlen_k,
                                step,
                            )
                        )
                    else:
                        curr_kv_block0, curr_kv_block1 = (
                            self._get_sparse_kv_blocks_for_load_rank(
                                sSparseKvMeta,
                                seqlen_k,
                                step,
                                load_warp_rank,
                            )
                        )
                    if cutlass.const_expr(self.sparse_block_size != self.n_block_size):
                        metadata_stage = (
                            sparse_metadata_work_stage
                            * Int32(self.max_sparse_steps)
                            + step
                        )
                        self._store_sparse_full_mask_stage(
                            sSparseFullMeta,
                            sSparseMaskMeta,
                            mQ2KIndices,
                            topk_len,
                            q_local,
                            seqlen_q,
                            seqlen_k,
                            head_kv_coord,
                            global_q,
                            step,
                            metadata_stage,
                            load_warp_rank,
                        )
                    # Columns [64, 256) once into the KV ring: K for QK and V
                    # for PV. Its stage frees when PV of three tiles earlier
                    # (or that tile's O epilogue) is done, so it goes first.
                    for iter in cutlass.range(self.iterations_pv, unroll=1):
                        kv_handle = load_v_producer.acquire_and_advance()
                        self._load_sparse_v_stage_cached(
                            tma_atom_V_sparse,
                            tVgV,
                            tVsV,
                            curr_kv_block0,
                            curr_kv_block1,
                            iter,
                            kv_handle.index,
                            kv_handle.barrier,
                            load_warp_rank,
                        )
                    # Columns [0, 64) into the K head ring, freed by the first
                    # QK k-tile of the previous tile.
                    k_handle = load_k_producer.acquire_and_advance()
                    self._load_sparse_k_stage_cached(
                        tma_atom_K_sparse,
                        tKgK,
                        tKsK,
                        curr_kv_block0,
                        curr_kv_block1,
                        k_handle.index,
                        k_handle.barrier,
                        load_warp_rank,
                    )

            if cutlass.const_expr(self.use_clc_scheduler):
                sparse_metadata_work_stage = (
                    sparse_metadata_work_stage + Int32(1)
                ) % Int32(self.sparse_metadata_work_stages)
            work_tile = tile_sched.advance_to_next_work()
            # End of persistent scheduler loop
        load_k_producer.tail()
        load_v_producer.tail()
        if warp_idx == self.load_warp_id:
            load_q_producer.tail()

    @cute.jit
    def softmax_step(
        self,
        value_args: Tuple,
        tensor_args: Tuple,
        pipeline_args: Tuple,
        nonlocal_args: Tuple,
    ) -> Tuple[
        Float32,
        Float32,
        pipeline.PipelineConsumer,
        pipeline.PipelineProducer,
        pipeline.PipelineProducer,
        Float32,
        Float32,
    ]:
        (
            col_limit,
            row_max,
            row_sum,
            scale_softmax_log2,
            step,
            sparse_metadata_work_stage,
            topk_len,
            q_local,
            seqlen_q,
            seqlen_k,
            head_kv_coord,
            global_q,
        ) = value_args
        (
            tStS,
            tScS,
            sSparseKvMeta,
            sSparseMaskMeta,
            sSparseFullMeta,
        ) = tensor_args
        (
            mma_s_consumer,
            p_mma_producer,
            s_corr_producer,
        ) = pipeline_args
        (
            nonlocal_ref,
            nonlocal_sum,
            nonlocal_segments,
            local_step,
        ) = nonlocal_args
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * len(self.softmax_warp_ids))
        s_handle = mma_s_consumer.wait_and_advance()
        metadata_stage = step
        if cutlass.const_expr(self.use_clc_scheduler):
            metadata_stage = (
                sparse_metadata_work_stage * Int32(self.max_sparse_steps) + step
            )
        tStS_slice = tStS[(None, None), 0, 0, s_handle.index]
        tScS_slice = tScS[(None, None), 0, 0]
        if cutlass.const_expr(self.sparse_block_size == self.n_block_size):
            score_tile_is_full = col_limit >= Int32(self.n_block_size)
        else:
            score_tile_is_full = (
                sSparseFullMeta[self._sparse_step_full_slot(metadata_stage)]
                != Uint32(0)
            )
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition(32)), self.qk_acc_dtype
        )
        tmem_tiled_load = tcgen05.make_tmem_copy(tmem_load_atom, tStS_slice)
        thr_load = tmem_tiled_load.get_slice(thread_idx)
        tTMEM_LOADtS = thr_load.partition_S(tStS_slice)
        tTMEM_LOADcS = thr_load.partition_D(tScS_slice)
        tTMEM_LOADrS = cute.make_rmem_tensor(tTMEM_LOADcS.shape, self.qk_acc_dtype)
        tmem_load_reduce_tiles = self.n_block_size // 32
        tTMEM_LOADrMax = cute.make_rmem_tensor(
            cute.make_layout(
                (1, tmem_load_reduce_tiles),
                stride=(0, 1),
            ),
            self.qk_acc_dtype,
        )
        if cutlass.const_expr(self.use_tmem_load_reduce):
            if score_tile_is_full:
                tmem_load_reduce_atom = cute.make_copy_atom(
                    tcgen05.LdRed32x32bOp(tcgen05.Repetition(32)),
                    self.qk_acc_dtype,
                )
                for i in cutlass.range_constexpr(tmem_load_reduce_tiles):
                    cute.copy_atom_call(
                        tmem_load_reduce_atom,
                        tTMEM_LOADtS[None, 0, i],
                        [
                            tTMEM_LOADrS[None, 0, i],
                            tTMEM_LOADrMax[None, i],
                        ],
                    )
            else:
                cute.copy(tmem_tiled_load, tTMEM_LOADtS, tTMEM_LOADrS)
        else:
            cute.copy(tmem_tiled_load, tTMEM_LOADtS, tTMEM_LOADrS)

        cute.arch.fence_view_async_tmem_load()
        s_handle.release()
        # A kv_blk=128 step maps to one sorted sparse q2k block.  The caller has
        # already computed col_limit from that block id, so only the in-tile
        # tail/causal boundary is masked here; q2k is not assumed contiguous.
        # Smaller kv_blk tiles are gathered from discrete q2k segments, so each
        # score column must be masked against its own sparse segment metadata.
        if cutlass.const_expr(self.sparse_block_size == self.n_block_size):
            if not score_tile_is_full:
                mask_r2p_lambda(
                    tTMEM_LOADrS,
                    lambda s: r2p_bitmask_below(col_limit, s),
                    rank1=True,
                )
        else:
            if not score_tile_is_full:
                mask_r2p_lambda(
                    tTMEM_LOADrS,
                    lambda s: self._sparse_score_bitmask(
                        sSparseMaskMeta,
                        metadata_stage,
                        s,
                    ),
                    rank1=True,
                )
        old_row_max = row_max
        if cutlass.const_expr(self.use_tmem_load_reduce):
            if score_tile_is_full:
                row_max_values = tTMEM_LOADrMax.load()
                row_max = fmax(
                    row_max,
                    row_max_values[0],
                    row_max_values[1],
                )
                row_max = fmax(
                    row_max,
                    row_max_values[2],
                    row_max_values[3],
                )
            else:
                row_max = tTMEM_LOADrS.load().reduce(
                    cute.ReductionOp.MAX, row_max, 0
                )
        else:
            row_max = tTMEM_LOADrS.load().reduce(cute.ReductionOp.MAX, row_max, 0)
        row_max_safe = row_max
        if row_max == -cutlass.Float32.inf:
            row_max_safe = 0.0
        corr_scale_log2 = scale_softmax_log2 * (old_row_max - row_max_safe)
        # BF16 P has enough dynamic range to defer correction exactly. Keep
        # the previous normalization point while the accumulated delta is at
        # most 4 in log2 space, and rescale only after crossing that bound.
        corr_scale = Float32(1.0)
        if corr_scale_log2 >= Float32(-4.0):
            row_max = old_row_max
            row_max_safe = old_row_max
            corr_scale_log2 = Float32(0.0)
        else:
            corr_scale = cute.math.exp2(corr_scale_log2, fastmath=True)

        stats_handle = s_corr_producer.acquire_and_advance()
        stats_layout = cute.composition(
            tStS_slice.layout, cute.make_layout((tStS_slice.shape[0], 1))
        )
        stats_c_layout = cute.composition(
            tScS_slice.layout, cute.make_layout((tScS_slice.shape[0], 1))
        )
        tOtStats = cute.make_tensor(
            tStS_slice.iterator + self.tile_p_like_fp32,
            stats_layout,
        )
        tOcStats = cute.make_tensor(tScS_slice.iterator, stats_c_layout)
        tmem_store_stats_atom = cute.make_copy_atom(
            tcgen05.copy.St32x32bOp(tcgen05.copy.Repetition(1)),
            self.qk_acc_dtype,
        )
        tiled_tmem_store_stats = tcgen05.make_tmem_copy(
            tmem_store_stats_atom,
            tOtStats,
        )
        thr_tmem_store_stats = tiled_tmem_store_stats.get_slice(thread_idx)
        tTMEM_STOREcStats = thr_tmem_store_stats.partition_S(tOcStats)
        tTMEM_STORErStats = cute.make_rmem_tensor(
            tTMEM_STOREcStats.shape,
            self.qk_acc_dtype,
        )
        tTMEM_STORErStats[0] = corr_scale
        tTMEM_STOREtStats = thr_tmem_store_stats.partition_D(tOtStats)
        cute.copy(
            tiled_tmem_store_stats,
            tTMEM_STORErStats,
            tTMEM_STOREtStats,
        )
        cute.arch.fence_view_async_tmem_store()
        stats_handle.commit()

        scale = scale_softmax_log2
        minus_row_max_scale = (0.0 - row_max_safe) * scale
        # Acquire P write slot early to overlap any pipeline stall with exp2.
        p_handle = p_mma_producer.acquire_and_advance()
        if cutlass.const_expr(self.has_nonlocal_lse):
            # Measured before exp2 overwrites the raw scores.
            if step == local_step:
                nonlocal_ref, nonlocal_sum = self._nonlocal_stats(
                    tTMEM_LOADrS,
                    old_row_max,
                    row_sum,
                    nonlocal_segments,
                    scale,
                )
        # Fragment-based FMA + exp2 + bf16 conversion.
        ex2_frg_tile = 16
        ex2_frg_cnt = cute.size(tTMEM_LOADrS) // ex2_frg_tile
        tTMEM_LOADrS_ex2 = cute.logical_divide(
            tTMEM_LOADrS, cute.make_layout(ex2_frg_tile)
        )
        tTMEM_STORErP = cute.make_rmem_tensor(tTMEM_LOADrS.shape, self.q_dtype)
        tTMEM_STORErP_ex2 = cute.logical_divide(
            tTMEM_STORErP, cute.make_layout(ex2_frg_tile)
        )
        for j in cutlass.range_constexpr(ex2_frg_cnt):
            for k in cutlass.range_constexpr(0, ex2_frg_tile, 2):
                tTMEM_LOADrS_ex2[k, j], tTMEM_LOADrS_ex2[k + 1, j] = (
                    cute.arch.fma_packed_f32x2(
                        (tTMEM_LOADrS_ex2[k, j], tTMEM_LOADrS_ex2[k + 1, j]),
                        (scale, scale),
                        (minus_row_max_scale, minus_row_max_scale),
                    )
                )
                tTMEM_LOADrS_ex2[k, j] = cute.math.exp2(
                    tTMEM_LOADrS_ex2[k, j], fastmath=True
                )
                tTMEM_LOADrS_ex2[k + 1, j] = cute.math.exp2(
                    tTMEM_LOADrS_ex2[k + 1, j], fastmath=True
                )
            tTMEM_STORErP_ex2[None, j].store(
                tTMEM_LOADrS_ex2[None, j].load().to(self.q_dtype)
            )
        tmem_store_atom = cute.make_copy_atom(
            tcgen05.St32x32bOp(tcgen05.Repetition(32)), self.qk_acc_dtype
        )
        tile_p_like_fp32 = tStS_slice.shape[1] // Float32.width * self.q_dtype.width
        tStS_P_layout = cute.composition(
            tStS_slice.layout,
            cute.make_layout((tStS_slice.shape[0], tile_p_like_fp32)),
        )
        tStS_P = cute.make_tensor(tStS_slice.iterator, tStS_P_layout)
        tScS_P_layout = cute.composition(
            tScS_slice.layout,
            cute.make_layout((tScS_slice.shape[0], tile_p_like_fp32)),
        )
        tScS_P = cute.make_tensor(tScS_slice.iterator, tScS_P_layout)
        tmem_tiled_store = tcgen05.make_tmem_copy(tmem_store_atom, tStS_P)
        thr_store = tmem_tiled_store.get_slice(thread_idx)
        tTMEM_STOREtP = thr_store.partition_D(tStS_P)
        tTMEM_STOREcS = thr_store.partition_S(tScS_P)
        tTMEM_STORErP_ = cute.make_tensor(
            cute.recast_ptr(tTMEM_STORErP.iterator, dtype=self.qk_acc_dtype),
            tTMEM_STOREcS.shape,
        )
        cute.copy(tmem_tiled_store, tTMEM_STORErP_, tTMEM_STOREtP)
        cute.arch.fence_view_async_tmem_store()

        p_handle.commit()
        acc_scale = corr_scale * 0.5
        row_sum *= acc_scale
        local_row_sum_0 = (row_sum, row_sum)
        local_row_sum_1 = (0.0, 0.0)
        local_row_sum_2 = (0.0, 0.0)
        local_row_sum_3 = (0.0, 0.0)
        reduction_unroll = 4
        frg_tile = cute.size(tTMEM_LOADrS) // reduction_unroll
        tTMEM_LOADrS_frg = cute.logical_divide(tTMEM_LOADrS, cute.make_layout(frg_tile))
        for j in cutlass.range_constexpr(0, cute.size(tTMEM_LOADrS_frg, mode=[0]), 2):
            local_row_sum_0 = cute.arch.add_packed_f32x2(
                local_row_sum_0, (tTMEM_LOADrS_frg[j, 0], tTMEM_LOADrS_frg[j + 1, 0])
            )
            local_row_sum_1 = cute.arch.add_packed_f32x2(
                local_row_sum_1, (tTMEM_LOADrS_frg[j, 1], tTMEM_LOADrS_frg[j + 1, 1])
            )
            local_row_sum_2 = cute.arch.add_packed_f32x2(
                local_row_sum_2, (tTMEM_LOADrS_frg[j, 2], tTMEM_LOADrS_frg[j + 1, 2])
            )
            local_row_sum_3 = cute.arch.add_packed_f32x2(
                local_row_sum_3, (tTMEM_LOADrS_frg[j, 3], tTMEM_LOADrS_frg[j + 1, 3])
            )
        local_row_sum_0 = cute.arch.add_packed_f32x2(local_row_sum_0, local_row_sum_1)
        local_row_sum_2 = cute.arch.add_packed_f32x2(local_row_sum_2, local_row_sum_3)
        local_row_sum_0 = cute.arch.add_packed_f32x2(local_row_sum_0, local_row_sum_2)
        row_sum = local_row_sum_0[0] + local_row_sum_0[1]
        return (
            row_max,
            row_sum,
            mma_s_consumer,
            p_mma_producer,
            s_corr_producer,
            nonlocal_ref,
            nonlocal_sum,
        )

    @cute.jit
    def _fold_leading_segments(
        self,
        tTMEM_LOADrS: cute.Tensor,
        num_segments: Int32,
        init: Float32,
        combine: cutlass.Constexpr[Callable],
    ) -> Float32:
        """Fold ``combine`` over the leading ``num_segments`` segments in order."""
        tTMEM_LOADrS_seg = cute.logical_divide(
            tTMEM_LOADrS, cute.make_layout(self.gather_block_size)
        )
        acc = init
        for seg in cutlass.range_constexpr(self.gather_blocks_per_tile):
            if Int32(seg) < num_segments:
                acc = combine(acc, tTMEM_LOADrS_seg[None, seg].load())
        return acc

    @cute.jit
    def _nonlocal_stats(
        self,
        tTMEM_LOADrS: cute.Tensor,
        old_row_max: Float32,
        old_row_sum: Float32,
        nonlocal_segments: Int32,
        scale: Float32,
    ) -> Tuple[Float32, Float32]:
        """Nonlocal (ref, sum) of a row from the local step's raw scores.

        Every earlier step is entirely nonlocal, so the running stats entering
        the local step seed the set; its leading ``nonlocal_segments`` segments
        complete it. The set takes its own max as the reference rather than
        P's, so a dominant local block cannot flush it to zero.
        """
        nonlocal_max = self._fold_leading_segments(
            tTMEM_LOADrS,
            nonlocal_segments,
            old_row_max,
            lambda acc, seg: fmax(acc, fmax_reduce(seg, arch=100)),
        )
        nonlocal_ref = nonlocal_max if nonlocal_max != -Float32.inf else Float32(0.0)
        minus_ref_scale = (0.0 - nonlocal_ref) * scale
        nonlocal_sum = self._fold_leading_segments(
            tTMEM_LOADrS,
            nonlocal_segments,
            old_row_sum
            * cute.math.exp2((old_row_max - nonlocal_ref) * scale, fastmath=True),
            lambda acc, seg: acc
            + fadd_reduce(
                cute.math.exp2(seg * scale + minus_ref_scale, fastmath=True),
                arch=100,
            ),
        )
        return nonlocal_ref, nonlocal_sum

    @cute.jit
    def correction_rescale(
        self,
        stats_args: tuple,
        o_args: tuple,
        epi_tile: cute.Tile,
    ) -> pipeline.PipelineConsumer:
        (s_corr_consumer, tStS, tScS) = stats_args
        (mma_o_consumer, tOtO_staged, cO_staged) = o_args
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * len(self.softmax_warp_ids))

        stats_handle = s_corr_consumer.wait_and_advance()
        tStS_slice = tStS[(None, None), 0, 0, stats_handle.index]
        tScS_slice = tScS[(None, None), 0, 0]
        stats_layout = cute.composition(
            tStS_slice.layout, cute.make_layout((tStS_slice.shape[0], 1))
        )
        stats_c_layout = cute.composition(
            tScS_slice.layout, cute.make_layout((tScS_slice.shape[0], 1))
        )
        tOtStats = cute.make_tensor(
            tStS_slice.iterator + self.tile_p_like_fp32, stats_layout
        )
        tOcStats = cute.make_tensor(tScS_slice.iterator, stats_c_layout)
        tmem_load_stats_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(1)),
            self.qk_acc_dtype,
        )
        tiled_tmem_load_stats = tcgen05.make_tmem_copy(tmem_load_stats_atom, tOtStats)
        thr_tmem_load_stats = tiled_tmem_load_stats.get_slice(thread_idx)
        tTMEM_LOADtStats = thr_tmem_load_stats.partition_S(tOtStats)
        tTMEM_LOADcStats = thr_tmem_load_stats.partition_D(tOcStats)
        tTMEM_LOADrStats = cute.make_rmem_tensor(
            tTMEM_LOADcStats.shape, self.qk_acc_dtype
        )
        cute.copy(tiled_tmem_load_stats, tTMEM_LOADtStats, tTMEM_LOADrStats)
        scale = tTMEM_LOADrStats[0]
        should_rescale = cute.arch.vote_ballot_sync(scale < 1.0) != 0
        stats_handle.release()
        o_handle = mma_o_consumer.wait_and_advance()
        if should_rescale:
            for iter in cutlass.range_constexpr(self.iterations_pv):
                tOtO = tOtO_staged[(None, None), 0, 0, iter]
                cO = cO_staged[None, None, iter]
                tOtO_epi = cute.zipped_divide(tOtO, epi_tile)
                cO_epi = cute.zipped_divide(cO, epi_tile)
                tmem_load_atom = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition(16)),
                    self.pv_acc_dtype,
                )
                tmem_tiled_load = tcgen05.make_tmem_copy(tmem_load_atom, tOtO_epi)
                thr_load = tmem_tiled_load.get_slice(thread_idx)
                tmem_store_copy_atom = cute.make_copy_atom(
                    tcgen05.St32x32bOp(tcgen05.Repetition(16)),
                    self.pv_acc_dtype,
                )
                tmem_tiled_store = tcgen05.make_tmem_copy(
                    tmem_store_copy_atom, tOtO_epi
                )
                thr_store = tmem_tiled_store.get_slice(thread_idx)
                tTMEM_LOADtO = thr_load.partition_S(tOtO_epi)
                tTMEM_LOADcO = thr_load.partition_D(cO_epi)
                tTMEM_STOREtO = thr_store.partition_D(tOtO_epi)
                tTMrO = cute.make_rmem_tensor_like(
                    cute.append(
                        cute.make_layout(tTMEM_LOADcO[None, 0, 0].shape),
                        cute.make_layout(
                            2, stride=cute.size(tTMEM_LOADcO[None, 0, 0].shape)
                        ),
                    ),
                    self.pv_acc_dtype,
                )
                tTMEM_LOADtO_0 = tTMEM_LOADtO[None, 0, 0]
                cute.copy(tmem_tiled_load, tTMEM_LOADtO_0, tTMrO[None, 0])
                iter_num = cute.size(tTMEM_LOADtO, mode=[1])
                for i in cutlass.range_constexpr(1, iter_num):
                    tTMEM_LOADtO_i = tTMEM_LOADtO[None, i, 0]
                    cute.copy(tmem_tiled_load, tTMEM_LOADtO_i, tTMrO[None, i % 2])
                    for j in cutlass.range_constexpr(
                        0, cute.size(tTMrO, mode=[0]), 2
                    ):
                        tTMrO[j, (i - 1) % 2], tTMrO[j + 1, (i - 1) % 2] = (
                            cute.arch.mul_packed_f32x2(
                                (tTMrO[j, (i - 1) % 2], tTMrO[j + 1, (i - 1) % 2]),
                                (scale, scale),
                            )
                        )
                    tTMEM_STOREtO_prev_i = tTMEM_STOREtO[None, i - 1, 0]
                    cute.copy(
                        tmem_tiled_store,
                        tTMrO[None, (i - 1) % 2],
                        tTMEM_STOREtO_prev_i,
                    )

                for j in cutlass.range_constexpr(
                    0, cute.size(tTMrO, mode=[0]), 2
                ):
                    tTMrO[j, (iter_num - 1) % 2], tTMrO[j + 1, (iter_num - 1) % 2] = (
                        cute.arch.mul_packed_f32x2(
                            (
                                tTMrO[j, (iter_num - 1) % 2],
                                tTMrO[j + 1, (iter_num - 1) % 2],
                            ),
                            (scale, scale),
                        )
                    )
                cute.copy(
                    tmem_tiled_store,
                    tTMrO[None, (iter_num - 1) % 2],
                    tTMEM_STOREtO[None, iter_num - 1, 0],
                )
            cute.arch.fence_view_async_tmem_store()
        o_handle.release()
        return mma_o_consumer, s_corr_consumer

    @cute.jit
    def correction_epilog(
        self,
        scale_output: Float32,
        sum_args: Tuple,
        o_args: Tuple,
    ) -> Tuple[pipeline.PipelineConsumer, pipeline.PipelineProducer]:
        (sum_consumer, sSum, row_sum_from_producer) = sum_args
        (
            mma_o_consumer,
            gO_tma,
            o_tma_dst_idx,
            sO,
            o_stage,
            kv_empty_mbar_ptr,
            tma_atom_O,
            tOtO_staged,
            tiled_mma_pv,
        ) = o_args
        tidx, _, _ = cute.arch.thread_idx()
        epilogue_group_threads: cutlass.Constexpr[int] = (
            self.threads_per_warp * len(self.correction_warp_ids)
        )
        epilogue_threads: cutlass.Constexpr[int] = (
            self.threads_per_warp
            * (len(self.softmax_warp_ids) + len(self.correction_warp_ids))
        )
        thread_idx = tidx % epilogue_group_threads
        if cutlass.const_expr(row_sum_from_producer is None):
            sum_handle = sum_consumer.wait_and_advance()
            row_sum = sSum[thread_idx]
            cute.arch.fence_view_async_shared()
            sum_handle.release()
        else:
            # Softmax threads already own the FP32 row sum in registers.
            row_sum = row_sum_from_producer
        row_sum_is_zero_or_nan = row_sum == 0.0 or row_sum != row_sum
        scale = scale_output / row_sum if not row_sum_is_zero_or_nan else 0.0
        o_handle = mma_o_consumer.wait_and_advance()
        corr_tile_size: cutlass.Constexpr[int] = 8 * 32 // self.o_dtype.width
        half_corr_tiles: cutlass.Constexpr[int] = self.mma_tiler_pv[1] // corr_tile_size
        epi_subtile = (self.o_tma_tile[0], corr_tile_size)
        thr_mma_pv = tiled_mma_pv.get_slice(0)
        # PVend has completed (mma_o_consumer), so the KV-ring stage of the
        # last tile is no longer read and can stage O.
        sO_stage = sO[None, None, o_stage]
        tOsO = thr_mma_pv.get_slice(0).partition_C(sO_stage)
        tOsO_epi = cute.logical_divide(tOsO, cute.make_layout(epi_subtile))
        cO_full = cute.make_identity_tensor(self.o_tma_tile)
        tOcO_full = thr_mma_pv.partition_C(cO_full)
        tOcO_epi = cute.logical_divide(tOcO_full, cute.make_layout(epi_subtile))
        corr_tiles: cutlass.Constexpr[int] = self.o_tma_tile[1] // corr_tile_size
        corr_tiles_per_group: cutlass.Constexpr[int] = corr_tiles // 2
        is_first_epilogue_group = tidx < Int32(epilogue_group_threads)
        for i in cutlass.range_constexpr(corr_tiles):
            participates = (
                is_first_epilogue_group and i < corr_tiles_per_group
            ) or (not is_first_epilogue_group and i >= corr_tiles_per_group)
            if participates:
                iter_pv: cutlass.Constexpr[int] = i // half_corr_tiles
                inner_i: cutlass.Constexpr[int] = i - iter_pv * half_corr_tiles
                tOtO_iter = tOtO_staged[(None, None), 0, 0, iter_pv]
                tOtO_iter_epi = cute.logical_divide(
                    tOtO_iter, cute.make_layout(epi_subtile)
                )
                tmem_copy_atom = sm100_utils.get_tmem_load_op(
                    self.mma_tiler_pv,
                    self.o_layout,
                    self.o_dtype,
                    self.pv_acc_dtype,
                    epi_subtile,
                    use_2cta_instrs=False,
                )
                tiled_tmem_load = tcgen05.make_tmem_copy(
                    tmem_copy_atom, tOtO_iter_epi[(None, None), 0]
                )
                thr_tmem_load = tiled_tmem_load.get_slice(thread_idx)
                smem_copy_atom = sm100_utils.get_smem_store_op(
                    self.o_layout,
                    self.o_dtype,
                    self.pv_acc_dtype,
                    tiled_tmem_load,
                )
                tiled_smem_store = cute.make_tiled_copy_D(
                    smem_copy_atom, tiled_tmem_load
                )
                tOsO_r2s = thr_tmem_load.partition_D(
                    tOsO_epi[(None, None), None]
                )
                tOcO = thr_tmem_load.partition_D(tOcO_epi[(None, None), None])
                tOtO_t2r = thr_tmem_load.partition_S(
                    tOtO_iter_epi[(None, None), None]
                )
                tOrO_frg = cute.make_rmem_tensor(
                    tOcO[None, 0, 0, i].shape, self.pv_acc_dtype
                )
                cute.copy(
                    tiled_tmem_load,
                    tOtO_t2r[None, 0, 0, inner_i],
                    tOrO_frg,
                )
                for j in cutlass.range_constexpr(0, cute.size(tOrO_frg), 2):
                    tOrO_frg[j], tOrO_frg[j + 1] = cute.arch.mul_packed_f32x2(
                        (tOrO_frg[j], tOrO_frg[j + 1]),
                        (scale, scale),
                    )
                copy_utils.cvt_copy(
                    tiled_smem_store,
                    tOrO_frg,
                    tOsO_r2s[None, 0, 0, i],
                )
        # O is out of TMEM: PV of the next work item may overwrite it while
        # the store below is still in flight.
        cute.arch.fence_view_async_tmem_load()
        o_handle.release()
        cute.arch.fence_view_async_shared()
        named_barrier_sync_unaligned(
            int(NamedBarrierFwdSm100.Epilogue), epilogue_threads
        )
        # The first correction warp stores O and returns the borrowed KV
        # stage, so softmax warps start the next work item without waiting
        # for the store; correction does not rescale on a work item's first
        # step, so the wait stays off the critical path.
        store_warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if store_warp == Int32(self.correction_warp_ids[0]):
            store_O, _, _ = copy_utils.tma_get_copy_fn(
                tma_atom_O,
                0,
                cute.make_layout(1),
                sO,
                gO_tma,
            )
            store_O(
                src_idx=o_stage,
                dst_idx=o_tma_dst_idx,
                cache_policy=Int64(copy_utils.L2_EVICT_FIRST),
            )
            cute.arch.cp_async_bulk_commit_group()
            # Only the SMEM read must finish before the stage is reloaded.
            cute.arch.cp_async_bulk_wait_group(0, read=True)
            cute.arch.sync_warp()
            if cute.arch.lane_idx() == Int32(0):
                cute.arch.mbarrier_arrive(kv_empty_mbar_ptr + o_stage)
        return mma_o_consumer, sum_consumer

    @cute.jit
    def store_sum_max(
        self,
        row_max,
        mLSE,
        row_sum,
        sSum,
        sum_producer,
        head_kv_coord,
        global_q,
        scale_softmax,
        mNonlocalLSE,
        nonlocal_ref,
        nonlocal_sum,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * len(self.softmax_warp_ids))
        sum_handle = sum_producer.acquire_and_advance()
        sSum[thread_idx] = row_sum
        cute.arch.fence_view_async_shared()
        sum_handle.commit()

        lse_coord = (tidx, ((global_q, head_kv_coord), Int32(0)))
        if cutlass.const_expr(mLSE is not None):
            lse_value = lse_from_stats(row_max, row_sum, scale_softmax)
            if cute.elem_less(tidx, Int32(128)):
                mLSE[lse_coord] = lse_value
        if cutlass.const_expr(mNonlocalLSE is not None):
            nonlocal_lse_value = lse_from_stats(
                nonlocal_ref, nonlocal_sum, scale_softmax
            )
            if cute.elem_less(tidx, Int32(128)):
                mNonlocalLSE[lse_coord] = nonlocal_lse_value
        return sum_producer
