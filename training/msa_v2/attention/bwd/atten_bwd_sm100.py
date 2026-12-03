# Copyright (c) 2025, Tri Dao.
import math
import operator
from functools import partial
from typing import Callable, NamedTuple, Optional

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, const_expr
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import PipelineAsync
from cutlass.utils import LayoutEnum
import cutlass.utils.blackwell_helpers as sm100_utils_basic
import cuda.bindings.driver as cuda

from msa_v2._common import copy_utils
from msa_v2._common import pipeline
from msa_v2._common import utils
from msa_v2._common.blackwell_helpers import gemm_ptx_w_idx
from msa_v2._common.cute_dsl_utils import assume_tensor_aligned
from msa_v2._common.named_barrier import NamedBarrierBwdSm100
from msa_v2._common.pack_gqa import pack_gqa_layout
from msa_v2._common.seqlen_info import SeqlenInfoQK
from msa_v2._common.tile_scheduler import (
    SM100_TMEM_CAPACITY_COLUMNS,
    SingleTileVarlenScheduler,
    TileSchedulerArguments,
)
from msa_v2._common.cute_dsl_utils import ParamsBase
from msa_v2._common import layout_utils
from msa_v2._common.barrier import ld_acquire, named_barrier_sync_unaligned, red_release
from msa_v2.attention.bwd import fp8_probability

LAYOUT_RANK_CONSTANT = 3


class QueryWork(NamedTuple):
    """One packed-GQA query of the persistent work sequence."""

    m_block: Int32
    head_idx: Int32
    batch_idx: Int32
    seqlen: SeqlenInfoQK
    global_q: Int32
    topk_len: Int32
    num_n_blocks: Int32


@cute.jit
def split_wg_dkdv(
    t: cute.Tensor, num_warp_groups: cutlass.Constexpr[int], wg_idx: Int32
) -> cute.Tensor:
    if cutlass.const_expr(cute.rank(t.layout) == LAYOUT_RANK_CONSTANT):
        p = cute.composition(
            t,
            cute.make_layout(
                (
                    t.shape[0],
                    t.shape[1],
                    (num_warp_groups, cute.size(t, mode=[2]) // num_warp_groups),
                )
            ),
        )
        return p[None, None, (wg_idx, None)]
    p = cute.composition(
        t,
        cute.make_layout(
            (
                t.shape[0],
                t.shape[1],
                t.shape[2],
                (num_warp_groups, cute.size(t, mode=[3]) // num_warp_groups),
            )
        ),
    )
    return p[None, None, None, (wg_idx, None)]


class SparseAttentionBackwardSm100(
    fp8_probability.SparseAttentionQatBackwardMixin
):
    """SM100 hd256 sparse varlen KV-shared backward, QdO outer / KV inner."""

    def __init__(
        self,
        head_dim: int = 256,
        head_dim_v: Optional[int] = None,
        tile_m: int = 128,
        tile_n: int = 64,
        qhead_per_kvhead: int = 1,
        sparse_block_size: int = 64,
        is_causal: bool = False,
        deterministic: bool = False,
        sparse_attn_p_mode: bool = False,
        fuse_preprocess: bool = False,
        persistent: bool = False,
    ):
        head_dim_v = 192 if head_dim_v is None else head_dim_v
        assert head_dim == 256 and head_dim_v == 192
        assert tile_m == 128 and tile_n == 64
        assert qhead_per_kvhead >= 1
        assert tile_m % qhead_per_kvhead == 0
        self.tile_hdim = head_dim
        self.tile_hdimv = head_dim_v
        self.zero_dO_prefix = head_dim_v < head_dim
        self.k_tile = 64
        assert head_dim % self.k_tile == 0
        self.k_subtiles_qk = head_dim // self.k_tile
        self.tile_m = tile_m
        self.tile_n = tile_n
        self.cta_group_size = 1
        self.cta_tiler = (tile_m, tile_n, self.tile_hdim)
        # S = Q @ K.T and dP = dO @ V.T keep physical MMA M=128.
        self.mma_tiler_qk = (tile_m, tile_n, self.tile_hdim)
        self.dP_hdim = self.tile_hdimv
        self.mma_tiler_dov = (tile_m, tile_n, self.dP_hdim)
        # dV_chunk.T and dK_chunk.T are physical [D_CHUNK, N].
        self.d_chunk = 128
        self.d_tail = head_dim_v - self.d_chunk
        assert self.d_tail > 0 and self.d_tail <= self.d_chunk
        self.d_tail_mma = self.d_chunk
        self.mma_tiler_dop = (self.d_chunk, tile_n, tile_m)
        self.mma_tiler_dop_tail = (self.d_tail_mma, tile_n, tile_m)
        self.mma_tiler_qds = (self.d_chunk, tile_n, tile_m)
        # dQ = dS_scaled @ K is physical [M, D].
        self.mma_tiler_dsk = (tile_m, self.tile_hdim, tile_n)
        self.acc_dtype = Float32
        self.cluster_shape_mn = (1, 1)
        assert sparse_block_size in (16, 32, 64, 128)
        if sparse_attn_p_mode and sparse_block_size != 16:
            raise NotImplementedError(
                "MSA v2 FP8 probability backward requires sparse_block_size=16"
            )
        self.qhead_per_kvhead = qhead_per_kvhead
        self.sparse_block_size = sparse_block_size
        self.gather_blocks_per_tile = tile_n // sparse_block_size if sparse_block_size < tile_n else 1
        self.tiles_per_sparse_block = sparse_block_size // tile_n if sparse_block_size > tile_n else 1
        self.tma_sparse_block_size = sparse_block_size if sparse_block_size < tile_n else tile_n
        self.dkv_lock_rows = min(sparse_block_size, tile_n)
        self.sync_units_per_dkv_lock = self.dkv_lock_rows // 16
        self.dkv_locks_per_tile = tile_n // self.dkv_lock_rows
        self.pack_gqa = qhead_per_kvhead > 1
        self.is_causal = is_causal
        self.deterministic = deterministic
        self.sparse_attn_p_mode = sparse_attn_p_mode
        # The nondeterministic BF16 path uses both: the preprocess (dPsum, LSE*log2e) is computed
        # inside this kernel, and CTAs are static-persistent (each walks queries tile_idx,
        # tile_idx + grid, ...) with every pipeline running across queries, so a query's loads
        # and first tiles overlap the previous query's dKV reduction and dQ epilogue.
        if fuse_preprocess != persistent:
            raise NotImplementedError("fused preprocess and persistent CTAs are used together")
        if persistent and (deterministic or sparse_attn_p_mode):
            raise NotImplementedError("persistent backward is only used by the nondeterministic BF16 path")
        self.fuse_preprocess = fuse_preprocess
        self.persistent = persistent
        self.use_smem_dS_for_mma_dK = True
        self.buffer_align_bytes = 1024
        self.tmem_alloc_cols = SM100_TMEM_CAPACITY_COLUMNS

        self.compute_warp_ids = (4, 5, 6, 7, 8, 9, 10, 11)
        self.reduce_warp_ids = (0, 1, 2, 3)
        self.dq_reduce_warp_count = 4
        self.mma_warp_id = 12
        self.load_warp_id = 13
        self.score_warp_id = 14
        self.empty_warp_ids = (15,)
        # Persistent CTAs re-zero the dO prefix once per query on the empty warp alone; the
        # score warp is already running the next query's S MMAs by then.
        self.zero_dO_warp_ids = (15,) if self.persistent else (14, 15)
        self.threads_per_cta = cute.arch.WARP_SIZE * len(
            (
                *self.reduce_warp_ids,
                *self.compute_warp_ids,
                self.mma_warp_id,
                self.load_warp_id,
                self.score_warp_id,
                *self.empty_warp_ids,
            )
        )
        self.compute_sync_barrier = cutlass.pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierBwdSm100.Compute),
            num_threads=len(self.compute_warp_ids) * cute.arch.WARP_SIZE,
        )
        self.reduce_sync_barrier = cutlass.pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierBwdSm100.dQaccReduce),
            num_threads=len(self.reduce_warp_ids) * cute.arch.WARP_SIZE,
        )
        # The dO-prefix zeroing warps and the gradient MMA warp that consumes the prefix.
        self.manual_dO_sync_barrier = cutlass.pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierBwdSm100.ManualDO),
            num_threads=(len(self.zero_dO_warp_ids) + 1) * cute.arch.WARP_SIZE,
        )

        # TMEM contract from design_gqa128_bwd_1cta.md.
        self.tmem_S_offset = 0
        self.tmem_dP_offset = 64
        self.tmem_dQ_offset = 128
        self.tmem_dKV_offset = 384
        self.tmem_dKV_stage0_offset = 384
        self.tmem_dKV_stage1_offset = 448
        self.tmem_P_offset = self.tmem_S_offset
        self.tmem_dS_offset = self.tmem_dP_offset
        self.tmem_dV_offset = self.tmem_dKV_offset
        self.tmem_dK_offset = self.tmem_dKV_offset
        assert self.tmem_dQ_offset + self.tile_hdim <= self.tmem_dKV_offset
        assert self.tmem_dKV_stage1_offset + self.tile_n <= self.tmem_alloc_cols

        self.num_regs_compute = 128
        self.num_regs_reduce = 152
        self.num_regs_load = 104
        self.num_regs_mma = 104
        self.num_regs_score = 104
        self.num_regs_empty = 24

    def _setup_attributes(self):
        self.Q_stage = 1
        self.dO_stage = 1
        self.KV_stage = 2
        self.single_stage = 1
        self.dKV_stage = 2
        self.dK_reduce_ncol = self.d_chunk
        self.num_epi_stages_dkv_reduce = self.tile_hdim // self.d_chunk
        self.cta_group = tcgen05.CtaGroup.ONE

    def _get_tiled_mma(self):
        tiled_mma_S = sm100_utils_basic.make_trivial_tiled_mma(
            self.q_dtype,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_qk[:2],
        )
        tiled_mma_dP = sm100_utils_basic.make_trivial_tiled_mma(
            self.do_dtype,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_dov[:2],
        )
        tiled_mma_dV = sm100_utils_basic.make_trivial_tiled_mma(
            self.do_dtype,
            tcgen05.OperandMajorMode.MN,
            tcgen05.OperandMajorMode.MN,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_dop[:2],
        )
        if self.d_tail_mma == self.d_chunk:
            tiled_mma_dV_tail = tiled_mma_dV
        else:
            tiled_mma_dV_tail = sm100_utils_basic.make_trivial_tiled_mma(
                self.do_dtype,
                tcgen05.OperandMajorMode.MN,
                tcgen05.OperandMajorMode.MN,
                self.acc_dtype,
                self.cta_group,
                self.mma_tiler_dop_tail[:2],
            )
        tiled_mma_dK = sm100_utils_basic.make_trivial_tiled_mma(
            self.q_dtype,
            tcgen05.OperandMajorMode.MN,
            tcgen05.OperandMajorMode.MN,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_qds[:2],
        )
        tiled_mma_dQ = sm100_utils_basic.make_trivial_tiled_mma(
            self.k_dtype,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.MN,
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_dsk[:2],
        )
        return (
            tiled_mma_S,
            tiled_mma_dP,
            tiled_mma_dK,
            tiled_mma_dV,
            tiled_mma_dV_tail,
            tiled_mma_dQ,
        )

    def _setup_smem_layout(self):
        sQ_layout = sm100_utils_basic.make_smem_layout_a(
            self.tiled_mma_S,
            self.mma_tiler_qk,
            self.q_dtype,
            self.Q_stage,
        )
        self.sQ_layout = sQ_layout
        sKV_layout = sm100_utils_basic.make_smem_layout_b(
            self.tiled_mma_S,
            self.mma_tiler_qk,
            self.k_dtype,
            self.KV_stage,
        )
        self.sKV_layout = sKV_layout
        self.sKV_sparse_load_layout = cute.make_composed_layout(
            sKV_layout.inner,
            0,
            cute.make_layout(
                (
                    self.tma_sparse_block_size,
                    self.k_tile,
                    (self.KV_stage, self.k_subtiles_qk, self.gather_blocks_per_tile),
                ),
                stride=(
                    self.k_tile,
                    1,
                    (
                        self.tile_n * self.tile_hdim,
                        self.tile_n * self.k_tile,
                        self.tma_sparse_block_size * self.k_tile,
                    ),
                ),
            ),
        )
        sdO_tma_mma_layout = sm100_utils_basic.make_smem_layout_a(
            self.tiled_mma_dP,
            self.mma_tiler_dov,
            self.do_dtype,
            self.dO_stage,
        )
        sdO_tma_layout = sdO_tma_mma_layout
        sdO_dP_layout = sdO_tma_mma_layout
        self.sdO_tma_layout = sdO_tma_layout
        self.sdO_dP_layout = sdO_dP_layout
        self.sdO_layout = sQ_layout
        sV_layout = cute.make_composed_layout(
            sKV_layout.inner,
            0,
            cute.make_layout(
                (
                    (self.tile_n, 16),
                    1,
                    (4, self.tile_hdimv // self.k_tile),
                    self.KV_stage,
                ),
                stride=(
                    (self.k_tile, 1),
                    0,
                    (16, self.tile_n * self.k_tile),
                    self.tile_n * self.tile_hdim,
                ),
            ),
        )
        self.sV_shared_layout = sV_layout
        sdOt_layout = sm100_utils_basic.make_smem_layout_a(
            self.tiled_mma_dV,
            self.mma_tiler_dop,
            self.do_dtype,
            self.dO_stage,
        )
        self.sdOt_layout = sdOt_layout
        if self.d_tail_mma == self.d_chunk:
            sdOt_tail_layout = sdOt_layout
        else:
            sdOt_tail_layout = sm100_utils_basic.make_smem_layout_a(
                self.tiled_mma_dV_tail,
                self.mma_tiler_dop_tail,
                self.do_dtype,
                self.dO_stage,
            )
        self.sdOt_tail_layout = sdOt_tail_layout
        sP_layout = sm100_utils_basic.make_smem_layout_b(
            self.tiled_mma_dV,
            self.mma_tiler_dop,
            self.q_dtype,
            1,
        )
        self.sP_layout = cute.slice_(sP_layout, (None, None, None, 0))
        sQt_layout = sm100_utils_basic.make_smem_layout_a(
            self.tiled_mma_dK,
            self.mma_tiler_qds,
            self.q_dtype,
            self.Q_stage,
        )
        self.sQt_layout = sQt_layout
        sdSt_layout = sm100_utils_basic.make_smem_layout_b(
            self.tiled_mma_dK,
            self.mma_tiler_qds,
            self.ds_dtype,
            1,
        )
        self.sdSt_layout = cute.slice_(sdSt_layout, (None, None, None, 0))
        sdS_layout = sm100_utils_basic.make_smem_layout_a(
            self.tiled_mma_dQ,
            self.mma_tiler_dsk,
            self.ds_dtype,
            1,
        )
        self.sdS_layout = cute.slice_(sdS_layout, (None, None, None, 0))
        sKt_layout = sm100_utils_basic.make_smem_layout_b(
            self.tiled_mma_dQ,
            self.mma_tiler_dsk,
            self.k_dtype,
            self.KV_stage,
        )
        self.sKt_shared_layout = sKt_layout
        self.sLSE_layout = cute.make_layout(
            shape=(self.tile_m, self.Q_stage), stride=(1, cute.round_up(self.tile_m, 64))
        )
        self.sdPsum_layout = cute.make_layout(
            shape=(self.tile_m, self.dO_stage),
            stride=(1, cute.round_up(self.tile_m, 64)),
        )

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mKV: cute.Tensor,
        mdO: cute.Tensor,
        mLSE: cute.Tensor,
        mdPsum: cute.Tensor,
        mQ2KIndices: cute.Tensor,
        mTopkLength: cute.Tensor,
        mdQ: cute.Tensor,
        mdKVaccum: cute.Tensor,
        mWriteOrder: Optional[cute.Tensor],
        mDkvSemaphore: Optional[cute.Tensor],
        softmax_scale: Float32,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor] = None,
        mO: Optional[cute.Tensor] = None,
        stream: cuda.CUstream = None,
    ):
        if const_expr(mCuSeqlensQ is None or mCuSeqlensK is None):
            raise TypeError("SM100 pro backward requires varlen cu_seqlens_q/cu_seqlens_k")
        if const_expr(self.fuse_preprocess):
            if const_expr(mO is None or mdPsum is not None):
                raise TypeError("fused preprocess takes O and natural-log LSE instead of dPsum")
            if const_expr(mO.element_type != mdO.element_type):
                raise TypeError("O and dO must share dtype")
            mO = assume_tensor_aligned(mO)

        self.q_dtype = mQ.element_type
        self.k_dtype = mKV.element_type
        self.v_dtype = mKV.element_type
        self.do_dtype = mdO.element_type
        self.lse_dtype = mLSE.element_type
        self.dpsum_dtype = Float32 if const_expr(mdPsum is None) else mdPsum.element_type
        self.dq_dtype = mdQ.element_type
        self.dk_dtype = mdKVaccum.element_type
        self.dv_dtype = mdKVaccum.element_type
        self.ds_dtype = self.q_dtype
        if const_expr(self.deterministic):
            if const_expr(mWriteOrder is None or mDkvSemaphore is None):
                raise TypeError("deterministic backward requires write-order and semaphore tensors")
            if const_expr(mWriteOrder.element_type != Int64):
                raise TypeError("write-order metadata must be int64")
            if const_expr(mDkvSemaphore.element_type != Int32):
                raise TypeError("dKV semaphore must be int32")

        mdQ, mdKVaccum = [assume_tensor_aligned(t) for t in (mdQ, mdKVaccum)]

        # (total, h, d) -> (total, d, h)
        mQ, mKV, mdO, mdQ = [
            layout_utils.select(t, mode=[0, 2, 1]) for t in (mQ, mKV, mdO, mdQ)
        ]
        # (h, total_rounded) -> (total_rounded, h)
        mLSE = layout_utils.select(mLSE, mode=[1, 0])
        if const_expr(mdPsum is not None):
            mdPsum = layout_utils.select(mdPsum, mode=[1, 0])
        if const_expr(self.pack_gqa):
            nheads_kv = mKV.shape[2]
            mQ = pack_gqa_layout(mQ, self.qhead_per_kvhead, nheads_kv, head_idx=2)
            mdO = pack_gqa_layout(mdO, self.qhead_per_kvhead, nheads_kv, head_idx=2)
            mdQ = pack_gqa_layout(mdQ, self.qhead_per_kvhead, nheads_kv, head_idx=2)
        # (h, total_k_rounded * d) -> (total_k_rounded * d, h)
        mdKVaccum = layout_utils.select(mdKVaccum, mode=[1, 0])

        self._setup_attributes()
        if const_expr(self.persistent and self.dO_stage != 1):
            # The dQ epilogue stages through, and then releases, dO's only SMEM stage.
            raise NotImplementedError("persistent backward expects a single dO stage")
        (
            self.tiled_mma_S,
            self.tiled_mma_dP,
            self.tiled_mma_dK,
            self.tiled_mma_dV,
            self.tiled_mma_dV_tail,
            self.tiled_mma_dQ,
        ) = self._get_tiled_mma()
        self._setup_smem_layout()

        self.cluster_shape_mnk = (1, 1, 1)
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (self.tiled_mma_S.thr_id.shape,),
        )

        tma_load_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
        tma_atom_Q, tma_tensor_Q = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op,
            mQ,
            cute.select(self.sQ_layout, mode=[0, 1, 2]),
            self.mma_tiler_qk,
            self.tiled_mma_S,
            self.cluster_layout_vmnk.shape,
        )
        KV_tma_op = sm100_utils_basic.cluster_shape_to_tma_atom_B(
            self.cluster_shape_mnk, self.tiled_mma_S.thr_id
        )
        tma_atom_KV, tma_tensor_KV = cute.nvgpu.make_tiled_tma_atom_B(
            KV_tma_op,
            mKV,
            cute.select(self.sKV_layout, mode=[0, 1, 2]),
            self.mma_tiler_qk,
            self.tiled_mma_S,
            self.cluster_layout_vmnk.shape,
        )
        tma_atom_KV_sparse, tma_tensor_KV_sparse = cpasync.make_tiled_tma_atom(
            tma_load_op,
            mKV,
            self.sKV_sparse_load_layout,
            (self.tma_sparse_block_size, self.k_tile),
        )
        tma_atom_dO, tma_tensor_dO = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op,
            mdO,
            cute.select(self.sdO_tma_layout, mode=[0, 1, 2]),
            self.mma_tiler_dov,
            self.tiled_mma_dP,
            self.cluster_layout_vmnk.shape,
        )

        num_dq_epi_wgs = 1
        if const_expr(self.deterministic):
            self.dq_tmem_load_cols = 32
            self.sdQ_epi_tile = (self.tile_m, self.dq_tmem_load_cols)
        else:
            self.dq_tmem_load_cols = 32
            self.sdQ_epi_tile = (self.tile_m, self.tile_hdim)
        self.num_epi_stages_dq = self.tile_hdim // self.dq_tmem_load_cols
        self.sdQ_layout = sm100_utils_basic.make_smem_layout_epi(
            self.dq_dtype,
            LayoutEnum.ROW_MAJOR,
            self.sdQ_epi_tile,
            num_dq_epi_wgs,
        )
        tma_store_op = cpasync.CopyBulkTensorTileS2GOp()
        tma_atom_dQ, tma_tensor_dQ = cpasync.make_tiled_tma_atom(
            tma_store_op,
            mdQ,
            cute.select(self.sdQ_layout, mode=[0, 1]),
            self.sdQ_epi_tile,
        )

        dO_copy_bytes = cute.size_in_bytes(
            self.do_dtype,
            cute.select(self.sdO_tma_layout, mode=[0, 1, 2]),
        )
        self.tma_copy_bytes = {
            "Q": cute.size_in_bytes(self.q_dtype, cute.select(self.sQ_layout, mode=[0, 1, 2])),
            "KV": cute.size_in_bytes(self.k_dtype, cute.select(self.sKV_layout, mode=[0, 1, 2])),
            "dO": dO_copy_bytes,
            "LSE": self.tile_m * Float32.width // 8,
            "dPsum": self.tile_m * Float32.width // 8,
            "dKVacc": self.tile_n * self.dK_reduce_ncol * Float32.width // 8,
        }
        self.sQ_storage_elems = max(
            cute.cosize(self.sQ_layout),
            cute.cosize(self.sQt_layout),
        )
        self.sKV_storage_elems = max(
            cute.cosize(self.sKV_layout),
            cute.cosize(self.sKV_sparse_load_layout),
            cute.cosize(self.sV_shared_layout),
            cute.cosize(self.sKt_shared_layout),
        )
        self.sdO_storage_elems = max(
            cute.cosize(self.sdO_layout),
            cute.cosize(self.sdO_tma_layout),
            cute.cosize(self.sdOt_layout),
        )
        self.sdS_storage_elems = max(
            cute.cosize(self.sdSt_layout),
            cute.cosize(self.sdS_layout),
        )
        @cute.struct
        class SharedStorage:
            Q_mbar_ptr: cute.struct.MemRange[Int64, 2 * self.Q_stage]
            KV_mbar_ptr: cute.struct.MemRange[Int64, 2 * self.KV_stage]
            dO_mbar_ptr: cute.struct.MemRange[Int64, 2 * self.dO_stage]
            LSE_mbar_ptr: cute.struct.MemRange[Int64, 2 * self.Q_stage]
            dPsum_mbar_ptr: cute.struct.MemRange[Int64, 2 * self.dO_stage]
            S_mbar_ptr: cute.struct.MemRange[Int64, 2]
            P_mbar_ptr: cute.struct.MemRange[Int64, 2]
            dP_mbar_ptr: cute.struct.MemRange[Int64, 2]
            dS_mbar_ptr: cute.struct.MemRange[Int64, 2]
            dKV_mbar_ptr: cute.struct.MemRange[Int64, 2 * self.dKV_stage]
            dQ_mbar_ptr: cute.struct.MemRange[Int64, 2]
            tmem_holding_buf: Int32
            tmem_dealloc_mbar_ptr: Int64
            sQ: cute.struct.Align[
                cute.struct.MemRange[self.q_dtype, self.sQ_storage_elems],
                self.buffer_align_bytes,
            ]
            sKV: cute.struct.Align[
                cute.struct.MemRange[self.k_dtype, self.sKV_storage_elems],
                self.buffer_align_bytes,
            ]
            sdO: cute.struct.Align[
                cute.struct.MemRange[self.do_dtype, self.sdO_storage_elems],
                self.buffer_align_bytes,
            ]
            sP: cute.struct.Align[
                cute.struct.MemRange[self.q_dtype, cute.cosize(self.sP_layout)],
                self.buffer_align_bytes,
            ]
            sdS: cute.struct.Align[
                cute.struct.MemRange[self.ds_dtype, self.sdS_storage_elems],
                128,
            ]
            sLSE: cute.struct.Align[
                cute.struct.MemRange[self.lse_dtype, cute.cosize(self.sLSE_layout)],
                128,
            ]
            sdPsum: cute.struct.Align[
                cute.struct.MemRange[self.dpsum_dtype, cute.cosize(self.sdPsum_layout)],
                128,
            ]
            sSparseKvMeta: cute.struct.Align[
                cute.struct.MemRange[Int32, self.gather_blocks_per_tile],
                128,
            ]
            sMaskKvMeta: cute.struct.Align[
                cute.struct.MemRange[Int32, self.gather_blocks_per_tile],
                128,
            ]
            sDkvSyncUnit: cute.struct.Align[
                cute.struct.MemRange[Int32, 4],
                16,
            ]
            sDkvWriterRank: cute.struct.Align[
                cute.struct.MemRange[Int32, 4],
                16,
            ]

        self.shared_storage = SharedStorage

        LOG2_E = math.log2(math.e)
        softmax_scale_log2 = softmax_scale * LOG2_E
        TileScheduler = SingleTileVarlenScheduler
        tile_sched_args = TileSchedulerArguments(
            cute.ceil_div(cute.size(mQ.shape[0]), self.tile_m),
            cute.size(mQ.shape[2]),
            cute.size(mCuSeqlensQ.shape[0] - 1),
            1,
            cute.size(mKV.shape[0]),
            mQ.shape[1],
            mKV.shape[1],
            total_q=cute.size(mTopkLength.shape[1]),
            tile_shape_mn=self.cta_tiler[:2],
            mCuSeqlensQ=mCuSeqlensQ,
            qhead_per_kvhead_packgqa=self.qhead_per_kvhead if const_expr(self.pack_gqa) else 1,
            element_size=self.k_dtype.width // 8,
            head_swizzle=self.deterministic,
            use_global_q_direct=self.pack_gqa,
            is_persistent=self.persistent,
        )
        tile_sched_params = TileScheduler.to_underlying_arguments(tile_sched_args)
        grid_dim = TileScheduler.get_grid_shape(tile_sched_params)

        self.kernel(
            tma_tensor_Q,
            tma_tensor_KV,
            tma_tensor_KV_sparse,
            tma_tensor_dO,
            mLSE,
            mdPsum,
            mQ2KIndices,
            mTopkLength,
            tma_tensor_dQ,
            mdQ,
            mdKVaccum,
            mWriteOrder,
            mDkvSemaphore,
            tma_atom_Q,
            tma_atom_KV,
            tma_atom_KV_sparse,
            tma_atom_dO,
            tma_atom_dQ,
            self.sQ_layout,
            self.sQt_layout,
            self.sKV_layout,
            self.sKV_sparse_load_layout,
            self.sKt_shared_layout,
            self.sV_shared_layout,
            self.sP_layout,
            self.sLSE_layout,
            self.sdPsum_layout,
            self.sdO_layout,
            self.sdO_tma_layout,
            self.sdO_dP_layout,
            self.sdOt_layout,
            self.sdOt_tail_layout,
            self.sdSt_layout,
            self.sdS_layout,
            self.sdQ_layout,
            self.tiled_mma_S,
            self.tiled_mma_dP,
            self.tiled_mma_dV,
            self.tiled_mma_dV_tail,
            self.tiled_mma_dK,
            self.tiled_mma_dQ,
            softmax_scale,
            softmax_scale_log2,
            mCuSeqlensQ,
            mCuSeqlensK,
            mFragmentIndices,
            mO,
            tile_sched_params,
            TileScheduler,
        ).launch(
            grid=grid_dim,
            block=[self.threads_per_cta, 1, 1],
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def load_stats(
        self,
        copy_atom_stats: cute.CopyAtom,
        gStats: cute.Tensor,
        sStats: cute.Tensor,
        pipeline_stats: PipelineAsync,
        producer_state: cutlass.pipeline.PipelineState,
        m_block: Int64,
    ):
        pipeline_stats.producer_acquire(producer_state)
        with cute.arch.elect_one():
            cute.copy(
                copy_atom_stats,
                gStats[None, m_block],
                sStats[None, producer_state.index],
                mbar_ptr=pipeline_stats.producer_get_barrier(producer_state),
            )

    @cute.jit
    def split_wg(
        self,
        t: cute.Tensor,
        wg_idx: cutlass.Int32,
        num_wg: cutlass.Constexpr[int],
    ):
        reduced_shape = cute.product_each(t.shape)
        rank = len(reduced_shape)
        if const_expr(reduced_shape[1] > 1):
            assert rank >= 2, "Need rank >= 2 for t in split_wg"
            t = cute.logical_divide(t, (reduced_shape[0], reduced_shape[1] // num_wg))
            coord = (None, (None, wg_idx)) + (None,) * (rank - 2)
        else:
            assert rank >= 3, "Need rank >= 3 for t in split_wg"
            if const_expr(rank == 3):
                t = cute.logical_divide(
                    t, (reduced_shape[0], reduced_shape[1], reduced_shape[2] // num_wg)
                )
                coord = (
                    None,
                    None,
                    (None, wg_idx),
                ) + (None,) * (rank - 3)
            else:
                t = cute.logical_divide(
                    t,
                    (
                        reduced_shape[0],
                        reduced_shape[1],
                        reduced_shape[2],
                        reduced_shape[3] // num_wg,
                    ),
                )
                coord = (
                    None,
                    None,
                    None,
                    (None, wg_idx),
                ) + (None,) * (rank - 4)
        return t[coord]

    @cute.jit
    def zero_dO_prefix_to_smem(self, sdO: cute.Tensor, worker_idx: Int32):
        lane_idx = cute.arch.lane_idx()
        sdO_logical = cute.composition(
            sdO,
            cute.make_ordered_layout((self.tile_m, self.tile_hdim), (0, 1)),
        )
        vec_elems = 8
        zero_vec = cute.make_rmem_tensor((vec_elems,), self.do_dtype)
        for i in cutlass.range_constexpr(vec_elems):
            zero_vec[i] = Float32(0.0).to(self.do_dtype)
        for row_group in cutlass.range_constexpr(
            self.tile_m // (cute.arch.WARP_SIZE * len(self.zero_dO_warp_ids))
        ):
            m_local = (
                Int32(row_group * cute.arch.WARP_SIZE * len(self.zero_dO_warp_ids))
                + worker_idx * Int32(cute.arch.WARP_SIZE)
                + lane_idx
            )
            for d_vec in cutlass.range_constexpr(
                (self.tile_hdim - self.tile_hdimv) // vec_elems
            ):
                dst_vec = cute.tiled_divide(
                    sdO_logical[m_local, None],
                    (vec_elems,),
                )[None, Int32(d_vec)]
                cute.autovec_copy(zero_vec, dst_vec)
        cute.arch.fence_view_async_shared()
        cute.arch.sync_warp()

    @cute.jit
    def _sparse_tiles_per_block(self) -> Int32:
        return Int32(self.tiles_per_sparse_block)

    @cute.jit
    def _sparse_blocks_per_tile(self) -> Int32:
        return Int32(self.gather_blocks_per_tile)

    @cute.jit
    def _get_topk_len(
        self,
        mTopkLength: cute.Tensor,
        head_idx: Int32,
        global_q: Int32,
    ) -> Int32:
        return mTopkLength[head_idx, global_q]

    @cute.jit
    def _get_sparse_num_n_blocks(self, topk_len: Int32) -> Int32:
        if const_expr(self.sparse_block_size < self.tile_n):
            gather = self._sparse_blocks_per_tile()
            return (topk_len + gather - Int32(1)) // gather
        return topk_len * self._sparse_tiles_per_block()

    @cute.jit
    def _get_sparse_num_n_blocks_causal(
        self,
        mQ2KIndices: cute.Tensor,
        topk_len: Int32,
        head_idx: Int32,
        global_q: Int32,
        seqlen: SeqlenInfoQK,
    ) -> Int32:
        num_n_blocks = self._get_sparse_num_n_blocks(topk_len)
        if const_expr(not self.is_causal or self.sparse_block_size <= self.tile_n):
            return num_n_blocks

        if topk_len > Int32(0):
            last_entry = topk_len - Int32(1)
            kv_block = mQ2KIndices[head_idx, global_q, last_entry]
            q_local = global_q - seqlen.offset_q
            causal_limit = q_local + seqlen.seqlen_k - seqlen.seqlen_q
            last_subtile_start = (
                kv_block * Int32(self.sparse_block_size)
                + (self._sparse_tiles_per_block() - Int32(1)) * Int32(self.tile_n)
            )
            if last_subtile_start > causal_limit:
                num_n_blocks -= Int32(1)
        return num_n_blocks

    @cute.jit
    def _get_sparse_entry_for_col(
        self,
        n_iter: Int32,
        n_local: Int32,
    ) -> tuple[Int32, Int32]:
        if const_expr(self.sparse_block_size < self.tile_n):
            gather = self._sparse_blocks_per_tile()
            segment = n_local // Int32(self.sparse_block_size)
            inner = n_local - segment * Int32(self.sparse_block_size)
            return n_iter * gather + segment, inner
        tiles_per_sparse_block = self._sparse_tiles_per_block()
        sparse_entry = n_iter // tiles_per_sparse_block
        subtile = n_iter - sparse_entry * tiles_per_sparse_block
        inner = subtile * Int32(self.tile_n) + n_local
        return sparse_entry, inner

    @cute.jit
    def _get_sparse_k_idx(
        self,
        mQ2KIndices: cute.Tensor,
        topk_len: Int32,
        head_idx: Int32,
        global_q: Int32,
        n_iter: Int32,
        n_local: Int32,
    ) -> tuple[Int32, cutlass.Boolean]:
        sparse_entry, inner = self._get_sparse_entry_for_col(n_iter, n_local)
        kv_block = Int32(0)
        if sparse_entry < topk_len:
            kv_block = mQ2KIndices[head_idx, global_q, sparse_entry]
        valid = sparse_entry < topk_len
        k_idx = kv_block * Int32(self.sparse_block_size) + inner
        return k_idx, valid

    @cute.jit
    def _get_sparse_k_idx_from_meta_unchecked(
        self,
        sSparseKvMeta: cute.Tensor,
        n_iter: Int32,
        n_local: Int32,
    ) -> Int32:
        _, inner = self._get_sparse_entry_for_col(n_iter, n_local)
        if const_expr(self.sparse_block_size < self.tile_n):
            meta_entry = n_local // Int32(self.sparse_block_size)
        else:
            meta_entry = Int32(0)
        kv_block = sSparseKvMeta[meta_entry]
        return kv_block * Int32(self.sparse_block_size) + inner

    @cute.jit
    def _get_sparse_n_block(
        self,
        mQ2KIndices: cute.Tensor,
        head_idx: Int32,
        global_q: Int32,
        n_iter: Int32,
    ) -> Int32:
        sparse_entry, inner = self._get_sparse_entry_for_col(n_iter, Int32(0))
        kv_block = Int32(0)
        kv_block = mQ2KIndices[head_idx, global_q, sparse_entry]
        if const_expr(self.sparse_block_size >= self.tile_n):
            tiles_per_sparse_block = self._sparse_tiles_per_block()
            subtile = inner // Int32(self.tile_n)
            return kv_block * tiles_per_sparse_block + subtile
        block_start = kv_block * Int32(self.sparse_block_size) + inner
        return block_start // Int32(self.tile_n)

    @cute.jit
    def reg_to_smem_tiled(
        self,
        regs: cute.Tensor,
        smem: cute.Tensor,
        tiler_mn: cutlass.Constexpr[tuple[int, int]],
        thr_t2r: cute.TiledCopy,
        dp_idx: Int32,
        num_wg: cutlass.Constexpr[int],
        wg_idx: Int32,
        transpose_coords: cutlass.Constexpr[bool] = False,
    ):
        smem_logical = cute.composition(smem, cute.make_ordered_layout(tiler_mn, (0, 1)))
        smem_t2r_coord = (
            layout_utils.transpose_view(smem_logical)
            if const_expr(transpose_coords)
            else smem_logical
        )
        copy_atom_r2s = sm100_utils_basic.get_smem_store_op(
            LayoutEnum.ROW_MAJOR,
            regs.element_type,
            Float32,
            thr_t2r,
        )
        thr_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, thr_t2r).get_slice(dp_idx)
        tRS_smem_full = thr_copy_r2s.partition_D(smem_t2r_coord)
        tRS_smem = split_wg_dkdv(tRS_smem_full, num_wg, wg_idx)
        tRS_regs = cute.make_tensor(regs.iterator, tRS_smem.shape)
        cute.autovec_copy(tRS_regs, tRS_smem)

    @cute.jit
    def quantize_elementwise(
        self,
        input_t: cute.Tensor,
        element_dtype: type[cutlass.Numeric],
    ) -> cute.Tensor:
        output = cute.make_rmem_tensor(input_t.shape, element_dtype)
        for i in cutlass.range(cute.size(input_t), unroll_full=True):
            output[i] = input_t[i].to(element_dtype)
        return output

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mKV: cute.Tensor,
        mKVSparse: cute.Tensor,
        mdO: cute.Tensor,
        mLSE: cute.Tensor,
        mdPsum: cute.Tensor,
        mQ2KIndices: cute.Tensor,
        mTopkLength: cute.Tensor,
        mdQ: cute.Tensor,
        mdQ_gmem: cute.Tensor,
        mdKVaccum: cute.Tensor,
        mWriteOrder: Optional[cute.Tensor],
        mDkvSemaphore: Optional[cute.Tensor],
        tma_atom_Q: cute.CopyAtom,
        tma_atom_KV: cute.CopyAtom,
        tma_atom_KV_sparse: cute.CopyAtom,
        tma_atom_dO: cute.CopyAtom,
        tma_atom_dQ: cute.CopyAtom,
        sQ_layout: cute.ComposedLayout,
        sQt_layout: cute.ComposedLayout,
        sKV_layout: cute.ComposedLayout,
        sKV_sparse_load_layout: cute.ComposedLayout,
        sKt_layout: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        sP_layout: cute.ComposedLayout,
        sLSE_layout: cute.Layout,
        sdPsum_layout: cute.Layout,
        sdO_layout: cute.ComposedLayout,
        sdO_tma_layout: cute.ComposedLayout,
        sdO_dP_layout: cute.ComposedLayout,
        sdOt_layout: cute.ComposedLayout,
        sdOt_tail_layout: cute.ComposedLayout,
        sdSt_layout: cute.ComposedLayout,
        sdS_layout: cute.ComposedLayout,
        sdQ_layout: cute.ComposedLayout,
        tiled_mma_S: cute.TiledMma,
        tiled_mma_dP: cute.TiledMma,
        tiled_mma_dV: cute.TiledMma,
        tiled_mma_dV_tail: cute.TiledMma,
        tiled_mma_dK: cute.TiledMma,
        tiled_mma_dQ: cute.TiledMma,
        softmax_scale: Float32,
        softmax_scale_log2: Float32,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        mO: Optional[cute.Tensor],
        tile_sched_params: ParamsBase,
        TileScheduler: cutlass.Constexpr[Callable],
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        is_valid_tile = True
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
            seqlen_q_static=mQ.shape[0][1] if const_expr(self.pack_gqa) else mQ.shape[0],
            seqlen_k_static=mKV.shape[0],
            mCuSeqlensQ=mCuSeqlensQ,
            mCuSeqlensK=mCuSeqlensK,
            mFragmentIndices=mFragmentIndices,
            tile_m=self.tile_m,
            tile_n=self.tile_n,
        )
        seqlen = SeqlenInfoCls(batch_idx)
        global_q = seqlen.offset_q + (
            m_block if const_expr(self.pack_gqa) else m_block * Int32(self.tile_m)
        )
        topk_len = self._get_topk_len(mTopkLength, head_idx, global_q)
        num_n_blocks = self._get_sparse_num_n_blocks_causal(
            mQ2KIndices, topk_len, head_idx, global_q, seqlen
        )
        has_work = is_valid_tile and num_n_blocks > Int32(0)

        if has_work and warp_idx == self.load_warp_id:
            with cute.arch.elect_one():
                cpasync.prefetch_descriptor(tma_atom_Q)
                cpasync.prefetch_descriptor(tma_atom_KV)
                if const_expr(self.sparse_block_size < self.tile_n):
                    cpasync.prefetch_descriptor(tma_atom_KV_sparse)
                cpasync.prefetch_descriptor(tma_atom_dO)
                cpasync.prefetch_descriptor(tma_atom_dQ)

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sSparseKvMeta = storage.sSparseKvMeta.get_tensor(
            cute.make_layout((self.gather_blocks_per_tile,))
        )
        sMaskKvMeta = storage.sMaskKvMeta.get_tensor(
            cute.make_layout((self.gather_blocks_per_tile,))
        )
        sDkvSyncUnit = storage.sDkvSyncUnit.get_tensor(cute.make_layout((4,)))
        sDkvWriterRank = storage.sDkvWriterRank.get_tensor(cute.make_layout((4,)))

        # Each role syncs this barrier at its own PC, so the roles call named_barrier_sync_unaligned
        # instead of tmem.wait_for_alloc() (an aligned bar.sync); the end-of-kernel arrives plus the
        # allocator warp's single sync are the producer/consumer form and stay aligned.
        tmem_alloc_barrier = cutlass.pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierBwdSm100.TmemPtr),
            num_threads=cute.arch.WARP_SIZE
            * len(
                (
                    *self.compute_warp_ids,
                    self.mma_warp_id,
                    self.score_warp_id,
                    *self.reduce_warp_ids,
                )
            ),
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
        producer_group_tma = cutlass.pipeline.CooperativeGroup(cutlass.pipeline.Agent.Thread, 1)
        consumer_group_mma = cutlass.pipeline.CooperativeGroup(cutlass.pipeline.Agent.Thread, 1)
        consumer_group_compute = cutlass.pipeline.CooperativeGroup(
            cutlass.pipeline.Agent.Thread, len(self.compute_warp_ids)
        )
        consumer_group_reduce = cutlass.pipeline.CooperativeGroup(
            cutlass.pipeline.Agent.Thread, len(self.reduce_warp_ids)
        )
        consumer_group_reduce_dQ = cutlass.pipeline.CooperativeGroup(
            cutlass.pipeline.Agent.Thread, self.dq_reduce_warp_count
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
        pipeline_KV = cutlass.pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.KV_mbar_ptr.data_ptr(),
            num_stages=self.KV_stage,
            producer_group=producer_group_tma,
            consumer_group=consumer_group_mma,
            tx_count=self.tma_copy_bytes["KV"],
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
        if const_expr(self.fuse_preprocess):
            # dPsum is produced in SMEM by the reduce warps (one elected arrive per warp).
            pipeline_dPsum = cutlass.pipeline.PipelineAsync.create(
                barrier_storage=storage.dPsum_mbar_ptr.data_ptr(),
                num_stages=self.dO_stage,
                producer_group=cutlass.pipeline.CooperativeGroup(
                    cutlass.pipeline.Agent.Thread, len(self.reduce_warp_ids)
                ),
                consumer_group=consumer_group_compute,
                defer_sync=True,
            )
        else:
            pipeline_dPsum = cutlass.pipeline.PipelineTmaAsync.create(
                barrier_storage=storage.dPsum_mbar_ptr.data_ptr(),
                num_stages=self.dO_stage,
                producer_group=producer_group_tma,
                consumer_group=consumer_group_compute,
                tx_count=self.tma_copy_bytes["dPsum"],
                defer_sync=True,
            )
        pipeline_S = cutlass.pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=cutlass.pipeline.CooperativeGroup(cutlass.pipeline.Agent.Thread, 1),
            consumer_group=consumer_group_compute,
            barrier_storage=storage.S_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        pipeline_P = cutlass.pipeline.PipelineAsyncUmma.create(
            num_stages=1,
            producer_group=consumer_group_compute,
            consumer_group=consumer_group_mma,
            barrier_storage=storage.P_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        pipeline_dP = cutlass.pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=cutlass.pipeline.CooperativeGroup(cutlass.pipeline.Agent.Thread, 1),
            consumer_group=consumer_group_compute,
            barrier_storage=storage.dP_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        pipeline_dS = cutlass.pipeline.PipelineAsyncUmma.create(
            num_stages=1,
            producer_group=consumer_group_compute,
            consumer_group=cutlass.pipeline.CooperativeGroup(cutlass.pipeline.Agent.Thread, 1),
            barrier_storage=storage.dS_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        pipeline_dKV = cutlass.pipeline.PipelineUmmaAsync.create(
            num_stages=self.dKV_stage,
            producer_group=cutlass.pipeline.CooperativeGroup(cutlass.pipeline.Agent.Thread, 1),
            consumer_group=consumer_group_reduce,
            barrier_storage=storage.dKV_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        pipeline_dQ = cutlass.pipeline.PipelineUmmaAsync.create(
            num_stages=1,
            producer_group=cutlass.pipeline.CooperativeGroup(cutlass.pipeline.Agent.Thread, 1),
            consumer_group=consumer_group_reduce_dQ,
            barrier_storage=storage.dQ_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cluster_layout_vmnk,
        )

        sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner, dtype=self.q_dtype)
        sQt = cute.make_tensor(
            cute.recast_ptr(sQ.iterator, sQt_layout.inner, dtype=self.q_dtype),
            sQt_layout.outer,
        )
        sQt_stage1 = cute.make_tensor(
            cute.recast_ptr(
                sQ.iterator
                + cute.crd2idx(((Int32(0), Int32(0)), Int32(0), (Int32(0), Int32(2)), Int32(0)), sQ.layout),
                sQt_layout.inner,
                dtype=self.q_dtype,
            ),
            sQt_layout.outer,
        )
        sKV_storage = storage.sKV.data_ptr()
        sKV = cute.make_tensor(
            cute.recast_ptr(sKV_storage, sKV_layout.inner, dtype=self.k_dtype),
            sKV_layout.outer,
        )
        sKV_sparse_load = cute.make_tensor(
            sKV.iterator,
            sKV_sparse_load_layout.outer,
        )
        sKt = cute.make_tensor(
            cute.recast_ptr(sKV_storage, sKt_layout.inner, dtype=self.k_dtype),
            sKt_layout.outer,
        )
        sV_offset = Int32(self.tile_n * (self.tile_hdim - self.tile_hdimv))
        sV = cute.make_tensor(
            cute.recast_ptr(sKV_storage + sV_offset, sV_layout.inner, dtype=self.v_dtype),
            sV_layout.outer,
        )
        sdO = storage.sdO.get_tensor(sdO_layout.outer, swizzle=sdO_layout.inner, dtype=self.do_dtype)
        sdO_suffix_offset = Int32(self.tile_m * (self.tile_hdim - self.tile_hdimv))
        sdO_tma = cute.make_tensor(
            cute.recast_ptr(
                sdO.iterator + sdO_suffix_offset,
                sdO_tma_layout.inner,
                dtype=self.do_dtype,
            ),
            sdO_tma_layout.outer,
        )
        sdO_dP = cute.make_tensor(
            cute.recast_ptr(
                sdO.iterator + sdO_suffix_offset,
                sdO_dP_layout.inner,
                dtype=self.do_dtype,
            ),
            sdO_dP_layout.outer,
        )
        sdOt = cute.make_tensor(
            cute.recast_ptr(sdO.iterator, sdOt_layout.inner, dtype=self.do_dtype),
            sdOt_layout.outer,
        )
        sdO_stage1_offset = cute.crd2idx(
            ((Int32(0), Int32(0)), Int32(0), (Int32(0), Int32(2)), Int32(0)),
            sdO.layout,
        )
        sdOt_stage1 = cute.make_tensor(
            cute.recast_ptr(
                sdO.iterator + sdO_stage1_offset,
                sdOt_layout.inner,
                dtype=self.do_dtype,
            ),
            sdOt_layout.outer,
        )
        sdOt_stage1_tail = cute.make_tensor(
            cute.recast_ptr(
                sdO.iterator + sdO_stage1_offset,
                sdOt_tail_layout.inner,
                dtype=self.do_dtype,
            ),
            sdOt_tail_layout.outer,
        )
        sP = storage.sP.get_tensor(sP_layout.outer, swizzle=sP_layout.inner, dtype=self.q_dtype)
        sdSt = storage.sdS.get_tensor(sdSt_layout.outer, swizzle=sdSt_layout.inner)
        sdS = cute.make_tensor(
            cute.recast_ptr(sdSt.iterator, sdS_layout.inner, dtype=self.ds_dtype),
            sdS_layout.outer,
        )
        sLSE = storage.sLSE.get_tensor(sLSE_layout)
        sdPsum = storage.sdPsum.get_tensor(sdPsum_layout)
        if const_expr(self.deterministic):
            sdQ_storage = sP.iterator
        else:
            # dO is dead before the nondeterministic dQ epilogue starts.
            sdQ_storage = sdO.iterator
        sdQ = cute.make_tensor(
            cute.recast_ptr(sdQ_storage, sdQ_layout.inner, dtype=self.dq_dtype),
            sdQ_layout.outer,
        )
        tmem_ptr = cute.make_ptr(Float32, 0, mem_space=cute.AddressSpace.tmem, assumed_align=16)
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
        thr_mma_dV = tiled_mma_dV.get_slice(0)
        thr_mma_dV_tail = tiled_mma_dV_tail.get_slice(0)
        tdVtdV0 = cute.make_tensor(
            tmem_ptr + self.tmem_dKV_stage0_offset,
            thr_mma_dV.make_fragment_C(thr_mma_dV.partition_shape_C(self.mma_tiler_dop[:2])).layout,
        )
        tdVtdV1 = cute.make_tensor(
            tmem_ptr + self.tmem_dKV_stage1_offset,
            thr_mma_dV.make_fragment_C(thr_mma_dV.partition_shape_C(self.mma_tiler_dop[:2])).layout,
        )
        tdVtdV1_tail = cute.make_tensor(
            tmem_ptr + self.tmem_dKV_stage1_offset,
            thr_mma_dV_tail.make_fragment_C(
                thr_mma_dV_tail.partition_shape_C(self.mma_tiler_dop_tail[:2])
            ).layout,
        )
        thr_mma_dK = tiled_mma_dK.get_slice(0)
        tdKtdK0 = cute.make_tensor(
            tmem_ptr + self.tmem_dKV_stage0_offset,
            thr_mma_dK.make_fragment_C(thr_mma_dK.partition_shape_C(self.mma_tiler_qds[:2])).layout,
        )
        tdKtdK1 = cute.make_tensor(
            tmem_ptr + self.tmem_dKV_stage1_offset,
            thr_mma_dK.make_fragment_C(thr_mma_dK.partition_shape_C(self.mma_tiler_qds[:2])).layout,
        )
        thr_mma_dQ = tiled_mma_dQ.get_slice(0)
        tdQtdQ = cute.make_tensor(
            tmem_ptr + self.tmem_dQ_offset,
            thr_mma_dQ.make_fragment_C(thr_mma_dQ.partition_shape_C(self.mma_tiler_dsk[:2])).layout,
        )

        if const_expr(self.persistent):
            # Static persistent warp roles. Every role walks the same work sequence and skips
            # queries without KV tiles, so all pipeline states advance identically across
            # queries. Cross-query reuse:
            # - sQ: the next Q load waits for the gradient MMA warp's release after the last dK MMA.
            # - sdO: holds the dQ staging tile of the nondeterministic epilogue, so the dQ epilogue
            #   (not the MMA warp) releases dO after the TMA store has read it; the load warp
            #   issues the next query's first KV stages before acquiring dO, and the empty warp
            #   re-zeroes the dO prefix once the next dO has landed.
            # - sLSE/sdPsum, TMEM S/dP/dKV/dQ, sP/sdS, KV ring: ordinary pipelines carried across
            #   queries.
            # The roles name SingleTileVarlenScheduler (the TileScheduler of __call__) directly: a
            # Constexpr class argument cannot be captured by the dynamic regions below.
            if warp_idx < self.compute_warp_ids[0] or warp_idx == self.empty_warp_ids[0]:
                cute.arch.setmaxregister_decrease(self.num_regs_empty)

            if is_valid_tile and warp_idx == self.load_warp_id:
                cute.arch.setmaxregister_decrease(self.num_regs_load)
                sched = SingleTileVarlenScheduler.create(tile_sched_params)
                work = sched.initial_work_tile_info()
                load_states = self.make_load_states()
                while work.is_valid_tile:
                    query = self._query_work(work, SeqlenInfoCls, mTopkLength, mQ2KIndices)
                    if query.num_n_blocks > Int32(0):
                        load_states = self.load(
                            thr_mma_S, thr_mma_dP, mQ, mKV, mKVSparse, mdO, mLSE, mdPsum,
                            sQ, sKV, sKV_sparse_load, sdO_tma, sLSE, sdPsum,
                            tma_atom_Q, tma_atom_KV, tma_atom_KV_sparse, tma_atom_dO,
                            pipeline_Q, pipeline_KV, pipeline_dO, pipeline_LSE, pipeline_dPsum,
                            cluster_layout_vmnk, query.seqlen, query.m_block, mQ2KIndices,
                            query.global_q, query.topk_len, query.head_idx, query.batch_idx,
                            query.num_n_blocks,
                            states=load_states,
                        )
                    work = sched.advance_to_next_work()

            if is_valid_tile and warp_idx == self.empty_warp_ids[0]:
                sched = SingleTileVarlenScheduler.create(tile_sched_params)
                work = sched.initial_work_tile_info()
                zero_dO_state = pipeline.make_pipeline_state(
                    cutlass.pipeline.PipelineUserType.Consumer, self.dO_stage
                )
                while work.is_valid_tile:
                    query = self._query_work(work, SeqlenInfoCls, mTopkLength, mQ2KIndices)
                    if query.num_n_blocks > Int32(0):
                        zero_dO_state = self.zero_dO_prefix_for_query(
                            sdO, pipeline_dO, zero_dO_state
                        )
                    work = sched.advance_to_next_work()

            if is_valid_tile and warp_idx == self.score_warp_id:
                cute.arch.setmaxregister_decrease(self.num_regs_score)
                named_barrier_sync_unaligned(
                    tmem_alloc_barrier.barrier_id, tmem_alloc_barrier.num_threads
                )
                sched = SingleTileVarlenScheduler.create(tile_sched_params)
                work = sched.initial_work_tile_info()
                score_states = self.make_score_states()
                while work.is_valid_tile:
                    query = self._query_work(work, SeqlenInfoCls, mTopkLength, mQ2KIndices)
                    if query.num_n_blocks > Int32(0):
                        score_states = self.mma_score(
                            tiled_mma_S, tiled_mma_dP, sQ, sKV, sV, sdO_dP, tStS, tdPtdP,
                            pipeline_Q, pipeline_KV, pipeline_dO, pipeline_S, pipeline_dP,
                            query.num_n_blocks,
                            states=score_states,
                        )
                    work = sched.advance_to_next_work()
                tmem_alloc_barrier.arrive()

            if is_valid_tile and warp_idx == self.mma_warp_id:
                cute.arch.setmaxregister_decrease(self.num_regs_mma)
                tmem.allocate(self.tmem_alloc_cols)
                named_barrier_sync_unaligned(
                    tmem_alloc_barrier.barrier_id, tmem_alloc_barrier.num_threads
                )
                tmem_ptr_alloc = tmem.retrieve_ptr(Float32)
                sched = SingleTileVarlenScheduler.create(tile_sched_params)
                work = sched.initial_work_tile_info()
                gradient_states = self.make_gradient_states()
                while work.is_valid_tile:
                    query = self._query_work(work, SeqlenInfoCls, mTopkLength, mQ2KIndices)
                    if query.num_n_blocks > Int32(0):
                        gradient_states = self.mma_gradient(
                            tiled_mma_dV, tiled_mma_dV_tail, tiled_mma_dK, tiled_mma_dQ,
                            sQt, sQt_stage1, sKt, sdOt, sdOt_stage1, sdOt_stage1_tail,
                            sP, sdSt, sdS,
                            (tdVtdV0, tdVtdV1, tdVtdV1_tail), (tdKtdK0, tdKtdK1), tdQtdQ,
                            pipeline_Q, pipeline_KV, pipeline_dO, pipeline_P, pipeline_dS,
                            pipeline_dKV, pipeline_dQ, query.num_n_blocks,
                            states=gradient_states,
                        )
                    work = sched.advance_to_next_work()
                tmem.relinquish_alloc_permit()
                tmem_alloc_barrier.arrive_and_wait()
                tmem.free(tmem_ptr_alloc)

            if (
                is_valid_tile
                and warp_idx >= self.compute_warp_ids[0]
                and warp_idx <= self.compute_warp_ids[-1]
            ):
                cute.arch.setmaxregister_increase(self.num_regs_compute)
                named_barrier_sync_unaligned(
                    tmem_alloc_barrier.barrier_id, tmem_alloc_barrier.num_threads
                )
                compute_warp_idx = warp_idx - Int32(self.compute_warp_ids[0])
                dq_tidx = cute.arch.thread_idx()[0] - Int32(
                    self.compute_warp_ids[0] * cute.arch.WARP_SIZE
                )
                sched = SingleTileVarlenScheduler.create(tile_sched_params)
                work = sched.initial_work_tile_info()
                compute_states = self.make_compute_states()
                dq_state = cutlass.pipeline.make_pipeline_state(
                    cutlass.pipeline.PipelineUserType.Consumer, 1
                )
                while work.is_valid_tile:
                    query = self._query_work(work, SeqlenInfoCls, mTopkLength, mQ2KIndices)
                    if query.num_n_blocks > Int32(0):
                        compute_states = self.compute_loop(
                            thr_mma_S, thr_mma_dP, tStS, tdPtdP, sLSE, sdPsum, mdPsum,
                            sMaskKvMeta, sP, sdSt, sdS, pipeline_LSE, pipeline_dPsum, pipeline_S,
                            pipeline_P, pipeline_dP, pipeline_dS, softmax_scale,
                            softmax_scale_log2, query.m_block, mQ2KIndices, query.global_q,
                            query.topk_len, query.head_idx, query.batch_idx,
                            query.seqlen.seqlen_k, query.seqlen.seqlen_q, query.num_n_blocks,
                            Int64(mTopkLength.shape[1]) * Int64(self.qhead_per_kvhead),
                            states=compute_states,
                        )
                        if compute_warp_idx < Int32(self.dq_reduce_warp_count):
                            dq_state = self.epilogue_dQ(
                                dq_tidx, query.batch_idx, query.head_idx, query.m_block,
                                query.seqlen, thr_mma_dQ, tdQtdQ, mdQ, sdQ, tma_atom_dQ,
                                pipeline_dQ, dq_state, Float32(1.0), pipeline_dO,
                            )
                    else:
                        if compute_warp_idx < Int32(self.dq_reduce_warp_count):
                            # Queries without KV tiles own dQ but touch no shared state.
                            self.store_zero_dQ(
                                dq_tidx, query.batch_idx, query.head_idx, query.m_block,
                                query.seqlen, mdQ_gmem,
                            )
                    work = sched.advance_to_next_work()
                tmem_alloc_barrier.arrive()

            if (
                is_valid_tile
                and warp_idx >= self.reduce_warp_ids[0]
                and warp_idx <= self.reduce_warp_ids[-1]
            ):
                cute.arch.setmaxregister_increase(self.num_regs_reduce)
                named_barrier_sync_unaligned(
                    tmem_alloc_barrier.barrier_id, tmem_alloc_barrier.num_threads
                )
                reduce_tidx = cute.arch.thread_idx()[0] % Int32(
                    cute.arch.WARP_SIZE * len(self.reduce_warp_ids)
                )
                sched = SingleTileVarlenScheduler.create(tile_sched_params)
                work = sched.initial_work_tile_info()
                dpsum_states = self.make_dpsum_states()
                reduce_states = (
                    cutlass.pipeline.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Consumer, self.dKV_stage
                    ),
                )
                while work.is_valid_tile:
                    query = self._query_work(work, SeqlenInfoCls, mTopkLength, mQ2KIndices)
                    if query.num_n_blocks > Int32(0):
                        dpsum_states = self.fused_dpsum(
                            reduce_tidx, sdPsum, pipeline_dPsum, mO, sdO, pipeline_dO,
                            query.global_q,
                            states=dpsum_states,
                        )
                        reduce_states = self.dKVacc_reduce(
                            query.batch_idx, query.head_idx, query.m_block, query.num_n_blocks,
                            mQ2KIndices, query.global_q, query.topk_len,
                            sSparseKvMeta, sDkvSyncUnit, sDkvWriterRank, query.seqlen,
                            thr_mma_dV, thr_mma_dV_tail, thr_mma_dK, thr_mma_dQ,
                            (tdVtdV0, tdVtdV1, tdVtdV1_tail), (tdKtdK0, tdKtdK1), tdQtdQ,
                            mdQ, sdQ, tma_atom_dQ, mdKVaccum, mWriteOrder, mDkvSemaphore,
                            pipeline_dKV, pipeline_dQ,
                            states=reduce_states,
                        )
                    work = sched.advance_to_next_work()
                tmem_alloc_barrier.arrive()
            return

        if warp_idx < self.compute_warp_ids[0] or warp_idx == self.empty_warp_ids[0]:
            cute.arch.setmaxregister_decrease(self.num_regs_empty)

        if (
            is_valid_tile
            and num_n_blocks == Int32(0)
            and warp_idx >= self.compute_warp_ids[0]
            and warp_idx < self.compute_warp_ids[0] + self.dq_reduce_warp_count
        ):
            # Empty queries own dQ but contribute nothing to shared dKV. Direct
            # stores avoid both the dO staging buffer and its async pipeline.
            self.store_zero_dQ(
                cute.arch.thread_idx()[0]
                - Int32(self.compute_warp_ids[0] * cute.arch.WARP_SIZE),
                batch_idx,
                head_idx,
                m_block,
                seqlen,
                mdQ_gmem,
            )

        if has_work and warp_idx == self.load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_load)
            self.load(
                thr_mma_S,
                thr_mma_dP,
                mQ,
                mKV,
                mKVSparse,
                mdO,
                mLSE,
                mdPsum,
                sQ,
                sKV,
                sKV_sparse_load,
                sdO_tma,
                sLSE,
                sdPsum,
                tma_atom_Q,
                tma_atom_KV,
                tma_atom_KV_sparse,
                tma_atom_dO,
                pipeline_Q,
                pipeline_KV,
                pipeline_dO,
                pipeline_LSE,
                pipeline_dPsum,
                cluster_layout_vmnk,
                seqlen,
                m_block,
                mQ2KIndices,
                global_q,
                topk_len,
                head_idx,
                batch_idx,
                num_n_blocks,
            )

        if has_work and warp_idx == self.score_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_score)
            named_barrier_sync_unaligned(
                tmem_alloc_barrier.barrier_id, tmem_alloc_barrier.num_threads
            )

        if (
            has_work
            and const_expr(self.zero_dO_prefix)
            and warp_idx >= self.zero_dO_warp_ids[0]
            and warp_idx <= self.zero_dO_warp_ids[-1]
        ):
            self.zero_dO_prefix_to_smem(
                sdO,
                warp_idx - Int32(self.zero_dO_warp_ids[0]),
            )
            if warp_idx == self.empty_warp_ids[0]:
                self.manual_dO_sync_barrier.arrive()
            else:
                named_barrier_sync_unaligned(
                    self.manual_dO_sync_barrier.barrier_id,
                    self.manual_dO_sync_barrier.num_threads,
                )

        if has_work and warp_idx == self.score_warp_id:
            self.mma_score(
                tiled_mma_S,
                tiled_mma_dP,
                sQ,
                sKV,
                sV,
                sdO_dP,
                tStS,
                tdPtdP,
                pipeline_Q,
                pipeline_KV,
                pipeline_dO,
                pipeline_S,
                pipeline_dP,
                num_n_blocks,
            )
            tmem_alloc_barrier.arrive()

        if has_work and warp_idx == self.mma_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_mma)
            tmem.allocate(self.tmem_alloc_cols)
            named_barrier_sync_unaligned(
                tmem_alloc_barrier.barrier_id, tmem_alloc_barrier.num_threads
            )
            tmem_ptr_alloc = tmem.retrieve_ptr(Float32)
            self.mma_gradient(
                tiled_mma_dV,
                tiled_mma_dV_tail,
                tiled_mma_dK,
                tiled_mma_dQ,
                sQt,
                sQt_stage1,
                sKt,
                sdOt,
                sdOt_stage1,
                sdOt_stage1_tail,
                sP,
                sdSt,
                sdS,
                (tdVtdV0, tdVtdV1, tdVtdV1_tail),
                (tdKtdK0, tdKtdK1),
                tdQtdQ,
                pipeline_Q,
                pipeline_KV,
                pipeline_dO,
                pipeline_P,
                pipeline_dS,
                pipeline_dKV,
                pipeline_dQ,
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
            self.compute_loop(
                thr_mma_S,
                thr_mma_dP,
                tStS,
                tdPtdP,
                sLSE,
                sdPsum,
                mdPsum,
                sMaskKvMeta,
                sP,
                sdSt,
                sdS,
                pipeline_LSE,
                pipeline_dPsum,
                pipeline_S,
                pipeline_P,
                pipeline_dP,
                pipeline_dS,
                softmax_scale,
                softmax_scale_log2,
                m_block,
                mQ2KIndices,
                global_q,
                topk_len,
                head_idx,
                batch_idx,
                seqlen.seqlen_k,
                seqlen.seqlen_q,
                num_n_blocks,
                Int64(mTopkLength.shape[1])
                * Int64(self.qhead_per_kvhead),
            )
            if const_expr(not self.deterministic):
                compute_warp_idx = warp_idx - Int32(self.compute_warp_ids[0])
                if compute_warp_idx < Int32(self.dq_reduce_warp_count):
                    dq_tidx = (
                        cute.arch.thread_idx()[0]
                        - Int32(self.compute_warp_ids[0] * cute.arch.WARP_SIZE)
                    )
                    consumer_state_dQ = cutlass.pipeline.make_pipeline_state(
                        cutlass.pipeline.PipelineUserType.Consumer, 1
                    )
                    self.epilogue_dQ(
                        dq_tidx,
                        batch_idx,
                        head_idx,
                        m_block,
                        seqlen,
                        thr_mma_dQ,
                        tdQtdQ,
                        mdQ,
                        sdQ,
                        tma_atom_dQ,
                        pipeline_dQ,
                        consumer_state_dQ,
                        Float32(1.0),
                    )
            tmem_alloc_barrier.arrive()

        if (
            has_work
            and warp_idx >= self.reduce_warp_ids[0]
            and warp_idx <= self.reduce_warp_ids[-1]
        ):
            cute.arch.setmaxregister_increase(self.num_regs_reduce)
            named_barrier_sync_unaligned(
                tmem_alloc_barrier.barrier_id, tmem_alloc_barrier.num_threads
            )
            self.dKVacc_reduce(
                batch_idx,
                head_idx,
                m_block,
                num_n_blocks,
                mQ2KIndices,
                global_q,
                topk_len,
                sSparseKvMeta,
                sDkvSyncUnit,
                sDkvWriterRank,
                seqlen,
                thr_mma_dV,
                thr_mma_dV_tail,
                thr_mma_dK,
                thr_mma_dQ,
                (tdVtdV0, tdVtdV1, tdVtdV1_tail),
                (tdKtdK0, tdKtdK1),
                tdQtdQ,
                mdQ,
                sdQ,
                tma_atom_dQ,
                mdKVaccum,
                mWriteOrder,
                mDkvSemaphore,
                pipeline_dKV,
                pipeline_dQ,
            )
            tmem_alloc_barrier.arrive()

    def _query_work(self, work_tile, SeqlenInfoCls, mTopkLength, mQ2KIndices) -> QueryWork:
        """Coordinates of one persistent work tile, computed as in the kernel prologue."""
        m_block, head_idx, batch_idx, _ = work_tile.tile_idx
        seqlen = SeqlenInfoCls(batch_idx)
        global_q = seqlen.offset_q + (
            m_block if const_expr(self.pack_gqa) else m_block * Int32(self.tile_m)
        )
        topk_len = self._get_topk_len(mTopkLength, head_idx, global_q)
        num_n_blocks = self._get_sparse_num_n_blocks_causal(
            mQ2KIndices, topk_len, head_idx, global_q, seqlen
        )
        return QueryWork(m_block, head_idx, batch_idx, seqlen, global_q, topk_len, num_n_blocks)

    @cute.jit
    def zero_dO_prefix_for_query(
        self,
        sdO: cute.Tensor,
        pipeline_dO: PipelineAsync,
        dO_state: cutlass.pipeline.PipelineState,
    ):
        """Re-zero the dO prefix once this query's dO has landed (the previous query's dQ
        staging overwrote it), then let the gradient MMA warp issue its first dV MMA."""
        pipeline_dO.consumer_wait(dO_state)
        self.zero_dO_prefix_to_smem(sdO, Int32(0))
        self.manual_dO_sync_barrier.arrive()
        dO_state.advance()
        return dO_state

    @cute.jit
    def load(
        self,
        thr_mma_S: cute.ThrMma,
        thr_mma_dP: cute.ThrMma,
        mQ: cute.Tensor,
        mKV: cute.Tensor,
        mKVSparse: cute.Tensor,
        mdO: cute.Tensor,
        mLSE: cute.Tensor,
        mdPsum: cute.Tensor,
        sQ: cute.Tensor,
        sKV: cute.Tensor,
        sKV_sparse_load: cute.Tensor,
        sdO: cute.Tensor,
        sLSE: cute.Tensor,
        sdPsum: cute.Tensor,
        tma_atom_Q: cute.CopyAtom,
        tma_atom_KV: cute.CopyAtom,
        tma_atom_KV_sparse: cute.CopyAtom,
        tma_atom_dO: cute.CopyAtom,
        pipeline_Q: PipelineAsync,
        pipeline_KV: PipelineAsync,
        pipeline_dO: PipelineAsync,
        pipeline_LSE: PipelineAsync,
        pipeline_dPsum: PipelineAsync,
        cluster_layout_vmnk: cute.Layout,
        seqlen: SeqlenInfoQK,
        m_block: Int32,
        mQ2KIndices: cute.Tensor,
        global_q: Int32,
        topk_len: Int32,
        head_idx: Int32,
        batch_idx: Int32,
        num_n_blocks: Int32,
        states: Optional[tuple] = None,
    ):
        if const_expr(states is None):
            states = self.make_load_states()
        (
            producer_state_Q,
            producer_state_KV,
            producer_state_dO,
            producer_state_LSE,
            producer_state_dPsum,
        ) = states

        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(Int32(0))
        cta_layout = cute.make_layout(1)

        mQ_cur = seqlen.offset_batch_Q(mQ, batch_idx, dim=3)[None, None, head_idx]
        mKV_cur = seqlen.offset_batch_K(mKV, batch_idx, dim=3)[None, None, head_idx]
        mKVSparse_cur = seqlen.offset_batch_K(mKVSparse, batch_idx, dim=3)[None, None, head_idx]
        mdO_cur = seqlen.offset_batch_Q(mdO, batch_idx, dim=3)[None, None, head_idx]
        stats_offset = Int64(seqlen.offset_q) * Int64(self.qhead_per_kvhead)
        mLSE_cur = cute.domain_offset((stats_offset,), mLSE[None, head_idx])
        gLSE = cute.local_tile(mLSE_cur, (self.tile_m,), (None,))
        if const_expr(not self.fuse_preprocess):
            mdPsum_cur = cute.domain_offset((stats_offset,), mdPsum[None, head_idx])
            gdPsum = cute.local_tile(mdPsum_cur, (self.tile_m,), (None,))

        gQ = cute.local_tile(mQ_cur, cute.select(self.mma_tiler_qk, mode=[0, 2]), (None, 0))
        tSgQ = thr_mma_S.partition_A(gQ)
        load_Q, _, _ = copy_utils.tma_get_copy_fn(tma_atom_Q, block_in_cluster_coord_vmnk[1], cta_layout, tSgQ, sQ)
        load_Q = copy_utils.tma_producer_copy_fn(load_Q, pipeline_Q)

        gKV = cute.local_tile(mKV_cur, cute.select(self.mma_tiler_qk, mode=[1, 2]), (None, 0))
        tSgKV = thr_mma_S.partition_B(gKV)
        load_KV, _, _ = copy_utils.tma_get_copy_fn(tma_atom_KV, block_in_cluster_coord_vmnk[2], cta_layout, tSgKV, sKV)
        load_KV = copy_utils.tma_producer_copy_fn(load_KV, pipeline_KV)
        if const_expr(self.sparse_block_size < self.tile_n):
            gKVSparse = cute.flat_divide(
                mKVSparse_cur,
                (self.tma_sparse_block_size, self.k_tile),
            )
            tKVsKV, tKVgKV = cpasync.tma_partition(
                tma_atom_KV_sparse,
                block_in_cluster_coord_vmnk[2],
                cta_layout,
                cute.group_modes(sKV_sparse_load, 0, 2),
                cute.group_modes(gKVSparse, 0, 2),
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
        copy_atom_stats = cute.make_copy_atom(cpasync.CopyBulkG2SOp(), Float32)

        pipeline_Q.producer_acquire(producer_state_Q)
        if const_expr(self.persistent):
            load_Q(
                Int64(m_block),
                producer_state=producer_state_Q,
                cache_policy=Int64(copy_utils.L2_EVICT_FIRST),
            )
        else:
            load_Q(Int64(m_block), producer_state=producer_state_Q)
        pipeline_Q.producer_commit(producer_state_Q)
        producer_state_Q.advance()

        self.load_stats(
            copy_atom_stats,
            gLSE,
            sLSE,
            pipeline_LSE,
            producer_state_LSE,
            Int64(m_block),
        )
        producer_state_LSE.advance()

        if const_expr(not self.persistent):
            pipeline_dO.producer_acquire(producer_state_dO)
            load_dO(Int64(m_block), producer_state=producer_state_dO)
            pipeline_dO.producer_commit(producer_state_dO)
            producer_state_dO.advance()

        if const_expr(not self.fuse_preprocess):
            self.load_stats(
                copy_atom_stats,
                gdPsum,
                sdPsum,
                pipeline_dPsum,
                producer_state_dPsum,
                Int64(m_block),
            )
            producer_state_dPsum.advance()

        if const_expr(self.sparse_block_size < self.tile_n):
            # Each lane keeps four strided entries so the sparse TMA loop can
            # recover a full topK row with warp shuffles.
            lane_idx = cute.arch.thread_idx()[0] % Int32(cute.arch.WARP_SIZE)
            cached_topk0 = Int32(0)
            cached_topk1 = Int32(0)
            cached_topk2 = Int32(0)
            cached_topk3 = Int32(0)
            if lane_idx < topk_len:
                cached_topk0 = mQ2KIndices[head_idx, global_q, lane_idx]
            if lane_idx + Int32(32) < topk_len:
                cached_topk1 = mQ2KIndices[head_idx, global_q, lane_idx + Int32(32)]
            if lane_idx + Int32(64) < topk_len:
                cached_topk2 = mQ2KIndices[head_idx, global_q, lane_idx + Int32(64)]
            if lane_idx + Int32(96) < topk_len:
                cached_topk3 = mQ2KIndices[head_idx, global_q, lane_idx + Int32(96)]

        if const_expr(self.persistent):
            # dO's SMEM doubles as the previous query's dQ staging buffer, so issue the first
            # KV stages before waiting for it to be released.
            dO_after_tile = cutlass.min(num_n_blocks, Int32(self.KV_stage)) - Int32(1)
        for loop_iter in cutlass.range(num_n_blocks, unroll=1):
            n_iter = num_n_blocks - Int32(1) - loop_iter
            pipeline_KV.producer_acquire(producer_state_KV)
            if const_expr(self.sparse_block_size < self.tile_n):
                mbar_ptr = pipeline_KV.producer_get_barrier(producer_state_KV)
                base_entry = n_iter * Int32(self.gather_blocks_per_tile)
                cache_slot = base_entry // Int32(cute.arch.WARP_SIZE)
                cached_topk = cached_topk0
                if cache_slot == Int32(1):
                    cached_topk = cached_topk1
                if cache_slot == Int32(2):
                    cached_topk = cached_topk2
                if cache_slot == Int32(3):
                    cached_topk = cached_topk3
                for segment in cutlass.range_constexpr(self.gather_blocks_per_tile):
                    source_lane = (
                        base_entry + Int32(segment)
                    ) % Int32(cute.arch.WARP_SIZE)
                    kv_block = cute.arch.shuffle_sync(cached_topk, source_lane)
                    for ks in cutlass.range_constexpr(self.k_subtiles_qk):
                        cute.copy(
                            tma_atom_KV_sparse,
                            tKVgKV[None, kv_block, Int32(ks)],
                            tKVsKV[None, (producer_state_KV.index, Int32(ks), Int32(segment))],
                            tma_bar_ptr=mbar_ptr,
                        )
            else:
                n_block = self._get_sparse_n_block(mQ2KIndices, head_idx, global_q, n_iter)
                load_KV(n_block, producer_state=producer_state_KV)
            pipeline_KV.producer_commit(producer_state_KV)
            producer_state_KV.advance()
            if const_expr(self.persistent):
                if loop_iter == dO_after_tile:
                    pipeline_dO.producer_acquire(producer_state_dO)
                    load_dO(
                        Int64(m_block),
                        producer_state=producer_state_dO,
                        cache_policy=Int64(copy_utils.L2_EVICT_FIRST),
                    )
                    pipeline_dO.producer_commit(producer_state_dO)
        if const_expr(self.persistent):
            # Exactly one dO load was issued inside the loop above (num_n_blocks > 0).
            producer_state_dO.advance()
        return (
            producer_state_Q,
            producer_state_KV,
            producer_state_dO,
            producer_state_LSE,
            producer_state_dPsum,
        )

    def make_load_states(self):
        return (
            cutlass.pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Producer, self.Q_stage),
            cutlass.pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Producer, self.KV_stage),
            cutlass.pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Producer, self.dO_stage),
            cutlass.pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Producer, self.Q_stage),
            cutlass.pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Producer, self.dO_stage),
        )

    @cute.jit
    def mma_score(
        self,
        tiled_mma_S: cute.TiledMma,
        tiled_mma_dP: cute.TiledMma,
        sQ: cute.Tensor,
        sKV: cute.Tensor,
        sV: cute.Tensor,
        sdO: cute.Tensor,
        tStS: cute.Tensor,
        tdPtdP: cute.Tensor,
        pipeline_Q: PipelineAsync,
        pipeline_KV: PipelineAsync,
        pipeline_dO: PipelineAsync,
        pipeline_S: PipelineAsync,
        pipeline_dP: PipelineAsync,
        num_n_blocks: Int32,
        states: Optional[tuple] = None,
    ):
        tSrQ = tiled_mma_S.make_fragment_A(sQ)
        tSrKV = tiled_mma_S.make_fragment_B(sKV)
        tdPrdO = tiled_mma_dP.make_fragment_A(sdO)
        tdPrV = tiled_mma_dP.make_fragment_B(sV)

        if const_expr(states is None):
            states = self.make_score_states()
        consumer_state_Q, consumer_state_KV, consumer_state_dO, producer_state_S, producer_state_dP = states

        pipeline_Q.consumer_wait(consumer_state_Q)
        if const_expr(not self.persistent):
            pipeline_dO.consumer_wait(consumer_state_dO)
        for loop_iter in cutlass.range(num_n_blocks, unroll=1):
            pipeline_KV.consumer_wait(consumer_state_KV)
            pipeline_S.producer_acquire(producer_state_S)
            gemm_ptx_w_idx(
                tiled_mma_S,
                tStS,
                tSrQ,
                tSrKV,
                sA=sQ,
                sB=sKV,
                A_idx=consumer_state_Q.index,
                B_idx=consumer_state_KV.index,
                zero_init=True,
            )
            cute.arch.fence_view_async_tmem_store()
            pipeline_S.producer_commit(producer_state_S)
            producer_state_S.advance()
            if const_expr(self.persistent):
                # dO arrives after the previous query's dQ epilogue frees its SMEM; S does not need it.
                if loop_iter == Int32(0):
                    pipeline_dO.consumer_wait(consumer_state_dO)
            pipeline_dP.producer_acquire(producer_state_dP)
            gemm_ptx_w_idx(
                tiled_mma_dP,
                tdPtdP,
                tdPrdO,
                tdPrV,
                sA=sdO,
                sB=sV,
                A_idx=consumer_state_dO.index,
                B_idx=consumer_state_KV.index,
                zero_init=True,
            )
            cute.arch.fence_view_async_tmem_store()
            pipeline_dP.producer_commit(producer_state_dP)
            producer_state_dP.advance()
            consumer_state_KV.advance()
        # Q and dO are released by other roles; only advance this warp's view of their phase.
        consumer_state_Q.advance()
        consumer_state_dO.advance()
        return (consumer_state_Q, consumer_state_KV, consumer_state_dO, producer_state_S, producer_state_dP)

    def make_score_states(self):
        return (
            pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Consumer, self.Q_stage),
            pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Consumer, self.KV_stage),
            pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Consumer, self.dO_stage),
            pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Producer, 1),
            pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Producer, 1),
        )

    @cute.jit
    def mma_gradient(
        self,
        tiled_mma_dV: cute.TiledMma,
        tiled_mma_dV_tail: cute.TiledMma,
        tiled_mma_dK: cute.TiledMma,
        tiled_mma_dQ: cute.TiledMma,
        sQt: cute.Tensor,
        sQt_stage1: cute.Tensor,
        sKt: cute.Tensor,
        sdOt: cute.Tensor,
        sdOt_stage1: cute.Tensor,
        sdOt_stage1_tail: cute.Tensor,
        sP: cute.Tensor,
        sdSt: cute.Tensor,
        sdS: cute.Tensor,
        tdVtdV: tuple,
        tdKtdK: tuple,
        tdQtdQ: cute.Tensor,
        pipeline_Q: PipelineAsync,
        pipeline_KV: PipelineAsync,
        pipeline_dO: PipelineAsync,
        pipeline_P: PipelineAsync,
        pipeline_dS: PipelineAsync,
        pipeline_dKV: PipelineAsync,
        pipeline_dQ: PipelineAsync,
        num_n_blocks: Int32,
        states: Optional[tuple] = None,
    ):
        tdVrdOt = tiled_mma_dV.make_fragment_A(sdOt)
        tdVrdOt1 = tiled_mma_dV.make_fragment_A(sdOt_stage1)
        tdVrdOt1_tail = tiled_mma_dV_tail.make_fragment_A(sdOt_stage1_tail)
        tdVrP = tiled_mma_dV.make_fragment_B(sP)
        tdVrP_tail = tiled_mma_dV_tail.make_fragment_B(sP)
        tdKrQ = tiled_mma_dK.make_fragment_A(sQt)
        tdKrQ1 = tiled_mma_dK.make_fragment_A(sQt_stage1)
        tdKrdS = tiled_mma_dK.make_fragment_B(sdSt)
        tdQrdS = tiled_mma_dQ.make_fragment_A(sdS)
        tdQrK = tiled_mma_dQ.make_fragment_B(sKt)
        tdVtdV0, tdVtdV1, tdVtdV1_tail = tdVtdV
        tdKtdK0, tdKtdK1 = tdKtdK

        if const_expr(states is None):
            states = self.make_gradient_states()
        (
            consumer_state_Q,
            consumer_state_KV,
            consumer_state_dO,
            consumer_state_P,
            consumer_state_dS,
            producer_state_dQ,
            producer_phase_dKV,
        ) = states

        pipeline_Q.consumer_wait(consumer_state_Q)
        q_release_state = consumer_state_Q.clone()
        consumer_state_Q.advance()
        pipeline_dO.consumer_wait(consumer_state_dO)
        if const_expr(self.zero_dO_prefix):
            # The zeroing warps and this warp sync at different PCs.
            named_barrier_sync_unaligned(
                self.manual_dO_sync_barrier.barrier_id, self.manual_dO_sync_barrier.num_threads
            )

        if num_n_blocks > Int32(0):
            pipeline_dQ.producer_acquire(producer_state_dQ)
            for loop_iter in cutlass.range(num_n_blocks, unroll=1):
                pipeline_KV.consumer_wait(consumer_state_KV)
                pipeline_P.consumer_wait(consumer_state_P)

                pipeline_dKV.sync_object_empty.wait(0, producer_phase_dKV)
                gemm_ptx_w_idx(
                    tiled_mma_dV,
                    tdVtdV0,
                    tdVrdOt,
                    tdVrP,
                    sA=sdOt,
                    sB=sP,
                    A_idx=consumer_state_dO.index,
                    zero_init=True,
                )

                pipeline_dS.consumer_wait(consumer_state_dS)
                gemm_ptx_w_idx(
                    tiled_mma_dK,
                    tdKtdK0,
                    tdKrQ,
                    tdKrdS,
                    sA=sQt,
                    sB=sdSt,
                    A_idx=q_release_state.index,
                    zero_init=False,
                )
                cute.arch.fence_view_async_tmem_store()
                pipeline_dKV.sync_object_full.arrive(
                    0, pipeline_dKV.producer_mask, pipeline_dKV.cta_group
                )

                pipeline_dKV.sync_object_empty.wait(1, producer_phase_dKV)
                if const_expr(self.tile_hdimv < self.tile_hdim):
                    gemm_ptx_w_idx(
                        tiled_mma_dK,
                        tdKtdK1,
                        tdKrQ1,
                        tdKrdS,
                        sA=sQt_stage1,
                        sB=sdSt,
                        A_idx=q_release_state.index,
                        zero_init=True,
                    )
                    gemm_ptx_w_idx(
                        tiled_mma_dV_tail,
                        tdVtdV1_tail,
                        tdVrdOt1_tail,
                        tdVrP_tail,
                        sA=sdOt_stage1_tail,
                        sB=sP,
                        A_idx=consumer_state_dO.index,
                        zero_init=False,
                    )
                else:
                    gemm_ptx_w_idx(
                        tiled_mma_dV,
                        tdVtdV1,
                        tdVrdOt1,
                        tdVrP,
                        sA=sdOt_stage1,
                        sB=sP,
                        A_idx=consumer_state_dO.index,
                        zero_init=True,
                    )
                    gemm_ptx_w_idx(
                        tiled_mma_dK,
                        tdKtdK1,
                        tdKrQ1,
                        tdKrdS,
                        sA=sQt_stage1,
                        sB=sdSt,
                        A_idx=q_release_state.index,
                        zero_init=False,
                    )
                pipeline_P.consumer_release(consumer_state_P)
                consumer_state_P.advance()
                cute.arch.fence_view_async_tmem_store()
                pipeline_dKV.sync_object_full.arrive(
                    1, pipeline_dKV.producer_mask, pipeline_dKV.cta_group
                )
                producer_phase_dKV ^= 1

                gemm_ptx_w_idx(
                    tiled_mma_dQ,
                    tdQtdQ,
                    tdQrdS,
                    tdQrK,
                    sA=sdS,
                    sB=sKt,
                    B_idx=consumer_state_KV.index,
                    zero_init=loop_iter == Int32(0),
                )
                pipeline_dS.consumer_release(consumer_state_dS)
                consumer_state_dS.advance()
                pipeline_KV.consumer_release(consumer_state_KV)
                consumer_state_KV.advance()

            cute.arch.fence_view_async_tmem_store()
            pipeline_dQ.producer_commit(producer_state_dQ)
            producer_state_dQ.advance()

        pipeline_Q.consumer_release(q_release_state)
        if const_expr(self.persistent):
            # The nondeterministic dQ epilogue stages through dO's SMEM; it releases dO
            # once the TMA store has read the staging buffer.
            consumer_state_dO.advance()
        else:
            pipeline_dO.consumer_release(consumer_state_dO)
        return (
            consumer_state_Q,
            consumer_state_KV,
            consumer_state_dO,
            consumer_state_P,
            consumer_state_dS,
            producer_state_dQ,
            producer_phase_dKV,
        )

    def make_gradient_states(self):
        return (
            pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Consumer, self.Q_stage),
            pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Consumer, self.KV_stage),
            pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Consumer, self.dO_stage),
            pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Consumer, 1),
            pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Consumer, 1),
            pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Producer, 1),
            Int32(1),
        )

    @cute.jit
    def compute_loop(
        self,
        thr_mma_S: cute.ThrMma,
        thr_mma_dP: cute.ThrMma,
        tStS: cute.Tensor,
        tdPtdP: cute.Tensor,
        sLSE: cute.Tensor,
        sdPsum: cute.Tensor,
        mPStats: cute.Tensor,
        sMaskKvMeta: cute.Tensor,
        sP: cute.Tensor,
        sdSt: cute.Tensor,
        sdS: cute.Tensor,
        pipeline_LSE: PipelineAsync,
        pipeline_dPsum: PipelineAsync,
        pipeline_S: PipelineAsync,
        pipeline_P: PipelineAsync,
        pipeline_dP: PipelineAsync,
        pipeline_dS: PipelineAsync,
        softmax_scale: Float32,
        softmax_scale_log2: Float32,
        m_block: Int32,
        mQ2KIndices: cute.Tensor,
        global_q: Int32,
        topk_len: Int32,
        head_idx: Int32,
        batch_idx: Int32,
        seqlen_k: Int32,
        seqlen_q: Int32,
        num_n_blocks: Int32,
        packed_total_q: Int64,
        states: Optional[tuple] = None,
    ):
        tidx = cute.arch.thread_idx()[0] % (cute.arch.WARP_SIZE * len(self.compute_warp_ids))
        dp_idx = tidx % 128

        if const_expr(states is None):
            states = self.make_compute_states()
        (
            consumer_state_S,
            producer_state_P,
            consumer_state_dP,
            producer_state_dS,
            consumer_state_LSE,
            consumer_state_dPsum,
        ) = states

        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(16)),
            Float32,
        )
        tST = tStS[(None, None), 0, 0]
        tdPT = tdPtdP[(None, None), 0, 0]
        cST = cute.make_identity_tensor(cute.select(self.cta_tiler, mode=[0, 1]))
        num_wg = len(self.compute_warp_ids) // 4
        wg_idx = tidx // 128
        tiled_t2r = tcgen05.make_tmem_copy(tmem_load_atom, tST)
        thr_t2r = tiled_t2r.get_slice(dp_idx)
        tTR_cST = split_wg_dkdv(thr_t2r.partition_D(cST), num_wg, wg_idx)
        tTR_tST = split_wg_dkdv(thr_t2r.partition_S(tST), num_wg, wg_idx)
        tTR_tdPT = split_wg_dkdv(thr_t2r.partition_S(tdPT), num_wg, wg_idx)

        if const_expr(self.fuse_preprocess):
            # Natural-log LSE -> log2 domain in SMEM once per query, exactly as the standalone
            # preprocess; the barrier below publishes it to the other compute threads.
            LOG2_E = math.log2(math.e)
            pipeline_LSE.consumer_wait(consumer_state_LSE)
            if tidx < Int32(self.tile_m):
                lse = sLSE[tidx, consumer_state_LSE.index]
                sLSE[tidx, consumer_state_LSE.index] = (
                    lse * LOG2_E if lse != -Float32.inf else Float32(0.0)
                )
        if const_expr(self.sparse_block_size < self.tile_n):
            if num_n_blocks > Int32(0):
                if tidx < Int32(self.gather_blocks_per_tile):
                    sparse_entry = (
                        (num_n_blocks - Int32(1)) * Int32(self.gather_blocks_per_tile)
                        + tidx
                    )
                    kv_block = Int32(0)
                    if sparse_entry < topk_len:
                        kv_block = mQ2KIndices[head_idx, global_q, sparse_entry]
                    sMaskKvMeta[tidx] = kv_block
                cute.arch.fence_view_async_shared()
                self.compute_sync_barrier.arrive_and_wait()
        elif const_expr(self.fuse_preprocess):
            self.compute_sync_barrier.arrive_and_wait()

        if const_expr(not self.fuse_preprocess):
            pipeline_LSE.consumer_wait(consumer_state_LSE)
            pipeline_dPsum.consumer_wait(consumer_state_dPsum)
        for loop_iter in cutlass.range(num_n_blocks, unroll=1):
            n_iter = num_n_blocks - Int32(1) - loop_iter
            pipeline_S.consumer_wait(consumer_state_S)
            tTR_rP = cute.make_rmem_tensor(tTR_cST.shape, Float32)
            cute.copy(tiled_t2r, tTR_tST, tTR_rP)
            cute.arch.fence_view_async_tmem_load()
            with cute.arch.elect_one():
                pipeline_S.consumer_release(consumer_state_S)
            consumer_state_S.advance()

            if loop_iter == Int32(0):
                for i in cutlass.range(cute.size(tTR_rP), unroll_full=True):
                    row_idx = cute.get(tTR_cST[i], mode=[0])
                    if const_expr(self.pack_gqa):
                        row_idx = (
                            m_block * Int32(self.tile_m // self.qhead_per_kvhead)
                            + row_idx // Int32(self.qhead_per_kvhead)
                        )
                    else:
                        row_idx = row_idx + m_block * Int32(self.tile_m)
                    n_local = cute.get(tTR_cST[i], mode=[1])
                    if const_expr(self.sparse_block_size < self.tile_n):
                        sparse_entry, inner = self._get_sparse_entry_for_col(n_iter, n_local)
                        k_idx = self._get_sparse_k_idx_from_meta_unchecked(
                            sMaskKvMeta,
                            n_iter,
                            n_local,
                        )
                        in_topk = sparse_entry < topk_len
                    else:
                        k_idx, in_topk = self._get_sparse_k_idx(
                            mQ2KIndices,
                            topk_len,
                            head_idx,
                            global_q,
                            n_iter,
                            n_local,
                        )
                    valid = in_topk & (k_idx < seqlen_k)
                    if const_expr(self.is_causal):
                        causal_limit = row_idx + seqlen_k - seqlen_q
                        valid = valid & (k_idx <= causal_limit)
                    tTR_rP[i] = tTR_rP[i] if valid else -Float32.inf

            if const_expr(self.sparse_attn_p_mode):
                tTR_rP_cvt = self.reconstruct_attention_ste_probabilities(
                    tTR_cST,
                    tTR_rP,
                    sLSE,
                    mPStats,
                    consumer_state_LSE.index,
                    softmax_scale_log2,
                    packed_total_q,
                    global_q,
                    head_idx,
                    n_iter,
                )
            else:
                for i in cutlass.range(
                    0, cute.size(tTR_rP), 2, unroll_full=True
                ):
                    lse = (
                        -sLSE[
                            cute.get(tTR_cST[i], mode=[0]),
                            consumer_state_LSE.index,
                        ],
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
                        tTR_rP[i + 1], fastmath=True
                    )

                tTR_rP_cvt = self.quantize_elementwise(
                    tTR_rP, self.q_dtype
                )
            pipeline_P.producer_acquire(producer_state_P)
            self.reg_to_smem_tiled(
                tTR_rP_cvt,
                sP,
                (self.tile_n, self.tile_m),
                thr_t2r,
                dp_idx,
                num_wg,
                wg_idx,
                True,
            )
            cute.arch.fence_view_async_shared()
            # The pipeline mbarrier aggregates compute threads in the fast path.
            if const_expr(self.deterministic):
                self.compute_sync_barrier.arrive_and_wait()
            with cute.arch.elect_one():
                pipeline_P.producer_commit(producer_state_P)
            producer_state_P.advance()

            if const_expr(self.fuse_preprocess):
                if loop_iter == Int32(0):
                    pipeline_dPsum.consumer_wait(consumer_state_dPsum)
            pipeline_dP.consumer_wait(consumer_state_dP)
            tTR_rdPT = cute.make_rmem_tensor(tTR_cST.shape, Float32)
            cute.copy(tiled_t2r, tTR_tdPT, tTR_rdPT)
            cute.arch.fence_view_async_tmem_load()
            with cute.arch.elect_one():
                pipeline_dP.consumer_release(consumer_state_dP)
            consumer_state_dP.advance()

            for i in cutlass.range(0, cute.size(tTR_rdPT), 2, unroll_full=True):
                dpsum = (
                    -sdPsum[cute.get(tTR_cST[i], mode=[0]), consumer_state_dPsum.index],
                    -sdPsum[cute.get(tTR_cST[i + 1], mode=[0]), consumer_state_dPsum.index],
                )
                tTR_rdPT[i], tTR_rdPT[i + 1] = cute.arch.add_packed_f32x2(
                    (tTR_rdPT[i], tTR_rdPT[i + 1]),
                    dpsum,
                )
                tTR_rdPT[i], tTR_rdPT[i + 1] = cute.arch.mul_packed_f32x2(
                    (tTR_rdPT[i], tTR_rdPT[i + 1]),
                    (tTR_rP[i], tTR_rP[i + 1]),
                )
                tTR_rdPT[i], tTR_rdPT[i + 1] = cute.arch.mul_packed_f32x2(
                    (tTR_rdPT[i], tTR_rdPT[i + 1]),
                    (softmax_scale, softmax_scale),
                )

            tTR_rdS = self.quantize_elementwise(tTR_rdPT, self.ds_dtype)
            pipeline_dS.producer_acquire(producer_state_dS)
            self.reg_to_smem_tiled(
                tTR_rdS,
                sdS,
                (self.tile_m, self.tile_n),
                thr_t2r,
                dp_idx,
                num_wg,
                wg_idx,
                False,
            )

            cute.arch.fence_view_async_shared()
            # The pipeline mbarrier aggregates compute threads in the fast path.
            if const_expr(self.deterministic):
                self.compute_sync_barrier.arrive_and_wait()
            with cute.arch.elect_one():
                pipeline_dS.producer_commit(producer_state_dS)
            producer_state_dS.advance()

        if const_expr(self.persistent):
            # One elected arrive per compute warp (consumer group size); every thread has
            # finished reading sLSE/sdPsum for this query at this point.
            cute.arch.sync_warp()
            with cute.arch.elect_one():
                pipeline_LSE.consumer_release(consumer_state_LSE)
                pipeline_dPsum.consumer_release(consumer_state_dPsum)
            consumer_state_LSE.advance()
            consumer_state_dPsum.advance()
        else:
            pipeline_LSE.consumer_release(consumer_state_LSE)
            if const_expr(not self.fuse_preprocess):
                pipeline_dPsum.consumer_release(consumer_state_dPsum)
        return (
            consumer_state_S,
            producer_state_P,
            consumer_state_dP,
            producer_state_dS,
            consumer_state_LSE,
            consumer_state_dPsum,
        )

    def make_compute_states(self):
        return (
            pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Consumer, 1),
            pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Producer, 1),
            pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Consumer, 1),
            pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Producer, 1),
            cutlass.pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Consumer, self.Q_stage),
            pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Consumer, self.dO_stage),
        )

    @cute.jit
    def fused_dpsum(
        self,
        tidx: Int32,
        sdPsum: cute.Tensor,
        pipeline_dPsum: PipelineAsync,
        mO: cute.Tensor,
        sdO: cute.Tensor,
        pipeline_dO: PipelineAsync,
        global_q: Int32,
        states: Optional[tuple] = None,
    ):
        """dPsum = rowsum(O * dO) for this query on the reduce warps, published through
        pipeline_dPsum. O comes from global memory, dO from the swizzled SMEM tile of the dP MMA.
        """
        # Same lane mapping and summation order as the standalone preprocess, so dPsum is
        # bit-identical: lanes_per_row lanes share a row, each accumulating its 128-bit vectors
        # in order (cols_per_pass apart), then a width-lanes_per_row butterfly.
        lanes_per_row = 8
        vec_elems = 128 // self.do_dtype.width
        cols_per_pass = lanes_per_row * vec_elems
        sdO_logical = cute.composition(
            sdO,
            cute.make_ordered_layout((self.tile_m, self.tile_hdim), (0, 1)),
        )
        dO_col_offset = self.tile_hdim - self.tile_hdimv
        warp = tidx // Int32(cute.arch.WARP_SIZE)
        lane = tidx % Int32(cute.arch.WARP_SIZE)
        lane_in_row = lane % Int32(lanes_per_row)
        row_in_pass = lane // Int32(lanes_per_row)
        num_warps = len(self.reduce_warp_ids)
        rows_per_warp = self.tile_m // num_warps
        rows_per_pass = cute.arch.WARP_SIZE // lanes_per_row
        vec_layout = cute.make_layout((vec_elems,), stride=(1,))
        gmem_vec_copy = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), self.do_dtype, num_bits_per_copy=128
        )
        q_row_base = Int64(global_q) * Int64(self.qhead_per_kvhead)
        num_m_iter = rows_per_warp // rows_per_pass
        num_vec = self.tile_hdimv // cols_per_pass
        # Issue every O load before waiting on the dO TMA so the two DRAM latencies overlap.
        rO = cute.make_rmem_tensor((vec_elems, num_vec, num_m_iter), self.do_dtype)
        for m_iter in cutlass.range_constexpr(num_m_iter):
            row = warp * Int32(rows_per_warp) + Int32(m_iter * rows_per_pass) + row_in_pass
            for vec_iter in cutlass.range_constexpr(num_vec):
                d = lane_in_row * Int32(vec_elems) + Int32(vec_iter * cols_per_pass)
                gO_vec_ptr = cute.make_ptr(
                    self.do_dtype,
                    mO.iterator.toint()
                    + ((q_row_base + Int64(row)) * Int64(self.tile_hdimv) + Int64(d))
                    * Int64(self.do_dtype.width // 8),
                    mem_space=mO.iterator.memspace,
                    assumed_align=16,
                )
                gO_vec = cute.make_tensor(gO_vec_ptr, vec_layout)
                cute.copy(gmem_vec_copy, gO_vec, rO[None, vec_iter, m_iter])
        if const_expr(states is None):
            states = self.make_dpsum_states()
        dO_state, dpsum_state = states
        # Wait-only: another role releases dO.
        pipeline_dO.consumer_wait(dO_state)
        for m_iter in cutlass.range_constexpr(num_m_iter):
            row = warp * Int32(rows_per_warp) + Int32(m_iter * rows_per_pass) + row_in_pass
            pdpsum = Float32(0.0)
            for vec_iter in cutlass.range_constexpr(num_vec):
                d = lane_in_row * Int32(vec_elems) + Int32(vec_iter * cols_per_pass)
                rO_vec = rO[None, vec_iter, m_iter]
                sdO_vec = cute.tiled_divide(sdO_logical[row, None], (vec_elems,))[
                    None, (d + Int32(dO_col_offset)) // Int32(vec_elems)
                ]
                rdO_vec = cute.make_rmem_tensor(vec_layout.shape, self.do_dtype)
                cute.autovec_copy(sdO_vec, rdO_vec)
                for elem in cutlass.range_constexpr(vec_elems):
                    o = rO_vec[elem].to(Float32)
                    do = rdO_vec[elem].to(Float32)
                    pdpsum += o * do
            if m_iter == 0:
                # sdPsum of the previous query must have been consumed.
                pipeline_dPsum.producer_acquire(dpsum_state)
            pdpsum = utils.warp_reduce(pdpsum, operator.add, width=lanes_per_row)
            if lane_in_row == Int32(0):
                sdPsum[row, 0] = pdpsum
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            pipeline_dPsum.producer_commit(dpsum_state)
        dO_state.advance()
        dpsum_state.advance()
        return (dO_state, dpsum_state)

    def make_dpsum_states(self):
        return (
            pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Consumer, self.dO_stage),
            pipeline.make_pipeline_state(cutlass.pipeline.PipelineUserType.Producer, self.dO_stage),
        )

    @cute.jit
    def dKVacc_reduce(
        self,
        batch_idx: Int32,
        head_idx: Int32,
        m_block: Int32,
        num_n_blocks: Int32,
        mQ2KIndices: cute.Tensor,
        global_q: Int32,
        topk_len: Int32,
        sSparseKvMeta: cute.Tensor,
        sDkvSyncUnit: cute.Tensor,
        sDkvWriterRank: cute.Tensor,
        seqlen: SeqlenInfoQK,
        thr_mma_dV: cute.ThrMma,
        thr_mma_dV_tail: cute.ThrMma,
        thr_mma_dK: cute.ThrMma,
        thr_mma_dQ: cute.ThrMma,
        tdVtdV: tuple,
        tdKtdK: tuple,
        tdQtdQ: cute.Tensor,
        mdQ: cute.Tensor,
        sdQ: cute.Tensor,
        tma_atom_dQ: cute.CopyAtom,
        mdKVaccum: cute.Tensor,
        mWriteOrder: Optional[cute.Tensor],
        mDkvSemaphore: Optional[cute.Tensor],
        pipeline_dKV: PipelineAsync,
        pipeline_dQ: PipelineAsync,
        states: Optional[tuple] = None,
    ):
        num_reduce_threads = cute.arch.WARP_SIZE * len(self.reduce_warp_ids)
        tidx = cute.arch.thread_idx()[0] % num_reduce_threads
        if const_expr(states is None):
            consumer_state_dKV = cutlass.pipeline.make_pipeline_state(
                cutlass.pipeline.PipelineUserType.Consumer, self.dKV_stage
            )
        else:
            consumer_state_dKV = states[0]
        tdVtdV0, tdVtdV1, tdVtdV1_tail = tdVtdV
        _, tdKtdK1 = tdKtdK
        if const_expr(self.tile_hdimv < self.tile_hdim):
            tdKV_stage1 = tdKtdK1
            thr_mma_stage1 = thr_mma_dK
        else:
            tdKV_stage1 = tdVtdV1
            thr_mma_stage1 = thr_mma_dV

        default_kv_block = (
            seqlen.seqlen_k + Int32(self.sparse_block_size) - Int32(1)
        ) // Int32(self.sparse_block_size)
        if const_expr(not self.deterministic and self.sparse_block_size < self.tile_n):
            # Cache the full topK row to remove dependent global loads from the
            # REDG address chain while preserving the ordered sparse row.
            lane_idx = tidx % Int32(cute.arch.WARP_SIZE)
            cached_topk0 = default_kv_block
            cached_topk1 = default_kv_block
            cached_topk2 = default_kv_block
            cached_topk3 = default_kv_block
            if lane_idx < topk_len:
                cached_topk0 = mQ2KIndices[head_idx, global_q, lane_idx]
            if lane_idx + Int32(32) < topk_len:
                cached_topk1 = mQ2KIndices[head_idx, global_q, lane_idx + Int32(32)]
            if lane_idx + Int32(64) < topk_len:
                cached_topk2 = mQ2KIndices[head_idx, global_q, lane_idx + Int32(64)]
            if lane_idx + Int32(96) < topk_len:
                cached_topk3 = mQ2KIndices[head_idx, global_q, lane_idx + Int32(96)]

        for loop_iter in cutlass.range(num_n_blocks, unroll=1):
            n_iter = num_n_blocks - Int32(1) - loop_iter
            rKvBlock = default_kv_block
            if const_expr(self.deterministic):
                if tidx == Int32(0):
                    for segment in cutlass.range_constexpr(
                        self.gather_blocks_per_tile
                    ):
                        if const_expr(self.sparse_block_size < self.tile_n):
                            sparse_entry = (
                                n_iter * Int32(self.gather_blocks_per_tile)
                                + Int32(segment)
                            )
                        else:
                            sparse_entry = n_iter // Int32(
                                self.tiles_per_sparse_block
                            )
                        kv_block = (
                            seqlen.seqlen_k
                            + Int32(self.sparse_block_size)
                            - Int32(1)
                        ) // Int32(self.sparse_block_size)
                        if sparse_entry < topk_len:
                            kv_block = mQ2KIndices[
                                head_idx,
                                global_q,
                                sparse_entry,
                            ]
                        sSparseKvMeta[Int32(segment)] = kv_block
                    q_local = global_q - seqlen.offset_q
                    q_word_base = (
                        seqlen.offset_q + Int32(31) * batch_idx
                    ) // Int32(32)
                    q_word = q_word_base + q_local // Int32(32)
                    q_lane = q_local % Int32(32)
                    lower_mask = (
                        utils.shl_u32(Uint32(1), Uint32(q_lane)) - Uint32(1)
                    )
                    for sync_local in cutlass.range_constexpr(4):
                        n_local = Int32(sync_local * 16)
                        sparse_entry, _ = self._get_sparse_entry_for_col(
                            n_iter, n_local
                        )
                        writer_rank = Int32(-1)
                        sync_unit = Int32(0)
                        if sparse_entry < topk_len:
                            n_idx = self._get_sparse_k_idx_from_meta_unchecked(
                                sSparseKvMeta,
                                n_iter,
                                n_local,
                            )
                            write_order_sync_unit = n_idx // Int32(16)
                            sync_unit = (
                                seqlen.padded_offset_k + n_idx
                            ) // Int32(16)
                            packed = mWriteOrder[
                                head_idx,
                                write_order_sync_unit,
                                q_word,
                            ]
                            prefix = Int32(packed >> Int64(32))
                            bitmap = Uint32(packed)
                            writer_rank = prefix + Int32(
                                cute.arch.popc(bitmap & lower_mask)
                            )
                        sDkvSyncUnit[Int32(sync_local)] = sync_unit
                        sDkvWriterRank[Int32(sync_local)] = writer_rank
                cute.arch.fence_view_async_shared()
                self.reduce_sync_barrier.arrive_and_wait()
            else:
                lane_idx = tidx % Int32(cute.arch.WARP_SIZE)
                if const_expr(self.sparse_block_size < self.tile_n):
                    base_entry = n_iter * Int32(self.gather_blocks_per_tile)
                    cache_slot = base_entry // Int32(cute.arch.WARP_SIZE)
                    cached_topk = cached_topk0
                    if cache_slot == Int32(1):
                        cached_topk = cached_topk1
                    if cache_slot == Int32(2):
                        cached_topk = cached_topk2
                    if cache_slot == Int32(3):
                        cached_topk = cached_topk3
                    source_lane = (
                        base_entry + lane_idx
                    ) % Int32(cute.arch.WARP_SIZE)
                    rKvBlock = cute.arch.shuffle_sync(cached_topk, source_lane)
                elif lane_idx < Int32(self.gather_blocks_per_tile):
                    sparse_entry = n_iter // Int32(
                        self.tiles_per_sparse_block
                    )
                    if sparse_entry < topk_len:
                        rKvBlock = mQ2KIndices[
                            head_idx,
                            global_q,
                            sparse_entry,
                        ]
            consumer_state_dKV = self.epilogue_dKV(
                tidx,
                batch_idx,
                head_idx,
                m_block,
                n_iter,
                Int32(0),
                loop_iter == Int32(0),
                sSparseKvMeta,
                sDkvSyncUnit,
                sDkvWriterRank,
                rKvBlock,
                seqlen,
                thr_mma_dV,
                tdVtdV0,
                mdKVaccum,
                mDkvSemaphore,
                pipeline_dKV,
                consumer_state_dKV,
            )
            consumer_state_dKV = self.epilogue_dKV(
                tidx,
                batch_idx,
                head_idx,
                m_block,
                n_iter,
                Int32(1),
                loop_iter == Int32(0),
                sSparseKvMeta,
                sDkvSyncUnit,
                sDkvWriterRank,
                rKvBlock,
                seqlen,
                thr_mma_stage1,
                tdKV_stage1,
                mdKVaccum,
                mDkvSemaphore,
                pipeline_dKV,
                consumer_state_dKV,
            )
            _ = thr_mma_dV_tail
            _ = tdVtdV1_tail
            if const_expr(self.deterministic):
                cute.arch.fence_view_async_shared()
                self.reduce_sync_barrier.arrive_and_wait()

        if const_expr(self.deterministic):
            consumer_state_dQ = cutlass.pipeline.make_pipeline_state(
                cutlass.pipeline.PipelineUserType.Consumer, 1
            )
            if tidx < Int32(cute.arch.WARP_SIZE * self.dq_reduce_warp_count):
                self.epilogue_dQ(
                    tidx,
                    batch_idx,
                    head_idx,
                    m_block,
                    seqlen,
                    thr_mma_dQ,
                    tdQtdQ,
                    mdQ,
                    sdQ,
                    tma_atom_dQ,
                    pipeline_dQ,
                    consumer_state_dQ,
                    Float32(1.0),
                )
        return (consumer_state_dKV,)

    @cute.jit
    def epilogue_dKV(
        self,
        tidx: Int32,
        batch_idx: Int32,
        head_idx: Int32,
        m_block: Int32,
        n_iter: Int32,
        d_stage: Int32,
        needs_mask: cutlass.Boolean,
        sSparseKvMeta: cute.Tensor,
        sDkvSyncUnit: cute.Tensor,
        sDkvWriterRank: cute.Tensor,
        rKvBlock: Int32,
        seqlen: SeqlenInfoQK,
        thr_mma: cute.ThrMma,
        tdKVtdKV: cute.Tensor,
        mdKVaccum: cute.Tensor,
        mDkvSemaphore: Optional[cute.Tensor],
        pipeline_dKV: PipelineAsync,
        consumer_state_dKV: cutlass.pipeline.PipelineState,
    ) -> cutlass.pipeline.PipelineState:
        mdKV_cur = cute.domain_offset(
            (Int64(seqlen.padded_offset_k) * Int64(self.tile_hdim),),
            mdKVaccum[None, head_idx],
        )
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld16x256bOp(tcgen05.copy.Repetition(4)), Float32
        )
        tiled_t2r = tcgen05.make_tmem_copy(tmem_load_atom, tdKVtdKV)
        copy_tidx = tidx % Int32(128)
        thr_t2r = tiled_t2r.get_slice(copy_tidx)
        cdKV = cute.make_identity_tensor((self.d_chunk, self.tile_n))
        tdKVcdKV = thr_mma.partition_C(cdKV)
        tdKVtdKV_t2r = thr_t2r.partition_S(tdKVtdKV)
        tdKVcdKV_t2r = thr_t2r.partition_D(tdKVcdKV)

        pipeline_dKV.consumer_wait(consumer_state_dKV)

        tdKVrdKV_t2r = cute.make_rmem_tensor(tdKVcdKV_t2r.shape, Float32)
        cute.copy(tiled_t2r, tdKVtdKV_t2r, tdKVrdKV_t2r)
        cute.arch.fence_view_async_tmem_load()
        cute.arch.sync_warp()
        if tidx % Int32(cute.arch.WARP_SIZE) == Int32(0):
            pipeline_dKV.consumer_release(consumer_state_dKV)
        consumer_state_dKV.advance()

        d_base = d_stage * Int32(self.d_chunk)
        memspace = mdKV_cur.iterator.memspace
        if const_expr(self.pack_gqa):
            causal_limit = m_block * Int32(self.tile_m // self.qhead_per_kvhead)
        else:
            causal_limit = m_block * Int32(self.tile_m)
        causal_limit = causal_limit + seqlen.seqlen_k - seqlen.seqlen_q

        g = tidx // Int32(32)
        d_group = g % Int32(4)
        n_group = g // Int32(4)
        rem32 = tidx - g * Int32(32)
        r = rem32 // Int32(4)
        lane_p = rem32 - r * Int32(4)
        fake_base = d_group * Int32(32) + r * Int32(4)

        p_phase = lane_p
        if const_expr(self.deterministic):
            for lock_local in cutlass.range_constexpr(self.dkv_locks_per_tile):
                first_sync_local = Int32(lock_local * self.sync_units_per_dkv_lock)
                writer_rank = sDkvWriterRank[first_sync_local]
                if writer_rank >= Int32(0):
                    sync_unit = (
                        sDkvSyncUnit[first_sync_local]
                        // Int32(self.sync_units_per_dkv_lock)
                    )
                    lock_ptr = mDkvSemaphore[
                        head_idx,
                        sync_unit,
                        None,
                    ].iterator + d_stage
                    if tidx == Int32(0):
                        observed_rank = Int32(-1)
                        while observed_rank != writer_rank:
                            observed_rank = ld_acquire(lock_ptr)
                    self.reduce_sync_barrier.arrive_and_wait()

                    for sync_in_lock in cutlass.range_constexpr(
                        self.sync_units_per_dkv_lock
                    ):
                        sync_local = Int32(
                            lock_local * self.sync_units_per_dkv_lock + sync_in_lock
                        )
                        for q_in_unit in cutlass.range_constexpr(2):
                            q = sync_local * Int32(2) + Int32(q_in_unit)
                            for b in cutlass.range_constexpr(2):
                                v0_idx = Int32(32 * (q // 4) + 4 * (q % 4) + b)
                                v1_idx = v0_idx + Int32(2)
                                v2_idx = v0_idx + Int32(16)
                                v3_idx = v0_idx + Int32(18)
                                n_local = Int32(8 * q + 2 * p_phase + b)
                                n_idx = self._get_sparse_k_idx_from_meta_unchecked(
                                    sSparseKvMeta,
                                    n_iter,
                                    n_local,
                                )
                                offset = (
                                    Int64(n_idx) * Int64(self.tile_hdim)
                                    + Int64(d_base)
                                    + Int64(fake_base)
                                )
                                ptr = cute.make_ptr(
                                    Float32,
                                    mdKV_cur.iterator.toint() + offset * Int64(4),
                                    mem_space=memspace,
                                    assumed_align=16,
                                )
                                dkv0 = tdKVrdKV_t2r[v0_idx]
                                dkv1 = tdKVrdKV_t2r[v1_idx]
                                dkv2 = tdKVrdKV_t2r[v2_idx]
                                dkv3 = tdKVrdKV_t2r[v3_idx]
                                if needs_mask:
                                    write_dkv = n_idx <= causal_limit
                                    dkv0 = dkv0 if write_dkv else Float32(0.0)
                                    dkv1 = dkv1 if write_dkv else Float32(0.0)
                                    dkv2 = dkv2 if write_dkv else Float32(0.0)
                                    dkv3 = dkv3 if write_dkv else Float32(0.0)
                                copy_utils.atomic_add_fp32x4(
                                    dkv0,
                                    dkv1,
                                    dkv2,
                                    dkv3,
                                    ptr,
                                )
                    self.reduce_sync_barrier.arrive_and_wait()
                    if tidx == Int32(0):
                        red_release(lock_ptr, 1)
        else:
            for q_local in cutlass.range_constexpr(
                8 // (len(self.reduce_warp_ids) // 4)
            ):
                q = n_group * Int32(
                    8 // (len(self.reduce_warp_ids) // 4)
                ) + Int32(q_local)
                for b in cutlass.range_constexpr(2):
                    v0_idx = Int32(32 * (q // 4) + 4 * (q % 4) + b)
                    v1_idx = v0_idx + Int32(2)
                    v2_idx = v0_idx + Int32(16)
                    v3_idx = v0_idx + Int32(18)
                    n_local = Int32(8 * q + 2 * p_phase + b)
                    _, inner = self._get_sparse_entry_for_col(n_iter, n_local)
                    meta_entry = n_local // Int32(self.sparse_block_size)
                    kv_block = cute.arch.shuffle_sync(rKvBlock, meta_entry)
                    n_idx = kv_block * Int32(self.sparse_block_size) + inner
                    offset = (
                        Int64(n_idx) * Int64(self.tile_hdim)
                        + Int64(d_base)
                        + Int64(fake_base)
                    )
                    ptr = cute.make_ptr(
                        Float32,
                        mdKV_cur.iterator.toint() + offset * Int64(4),
                        mem_space=memspace,
                        assumed_align=16,
                    )
                    dkv0 = tdKVrdKV_t2r[v0_idx]
                    dkv1 = tdKVrdKV_t2r[v1_idx]
                    dkv2 = tdKVrdKV_t2r[v2_idx]
                    dkv3 = tdKVrdKV_t2r[v3_idx]
                    if needs_mask:
                        write_dkv = n_idx <= causal_limit
                        dkv0 = dkv0 if write_dkv else Float32(0.0)
                        dkv1 = dkv1 if write_dkv else Float32(0.0)
                        dkv2 = dkv2 if write_dkv else Float32(0.0)
                        dkv3 = dkv3 if write_dkv else Float32(0.0)
                    copy_utils.atomic_add_fp32x4(
                        dkv0,
                        dkv1,
                        dkv2,
                        dkv3,
                        ptr,
                    )
                    if needs_mask:
                        cute.arch.sync_warp()
        return consumer_state_dKV

    @cute.jit
    def store_zero_dQ(
        self,
        tidx: Int32,
        batch_idx: Int32,
        head_idx: Int32,
        m_block: Int32,
        seqlen: SeqlenInfoQK,
        mdQ: cute.Tensor,
    ):
        mdQ_cur = seqlen.offset_batch_Q(mdQ, batch_idx, dim=3)[None, None, head_idx]
        gdQ = cute.local_tile(mdQ_cur, (self.tile_m, self.tile_hdim), (m_block, 0))
        cdQ = cute.make_identity_tensor((self.tile_m, self.tile_hdim))
        copy_r2g = copy_utils.tiled_copy_2d(
            self.dq_dtype,
            self.tile_hdim,
            self.dq_reduce_warp_count * cute.arch.WARP_SIZE,
        )
        thread_copy = copy_r2g.get_slice(tidx)
        tDgdQ = thread_copy.partition_D(gdQ)
        tDcdQ = thread_copy.partition_D(cdQ)
        zero = cute.make_rmem_tensor_like(tDgdQ[None, 0, 0])
        zero.fill(self.dq_dtype(0.0))
        row_limit = seqlen.seqlen_q
        if const_expr(self.pack_gqa):
            row_limit *= Int32(self.qhead_per_kvhead)
        for m in cutlass.range(cute.size(tDgdQ.shape[1]), unroll_full=True):
            if m_block * Int32(self.tile_m) + tDcdQ[0, m, 0][0] < row_limit:
                for d in cutlass.range(cute.size(tDgdQ.shape[2]), unroll_full=True):
                    cute.copy(copy_r2g, zero, tDgdQ[None, m, d])

    @cute.jit
    def epilogue_dQ(
        self,
        tidx: Int32,
        batch_idx: Int32,
        head_idx: Int32,
        m_block: Int32,
        seqlen: SeqlenInfoQK,
        thr_mma_dQ: cute.ThrMma,
        tdQtdQ: cute.Tensor,
        mdQ: cute.Tensor,
        sdQ: cute.Tensor,
        tma_atom_dQ: cute.CopyAtom,
        pipeline_dQ: PipelineAsync,
        consumer_state_dQ: cutlass.pipeline.PipelineState,
        softmax_scale: Float32,
        pipeline_dO: Optional[PipelineAsync] = None,
    ) -> cutlass.pipeline.PipelineState:
        wg_idx = Int32(0)
        num_wg = 1
        leader_warp = (cute.arch.make_warp_uniform(cute.arch.warp_idx()) % 4) == 0
        sdQ_cur = sdQ[None, None, wg_idx]
        thr_layout_r2s_dQ = cute.make_ordered_layout((128, 1), order=(1, 0))
        val_layout_r2s_dQ = cute.make_ordered_layout(
            (1, 128 // self.dq_dtype.width), order=(1, 0)
        )
        copy_atom_r2s_dQ = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.dq_dtype,
            num_bits_per_copy=128,
        )
        thr_copy_r2s_dQ = cute.make_tiled_copy_tv(
            copy_atom_r2s_dQ, thr_layout_r2s_dQ, val_layout_r2s_dQ
        ).get_slice(tidx)
        if const_expr(self.deterministic):
            tdQsdQ_r2s = thr_copy_r2s_dQ.partition_D(sdQ_cur)
        mdQ_cur = seqlen.offset_batch_Q(mdQ, batch_idx, dim=3)[None, None, head_idx]
        gdQ_p = cute.local_tile(mdQ_cur, (self.tile_m, self.tile_hdim), (m_block, 0))
        gdQ = self.split_wg(gdQ_p, wg_idx, num_wg)
        gdQ_epi = cute.local_tile(gdQ, self.sdQ_epi_tile, (0, None))
        tdQsdQ, tdQgdQ = cpasync.tma_partition(
            tma_atom_dQ,
            0,
            cute.make_layout(1),
            cute.group_modes(sdQ_cur, 0, 2),
            cute.group_modes(gdQ_epi, 0, 2),
        )
        tmem_load_atom = cute.make_copy_atom(
            tcgen05.copy.Ld32x32bOp(
                tcgen05.copy.Repetition(self.dq_tmem_load_cols)
            ),
            Float32,
        )
        pipeline_dQ.consumer_wait(consumer_state_dQ)
        for epi_stage in cutlass.range_constexpr(self.num_epi_stages_dq):
            thr_copy_t2r = tcgen05.make_tmem_copy(tmem_load_atom, tdQtdQ).get_slice(tidx)
            tdQtdQ_t2r_p = thr_copy_t2r.partition_S(tdQtdQ)
            tdQtdQ_t2r = self.split_wg(tdQtdQ_t2r_p, wg_idx, num_wg)[None, None, 0, 0]
            tdQtdQ_t2r = tdQtdQ_t2r[None, epi_stage]
            cdQ = cute.make_identity_tensor((self.tile_m, self.tile_hdim))
            tdQcdQ = thr_mma_dQ.partition_C(cdQ)
            tdQcdQ_t2r_p = thr_copy_t2r.partition_D(tdQcdQ)
            tdQcdQ_t2r = self.split_wg(tdQcdQ_t2r_p, wg_idx, num_wg)[None, None, 0, 0]
            tdQcdQ_t2r = tdQcdQ_t2r[None, epi_stage]
            tdQrdQ_t2r = cute.make_rmem_tensor(tdQcdQ_t2r.shape, Float32)
            cute.copy(thr_copy_t2r, tdQtdQ_t2r, tdQrdQ_t2r)
            cute.arch.fence_view_async_tmem_load()
            for i in cutlass.range(
                cute.size(tdQrdQ_t2r.shape) // 2,
                unroll_full=True,
            ):
                tdQrdQ_t2r[2 * i], tdQrdQ_t2r[2 * i + 1] = (
                    cute.arch.mul_packed_f32x2(
                        (tdQrdQ_t2r[2 * i], tdQrdQ_t2r[2 * i + 1]),
                        (softmax_scale, softmax_scale),
                    )
                )
            tdQrdQ = cute.make_rmem_tensor(tdQrdQ_t2r.shape, self.dq_dtype)
            utils.cvt_f16(tdQrdQ_t2r, tdQrdQ)
            if const_expr(not self.deterministic):
                sdQ_stage = cute.local_tile(
                    sdQ_cur,
                    (self.tile_m, self.dq_tmem_load_cols),
                    (0, epi_stage),
                )
                tdQsdQ_r2s = thr_copy_r2s_dQ.partition_D(sdQ_stage)
            tdQrdQ_r2s = cute.make_tensor(tdQrdQ.iterator, tdQsdQ_r2s.shape)
            cute.copy(thr_copy_r2s_dQ, tdQrdQ_r2s, tdQsdQ_r2s)
            if const_expr(self.deterministic):
                cute.arch.fence_view_async_shared()
                cute.arch.barrier(
                    barrier_id=int(NamedBarrierBwdSm100.EpilogueWG1) + wg_idx,
                    number_of_threads=128,
                )
                if leader_warp:
                    cute.copy(tma_atom_dQ, tdQsdQ, tdQgdQ[None, epi_stage])
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                    cute.arch.barrier_arrive(
                        barrier_id=int(NamedBarrierBwdSm100.EpilogueWG1) + wg_idx,
                        number_of_threads=128 + cute.arch.WARP_SIZE,
                    )
                cute.arch.fence_view_async_shared()
                cute.arch.barrier(
                    barrier_id=int(NamedBarrierBwdSm100.EpilogueWG1) + wg_idx,
                    number_of_threads=128 + cute.arch.WARP_SIZE,
                )
            elif const_expr(epi_stage == self.num_epi_stages_dq - 1):
                cute.arch.fence_view_async_shared()
                cute.arch.barrier(
                    barrier_id=int(NamedBarrierBwdSm100.EpilogueWG1) + wg_idx,
                    number_of_threads=128,
                )
                if leader_warp:
                    # All dQ stages share one full-tile TMA store.
                    if const_expr(self.persistent):
                        cute.copy(
                            tma_atom_dQ,
                            tdQsdQ,
                            tdQgdQ[None, 0],
                            cache_policy=Int64(copy_utils.L2_EVICT_FIRST),
                        )
                    else:
                        cute.copy(tma_atom_dQ, tdQsdQ, tdQgdQ[None, 0])
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                    if const_expr(self.persistent):
                        # The staging buffer is dO's only SMEM stage: hand it back to the next
                        # query's load once the TMA store has read it.
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive(
                                pipeline_dO.sync_object_empty.get_barrier(Int32(0))
                            )

        cute.arch.sync_warp()
        with cute.arch.elect_one():
            pipeline_dQ.consumer_release(consumer_state_dQ)
        consumer_state_dQ.advance()
        return consumer_state_dQ


__all__ = ["SparseAttentionBackwardSm100"]
