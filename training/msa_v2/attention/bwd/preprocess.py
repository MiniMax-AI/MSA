"""Preprocess kernel for SM100 BF16 D=256 sparse backward attention."""

from __future__ import annotations

import math
import operator
from typing import Type

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, const_expr

from msa_v2._common import copy_utils, utils
from msa_v2._common.cute_dsl_utils import assume_tensor_aligned
from msa_v2._common.seqlen_info import SeqlenInfo
from msa_v2._common.tile_scheduler import (
    ParamsBase,
    SingleTileVarlenScheduler,
    TileSchedulerArguments,
)


class SparseAttentionBackwardPreprocessSm100:
    """Compute dPsum and LSElog2 for the pro D=256 GQA=128 backward kernel."""

    def __init__(
        self,
        dtype: Type[cutlass.Numeric],
        *,
        head_dim: int = 256,
        tile_m: int = 128,
        qhead_per_kvhead: int = 128,
        num_threads: int = 256,
    ):
        if head_dim not in (192, 256):
            raise NotImplementedError(
                "SparseAttentionBackwardPreprocessSm100 supports only head_dim in {192, 256}"
            )
        if dtype not in (cutlass.BFloat16, cutlass.Float16):
            raise TypeError("Preprocess only supports bf16/f16 O/dO")
        if num_threads % 32 != 0 or num_threads < tile_m:
            raise ValueError("num_threads must be a positive multiple of 32 and >= tile_m")
        self.dtype = dtype
        self.head_dim = head_dim
        self.tile_m = tile_m
        self.qhead_per_kvhead = qhead_per_kvhead
        self.num_threads = num_threads

    def _setup_attributes(self):
        copy_head_dim = 256 if self.head_dim != 256 else self.head_dim
        self.gmem_tiled_copy_O = copy_utils.tiled_copy_2d(
            self.dtype, copy_head_dim, self.num_threads
        )
        self.gmem_vec_copy_O = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.dtype,
            num_bits_per_copy=128,
        )

    @cute.jit
    def __call__(
        self,
        mO: cute.Tensor,
        mdO: cute.Tensor,
        mPdPsum: cute.Tensor,
        mLSE: cute.Tensor,
        mLSElog2: cute.Tensor,
        mTopkLength: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        stream: cuda.CUstream = None,
    ):
        if const_expr(mO.element_type != mdO.element_type):
            raise TypeError("mO and mdO must share dtype")
        if const_expr(mO.element_type not in (cutlass.BFloat16, cutlass.Float16)):
            raise TypeError("Only bf16/f16 O tensors are supported")
        if const_expr(mPdPsum.element_type != Float32):
            raise TypeError("mPdPsum must be fp32")
        if const_expr(mLSE.element_type != Float32):
            raise TypeError("mLSE must be fp32")
        if const_expr(mLSElog2.element_type != Float32):
            raise TypeError("mLSElog2 must be fp32")
        if const_expr(mTopkLength.element_type != Int32):
            raise TypeError("topk lengths must be int32")

        mO, mdO, mPdPsum, mLSE, mLSElog2 = [
            assume_tensor_aligned(t) for t in (mO, mdO, mPdPsum, mLSE, mLSElog2)
        ]
        self._setup_attributes()

        tile_sched_args = TileSchedulerArguments(
            num_block=cute.ceil_div(mO.shape[0], self.tile_m),
            num_head=mO.shape[1],
            num_batch=mCuSeqlensQ.shape[0] - 1,
            num_splits=1,
            seqlen_k=0,
            headdim=0,
            headdim_v=mO.shape[2],
            total_q=mO.shape[0],
            tile_shape_mn=(self.tile_m, 1),
            mCuSeqlensQ=mCuSeqlensQ,
        )
        tile_sched_params = SingleTileVarlenScheduler.to_underlying_arguments(tile_sched_args)
        grid = SingleTileVarlenScheduler.get_grid_shape(tile_sched_params)

        self.kernel(
            mO,
            mdO,
            mPdPsum,
            mLSE,
            mLSElog2,
            mTopkLength,
            mCuSeqlensQ,
            self.gmem_tiled_copy_O,
            self.gmem_vec_copy_O,
            tile_sched_params,
        ).launch(
            grid=grid,
            block=[self.num_threads, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mO: cute.Tensor,
        mdO: cute.Tensor,
        mPdPsum: cute.Tensor,
        mLSE: cute.Tensor,
        mLSElog2: cute.Tensor,
        mTopkLength: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        gmem_tiled_copy_O: cute.TiledCopy,
        gmem_vec_copy_O: cute.CopyAtom,
        tile_sched_params: ParamsBase,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tile_scheduler = SingleTileVarlenScheduler.create(tile_sched_params)
        work_tile = tile_scheduler.initial_work_tile_info()
        m_block, head_idx, batch_idx, _ = work_tile.tile_idx

        if work_tile.is_valid_tile:
            seqlen = SeqlenInfo.create(
                batch_idx,
                mO.shape[0],
                cu_seqlens=mCuSeqlensQ,
                tile=self.tile_m,
            )
            mO_cur = seqlen.offset_batch(mO, batch_idx, dim=0)[None, head_idx, None]
            mdO_cur = seqlen.offset_batch(mdO, batch_idx, dim=0)[None, head_idx, None]
            mLSE_cur = cute.domain_offset((seqlen.offset,), mLSE[None, head_idx])

            seqlen_q = seqlen.seqlen
            seqlen_limit = seqlen_q - m_block * self.tile_m
            hkv = head_idx // Int32(self.qhead_per_kvhead)
            hq_in_group = head_idx - hkv * Int32(self.qhead_per_kvhead)

            if const_expr(self.head_dim == 256):
                blk_shape = (self.tile_m, self.head_dim)
                gO = cute.local_tile(mO_cur, blk_shape, (m_block, 0))
                gdO = cute.local_tile(mdO_cur, blk_shape, (m_block, 0))
                gmem_thr_copy_O = gmem_tiled_copy_O.get_slice(tidx)
                tOgO = gmem_thr_copy_O.partition_S(gO)
                tOgdO = gmem_thr_copy_O.partition_S(gdO)
                cO = cute.make_identity_tensor(blk_shape)
                tOcO = gmem_thr_copy_O.partition_S(cO)
                t0OcO = gmem_tiled_copy_O.get_slice(0).partition_S(cO)

                tOrO = cute.make_rmem_tensor_like(tOgO)
                tOrdO = cute.make_rmem_tensor_like(tOgdO)
                tOrO.fill(0.0)
                tOrdO.fill(0.0)

                for m in cutlass.range(cute.size(tOrO.shape[1]), unroll_full=True):
                    if t0OcO[0, m, 0][0] < seqlen_limit - tOcO[0][0]:
                        q_abs = seqlen.offset + m_block * Int32(self.tile_m) + tOcO[0, m, 0][0]
                        if mTopkLength[hkv, q_abs] > Int32(0):
                            cute.copy(gmem_tiled_copy_O, tOgO[None, m, None], tOrO[None, m, None])
                            cute.copy(
                                gmem_tiled_copy_O,
                                tOgdO[None, m, None],
                                tOrdO[None, m, None],
                            )

                pdpsum = (tOrO.load().to(Float32) * tOrdO.load().to(Float32)).reduce(
                    cute.ReductionOp.ADD,
                    init_val=0.0,
                    reduction_profile=(0, None, 1),
                )
                threads_per_row = gmem_tiled_copy_O.layout_src_tv_tiled[0].shape[0]
                assert cute.arch.WARP_SIZE % threads_per_row == 0
                pdpsum = utils.warp_reduce(pdpsum, operator.add, width=threads_per_row)
                PdP_sum = cute.make_rmem_tensor(cute.size(tOrO, mode=[1]), Float32)
                PdP_sum.store(pdpsum)

                if tOcO[0, 0, 0][1] == 0:
                    for m in cutlass.range(cute.size(PdP_sum), unroll_full=True):
                        row = tOcO[0, m, 0][0]
                        if row < seqlen_limit:
                            q_abs = seqlen.offset + m_block * Int32(self.tile_m) + row
                            packed_idx = (
                                Int64(q_abs) * Int64(self.qhead_per_kvhead)
                                + Int64(hq_in_group)
                            )
                            mPdPsum[hkv, packed_idx] = PdP_sum[m]
            else:
                blk_shape = (self.tile_m, self.head_dim)
                gO = cute.local_tile(mO_cur, blk_shape, (m_block, 0))
                gdO = cute.local_tile(mdO_cur, blk_shape, (m_block, 0))
                lane_idx = tidx % Int32(cute.arch.WARP_SIZE)
                warp_idx = tidx // Int32(cute.arch.WARP_SIZE)
                lane_in_row = lane_idx % Int32(8)
                row_in_pass = lane_idx // Int32(8)
                num_warps = self.num_threads // cute.arch.WARP_SIZE
                rows_per_warp = self.tile_m // num_warps
                rows_per_pass = cute.arch.WARP_SIZE // 8
                vec_layout = cute.make_layout((8,), stride=(1,))
                gLSE = cute.local_tile(mLSE_cur, (self.tile_m,), (m_block,))

                # Eight lanes cooperate on each row; every lane issues three
                # aligned 128-bit O/dO vector loads.
                for m_iter in cutlass.range_constexpr(
                    rows_per_warp // rows_per_pass
                ):
                    row = (
                        warp_idx * Int32(rows_per_warp)
                        + Int32(m_iter * rows_per_pass)
                        + row_in_pass
                    )
                    pdpsum = Float32(0.0)
                    has_work = cutlass.Boolean(False)
                    if row < seqlen_limit:
                        q_abs = seqlen.offset + m_block * Int32(self.tile_m) + row
                        has_work = mTopkLength[hkv, q_abs] > Int32(0)
                    # Every lane still participates in the width-8 reduction.
                    # Empty rows never read O/dO, even when their values are NaN.
                    if has_work:
                        for vec_iter in cutlass.range_constexpr(3):
                            d = lane_in_row * Int32(8) + Int32(vec_iter * 64)
                            gO_vec_ptr = cute.make_ptr(
                                self.dtype,
                                gO[row, None].iterator.toint()
                                + Int64(d) * Int64(self.dtype.width // 8),
                                mem_space=gO.iterator.memspace,
                                assumed_align=16,
                            )
                            gdO_vec_ptr = cute.make_ptr(
                                self.dtype,
                                gdO[row, None].iterator.toint()
                                + Int64(d) * Int64(self.dtype.width // 8),
                                mem_space=gdO.iterator.memspace,
                                assumed_align=16,
                            )
                            gO_vec = cute.make_tensor(gO_vec_ptr, vec_layout)
                            gdO_vec = cute.make_tensor(gdO_vec_ptr, vec_layout)
                            rO_vec = cute.make_rmem_tensor(vec_layout.shape, self.dtype)
                            rdO_vec = cute.make_rmem_tensor(vec_layout.shape, self.dtype)
                            cute.copy(gmem_vec_copy_O, gO_vec, rO_vec)
                            cute.copy(gmem_vec_copy_O, gdO_vec, rdO_vec)
                            for elem in cutlass.range_constexpr(8):
                                o = rO_vec[elem].to(Float32)
                                do = rdO_vec[elem].to(Float32)
                                pdpsum += o * do
                    pdpsum = utils.warp_reduce(pdpsum, operator.add, width=8)
                    if lane_in_row == Int32(0) and row < seqlen_limit:
                        q_abs = seqlen.offset + m_block * Int32(self.tile_m) + row
                        packed_idx = (
                            Int64(q_abs) * Int64(self.qhead_per_kvhead)
                            + Int64(hq_in_group)
                        )
                        mPdPsum[hkv, packed_idx] = pdpsum
                    if lane_in_row == Int32(1) and row < seqlen_limit:
                        q_abs = seqlen.offset + m_block * Int32(self.tile_m) + row
                        packed_idx = (
                            Int64(q_abs) * Int64(self.qhead_per_kvhead)
                            + Int64(hq_in_group)
                        )
                        lse = -Float32.inf
                        if has_work:
                            lse = gLSE[row]
                        mLSElog2[hkv, packed_idx] = (
                            lse * math.log2(math.e) if lse != -Float32.inf else 0.0
                        )

            if const_expr(self.head_dim == 256):
                gLSE = cute.local_tile(mLSE_cur, (self.tile_m,), (m_block,))
                lse = -Float32.inf
                if tidx < Int32(self.tile_m) and tidx < seqlen_limit:
                    q_abs = seqlen.offset + m_block * Int32(self.tile_m) + tidx
                    if mTopkLength[hkv, q_abs] > Int32(0):
                        lse = gLSE[tidx]
                LOG2_E = math.log2(math.e)
                if tidx < Int32(self.tile_m) and tidx < seqlen_limit:
                    q_abs = seqlen.offset + m_block * Int32(self.tile_m) + tidx
                    packed_idx = (
                        Int64(q_abs) * Int64(self.qhead_per_kvhead)
                        + Int64(hq_in_group)
                    )
                    mLSElog2[hkv, packed_idx] = (
                        lse * LOG2_E if lse != -Float32.inf else 0.0
                    )


__all__ = ["SparseAttentionBackwardPreprocessSm100"]
