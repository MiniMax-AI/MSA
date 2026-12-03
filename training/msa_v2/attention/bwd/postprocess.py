"""Postprocess for SM100 pro hd256 varlen fake-DIM dKV accumulators."""

from typing import Optional

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cute.typing import Float32, Int32, Int64

from msa_v2._common.cute_dsl_utils import assume_tensor_aligned
from msa_v2._common.seqlen_info import SeqlenInfoQK


def _real_d_to_fake_d(real_d: Int32) -> Int32:
    """Map local real DIM in [0, 128) to local fake DIM."""
    g = real_d // Int32(32)
    rem32 = real_d - g * Int32(32)
    h = rem32 // Int32(8)
    r = rem32 - h * Int32(8)
    return g * Int32(32) + r * Int32(4) + h


class SparseAttentionBackwardDkvPostprocessSm100:
    """Convert fake-DIM FP32 dKV accumulator to final dKV."""

    def __init__(
        self,
        dtype: type[cutlass.Numeric],
        tile_n: int = 64,
        head_dim: int = 256,
        d_chunk: int = 128,
        num_threads: int = 256,
    ):
        if tile_n != 64:
            raise NotImplementedError("SM100 pro dKV postprocess assumes tile_n=64")
        if head_dim != 256:
            raise NotImplementedError("SM100 pro dKV postprocess assumes D=256")
        if d_chunk != 128:
            raise NotImplementedError("SM100 pro dKV postprocess assumes d_chunk=128")
        if num_threads != 256:
            raise NotImplementedError("SM100 pro dKV postprocess assumes 256 threads")
        self.dtype = dtype
        self.tile_n = tile_n
        self.head_dim = head_dim
        self.d_chunk = d_chunk
        self.num_threads = num_threads

    @cute.jit
    def __call__(
        self,
        mdKVaccum_fake: cute.Tensor,
        mdKV: cute.Tensor,
        scale: Float32,
        mCuSeqlensK: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor] = None,
        max_seqlen_k: Int32 = 0,
        stream: cuda.CUstream = None,
    ):
        if cutlass.const_expr(mdKV.element_type not in [cutlass.Float16, cutlass.BFloat16]):
            raise TypeError("Only Float16 or BFloat16 dKV is supported")
        if cutlass.const_expr(mdKVaccum_fake.element_type not in [Float32]):
            raise TypeError("dKV accumulator tensor must be Float32")
        if cutlass.const_expr(mCuSeqlensK is None):
            raise TypeError("SM100 pro dKV postprocess requires varlen cu_seqlens_k")
        if cutlass.const_expr(cute.rank(mdKV.layout) != 3):
            raise TypeError("varlen postprocess expects rank3 dKV")
        if cutlass.const_expr(cute.rank(mdKVaccum_fake.layout) != 2):
            raise TypeError("varlen postprocess expects rank2 dKVaccum")

        mdKVaccum_fake, mdKV = [assume_tensor_aligned(t) for t in (mdKVaccum_fake, mdKV)]

        @cute.struct
        class SharedStorage:
            sfake: cute.struct.Align[
                cute.struct.MemRange[
                    Float32,
                    (self.num_threads // cute.arch.WARP_SIZE) * self.d_chunk,
                ],
                128,
            ]

        self.shared_storage = SharedStorage
        load_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            Float32,
            num_bits_per_copy=128,
        )
        store_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.dtype,
            num_bits_per_copy=2 * self.dtype.width,
        )
        grid_dim = (
            cute.ceil_div(max_seqlen_k, self.tile_n),
            mdKV.shape[1],
            (mCuSeqlensK.shape[0] - 1) * 2,
        )
        self.kernel(
            mdKVaccum_fake,
            mdKV,
            scale,
            mCuSeqlensK,
            mFragmentIndices,
            load_atom,
            store_atom,
        ).launch(
            grid=grid_dim,
            block=(self.num_threads, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mdKVaccum_fake: cute.Tensor,
        mdKV: cute.Tensor,
        scale: Float32,
        mCuSeqlensK: cute.Tensor,
        mFragmentIndices: Optional[cute.Tensor],
        load_atom: cute.CopyAtom,
        store_atom: cute.CopyAtom,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        n_block, head_idx, batch_stage = cute.arch.block_idx()
        stage = batch_stage % Int32(2)
        batch_idx = batch_stage // Int32(2)
        d_base = stage * Int32(self.d_chunk)
        seqlen = SeqlenInfoQK.create(
            batch_idx,
            0,
            mdKV.shape[0],
            mCuSeqlensQ=None,
            mCuSeqlensK=mCuSeqlensK,
            mFragmentIndices=mFragmentIndices,
            tile_m=self.tile_n,
            tile_n=self.tile_n,
        )
        is_group_end = True
        if cutlass.const_expr(mFragmentIndices is not None):
            batch = mFragmentIndices.shape[0]
            if batch_idx + Int32(1) < batch:
                is_group_end = (
                    mFragmentIndices[batch_idx + Int32(1)]
                    != mFragmentIndices[batch_idx]
                )
        seqlen_k = seqlen.seqlen_k if is_group_end else Int32(0)
        offset_k = seqlen.offset_k
        padded_offset_k = seqlen.padded_offset_k

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        num_warps = self.num_threads // cute.arch.WARP_SIZE
        sfake = storage.sfake.get_tensor(
            cute.make_layout(
                (num_warps, self.d_chunk),
                stride=(self.d_chunk, 1),
            )
        )
        warp_idx = tidx // Int32(cute.arch.WARP_SIZE)
        lane_idx = tidx % Int32(cute.arch.WARP_SIZE)
        vec_layout_f32 = cute.make_layout((4,), stride=(1,))
        vec_layout_out = cute.make_layout((2,), stride=(1,))

        # One warp owns one row at a time, using coalesced float4 loads and
        # BF16x2 stores around a warp-local permutation.
        rsrc = cute.make_rmem_tensor(vec_layout_f32.shape, Float32)
        first_n_local = warp_idx
        first_n_idx = n_block * Int32(self.tile_n) + first_n_local
        if first_n_idx < seqlen_k:
            first_accum_offset = (
                (Int64(padded_offset_k) + Int64(first_n_idx))
                * Int64(self.head_dim)
                + Int64(d_base)
                + Int64(lane_idx * Int32(4))
            )
            first_gsrc_ptr = cute.make_ptr(
                Float32,
                mdKVaccum_fake[head_idx, None].iterator.toint()
                + first_accum_offset * Int64(4),
                mem_space=mdKVaccum_fake.iterator.memspace,
                assumed_align=16,
            )
            first_gsrc = cute.make_tensor(first_gsrc_ptr, vec_layout_f32)
            cute.copy(load_atom, first_gsrc, rsrc)

        for n_iter in cutlass.range_constexpr(self.tile_n // num_warps):
            n_local = warp_idx + Int32(n_iter * num_warps)
            n_idx = n_block * Int32(self.tile_n) + n_local
            if n_idx < seqlen_k:
                sdst = cute.make_tensor(
                    sfake[warp_idx, None].iterator + lane_idx * Int32(4),
                    vec_layout_f32,
                )
                sdst.store(rsrc.load())
                cute.arch.sync_warp()

                if cutlass.const_expr(n_iter + 1 < self.tile_n // num_warps):
                    next_n_idx = n_idx + Int32(num_warps)
                    rnext = cute.make_rmem_tensor(vec_layout_f32.shape, Float32)
                    if next_n_idx < seqlen_k:
                        next_accum_offset = (
                            (Int64(padded_offset_k) + Int64(next_n_idx))
                            * Int64(self.head_dim)
                            + Int64(d_base)
                            + Int64(lane_idx * Int32(4))
                        )
                        next_gsrc_ptr = cute.make_ptr(
                            Float32,
                            mdKVaccum_fake[head_idx, None].iterator.toint()
                            + next_accum_offset * Int64(4),
                            mem_space=mdKVaccum_fake.iterator.memspace,
                            assumed_align=16,
                        )
                        next_gsrc = cute.make_tensor(next_gsrc_ptr, vec_layout_f32)
                        cute.copy(load_atom, next_gsrc, rnext)

                for half in cutlass.range_constexpr(2):
                    pair = Int32(half * cute.arch.WARP_SIZE) + lane_idx
                    real_d = pair * Int32(2)
                    fake_d0 = _real_d_to_fake_d(real_d)
                    fake_d1 = _real_d_to_fake_d(real_d + Int32(1))
                    rout = cute.make_rmem_tensor(vec_layout_out.shape, self.dtype)
                    rout[0] = (sfake[warp_idx, fake_d0] * scale).to(self.dtype)
                    rout[1] = (sfake[warp_idx, fake_d1] * scale).to(self.dtype)
                    gdst_ptr = cute.make_ptr(
                        self.dtype,
                        mdKV[offset_k + n_idx, head_idx, None].iterator.toint()
                        + Int64(d_base + real_d) * Int64(self.dtype.width // 8),
                        mem_space=mdKV.iterator.memspace,
                        assumed_align=4,
                    )
                    gdst = cute.make_tensor(
                        gdst_ptr,
                        vec_layout_out,
                    )
                    cute.copy(store_atom, rout, gdst)
                cute.arch.sync_warp()
                if cutlass.const_expr(n_iter + 1 < self.tile_n // num_warps):
                    if next_n_idx < seqlen_k:
                        rsrc.store(rnext.load())


__all__ = ["SparseAttentionBackwardDkvPostprocessSm100"]
