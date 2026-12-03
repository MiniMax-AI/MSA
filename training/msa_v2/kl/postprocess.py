"""In-place fake-D to real-D conversion for SM100 KL dKI."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64
from cuda.bindings import driver as cuda

from msa_v2._common.cute_dsl_utils import assume_tensor_aligned


class SparseKlLossDkiPostprocessSm100:
    """Convert an in-place fake-D FP32 dKI accumulator to real-D."""

    def __init__(
        self,
        dtype: type[cutlass.Numeric],
        index_dim: int = 128,
        rows_per_cta: int = 128,
    ):
        assert dtype == Float32
        assert index_dim == 128
        assert rows_per_cta == 128
        self.dtype = dtype
        self.index_dim = index_dim
        self.rows_per_cta = rows_per_cta
        self.rows_per_warp = 4
        self.warps_per_cta = rows_per_cta // self.rows_per_warp
        self.load_vec_elems = 4
        self.store_vec_elems = 2
        self.threads_per_row = index_dim // self.load_vec_elems
        self.num_threads = self.warps_per_cta * cute.arch.WARP_SIZE

    @cute.jit
    def __call__(
        self,
        mDKI: cute.Tensor,
        scale: Float32,
        stream: cuda.CUstream,
    ):
        if cutlass.const_expr(mDKI.element_type != self.dtype):
            raise TypeError("dKI must be FP32")
        if cutlass.const_expr(cute.rank(mDKI.layout) != 3):
            raise TypeError("dKI must have rank 3")
        if cutlass.const_expr(mDKI.shape[2] != self.index_dim):
            raise TypeError("dKI must have index dimension 128")

        mDKI = assume_tensor_aligned(mDKI)
        load_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            Float32,
            num_bits_per_copy=self.load_vec_elems * Float32.width,
        )
        store_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            Float32,
            num_bits_per_copy=self.store_vec_elems * Float32.width,
        )
        grid_dim = (
            cute.ceil_div(cute.size(mDKI.shape[0]), self.rows_per_cta),
            1,
            1,
        )
        self.kernel(mDKI, scale, load_atom, store_atom).launch(
            grid=grid_dim,
            block=(self.num_threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mDKI: cute.Tensor,
        scale: Float32,
        load_atom: cute.CopyAtom,
        store_atom: cute.CopyAtom,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta_idx, _, _ = cute.arch.block_idx()
        total_k = Int32(mDKI.shape[0])
        warp_idx = tidx // Int32(cute.arch.WARP_SIZE)
        vec_in_row = tidx - warp_idx * Int32(cute.arch.WARP_SIZE)
        row_base = cta_idx * Int32(self.rows_per_cta) + warp_idx * Int32(
            self.rows_per_warp
        )
        fake_dim = vec_in_row * Int32(self.load_vec_elems)
        row_values = []
        zero_rows = []
        for row_offset in cutlass.range_constexpr(self.rows_per_warp):
            row_idx = row_base + Int32(row_offset)
            tDrDKI = cute.make_rmem_tensor((self.load_vec_elems,), Float32)
            tDrDKI.fill(0.0)
            if row_idx < total_k:
                element_offset = Int64(mDKI.layout((row_idx, Int32(0), fake_dim)))
                ptr = cute.make_ptr(
                    Float32,
                    mDKI.iterator.toint() + element_offset * Int64(4),
                    mem_space=mDKI.iterator.memspace,
                    assumed_align=16,
                )
                gVector = cute.make_tensor(
                    ptr,
                    cute.make_layout((self.load_vec_elems,), stride=(1,)),
                )
                cute.copy(load_atom, gVector, tDrDKI)
            row_values.append(tDrDKI)
            lane_is_zero = (
                (tDrDKI[0] == Float32(0.0))
                & (tDrDKI[1] == Float32(0.0))
                & (tDrDKI[2] == Float32(0.0))
                & (tDrDKI[3] == Float32(0.0))
            )
            zero_rows.append(cute.arch.vote_all_sync(lane_is_zero))

        cute.arch.sync_warp()
        # Only positive finite scales preserve untouched +0 rows without stores.
        scale_allows_zero_skip = (scale > Float32(0.0)) & (
            scale <= Float32(3.4028234663852886e38)
        )
        tile_16 = vec_in_row // Int32(4)
        rank = vec_in_row - tile_16 * Int32(4)
        real_dim_lo = tile_16 * Int32(16) + rank * Int32(2)
        real_dim_hi = real_dim_lo + Int32(8)
        for row_offset in cutlass.range_constexpr(self.rows_per_warp):
            row_idx = row_base + Int32(row_offset)
            tDrDKI = row_values[row_offset]
            tDrPairLo = cute.make_rmem_tensor((self.store_vec_elems,), Float32)
            tDrPairHi = cute.make_rmem_tensor((self.store_vec_elems,), Float32)
            tDrPairLo[0], tDrPairLo[1] = cute.arch.mul_packed_f32x2(
                (tDrDKI[0], tDrDKI[1]),
                (scale, scale),
            )
            tDrPairHi[0], tDrPairHi[1] = cute.arch.mul_packed_f32x2(
                (tDrDKI[2], tDrDKI[3]),
                (scale, scale),
            )
            if row_idx < total_k and not (
                zero_rows[row_offset] & scale_allows_zero_skip
            ):
                row_base_offset = Int64(mDKI.layout((row_idx, Int32(0), Int32(0))))
                ptr_lo = cute.make_ptr(
                    Float32,
                    mDKI.iterator.toint()
                    + (row_base_offset + Int64(real_dim_lo)) * Int64(4),
                    mem_space=mDKI.iterator.memspace,
                    assumed_align=8,
                )
                ptr_hi = cute.make_ptr(
                    Float32,
                    mDKI.iterator.toint()
                    + (row_base_offset + Int64(real_dim_hi)) * Int64(4),
                    mem_space=mDKI.iterator.memspace,
                    assumed_align=8,
                )
                gPairLo = cute.make_tensor(
                    ptr_lo,
                    cute.make_layout((self.store_vec_elems,), stride=(1,)),
                )
                gPairHi = cute.make_tensor(
                    ptr_hi,
                    cute.make_layout((self.store_vec_elems,), stride=(1,)),
                )
                cute.copy(store_atom, tDrPairLo, gPairLo)
                cute.copy(store_atom, tDrPairHi, gPairHi)


__all__ = ["SparseKlLossDkiPostprocessSm100"]
