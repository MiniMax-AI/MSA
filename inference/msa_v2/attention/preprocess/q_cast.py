"""Saturating BF16-to-E4M3 query conversion kernel."""

import cutlass
from cutlass import BFloat16, Float32, Float8E4M3FN, Int32
import cutlass.cute as cute
import cuda.bindings.driver as cuda


class _CastBf16ToE4m3:
    """Saturating finite BF16 -> E4M3FN conversion with PDL stream chaining."""

    def __init__(self, *, use_pdl: bool = True) -> None:
        self.threads = 256
        self.max_grid = 4096
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        mSrc: cute.Tensor,
        mDst: cute.Tensor,
        num_vecs: Int32,
        stream: cuda.CUstream = None,
    ):
        grid_x = (num_vecs + Int32(self.threads - 1)) // Int32(self.threads)
        if grid_x < Int32(1):
            grid_x = Int32(1)
        if grid_x > Int32(self.max_grid):
            grid_x = Int32(self.max_grid)
        self.kernel(mSrc, mDst, num_vecs).launch(
            grid=(grid_x, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mSrc: cute.Tensor,
        mDst: cute.Tensor,
        num_vecs: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        mSrcVec = cute.tiled_divide(mSrc, (8,))
        mDstVec = cute.tiled_divide(mDst, (8,))
        stride = gdim * Int32(self.threads)
        for vec_idx in cutlass.range(
            bidx * Int32(self.threads) + tidx, num_vecs, stride, unroll=1
        ):
            rSrc = cute.make_rmem_tensor((8,), BFloat16)
            rF32 = cute.make_rmem_tensor((8,), Float32)
            rDst = cute.make_rmem_tensor((8,), Float8E4M3FN)
            cute.autovec_copy(mSrcVec[None, vec_idx], rSrc)
            rF32.store(rSrc.load().to(Float32))
            rDst.store(rF32.load().to(Float8E4M3FN))
            cute.autovec_copy(rDst, mDstVec[None, vec_idx])
