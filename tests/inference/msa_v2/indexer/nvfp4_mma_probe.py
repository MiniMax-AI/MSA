"""Single-tile probe of the Q4KV4 NVFP4 MMA operand and scale layouts.

``Nvfp4TileProbeSm100`` takes one 128-center K tile from four pool pages and one query's 16 heads through the
building blocks of :mod:`inference.msa_v2.indexer.common.nvfp4_mma` (page copies, scale transposition, UTCCP,
two MMAs, TMEM load) into a ``[128, 16]`` FP32 product, so ``test_nvfp4_mma_probe`` checks the operand and
scale layouts against torch. One warp's ``cp.async`` lands a pool page under the 64-byte swizzle
(``cp_async_page_sw64``); the mbarrier waits are bounded, so a phase that never completes is reported instead
of hanging the test.
"""

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cuda.bindings.driver as cuda
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from inference.msa_v2.indexer.common.nvfp4_mma import (
    SWIZZLE_64B,
    SWIZZLE_NONE,
    _i32,
    bulk_copy_g2s,
    ld_shared_u32,
    mma_mxf4nvf4,
    mxf4nvf4_idesc,
    shared_address,
    smem_desc,
    st_shared_v4_u32,
    tcgen05_fence_after,
    tcgen05_fence_before,
    tmem_alloc_warp,
    tmem_dealloc_warp,
    tmem_load_32x32b_x16,
    umma_commit,
    utccp_32x128b_warpx4,
)

ROW_BYTES = 64  # one center / head row: 128 E2M1 values
K_STEP_BYTES = 32  # 64 values: one MMA K step
UTCCP_TILE_BYTES = 512  # 32 lines x 16 bytes
PAGE_ROWS = 32
PAGE_BYTES = PAGE_ROWS * ROW_BYTES  # 2048


@dsl_user_op
def cp_async_16(dst: cutlass.Int32, src: cutlass.Int64, *, loc=None, ip=None) -> None:
    """``cp.async.cg`` of 16 bytes global -> shared (L1 bypassed)."""

    llvm.inline_asm(None, [_i32(dst, loc, ip), cutlass.Int64(src).ir_value(loc=loc, ip=ip)],
                    "cp.async.cg.shared.global [$0], [$1], 16;", "r,l", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def cp_async_mbar_arrive_noinc(mbar: cutlass.Int32, *, loc=None, ip=None) -> None:
    """This thread's prior cp.async copies arrive on mbarrier ``mbar`` when they complete (counts one arrival)."""

    llvm.inline_asm(None, [_i32(mbar, loc, ip)], "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];", "r",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@cute.jit
def cp_async_page_sw64(dst_slab: cutlass.Int32, src_page: cutlass.Int64, lane: cutlass.Int32) -> None:
    """One 2048-byte page (32 rows x 64 B) into a SWIZZLE_64B slab by one warp: 16-byte chunk c of row r lands at
    chunk c ^ ((r >> 1) & 3) of the row, the layout the UMMA K-major SW64 descriptor reads."""

    for k in cutlass.range_constexpr(4):
        j = lane + cutlass.Int32(32 * k)
        r = j >> cutlass.Int32(2)
        c = j & cutlass.Int32(3)
        d = c ^ ((r >> cutlass.Int32(1)) & cutlass.Int32(3))
        cp_async_16(dst_slab + r * cutlass.Int32(ROW_BYTES) + (d << cutlass.Int32(4)),
                    src_page + cutlass.Int64(r * cutlass.Int32(ROW_BYTES) + (c << cutlass.Int32(4))))


@dsl_user_op
def mbar_wait_bounded(mbar: cutlass.Int32, parity: cutlass.Int32, limit: cutlass.Int32, *, loc=None, ip=None):
    """Non-blocking ``mbarrier.test_wait.parity`` up to ``limit`` times; 1 when the phase completed, else 0."""

    res = llvm.inline_asm(
        T.i32(),
        [_i32(mbar, loc, ip), _i32(parity, loc, ip), _i32(limit, loc, ip)],
        "{ .reg .pred p, q; .reg .b32 i; mov.b32 i, 0; mov.b32 $0, 0;\n"
        "W${:uid}: mbarrier.test_wait.parity.shared::cta.b64 p, [$1], $2;\n"
        "@p bra D${:uid};\n add.s32 i, i, 1; setp.lt.s32 q, i, $3; @q bra W${:uid}; bra E${:uid};\n"
        "D${:uid}: mov.b32 $0, 1;\nE${:uid}: }",
        "=r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int32(res)


class Nvfp4TileProbeSm100:
    """``out[m, h] = sum_d q[h, d] k[m, d]`` for the 128 centers of pages ``pages[0..3]`` (32 each, in
    order) and the 16 heads of one NVFP4 query (``q_packed [16, 64]`` contiguous, UTCCP scale tile pair
    ``q_sf [2, 512]``), K scales in sglang's split order ``[P, 2, 32, 4]`` (page stride ``scale_page_stride``)."""

    threads = 160
    acc_col, sfa_col, sfb_col, tmem_cols = 0, 16, 24, 32

    def __init__(self, mode: int = 0):
        self.mode = mode  # 0: full product; 1: loads + scale transposition, shared memory dumped to mDbg;
        # 2: setup and TMEM only; 3: + bulk copies
        self.do_bulk = mode in (0, 1, 3)
        self.do_cp = mode in (0, 1)
        self.product = mode == 0
        self.dump = mode == 1

    @cute.jit
    def __call__(self, mK: cute.Tensor, mKScale: cute.Tensor, mPages: cute.Tensor, mQ: cute.Tensor,
                 mQSf: cute.Tensor, mOut: cute.Tensor, mDbg: cute.Tensor, k_page_stride: cutlass.Int64,
                 scale_page_stride: cutlass.Int64, stream: cuda.CUstream = None):
        self.kernel(mK, mKScale, mPages, mQ, mQSf, mOut, mDbg, k_page_stride, scale_page_stride).launch(
            grid=(1, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, mK: cute.Tensor, mKScale: cute.Tensor,
               mPages: cute.Tensor, mQ: cute.Tensor, mQSf: cute.Tensor, mOut: cute.Tensor, mDbg: cute.Tensor,
               k_page_stride: cutlass.Int64, scale_page_stride: cutlass.Int64):
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // cutlass.Int32(32)
        lane = tidx % cutlass.Int32(32)

        @cute.struct
        class Storage:
            cp_bar: cutlass.Int64
            bulk_bar: cutlass.Int64
            acc_bar: cutlass.Int64
            tmem_holder: cutlass.Int32

        smem = utils.SmemAllocator()
        st = smem.allocate(Storage)
        sK = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((4 * PAGE_BYTES,)), byte_alignment=1024)
        sQ = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1024,)), byte_alignment=1024)
        sRaw = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1024,)), byte_alignment=128)
        sKSf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1024,)), byte_alignment=128)
        sQSf = smem.allocate_tensor(cutlass.Uint8, cute.make_layout((1024,)), byte_alignment=128)
        bulk_bar = shared_address(st.bulk_bar.ptr)
        acc_bar = shared_address(st.acc_bar.ptr)
        k_base = shared_address(sK.iterator)
        q_base = shared_address(sQ.iterator)
        raw_base = shared_address(sRaw.iterator)
        ksf_base = shared_address(sKSf.iterator)
        qsf_base = shared_address(sQSf.iterator)

        if warp == cutlass.Int32(4):
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(st.bulk_bar.ptr, 1)
                cute.arch.mbarrier_init(st.cp_bar.ptr, 32)
                cute.arch.mbarrier_init(st.acc_bar.ptr, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        holder = shared_address(st.tmem_holder.ptr)
        if warp == cutlass.Int32(4):
            tmem_alloc_warp(holder, self.tmem_cols)
        tcgen05_fence_before()
        cute.arch.barrier()
        tcgen05_fence_after()
        tbase = cutlass.Int32(ld_shared_u32(holder))

        if warp == cutlass.Int32(4):
            with cute.arch.elect_one():
                if cutlass.const_expr(self.do_bulk):
                    cute.arch.mbarrier_arrive_and_expect_tx(st.bulk_bar.ptr, 3 * 1024)
                    for i in cutlass.range_constexpr(4):
                        bulk_copy_g2s(raw_base + cutlass.Int32(i * 256),
                                      mKScale.iterator.toint() + cutlass.Int64(mPages[i]) * scale_page_stride, 256, bulk_bar)
                    bulk_copy_g2s(q_base, mQ.iterator.toint(), 1024, bulk_bar)
                    bulk_copy_g2s(qsf_base, mQSf.iterator.toint(), 1024, bulk_bar)
        if cutlass.const_expr(self.do_cp):
            if warp == cutlass.Int32(4):
                for i in cutlass.range_constexpr(4):
                    cp_async_page_sw64(k_base + cutlass.Int32(i * PAGE_BYTES),
                                       mK.iterator.toint() + cutlass.Int64(mPages[i]) * k_page_stride, lane)
                cp_async_mbar_arrive_noinc(shared_address(st.cp_bar.ptr))
        ok_bulk = cutlass.Int32(2)
        ok = cutlass.Int32(2)
        if cutlass.const_expr(self.do_cp):
            ok = mbar_wait_bounded(shared_address(st.cp_bar.ptr), cutlass.Int32(0), cutlass.Int32(1 << 20))
        if cutlass.const_expr(self.do_bulk):
            ok_bulk = mbar_wait_bounded(bulk_bar, cutlass.Int32(0), cutlass.Int32(1 << 20))
        if tidx == cutlass.Int32(0):
            mDbg[16384] = cutlass.Uint8(ok)
            mDbg[16386] = cutlass.Uint8(ok_bulk)
        if warp == cutlass.Int32(0):
            # Line r of step s's tile: word i = the four step-s scales of row r of page i (split order).
            for s in cutlass.range_constexpr(2):
                w = [ld_shared_u32(raw_base + cutlass.Int32(i * 256 + s * 128) + lane * cutlass.Int32(4)) for i in range(4)]
                st_shared_v4_u32(ksf_base + cutlass.Int32(s * UTCCP_TILE_BYTES) + lane * cutlass.Int32(16), *w)
            cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.barrier()
        if cutlass.const_expr(self.dump):
            # Dump: sK (8192 B), raw scales, transposed scales, Q, Q scales (1024 B each).
            for i in cutlass.range(tidx, 8192 // 4, self.threads):
                for b in cutlass.range_constexpr(4):
                    mDbg[i * 4 + b] = cutlass.Uint8(ld_shared_u32(k_base + i * 4) >> cutlass.Uint32(8 * b))
            for i in cutlass.range(tidx, 1024 // 4, self.threads):
                for b in cutlass.range_constexpr(4):
                    sh = cutlass.Uint32(8 * b)
                    mDbg[8192 + i * 4 + b] = cutlass.Uint8(ld_shared_u32(raw_base + i * 4) >> sh)
                    mDbg[9216 + i * 4 + b] = cutlass.Uint8(ld_shared_u32(ksf_base + i * 4) >> sh)
                    mDbg[10240 + i * 4 + b] = cutlass.Uint8(ld_shared_u32(q_base + i * 4) >> sh)
                    mDbg[11264 + i * 4 + b] = cutlass.Uint8(ld_shared_u32(qsf_base + i * 4) >> sh)
        if cutlass.const_expr(self.product):
            if warp == cutlass.Int32(4):
                with cute.arch.elect_one():
                    tcgen05_fence_after()
                    for s in cutlass.range_constexpr(2):
                        utccp_32x128b_warpx4(tbase + cutlass.Int32(self.sfa_col + 4 * s),
                                             smem_desc(ksf_base + cutlass.Int32(s * UTCCP_TILE_BYTES), SWIZZLE_NONE, 128))
                        utccp_32x128b_warpx4(tbase + cutlass.Int32(self.sfb_col + 4 * s),
                                             smem_desc(qsf_base + cutlass.Int32(s * UTCCP_TILE_BYTES), SWIZZLE_NONE, 128))
                    for s in cutlass.range_constexpr(2):
                        mma_mxf4nvf4(tbase + cutlass.Int32(self.acc_col),
                                     smem_desc(k_base + cutlass.Int32(s * K_STEP_BYTES), SWIZZLE_64B, 512),
                                     smem_desc(q_base + cutlass.Int32(s * K_STEP_BYTES), SWIZZLE_64B, 512),
                                     tbase + cutlass.Int32(self.sfa_col + 4 * s), tbase + cutlass.Int32(self.sfb_col + 4 * s),
                                     cutlass.Int32(s), idesc=mxf4nvf4_idesc(16))
                    umma_commit(acc_bar)
        if cutlass.const_expr(self.product):
            if warp < cutlass.Int32(4):
                ok2 = mbar_wait_bounded(acc_bar, cutlass.Int32(0), cutlass.Int32(1 << 22))
                if tidx == cutlass.Int32(0):
                    mDbg[16385] = cutlass.Uint8(ok2)
                tcgen05_fence_after()
                vals = tmem_load_32x32b_x16(tbase + ((warp * cutlass.Int32(32)) << cutlass.Int32(16)) + cutlass.Int32(self.acc_col))
                row = warp * cutlass.Int32(32) + lane
                for j in cutlass.range_constexpr(16):
                    mOut[row * cutlass.Int32(16) + cutlass.Int32(j)] = vals[j]
                tcgen05_fence_before()
        cute.arch.barrier()
        if warp == cutlass.Int32(4):
            tmem_dealloc_warp(tbase, self.tmem_cols)
