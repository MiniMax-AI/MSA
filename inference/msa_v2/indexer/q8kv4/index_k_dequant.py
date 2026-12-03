"""Packed NVFP4 to E4M3 dequantization for the indexer K operand.

Each thread owns one 16-channel scale group and converts it with the group
sequence of ``inference.msa_v2.common.nvfp4_e4m3_ptx``, whose closing E4M3
re-round is numerically load-bearing.
"""

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from inference.msa_v2.common.nvfp4_e4m3_ptx import (
    group16_to_e4m3_ptx,
    replicated_scale_ptx,
)


@dsl_user_op
def _dequant_group16(
    packed_addr: cutlass.Int64,
    scale_addr: cutlass.Int64,
    output_addr: cutlass.Int64,
    *,
    loc=None,
    ip=None,
):
    """Load eight packed bytes and one scale, then store sixteen E4M3 bytes."""

    llvm.inline_asm(
        None,
        [
            cutlass.Int64(packed_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int64(scale_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int64(output_addr).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t"
        ".reg .b8 b0, b1, b2, b3, b4, b5, b6, b7;\n\t"
        ".reg .b16 sf_pair, e0, e1, e2, e3, e4, e5, e6, e7;\n\t"
        ".reg .b32 w0, w1, sf, sf_bytes, sf_f16x2;\n\t"
        ".reg .b32 h0, h1, h2, h3, h4, h5, h6, h7;\n\t"
        ".reg .b32 p0, p1, p2, p3;\n\t"
        "ld.global.v2.b32 {w0, w1}, [$0];\n\t"
        "ld.global.u8 sf, [$1];\n\t"
        + replicated_scale_ptx("sf", 0)
        + group16_to_e4m3_ptx("w0", "w1")
        + "st.global.v4.b32 [$2], {p0, p1, p2, p3};\n\t"
        "}\n",
        "l,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class Nvfp4DequantSm100:
    """Bandwidth-oriented one-thread-per-scale-group conversion kernel.

    ``use_pdl`` launches the kernel as a programmatic dependent: it signals
    ``griddepcontrol.launch_dependents`` at entry so the score GEMM can set up
    early, and waits for its stream predecessor before touching any operand.
    """

    def __init__(self, *, use_pdl: bool = False):
        self.threads_per_cta = 256
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        mPacked: cute.Tensor,
        mScale: cute.Tensor,
        mOutput: cute.Tensor,
        total_groups: cutlass.Int32,
        stream: cuda.CUstream = None,
    ):
        self.kernel(mPacked, mScale, mOutput, total_groups).launch(
            grid=(cute.ceil_div(total_groups, self.threads_per_cta), 1, 1),
            block=(self.threads_per_cta, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
            min_blocks_per_mp=2,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        mPacked: cute.Tensor,
        mScale: cute.Tensor,
        mOutput: cute.Tensor,
        total_groups: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.use_pdl):
            # The dependent score GEMM waits for this whole grid before reading K, so
            # it may launch now; this grid's own reads and writes follow its
            # stream predecessor.
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()
        group = bidx * cutlass.Int32(self.threads_per_cta) + tidx
        if group < total_groups:
            group64 = cutlass.Int64(group)
            _dequant_group16(
                mPacked.iterator.toint() + group64 * cutlass.Int64(8),
                mScale.iterator.toint() + group64,
                mOutput.iterator.toint() + group64 * cutlass.Int64(16),
            )


@dsl_user_op
def _prefetch_l2_bulk(
    address: cutlass.Int64,
    size: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Hint an asynchronous L2 prefetch of ``size`` bytes (16-byte multiple)."""

    llvm.inline_asm(
        None,
        [
            cutlass.Int64(address).ir_value(loc=loc, ip=ip),
            cutlass.Int32(size).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_group16_if(
    packed_addr: cutlass.Int64,
    scale_addr: cutlass.Int64,
    valid: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Eight packed bytes and one scale byte of a group when ``valid`` is
    nonzero, else zeros (a zero group converts to sixteen E4M3 zeros)."""

    word_type = cutlass.Uint32.mlir_type
    result = llvm.inline_asm(
        llvm.StructType.get_literal([word_type, word_type, word_type]),
        [
            cutlass.Int64(packed_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int64(scale_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(valid).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, $5, 0;\n\t"
        "mov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\tmov.b32 $2, 0;\n\t"
        "@p ld.global.v2.b32 {$0, $1}, [$3];\n\t"
        "@p ld.global.u8 $2, [$4];\n\t}",
        "=r,=r,=r,l,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint32(llvm.extractvalue(word_type, result, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(word_type, result, [1], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(word_type, result, [2], loc=loc, ip=ip)),
    )


@dsl_user_op
def _convert_store_group16(
    w0: cutlass.Uint32,
    w1: cutlass.Uint32,
    sf: cutlass.Uint32,
    output_addr: cutlass.Int64,
    *,
    loc=None,
    ip=None,
):
    """The conversion of ``_dequant_group16`` on loaded words: sixteen E4M3
    bytes from eight packed bytes and one scale byte."""

    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(sf).ir_value(loc=loc, ip=ip),
            cutlass.Int64(output_addr).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t"
        ".reg .b8 b0, b1, b2, b3, b4, b5, b6, b7;\n\t"
        ".reg .b16 sf_pair, e0, e1, e2, e3, e4, e5, e6, e7;\n\t"
        ".reg .b32 sf_bytes, sf_f16x2;\n\t"
        ".reg .b32 h0, h1, h2, h3, h4, h5, h6, h7;\n\t"
        ".reg .b32 p0, p1, p2, p3;\n\t"
        + replicated_scale_ptx("$2", 0)
        + group16_to_e4m3_ptx("$0", "$1")
        + "st.global.v4.b32 [$3], {p0, p1, p2, p3};\n\t"
        "}\n",
        "r,r,r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class Nvfp4DequantPagedSm100:
    """Paged form of the K dequant conversion: one 128-token page per CTA step.

    The plan's schedule kernel lists ``(source page, workspace page)`` pairs
    (``mPages`` [N, 2], count in ``mPageCount``): each extend request's pages
    land in its own slot of the E4M3 workspace in logical order, so the
    score GEMM reads them with the contiguous tile TMA. A source page of -1
    (past the request's KV inside its last K tile) is stored as zeros. A
    fixed grid strides over the list; each of the 256 threads converts one
    16-channel group of one of the page's 32 center rows. ``scale_split``
    reads the sglang scale order (row r's groups 4s..4s+3 at byte
    s * 128 + r * 4 of the page) instead of the natural [32, 8] rows.
    """

    def __init__(self, *, use_pdl: bool = False, scale_split: bool = False):
        self.threads_per_cta = 256
        self.use_pdl = use_pdl
        self.scale_split = scale_split
        self.rows_per_page = 32
        self.groups_per_row = 8
        # Items per CTA whose source pages are prefetched ahead of the wait.
        self.prefetch_items = 2
        # List items a CTA converts per trip (``_convert_trip``): their loads
        # are all in flight before the first conversion.
        self.trip_items = 4

    @cute.jit
    def __call__(
        self,
        mPacked: cute.Tensor,
        mScale: cute.Tensor,
        mOutput: cute.Tensor,
        mPages: cute.Tensor,
        mPageCount: cute.Tensor,
        k_page_stride: cutlass.Int32,
        scale_page_stride: cutlass.Int32,
        grid: cutlass.Int32,
        stream: cuda.CUstream = None,
    ):
        self.kernel(
            mPacked,
            mScale,
            mOutput,
            mPages,
            mPageCount,
            k_page_stride,
            scale_page_stride,
        ).launch(
            grid=(grid, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
            min_blocks_per_mp=2,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _page_pair(
        self, mPages: cute.Tensor, item: cutlass.Int32, num_pages: cutlass.Int32
    ):
        """``(source page, workspace page)`` of list item ``item``; (-1, -1)
        past the list (nothing is read or written for it)."""
        src = cutlass.Int32(-1)
        dst = cutlass.Int32(-1)
        if item < num_pages:
            src = mPages[item * cutlass.Int32(2)]
            dst = mPages[item * cutlass.Int32(2) + cutlass.Int32(1)]
        return src, dst

    @cute.jit
    def _convert_trip(
        self,
        mPacked: cute.Tensor,
        mScale: cute.Tensor,
        mOutput: cute.Tensor,
        src0: cutlass.Int32,
        dst0: cutlass.Int32,
        src1: cutlass.Int32,
        dst1: cutlass.Int32,
        src2: cutlass.Int32,
        dst2: cutlass.Int32,
        src3: cutlass.Int32,
        dst3: cutlass.Int32,
        row: cutlass.Int32,
        group: cutlass.Int32,
        packed_offset: cutlass.Int32,
        scale_offset: cutlass.Int32,
        k_page_stride: cutlass.Int32,
        scale_page_stride: cutlass.Int32,
    ):
        """Convert this thread's group of up to four list items: every item's
        loads issue before any conversion, so one trip costs one DRAM round
        trip. A source page of -1 loads nothing and converts to zeros; a
        workspace page of -1 (past the list) is not written."""
        w00, w01, sf0 = self._load_item(
            mPacked, mScale, src0, packed_offset, scale_offset,
            k_page_stride, scale_page_stride,
        )
        w10, w11, sf1 = self._load_item(
            mPacked, mScale, src1, packed_offset, scale_offset,
            k_page_stride, scale_page_stride,
        )
        w20, w21, sf2 = self._load_item(
            mPacked, mScale, src2, packed_offset, scale_offset,
            k_page_stride, scale_page_stride,
        )
        w30, w31, sf3 = self._load_item(
            mPacked, mScale, src3, packed_offset, scale_offset,
            k_page_stride, scale_page_stride,
        )
        if dst0 >= cutlass.Int32(0):
            _convert_store_group16(w00, w01, sf0, self._output_address(mOutput, dst0, row, group))
        if dst1 >= cutlass.Int32(0):
            _convert_store_group16(w10, w11, sf1, self._output_address(mOutput, dst1, row, group))
        if dst2 >= cutlass.Int32(0):
            _convert_store_group16(w20, w21, sf2, self._output_address(mOutput, dst2, row, group))
        if dst3 >= cutlass.Int32(0):
            _convert_store_group16(w30, w31, sf3, self._output_address(mOutput, dst3, row, group))

    @cute.jit
    def _load_item(
        self,
        mPacked: cute.Tensor,
        mScale: cute.Tensor,
        src: cutlass.Int32,
        packed_offset: cutlass.Int32,
        scale_offset: cutlass.Int32,
        k_page_stride: cutlass.Int32,
        scale_page_stride: cutlass.Int32,
    ):
        valid = cutlass.Int32(0)
        page = cutlass.Int32(0)
        if src >= cutlass.Int32(0):
            valid = cutlass.Int32(1)
            page = src
        return _load_group16_if(
            mPacked.iterator.toint()
            + cutlass.Int64(page) * cutlass.Int64(k_page_stride)
            + cutlass.Int64(packed_offset),
            mScale.iterator.toint()
            + cutlass.Int64(page) * cutlass.Int64(scale_page_stride)
            + cutlass.Int64(scale_offset),
            valid,
        )

    @cute.jit
    def _output_address(
        self,
        mOutput: cute.Tensor,
        dst: cutlass.Int32,
        row: cutlass.Int32,
        group: cutlass.Int32,
    ) -> cutlass.Int64:
        return mOutput.iterator.toint() + (
            cutlass.Int64(dst) * cutlass.Int64(self.rows_per_page)
            + cutlass.Int64(row)
        ) * cutlass.Int64(self.groups_per_row * 16) + cutlass.Int64(group * cutlass.Int32(16))

    @cute.kernel
    def kernel(
        self,
        mPacked: cute.Tensor,
        mScale: cute.Tensor,
        mOutput: cute.Tensor,
        mPages: cute.Tensor,
        mPageCount: cute.Tensor,
        k_page_stride: cutlass.Int32,
        scale_page_stride: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        if cutlass.const_expr(self.use_pdl):
            # The dependent score GEMM waits for this whole grid before reading K, so
            # it may launch now; this grid's own reads and writes follow its
            # stream predecessor.
            cute.arch.griddepcontrol_launch_dependents()
        # The page list is plan-owned: read it before the PDL wait, together
        # with this CTA's first trip of (source, workspace) page pairs, so the
        # first trip's loads issue as soon as the wait returns. A CTA takes
        # list items bidx + k * gdim, ``trip_items`` of them per trip.
        num_pages = mPageCount[0]
        row = tidx // cutlass.Int32(self.groups_per_row)
        group = tidx - row * cutlass.Int32(self.groups_per_row)
        first = cutlass.Int32(bidx)
        step = cutlass.Int32(gdim)
        src0, dst0 = self._page_pair(mPages, first, num_pages)
        src1, dst1 = self._page_pair(mPages, first + step, num_pages)
        src2, dst2 = self._page_pair(mPages, first + step * cutlass.Int32(2), num_pages)
        src3, dst3 = self._page_pair(mPages, first + step * cutlass.Int32(3), num_pages)
        if cutlass.const_expr(self.use_pdl):
            # Warm L2 with the source pages of this CTA's first two items
            # while the stream predecessor still runs (lanes 0-1 of warp 0,
            # one item each): a pure cache hint, no value is read before the
            # wait.
            if tidx < cutlass.Int32(self.prefetch_items):
                pf_item = first + tidx * cutlass.Int32(gdim)
                if pf_item < num_pages:
                    pf_src = mPages[pf_item * cutlass.Int32(2)]
                    if pf_src >= cutlass.Int32(0):
                        _prefetch_l2_bulk(
                            mPacked.iterator.toint()
                            + cutlass.Int64(pf_src) * cutlass.Int64(k_page_stride),
                            cutlass.Int32(self.rows_per_page * self.groups_per_row * 8),
                        )
                        _prefetch_l2_bulk(
                            mScale.iterator.toint()
                            + cutlass.Int64(pf_src) * cutlass.Int64(scale_page_stride),
                            cutlass.Int32(self.rows_per_page * self.groups_per_row),
                        )
            # The grid covers the plan's capacity pages: a CTA past the page
            # list reads and writes nothing, so it exits without waiting for
            # the predecessor (CTA 0 always waits, so this grid never
            # completes ahead of it).
            if first < num_pages or first == cutlass.Int32(0):
                cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.scale_split):
            scale_offset = (group // cutlass.Int32(4)) * cutlass.Int32(
                4 * self.rows_per_page
            ) + row * cutlass.Int32(4) + (group & cutlass.Int32(3))
        else:
            scale_offset = row * cutlass.Int32(self.groups_per_row) + group
        packed_offset = row * cutlass.Int32(self.groups_per_row * 8) + group * cutlass.Int32(8)
        trip = step * cutlass.Int32(self.trip_items)
        for base in cutlass.range(first, num_pages, trip, unroll=1):
            # The next trip's page pairs (plan-owned list, L2) load while this
            # trip's packed groups are in flight.
            next_base = base + trip
            nsrc0, ndst0 = self._page_pair(mPages, next_base, num_pages)
            nsrc1, ndst1 = self._page_pair(mPages, next_base + step, num_pages)
            nsrc2, ndst2 = self._page_pair(
                mPages, next_base + step * cutlass.Int32(2), num_pages
            )
            nsrc3, ndst3 = self._page_pair(
                mPages, next_base + step * cutlass.Int32(3), num_pages
            )
            self._convert_trip(
                mPacked, mScale, mOutput,
                src0, dst0, src1, dst1, src2, dst2, src3, dst3,
                row, group, packed_offset, scale_offset,
                k_page_stride, scale_page_stride,
            )
            src0 = nsrc0
            dst0 = ndst0
            src1 = nsrc1
            dst1 = ndst1
            src2 = nsrc2
            dst2 = ndst2
            src3 = nsrc3
            dst3 = ndst3


__all__ = ["Nvfp4DequantPagedSm100", "Nvfp4DequantSm100"]
