"""Packed NVFP4 to E4M3 conversion of the KV a Q8KV4 prefill attends.

The prefill converts its KV into a plan-owned E4M3 workspace and runs the
Q8KV8 prefill kernel on it. Every 16-channel group is converted with the
sequence of ``inference.msa_v2.common.nvfp4_e4m3_ptx``, whose closing E4M3
re-round is numerically load-bearing.

``launch_flat_dequant`` converts a flat ``[total_k, 1, 128]`` cache;
``launch_paged_dequant`` converts the live pages of the requests with query
rows into the workspace, either packed into consecutive pages in request
order or into one fixed region per request, and writes the page table the
attention reads them through. Both launch one CTA per 128 workspace
tokens. Each warp converts 32 consecutive tokens as four 8-token units and
issues the next unit's loads (and an L2 prefetch of the unit after it)
before it converts the current one. No token at or past the cache end
(flat) or the request's KV length (paged) is read; the workspace tokens of a
converted 32-token span past that end receive zeros.
"""

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass import Uint32
from cutlass.cute.typing import Int32, Int64
import cuda.bindings.driver as cuda

from inference.msa_v2.common.nvfp4_e4m3_ptx import group16_to_e4m3_ptx

PAGE_TOKENS = 128
PACKED_TOKEN_BYTES = 128
SCALE_TOKEN_BYTES = 16
WORKSPACE_TOKEN_BYTES = 256
# A warp converts UNITS_PER_WARP units of UNIT_TOKENS tokens; a CTA of
# WARPS_PER_CTA warps converts one 128-token page (or flat span).
UNIT_TOKENS = 8
UNITS_PER_WARP = 4
WARP_TOKENS = UNIT_TOKENS * UNITS_PER_WARP
WARPS_PER_CTA = 4
CTA_TOKENS = WARP_TOKENS * WARPS_PER_CTA
assert CTA_TOKENS == PAGE_TOKENS


def _group16_asm(wlo: str, whi: str, sel: int, scales: str, phalf: int) -> str:
    """One 16-channel group: eight packed bytes from {wlo, whi} scaled by
    scale byte ``sel`` of ``scales``, packed into p0..p3 (phalf 0) or p4..p7
    (phalf 1). Callers emit the groups of one ``scales`` word in byte order
    0..3. The conversion is ``group16_to_e4m3_ptx``; only the scale
    replication differs from ``replicated_scale_ptx``."""
    lines = []
    # Groups come in scale-byte order 0..3. An even group converts its scale
    # byte and the next group's together (e4m3 -> f16 is exact and per
    # element) into sf_bytes; each group then replicates its own f16 half.
    if sel % 2 == 0:
        unpack = "mov.b32 {sf_pair, _}, %s;" if sel == 0 else "mov.b32 {_, sf_pair}, %s;"
        lines.append(unpack % scales)
        lines.append("cvt.rn.f16x2.e4m3x2 sf_bytes, sf_pair;")
    lines.append(
        "prmt.b32 sf_f16x2, sf_bytes, 0, 0x%s;" % ("1010" if sel % 2 == 0 else "3232")
    )
    return "".join(line + "\n\t" for line in lines) + group16_to_e4m3_ptx(
        wlo, whi, 4 * phalf
    )


def _pair_type():
    return llvm.StructType.get_literal([T.i32()] * 10)


@dsl_user_op
def _load_split_pair_masked(
    packed_addr: cutlass.Int64,
    scale_addr: cutlass.Int64,
    has_a,
    has_b,
    *,
    loc=None,
    ip=None,
):
    """Load a lane's two group pairs of its warp's 128 groups: pair A (groups
    2l, 2l+1: 16 packed bytes, 2 scale bytes) when ``has_a`` and pair B 64
    groups later (512 packed bytes, 64 scale bytes further) when ``has_b``.
    Disabled pairs read nothing and return zeros."""
    result = llvm.inline_asm(
        _pair_type(),
        [
            cutlass.Int64(packed_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int64(scale_addr).ir_value(loc=loc, ip=ip),
            Int32(has_a).ir_value(loc=loc, ip=ip),
            Int32(has_b).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .b64 polf;\n\t.reg .pred pa, pb;\n\t.reg .b16 sa16, sb16;\n\t"
        "createpolicy.fractional.L2::evict_first.b64 polf, 1.0;\n\t"
        "setp.ne.u32 pa, $12, 0;\n\t"
        "setp.ne.u32 pb, $13, 0;\n\t"
        "mov.b16 sa16, 0;\n\tmov.b16 sb16, 0;\n\t"
        "mov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\tmov.b32 $2, 0;\n\tmov.b32 $3, 0;\n\t"
        "mov.b32 $4, 0;\n\tmov.b32 $5, 0;\n\tmov.b32 $6, 0;\n\tmov.b32 $7, 0;\n\t"
        "@pa ld.global.L2::cache_hint.v4.b32 {$0, $1, $2, $3}, [$10], polf;\n\t"
        "@pa ld.global.L2::cache_hint.b16 sa16, [$11], polf;\n\t"
        "@pb ld.global.L2::cache_hint.v4.b32 {$4, $5, $6, $7}, [$10+512], polf;\n\t"
        "@pb ld.global.L2::cache_hint.b16 sb16, [$11+64], polf;\n\t"
        "mov.b32 $8, {sa16, sa16};\n\t"
        "mov.b32 $9, {sb16, sb16};\n\t}\n",
        "=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,l,l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Int32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(10)
    )


def _convert_split_next_asm_body() -> str:
    """Issue the next unit's pair loads ($22 packed A, $23 scales A; pair B
    512 / 64 bytes further; $24 = 0 skips A, $25 = 0 skips B; returned in
    $0..$9) and the L2 prefetch of the unit after ($26, $27; $28 = 0 skips
    A, $29 = 0 skips pair B), then convert the current pairs ($10..$13 + scales $18 to [$20],
    $14..$17 + scales $19 to [$20+1024] unless $21 = 0). Each warp store
    writes 1 KiB of contiguous whole lines. Same per-group sequence as every
    other path of this module."""
    body = (
        ".reg .pred pn, pnb, pp, ppb, pb;\n\t"
        ".reg .b8 b0, b1, b2, b3, b4, b5, b6, b7;\n\t"
        ".reg .b16 sf_pair, e0, e1, e2, e3, e4, e5, e6, e7, ta16, tb16;\n\t"
        ".reg .b32 sf_bytes, sf_f16x2;\n\t"
        ".reg .b32 h0, h1, h2, h3, h4, h5, h6, h7;\n\t"
        ".reg .b32 p0, p1, p2, p3, p4, p5, p6, p7;\n\t"
        ".reg .b32 t0, t1, t2, t3, t4, t5, t6, t7;\n\t"
        ".reg .b64 polf;\n\t"
        "createpolicy.fractional.L2::evict_first.b64 polf, 1.0;\n\t"
        "setp.ne.u32 pn, $24, 0;\n\t"
        "setp.ne.u32 pnb, $25, 0;\n\t"
        "setp.ne.u32 pp, $28, 0;\n\t"
        "setp.ne.u32 ppb, $29, 0;\n\t"
        "setp.ne.u32 pb, $21, 0;\n\t"
        "mov.b16 ta16, 0;\n\tmov.b16 tb16, 0;\n\t"
        "mov.b32 t0, 0;\n\tmov.b32 t1, 0;\n\tmov.b32 t2, 0;\n\tmov.b32 t3, 0;\n\t"
        "mov.b32 t4, 0;\n\tmov.b32 t5, 0;\n\tmov.b32 t6, 0;\n\tmov.b32 t7, 0;\n\t"
        "@pn ld.global.L2::cache_hint.v4.b32 {t0, t1, t2, t3}, [$22], polf;\n\t"
        "@pn ld.global.L2::cache_hint.b16 ta16, [$23], polf;\n\t"
        "@pnb ld.global.L2::cache_hint.v4.b32 {t4, t5, t6, t7}, [$22+512], polf;\n\t"
        "@pnb ld.global.L2::cache_hint.b16 tb16, [$23+64], polf;\n\t"
        "@pp prefetch.global.L2 [$26];\n\t"
        "@ppb prefetch.global.L2 [$26+512];\n\t"
        "@pp prefetch.global.L2 [$27];\n\t"
    )
    body += _group16_asm("$10", "$11", 0, "$18", 0)
    body += _group16_asm("$12", "$13", 1, "$18", 1)
    body += "st.global.L2::evict_last.v8.b32 [$20], {p0, p1, p2, p3, p4, p5, p6, p7};\n\t"
    body += _group16_asm("$14", "$15", 0, "$19", 0)
    body += _group16_asm("$16", "$17", 1, "$19", 1)
    body += "@pb st.global.L2::evict_last.v8.b32 [$20+1024], {p0, p1, p2, p3, p4, p5, p6, p7};\n\t"
    body += "".join("mov.b32 $%d, t%d;\n\t" % (i, i) for i in range(8))
    body += "mov.b32 $8, {ta16, ta16};\n\t"
    body += "mov.b32 $9, {tb16, tb16};\n\t"
    return "{\n\t" + body + "}\n"


_CONVERT_SPLIT_NEXT_ASM = _convert_split_next_asm_body()


@dsl_user_op
def _convert_split_load_next(
    a0: Int32,
    a1: Int32,
    a2: Int32,
    a3: Int32,
    b0: Int32,
    b1: Int32,
    b2: Int32,
    b3: Int32,
    scales_a: Int32,
    scales_b: Int32,
    output_addr: cutlass.Int64,
    has_b,
    next_packed: cutlass.Int64,
    next_scale: cutlass.Int64,
    has_next,
    has_next_b,
    ahead_packed: cutlass.Int64,
    ahead_scale: cutlass.Int64,
    has_ahead,
    has_ahead_b,
    *,
    loc=None,
    ip=None,
):
    """Convert the loaded group pairs and load the next ones (see
    ``_convert_split_next_asm_body``)."""
    operands = [
        Int32(v).ir_value(loc=loc, ip=ip)
        for v in (a0, a1, a2, a3, b0, b1, b2, b3, scales_a, scales_b)
    ]
    operands += [
        cutlass.Int64(output_addr).ir_value(loc=loc, ip=ip),
        Int32(has_b).ir_value(loc=loc, ip=ip),
        cutlass.Int64(next_packed).ir_value(loc=loc, ip=ip),
        cutlass.Int64(next_scale).ir_value(loc=loc, ip=ip),
        Int32(has_next).ir_value(loc=loc, ip=ip),
        Int32(has_next_b).ir_value(loc=loc, ip=ip),
        cutlass.Int64(ahead_packed).ir_value(loc=loc, ip=ip),
        cutlass.Int64(ahead_scale).ir_value(loc=loc, ip=ip),
        Int32(has_ahead).ir_value(loc=loc, ip=ip),
        Int32(has_ahead_b).ir_value(loc=loc, ip=ip),
    ]
    result = llvm.inline_asm(
        _pair_type(),
        operands,
        _CONVERT_SPLIT_NEXT_ASM,
        "=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r,l,r,l,l,r,r,l,l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Int32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(10)
    )



@cute.jit
def _token_live(token: Int32, live: Int32) -> Int32:
    valid = Int32(0)
    if token < live:
        valid = Int32(1)
    return valid


@cute.jit
def _convert_warp_tokens(packed: Int64, scale: Int64, out: Int64, live: Int32):
    """Convert the warp's 32 tokens whose packed, scale and workspace rows
    start at ``packed``, ``scale`` and ``out``; only the first ``live`` of
    them are read.

    Lane ``l`` takes the group pairs ``(2l, 2l + 1)`` of tokens 0..3 (pair A)
    and 4..7 (pair B) of every unit, so each warp store writes 1 KiB of
    contiguous whole lines.
    """
    lane = cute.arch.lane_idx()
    token_a = lane // Int32(8)
    lane_packed = packed + Int64(lane * Int32(16))
    lane_scale = scale + Int64(lane * Int32(2))
    lane_out = out + Int64(lane * Int32(32))
    has_a = []
    has_b = []
    for unit in cutlass.range_constexpr(UNITS_PER_WARP):
        first = Int32(unit * UNIT_TOKENS) + token_a
        has_a.append(_token_live(first, live))
        has_b.append(_token_live(first + Int32(UNIT_TOKENS // 2), live))
    has_a.extend([Int32(0)] * 2)
    has_b.extend([Int32(0)] * 2)
    a0, a1, a2, a3, b0, b1, b2, b3, sa, sb = _load_split_pair_masked(
        lane_packed, lane_scale, has_a[0], has_b[0]
    )
    for unit in cutlass.range_constexpr(UNITS_PER_WARP):
        upcoming = min(unit + 1, UNITS_PER_WARP - 1) * UNIT_TOKENS
        ahead = min(unit + 2, UNITS_PER_WARP - 1) * UNIT_TOKENS
        a0, a1, a2, a3, b0, b1, b2, b3, sa, sb = _convert_split_load_next(
            a0,
            a1,
            a2,
            a3,
            b0,
            b1,
            b2,
            b3,
            sa,
            sb,
            lane_out + Int64(unit * UNIT_TOKENS * WORKSPACE_TOKEN_BYTES),
            Int32(1),
            lane_packed + Int64(upcoming * PACKED_TOKEN_BYTES),
            lane_scale + Int64(upcoming * SCALE_TOKEN_BYTES),
            has_a[unit + 1],
            has_b[unit + 1],
            lane_packed + Int64(ahead * PACKED_TOKEN_BYTES),
            lane_scale + Int64(ahead * SCALE_TOKEN_BYTES),
            has_a[unit + 2],
            has_b[unit + 2],
        )


@cute.kernel
def flat_dequant_kernel(
    mKVPacked: cute.Tensor, mKVScale: cute.Tensor, mWorkspace: cute.Tensor
):
    """Convert the 128 flat tokens of this CTA into the workspace, which
    holds the tokens of every CTA (at least ``total_k`` rounded up to
    ``CTA_TOKENS``)."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    total_k = Int32(mKVPacked.shape[0])
    first = bidx * Int32(CTA_TOKENS) + (tidx // Int32(32)) * Int32(WARP_TOKENS)
    cute.arch.griddepcontrol_launch_dependents()
    # The cache and the workspace (which the previous attention may still
    # read) are touched only after the stream predecessor completes.
    cute.arch.griddepcontrol_wait()
    if first < total_k:
        _convert_warp_tokens(
            mKVPacked.iterator.toint() + Int64(first) * Int64(PACKED_TOKEN_BYTES),
            mKVScale.iterator.toint() + Int64(first) * Int64(SCALE_TOKEN_BYTES),
            mWorkspace.iterator.toint() + Int64(first) * Int64(WORKSPACE_TOKEN_BYTES),
            total_k - first,
        )


@cute.jit
def _find_request_page(
    mRequestRows: cute.Tensor,
    mSeqLens: cute.Tensor,
    region_pages: Int32,
    page: Int32,
):
    """Request and logical page that own workspace page ``page``, or request
    -1 past the step's pages.

    Requests with query rows take ``ceil(seq_lens / 128)`` (at most
    ``region_pages``) consecutive workspace pages in request order; the warp
    scans 32 requests at a time with an inclusive prefix sum of their page
    counts until one ends past ``page``.
    """
    lane = cute.arch.lane_idx()
    batch = Int32(mSeqLens.shape[0])
    request = Int32(-1)
    index = Int32(0)
    base = Int32(0)
    chunk = Int32(0)
    while chunk < batch:
        b = chunk + lane
        pages = Int32(0)
        if b < batch:
            if mRequestRows[b] > Int32(0):
                pages = cutlass.min(
                    (mSeqLens[b] + Int32(PAGE_TOKENS - 1)) // Int32(PAGE_TOKENS),
                    region_pages,
                )
        ends = pages
        for shift in cutlass.range_constexpr(5):
            below = cute.arch.shuffle_sync_up(ends, offset=1 << shift, mask_and_clamp=0)
            if lane >= Int32(1 << shift):
                ends = ends + below
        ends = ends + base
        mask = Uint32(cute.arch.vote_ballot_sync((b < batch) & (ends > page)))
        if mask != Uint32(0):
            owner = Int32(cute.arch.bfind(mask & (Uint32(0) - mask)))
            start = cute.arch.shuffle_sync(ends - pages, owner)
            request = chunk + owner
            index = page - start
            chunk = batch
        else:
            base = cute.arch.shuffle_sync(ends, 31)
            chunk = chunk + Int32(32)
    return request, index


@cute.kernel
def paged_dequant_kernel(
    mKVPacked: cute.Tensor,
    mKVScale: cute.Tensor,
    mWorkspace: cute.Tensor,
    mRequestRows: cute.Tensor,
    mSeqLens: cute.Tensor,
    mPageTable: cute.Tensor,
    mWorkspaceTable: cute.Tensor,
    mRegionRequest: cute.Tensor,
    packed: Int32,
):
    """Convert the request page that owns workspace page ``p`` (this CTA)
    and record it in the attention's workspace page table.

    With ``packed``, the pages of the requests follow each other (found by a
    prefix sum over ``seq_lens``); pages past the workspace (a step longer
    than the plan's ``total_k``) are never written, their requests' table
    entries keep earlier in-bounds values and their results are undefined.
    Otherwise region ``r`` of ``capacity / 128`` pages belongs to request
    ``mRegionRequest[r]``.
    """
    tidx, _, _ = cute.arch.thread_idx()
    page, _, _ = cute.arch.block_idx()
    first = (tidx // Int32(32)) * Int32(WARP_TOKENS)
    cute.arch.griddepcontrol_launch_dependents()
    # The previous attention may still read the workspace and its table.
    cute.arch.griddepcontrol_wait()
    region_pages = Int32(mWorkspaceTable.shape[1])
    request = Int32(-1)
    index = Int32(0)
    if packed != Int32(0):
        request, index = _find_request_page(mRequestRows, mSeqLens, region_pages, page)
    else:
        region = page // region_pages
        request = mRegionRequest[region]
        index = page - region * region_pages
    if request >= Int32(0):
        if tidx == Int32(0):
            mWorkspaceTable[(request, index)] = page
        live = mSeqLens[request] - index * Int32(PAGE_TOKENS) - first
        if live > Int32(0):
            phys = Int64(mPageTable[(request, index)])
            _convert_warp_tokens(
                mKVPacked.iterator.toint()
                + phys * Int64(mKVPacked.stride[0])
                + Int64(first * Int32(PACKED_TOKEN_BYTES)),
                mKVScale.iterator.toint()
                + phys * Int64(mKVScale.stride[0])
                + Int64(first * Int32(SCALE_TOKEN_BYTES)),
                mWorkspace.iterator.toint()
                + (Int64(page) * Int64(PAGE_TOKENS) + Int64(first))
                * Int64(WORKSPACE_TOKEN_BYTES),
                live,
            )


@cute.jit
def launch_flat_dequant(
    mKVPacked: cute.Tensor,
    mKVScale: cute.Tensor,
    mWorkspace: cute.Tensor,
    stream: cuda.CUstream,
):
    """Convert the flat cache ahead of the attention on ``stream`` (PDL)."""
    ctas = (Int32(mKVPacked.shape[0]) + Int32(CTA_TOKENS - 1)) // Int32(CTA_TOKENS)
    flat_dequant_kernel(mKVPacked, mKVScale, mWorkspace).launch(
        grid=(ctas, 1, 1),
        block=[WARPS_PER_CTA * 32, 1, 1],
        stream=stream,
        use_pdl=True,
    )


@cute.jit
def launch_paged_dequant(
    mKVPacked: cute.Tensor,
    mKVScale: cute.Tensor,
    mWorkspace: cute.Tensor,
    mRequestRows: cute.Tensor,
    mSeqLens: cute.Tensor,
    mPageTable: cute.Tensor,
    mWorkspaceTable: cute.Tensor,
    mRegionRequest: cute.Tensor,
    packed: Int32,
    stream: cuda.CUstream,
):
    """Convert the step's live request pages ahead of the attention on
    ``stream`` (PDL): one CTA per workspace page, whatever the lengths."""
    paged_dequant_kernel(
        mKVPacked,
        mKVScale,
        mWorkspace,
        mRequestRows,
        mSeqLens,
        mPageTable,
        mWorkspaceTable,
        mRegionRequest,
        packed,
    ).launch(
        grid=(Int32(mWorkspace.shape[0]), 1, 1),
        block=[WARPS_PER_CTA * 32, 1, 1],
        stream=stream,
        use_pdl=True,
    )


__all__ = ["launch_flat_dequant", "launch_paged_dequant"]
