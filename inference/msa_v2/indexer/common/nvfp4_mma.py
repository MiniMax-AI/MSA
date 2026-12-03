"""Block-scaled NVFP4 UMMA building blocks (``tcgen05.mma kind::mxf4nvf4``) for the Q4KV4 indexer kernels.

Operands are K-major in shared memory with 64-byte rows (128 E2M1 values) under the 64-byte swizzle (16-byte
chunk ``c`` of row ``r`` at chunk ``c ^ ((r >> 1) & 3)``); one K step (64 values) is 32 bytes of a row, so the
second step's descriptor is the first one advanced by 32 bytes. Scale factors reach TMEM through
``tcgen05.cp 32x128b.warpx4`` from a 32-line x 16-byte tile: word ``i`` of line ``r`` holds the four E4M3
scales of one K step of operand row ``32 i + r``.
"""

import cutlass
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

SWIZZLE_NONE = 0
SWIZZLE_64B = 4


def mxf4nvf4_idesc(n: int, m: int = 128) -> int:
    """Instruction descriptor of ``kind::mxf4nvf4`` with E2M1 A/B (both K-major), UE4M3 scales, scale data ids 0,
    dense K 64: bits 7-9 / 10-12 A / B format (E2M1 = 1 in the MXF4 family), 17-22 N >> 3, 24-28 M >> 4."""

    if m != 128 or n % 16 or not 16 <= n <= 256:
        raise ValueError("kind::mxf4nvf4 with one CTA takes M = 128 and N a multiple of 16 in [16, 256]")
    return (1 << 7) | (1 << 10) | ((n >> 3) << 17) | ((m >> 4) << 24)


def _i32(v, loc, ip):
    return cutlass.Int32(v).ir_value(loc=loc, ip=ip)


@dsl_user_op
def smem_desc(address: cutlass.Int32, layout_type: int, sbo_bytes: int, *, loc=None, ip=None) -> cutlass.Int64:
    """UMMA shared-memory descriptor (version 1, base offset 0, LBO 0) of shared address ``address``."""

    hi = (sbo_bytes >> 4) | (1 << 14) | (layout_type << 29)  # bits 32-45 SBO, 46-47 version, 61-63 layout
    res = llvm.inline_asm(
        T.i64(),
        [_i32(address, loc, ip)],
        "{ .reg .b32 lo; .reg .b32 a; shr.u32 a, $1, 4; and.b32 lo, a, 0x3FFF; "
        f"mov.b64 $0, {{lo, {hi:#x}}}; }}",
        "=l,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int64(res)


@dsl_user_op
def utccp_32x128b_warpx4(tmem_dst: cutlass.Int32, desc: cutlass.Int64, *, loc=None, ip=None) -> None:
    """``tcgen05.cp.cta_group::1.32x128b.warpx4`` (single thread): 4 TMEM columns from a 32 x 16-byte tile."""

    llvm.inline_asm(
        None,
        [_i32(tmem_dst, loc, ip), cutlass.Int64(desc).ir_value(loc=loc, ip=ip)],
        "tcgen05.cp.cta_group::1.32x128b.warpx4 [$0], $1;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mma_mxf4nvf4(
    d_tmem: cutlass.Int32,
    a_desc: cutlass.Int64,
    b_desc: cutlass.Int64,
    sfa_tmem: cutlass.Int32,
    sfb_tmem: cutlass.Int32,
    accumulate: cutlass.Int32,
    *,
    idesc: int,
    collector: str = "",
    loc=None,
    ip=None,
) -> None:
    """One block-scaled NVFP4 MMA (single thread; the caller elects): ``D (+)= A x B`` with block-16 scales.

    ``collector`` (``"fill"``, ``"use"`` or ``"lastuse"``) adds the ``.collector::a`` qualifier so
    consecutive MMAs sharing ``A`` may read it from the collector buffer instead of shared memory; the
    default is the implicit ``discard``. The operand order and constraint string do not change.
    """

    if collector not in ("", "fill", "use", "lastuse"):
        raise ValueError("collector must be '', 'fill', 'use' or 'lastuse'")
    usage = f".collector::a::{collector}" if collector else ""
    llvm.inline_asm(
        None,
        [
            _i32(d_tmem, loc, ip),
            cutlass.Int64(a_desc).ir_value(loc=loc, ip=ip),
            cutlass.Int64(b_desc).ir_value(loc=loc, ip=ip),
            _i32(sfa_tmem, loc, ip),
            _i32(sfb_tmem, loc, ip),
            _i32(accumulate, loc, ip),
        ],
        "{ .reg .b32 id; .reg .pred p; "
        f"mov.b32 id, {idesc:#010x}; setp.ne.b32 p, $5, 0; "
        f"tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X{usage} [$0], $1, $2, id, [$3], [$4], p; }}",
        "r,l,l,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def umma_commit(mbar: cutlass.Int32, *, loc=None, ip=None) -> None:
    """``tcgen05.commit`` of this thread's prior tcgen05 operations to the mbarrier at shared address ``mbar``."""

    llvm.inline_asm(
        None,
        [_i32(mbar, loc, ip)],
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$0];",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tcgen05_fence_after(*, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [], "tcgen05.fence::after_thread_sync;", "", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def tcgen05_fence_before(*, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [], "tcgen05.fence::before_thread_sync;", "", has_side_effects=True,
                    is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def tmem_load_32x32b_x16(taddr: cutlass.Int32, *, loc=None, ip=None):
    """16 consecutive FP32 columns of this thread's TMEM lane (warp-collective, waits for the load)."""

    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 16),
        [_i32(taddr, loc, ip)],
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{$0, $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15}, [$16]; "
        "tcgen05.wait::ld.sync.aligned;",
        "=f," * 16 + "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(16)]


@dsl_user_op
def ld_shared_u32(address: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Uint32:
    res = llvm.inline_asm(T.i32(), [_i32(address, loc, ip)], "ld.shared.b32 $0, [$1];", "=r,r",
                          has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
                          loc=loc, ip=ip)
    return cutlass.Uint32(res)


@dsl_user_op
def st_shared_v4_u32(address: cutlass.Int32, a, b, c, d, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [_i32(address, loc, ip)] + [cutlass.Uint32(v).ir_value(loc=loc, ip=ip) for v in (a, b, c, d)],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def bulk_copy_g2s(dst: cutlass.Int32, src: cutlass.Int64, size: cutlass.Int32, mbar: cutlass.Int32,
                  *, loc=None, ip=None) -> None:
    """``size`` bytes (16-byte multiple) from global ``src`` to shared ``dst``, completing on mbarrier ``mbar``."""

    llvm.inline_asm(
        None,
        [_i32(dst, loc, ip), cutlass.Int64(src).ir_value(loc=loc, ip=ip), _i32(size, loc, ip), _i32(mbar, loc, ip)],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def bulk_copy_g2s_hint(dst: cutlass.Int32, src: cutlass.Int64, size: cutlass.Int32, mbar: cutlass.Int32,
                       policy: cutlass.Int64, *, loc=None, ip=None) -> None:
    """:func:`bulk_copy_g2s` with the L2 cache policy ``policy`` (a ``createpolicy`` result) on the read."""

    llvm.inline_asm(
        None,
        [_i32(dst, loc, ip), cutlass.Int64(src).ir_value(loc=loc, ip=ip), _i32(size, loc, ip), _i32(mbar, loc, ip),
         cutlass.Int64(policy).ir_value(loc=loc, ip=ip)],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [$0], [$1], $2, [$3], $4;",
        "r,l,r,r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tmem_alloc_warp(holder: cutlass.Int32, cols: int, *, loc=None, ip=None) -> None:
    """``tcgen05.alloc`` of ``cols`` columns by this whole warp; the TMEM address lands at shared ``holder``."""

    llvm.inline_asm(
        None,
        [_i32(holder, loc, ip)],
        f"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$0], {cols}; "
        "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tmem_dealloc_warp(taddr: cutlass.Int32, cols: int, *, loc=None, ip=None) -> None:
    llvm.inline_asm(None, [_i32(taddr, loc, ip)], f"tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, {cols};", "r",
                    has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


def shared_address(pointer, *, loc=None, ip=None) -> cutlass.Int32:
    return cutlass.Int32(llvm.ptrtoint(cutlass.Int32.mlir_type, pointer.llvm_ptr, loc=loc, ip=ip))


__all__ = [
    "SWIZZLE_64B",
    "SWIZZLE_NONE",
    "bulk_copy_g2s",
    "bulk_copy_g2s_hint",
    "tmem_alloc_warp",
    "tmem_dealloc_warp",
    "ld_shared_u32",
    "mma_mxf4nvf4",
    "mxf4nvf4_idesc",
    "shared_address",
    "smem_desc",
    "st_shared_v4_u32",
    "tcgen05_fence_after",
    "tcgen05_fence_before",
    "tmem_load_32x32b_x16",
    "umma_commit",
    "utccp_32x128b_warpx4",
]
