import math
from typing import Optional, Tuple

import cutlass
import cutlass.cute as cute

from cutlass import Float32, Int32, Int64, const_expr
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir import ir
from cutlass._mlir.dialects import nvvm, llvm


@dsl_user_op
def fmax(
    a: float | Float32, b: float | Float32, c: float | Float32 | None = None, *, loc=None, ip=None
) -> Float32:
    from cutlass import CUDA_VERSION

    if CUDA_VERSION.major == 12 and CUDA_VERSION.minor == 9:
        return Float32(
            nvvm.fmax(
                T.f32(),
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
                c=Float32(c).ir_value(loc=loc, ip=ip) if c is not None else None,
                loc=loc,
                ip=ip,
            )
        )
    return Float32(
        nvvm.fmax(
            Float32(a).ir_value(loc=loc, ip=ip),
            Float32(b).ir_value(loc=loc, ip=ip),
            c=Float32(c).ir_value(loc=loc, ip=ip) if c is not None else None,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def warp_prefix_sum(val: cutlass.Int32, lane: Optional[cutlass.Int32] = None) -> cutlass.Int32:
    if const_expr(lane is None):
        lane = cute.arch.lane_idx()
    for i in cutlass.range_constexpr(int(math.log2(cute.arch.WARP_SIZE))):
        offset = 1 << i
        # Very important that we set mask_and_clamp to 0
        partial_sum = cute.arch.shuffle_sync_up(val, offset=offset, mask_and_clamp=0)
        if lane >= offset:
            val += partial_sum
    return val


@dsl_user_op
def cvt_fp8x4_e4m3_f32(
    a: float | Float32,
    b: float | Float32,
    c: float | Float32,
    d: float | Float32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Int32:
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
                Float32(c).ir_value(loc=loc, ip=ip),
                Float32(d).ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            ".reg .b16 h0, h1;\n"
            "cvt.rn.satfinite.e4m3x2.f32 h0, $2, $1;\n"
            "cvt.rn.satfinite.e4m3x2.f32 h1, $4, $3;\n"
            "mov.b32 $0, {h0, h1};\n"
            "}\n",
            "=r,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def fabs_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    out = llvm.inline_asm(
        T.f32(),
        [Float32(x).ir_value(loc=loc, ip=ip)],
        "abs.f32 $0, $1;",
        "=f,f",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Float32(out)


@dsl_user_op
def round_bf16_f32x2(
    lo: Float32, hi: Float32, *, loc=None, ip=None
) -> Tuple[Float32, Float32]:
    """Round two FP32 values to BF16 (RN) and widen back to FP32."""
    struct_ty = ir.Type.parse("!llvm.struct<(f32,f32)>")
    res = llvm.inline_asm(
        struct_ty,
        [
            Float32(lo).ir_value(loc=loc, ip=ip),
            Float32(hi).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .b32 p, u0, u1;\n\t"
        "cvt.rn.bf16x2.f32 p, $3, $2;\n\t"
        "shl.b32 u0, p, 16;\n\t"
        "and.b32 u1, p, 0xffff0000;\n\t"
        "mov.b32 $0, u0;\n\t"
        "mov.b32 $1, u1;\n\t}",
        "=f,=f,f,f",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def rcp_approx_ftz_f32(x: float | Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "rcp.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def mx_e8m0_exp_and_inv(
    amax: Float32, rcp_448: Float32, *, loc=None, ip=None
) -> Tuple[Int32, Float32]:
    """UE8M0 byte and inverse scale of a 32-element MXFP8 group, matching
    FlashInfer's ``mxfp8_quantize``: ``amax * rcp_approx_ftz(448)`` rounded up
    to a power of two; byte 0 maps to a zero inverse scale.

    Note: ``254 - e`` maps ``e == 254`` to 0 rather than subnormal ``2^-127``;
    BF16-rounded inputs satisfy ``amax <= 3.39e38`` so ``e <= 247``.
    """
    struct_ty = ir.Type.parse("!llvm.struct<(i32,f32)>")
    res = llvm.inline_asm(
        struct_ty,
        [
            Float32(amax).ir_value(loc=loc, ip=ip),
            Float32(rcp_448).ir_value(loc=loc, ip=ip),
            Float32(0.0).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .f32 raw;\n\t.reg .b16 h;\n\t.reg .u32 e, inv;\n\t"
        ".reg .pred z;\n\t"
        "mul.rn.f32 raw, $2, $3;\n\t"
        "cvt.rp.satfinite.ue8m0x2.f32 h, $4, raw;\n\t"
        "cvt.u32.u16 e, h;\n\t"
        "and.b32 e, e, 255;\n\t"
        "sub.u32 inv, 254, e;\n\t"
        "shl.b32 inv, inv, 23;\n\t"
        "setp.eq.u32 z, e, 0;\n\t"
        "selp.b32 inv, 0, inv, z;\n\t"
        "mov.b32 $0, e;\n\t"
        "mov.b32 $1, inv;\n\t}",
        "=r,=f,f,f,f",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def st_global_b32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.global.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
