"""NVFP4 quantization of the BF16 index Q (the Q4KV4 indexer's Q operand).

The recipe is sglang's ``_quantize_nvfp4`` with global scale 1, instruction by
instruction, so the result is bitwise identical: per 16-value group,
``scale = cvt.rn.satfinite.e4m3(peak * rcp.approx(6))``; the codes are
``cvt.rn.satfinite.e2m1x2(x * rcp.approx(scale))`` (0 for an all-zero group;
``rcp(0) = inf`` when a non-zero peak rounds to a zero scale), the even value in
the low nibble. Multiplications by ``rcp(global scale) = 1`` are dropped: they
are exact.

``load_q128_global`` loads four groups of 16 BF16 values (128 bytes) into
registers, and ``quantize_group16_words*`` quantize one group of those words
into 8 packed bytes and one E4M3 scale byte; the Q4KV4 score kernel fuses them
into its Q load. ``_quantize`` also takes the group's global address, the form
the standalone bitwise reference kernel of the tests uses.
"""

import cutlass
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

def _quant_ptx(space: str, packed: bool = False) -> str:
    lines = [
        "{",
        ".reg .b32 a<8>, w<16>, lo, hi, sbits, sbits16;",
        ".reg .f32 x<16>, y<16>, peak, rcp6, s, sf, inv;",
        ".reg .b16 sb, sh;",
        ".reg .b8 c<8>;",
        ".reg .pred nz;",
    ]
    if packed:
        lines += [
            ".reg .f32 m<5>, n<2>, inv2;",
            ".reg .b64 p<8>, r<8>, iv;",
        ]
    if space == "regs":
        # The group's eight BF16-pair words arrive as operands $3..$10 (loaded ahead by
        # ``load_q128_global``); the arithmetic below is unchanged.
        lines += [f"mov.b32 a{k}, ${3 + k};" for k in range(8)]
    else:
        lines += [
            "ld.global.v4.b32 {a0, a1, a2, a3}, [$3];",
            "ld.global.v4.b32 {a4, a5, a6, a7}, [$3+16];",
        ]
    # BF16 pair word a_k holds values 2k (low half) and 2k+1 (high half); BF16 -> FP32 is a 16-bit left shift.
    for k in range(8):
        lines.append(f"shl.b32 w{2 * k}, a{k}, 16;")
        lines.append(f"and.b32 w{2 * k + 1}, a{k}, 0xffff0000;")
    for i in range(16):
        lines.append(f"mov.b32 x{i}, w{i};")
    # peak = max |x| (fmax ignores no NaN here: BF16 index Q is finite by contract).
    if packed:
        # The same maximum of the sixteen magnitudes through three-input
        # max.abs (sm_100+): a maximum is exact, so the grouping is free.
        for j in range(5):
            lines.append(f"max.abs.f32 m{j}, x{3 * j}, x{3 * j + 1}, x{3 * j + 2};")
        lines.append("max.abs.f32 n0, m0, m1, m2;")
        lines.append("max.abs.f32 n1, m3, m4, x15;")
        lines.append("max.f32 peak, n0, n1;")
    else:
        lines.append("abs.f32 peak, x0;")
        for i in range(1, 16):
            lines.append(f"abs.f32 y{i}, x{i};")
            lines.append(f"max.f32 peak, peak, y{i};")
    lines += [
        "mov.f32 rcp6, 0f40C00000;",
        "rcp.approx.ftz.f32 rcp6, rcp6;",
        "mul.rn.f32 s, peak, rcp6;",
        # cvt d, a, b puts a in the upper and b in the lower byte: the scale is the low byte.
        "mov.f32 sf, 0f00000000;",
        "cvt.rn.satfinite.e4m3x2.f32 sb, sf, s;",
        "cvt.u32.u16 sbits16, sb;",
        "and.b32 sbits, sbits16, 0xff;",
        # The E4M3 scale back to FP32 (exact): e4m3x2 -> f16x2, take the low half.
        "cvt.rn.f16x2.e4m3x2 lo, sb;",
        "mov.b32 {sh, _}, lo;",
        "cvt.f32.f16 sf, sh;",
        "rcp.approx.ftz.f32 inv, sf;",
        "setp.ne.f32 nz, peak, 0f00000000;",
        "selp.f32 inv, inv, 0f00000000, nz;",
    ]
    if packed:
        # Two round-to-nearest products per mul.rn.f32x2 (sm_100+), each
        # bitwise the scalar mul.rn.f32 of the same operands.
        lines.append("mov.f32 inv2, inv;")
        lines.append("mov.b64 iv, {inv, inv2};")
        for k in range(8):
            lines.append(f"mov.b64 p{k}, {{x{2 * k}, x{2 * k + 1}}};")
            lines.append(f"mul.rn.f32x2 r{k}, p{k}, iv;")
            lines.append(f"mov.b64 {{y{2 * k}, y{2 * k + 1}}}, r{k};")
    else:
        for i in range(16):
            lines.append(f"mul.rn.f32 y{i}, x{i}, inv;")
    for k in range(8):
        lines.append(f"cvt.rn.satfinite.e2m1x2.f32 c{k}, y{2 * k + 1}, y{2 * k};")
    lines += [
        "mov.b32 lo, {c0, c1, c2, c3};",
        "mov.b32 hi, {c4, c5, c6, c7};",
        "mov.b32 $0, lo;",
        "mov.b32 $1, hi;",
        "mov.b32 $2, sbits;",
        "}",
    ]
    return "\n\t".join(lines) + "\n"


def _quantize(addr_value, space: str, loc, ip, packed: bool = False):
    """``space`` is ``"regs"`` (``addr_value`` holds the group's eight words) or ``"global"`` (its address)."""
    if space not in ("regs", "global"):
        raise ValueError(f"unsupported NVFP4 quantization operand space {space!r}")
    i32 = ir.IntegerType.get_signless(32)
    if space == "regs":
        operands = list(addr_value)
        constraints = "=r,=r,=r," + ",".join(["r"] * 8)
    else:
        operands = [addr_value]
        constraints = "=r,=r,=r,l"
    res = llvm.inline_asm(
        llvm.StructType.get_literal([i32, i32, i32]),
        operands,
        _quant_ptx(space, packed),
        constraints,
        # Register operands make the arithmetic a pure function of its inputs.
        has_side_effects=space != "regs",
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    lo = cutlass.Uint32(llvm.extractvalue(i32, res, [0], loc=loc, ip=ip))
    hi = cutlass.Uint32(llvm.extractvalue(i32, res, [1], loc=loc, ip=ip))
    sc = cutlass.Uint32(llvm.extractvalue(i32, res, [2], loc=loc, ip=ip))
    return lo, hi, sc


@dsl_user_op
def quantize_group16_words(words, *, loc=None, ip=None):
    """sglang NVFP4 quantization of a group of 16 BF16 values already loaded: ``words`` are its eight
    BF16-pair words (values ``2k`` and ``2k + 1`` in word ``k``), as returned by :func:`load_q128_global`.

    Returns ``(lo, hi, scale)``: packed codes of values 0-7 and 8-15 (low nibble = even value) and the E4M3
    scale byte in the low 8 bits of ``scale``.
    """

    return _quantize([cutlass.Uint32(w).ir_value(loc=loc, ip=ip) for w in words], "regs", loc, ip)


@dsl_user_op
def quantize_group16_words_packed(words, *, loc=None, ip=None):
    """:func:`quantize_group16_words` with the peak taken by three-input
    ``max.abs`` and the products by ``mul.rn.f32x2`` (sm_100+): the same
    values, operations and roundings, about a fifth fewer instructions."""

    return _quantize([cutlass.Uint32(w).ir_value(loc=loc, ip=ip) for w in words], "regs", loc, ip, True)


@dsl_user_op
def load_q128_global(src: cutlass.Int64, present, *, loc=None, ip=None):
    """The 128 bytes (four 16-value groups) at global address ``src`` (16-byte aligned) as 32 words, all
    eight 16-byte loads issued back to back; zeros when ``present`` is false (no load is issued).

    Quantizing a zero group yields zero codes and a zero scale, the encoding of an absent query."""

    i32 = ir.IntegerType.get_signless(32)
    lines = ["{", ".reg .pred p;", "setp.ne.u32 p, $33, 0;"]
    lines += [f"mov.b32 ${i}, 0;" for i in range(32)]
    lines += [
        f"@p ld.global.v4.b32 {{${4 * j}, ${4 * j + 1}, ${4 * j + 2}, ${4 * j + 3}}}, [$32+{16 * j}];"
        for j in range(8)
    ]
    lines.append("}")
    res = llvm.inline_asm(
        llvm.StructType.get_literal([i32] * 32),
        [cutlass.Int64(src).ir_value(loc=loc, ip=ip), cutlass.Uint32(present).ir_value(loc=loc, ip=ip)],
        "\n\t".join(lines) + "\n",
        ",".join(["=r"] * 32) + ",l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Uint32(llvm.extractvalue(i32, res, [i], loc=loc, ip=ip)) for i in range(32)]


__all__ = [
    "load_q128_global",
    "quantize_group16_words",
    "quantize_group16_words_packed",
]
