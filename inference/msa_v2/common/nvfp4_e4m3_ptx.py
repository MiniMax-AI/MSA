"""Inline-PTX text of the NVFP4 to E4M3 group conversion.

A 16-channel NVFP4 group is eight packed bytes of signed E2M1 nibbles and one
E4M3 scale. Its conversion to sixteen E4M3 bytes widens each nibble pair to
f16 (``cvt.rn.f16x2.e2m1x2``), multiplies it by the group scale replicated in
f16x2 (``mul.rn.f16x2``) and re-rounds the products to E4M3
(``cvt.rn.satfinite.e4m3x2.f16x2``). The closing re-round is numerically
load-bearing, not a lossless widening.

The functions return instructions for the caller's inline-asm block, each
followed by ``"\\n\\t"``. The block declares the registers they use: ``.b8``
``b0``..``b7``; ``.b16`` ``sf_pair`` and ``e0``..``e7``; ``.b32``
``sf_bytes``, ``sf_f16x2``, ``h0``..``h7`` and the output words ``p0``..``p3``
(``p4``..``p7`` too when a group lands there), and any other scale register
it passes to ``group16_to_e4m3_ptx``.
"""


def replicated_scale_ptx(scale_word: str, byte: int) -> str:
    """Load ``sf_f16x2`` with E4M3 scale byte ``byte`` (0..3) of the 32-bit
    ``scale_word``, converted to f16 in both halves."""
    return (
        "prmt.b32 sf_bytes, %s, 0, 0x%d%d%d%d;\n\t" % (scale_word, byte, byte, byte, byte)
        + "mov.b32 {sf_pair, _}, sf_bytes;\n\t"
        "cvt.rn.f16x2.e4m3x2 sf_f16x2, sf_pair;\n\t"
    )


def group16_to_e4m3_ptx(
    lo_word: str, hi_word: str, out_base: int = 0, scale: str = "sf_f16x2"
) -> str:
    """Convert the group whose packed bytes are the 32-bit ``lo_word`` and
    ``hi_word``, scaled by the replicated f16x2 register ``scale``, into
    sixteen E4M3 bytes in ``p<out_base>``..``p<out_base + 3>``."""
    lines = [
        "mov.b32 {b0, b1, b2, b3}, %s;" % lo_word,
        "mov.b32 {b4, b5, b6, b7}, %s;" % hi_word,
    ]
    lines += ["cvt.rn.f16x2.e2m1x2 h%d, b%d;" % (i, i) for i in range(8)]
    lines += ["mul.rn.f16x2 h%d, h%d, %s;" % (i, i, scale) for i in range(8)]
    lines += ["cvt.rn.satfinite.e4m3x2.f16x2 e%d, h%d;" % (i, i) for i in range(8)]
    lines += [
        "mov.b32 p%d, {e%d, e%d};" % (out_base + i, 2 * i, 2 * i + 1) for i in range(4)
    ]
    return "".join(line + "\n\t" for line in lines)


__all__ = ["group16_to_e4m3_ptx", "replicated_scale_ptx"]
