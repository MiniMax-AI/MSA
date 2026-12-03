"""Standalone NVFP4 quantization of the BF16 index Q: the bitwise reference
kernel of the Q4KV4 score kernel's fused quantization.

``IndexQNvfp4QuantSm100`` runs one thread per 16-value group of ``q [rows, 16,
128]`` and writes ``packed [rows, 16, 64]`` and ``scale [rows, 16, 8]``. Each
group goes through the PTX recipe of
:mod:`inference.msa_v2.indexer.common.nvfp4_quant`, loaded from global memory
instead of from registers; the arithmetic is the one the score kernel runs on
the words ``load_q128_global`` returns. ``test_index_q_nvfp4_quant`` compares
its bytes with the oracle's replica of sglang's ``_quantize_nvfp4``.
"""

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from inference.msa_v2.indexer.common.nvfp4_quant import _quantize


@dsl_user_op
def quantize_group16_global(src: cutlass.Int64, *, loc=None, ip=None):
    """sglang NVFP4 quantization of 16 BF16 values at global address ``src`` (32-byte aligned).

    Returns ``(lo, hi, scale)``: packed codes of values 0-7 and 8-15 (low nibble = even value) and the E4M3
    scale byte in the low 8 bits of ``scale``.
    """

    return _quantize(cutlass.Int64(src).ir_value(loc=loc, ip=ip), "global", loc, ip)


@dsl_user_op
def _store_group(packed_addr: cutlass.Int64, scale_addr: cutlass.Int64, lo, hi, scale, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(packed_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int64(scale_addr).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(lo).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(hi).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(scale).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b16 s16; cvt.u16.u32 s16, $4; st.global.v2.b32 [$0], {$2, $3}; st.global.u8 [$1], s16; }",
        "l,l,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class IndexQNvfp4QuantSm100:
    """One thread per 16-value group of ``q [rows, 16, 128]`` BF16 (rows of 4096 bytes, row stride in bytes a
    multiple of 32): ``packed [rows, 16, 64]`` uint8 and ``scale [rows, 16, 8]`` E4M3 bytes, contiguous."""

    def __init__(self):
        self.threads_per_cta = 256

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mPacked: cute.Tensor,
        mScale: cute.Tensor,
        rows: cutlass.Int32,
        q_row_stride: cutlass.Int64,
        stream: cuda.CUstream = None,
    ):
        groups = rows * cutlass.Int32(16 * 8)
        self.kernel(mQ, mPacked, mScale, groups, q_row_stride).launch(
            grid=(cute.ceil_div(groups, self.threads_per_cta), 1, 1),
            block=(self.threads_per_cta, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mPacked: cute.Tensor,
        mScale: cute.Tensor,
        groups: cutlass.Int32,
        q_row_stride: cutlass.Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        group = bidx * cutlass.Int32(self.threads_per_cta) + tidx
        if group < groups:
            g = cutlass.Int64(group)
            row = g // cutlass.Int64(128)
            within = g - row * cutlass.Int64(128)  # head * 8 + group of 16 channels
            src = mQ.iterator.toint() + row * q_row_stride + within * cutlass.Int64(32)
            lo, hi, scale = quantize_group16_global(src)
            _store_group(mPacked.iterator.toint() + g * cutlass.Int64(8), mScale.iterator.toint() + g, lo, hi, scale)
