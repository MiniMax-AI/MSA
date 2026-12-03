"""NVFP4 row-wise dequantization kernel (BF16 output, optional FP32 row rescale) over per-domain chunk queues.

Every 16 consecutive elements of a row share one E4M3 scale ``s`` and decode as
``bf16(e2m1 * ((fp32(s) * amax) * factor_inv))`` with ``factor_inv = 1 / (6 * e4m3_max)``; the optional row rescale
then gives ``bf16(fp32(value) * row_scale[row])``. The low nibble of a data byte is the even element.
"""

from typing import Optional

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64
from cuda.bindings import driver as cuda

from ops.common import die_queue

THREADS = 256
UNROLL = 4
CTAS_PER_SM = 4
VECTOR_ELEMS = 8
CHUNK_ELEMS = die_queue.CHUNK_BYTES // 2


# Eight E2M1 codes of a 32-bit word -> eight exact FP32 values: the hardware E2M1x2 -> F16x2 conversion (low nibble =
# even element), then exact F16 -> F32 widening.
_E2M1X8_TO_F32 = (
    "{\n"
    ".reg .b8 b0, b1, b2, b3;\n"
    ".reg .b32 p0, p1, p2, p3;\n"
    ".reg .b16 h0, h1, h2, h3, h4, h5, h6, h7;\n"
    "mov.b32 {b0, b1, b2, b3}, {$r0};\n"
    "cvt.rn.f16x2.e2m1x2 p0, b0;\n"
    "cvt.rn.f16x2.e2m1x2 p1, b1;\n"
    "cvt.rn.f16x2.e2m1x2 p2, b2;\n"
    "cvt.rn.f16x2.e2m1x2 p3, b3;\n"
    "mov.b32 {h0, h1}, p0;\n"
    "mov.b32 {h2, h3}, p1;\n"
    "mov.b32 {h4, h5}, p2;\n"
    "mov.b32 {h6, h7}, p3;\n"
    "cvt.f32.f16 {$w0}, h0;\n"
    "cvt.f32.f16 {$w1}, h1;\n"
    "cvt.f32.f16 {$w2}, h2;\n"
    "cvt.f32.f16 {$w3}, h3;\n"
    "cvt.f32.f16 {$w4}, h4;\n"
    "cvt.f32.f16 {$w5}, h5;\n"
    "cvt.f32.f16 {$w6}, h6;\n"
    "cvt.f32.f16 {$w7}, h7;\n"
    "}"
)


@cute.jit
def e2m1x8_to_float(word: Int32):
    """The eight E2M1 codes of ``word`` (element ``j`` in bits ``4j .. 4j+3``) as exact FP32 values."""
    return cute.arch.inline_ptx(
        _E2M1X8_TO_F32, write_only_types=[Float32] * VECTOR_ELEMS, read_only_args=[word]
    )


@cute.jit
def e4m3_to_float(code: Int32) -> Float32:
    """Exact FP32 value of the E4M3 (finite, NaN = 0x7F / 0xFF) byte ``code``."""
    magnitude = code & Int32(0x7F)
    normal = ((magnitude + Int32(120 << 3)) << Int32(20)).bitcast(Float32)
    value = normal if magnitude >= Int32(8) else magnitude.to(Float32) * Float32(2.0**-9)
    value = Float32(float("nan")) if magnitude == Int32(0x7F) else value
    return -value if code >= Int32(0x80) else value


def row_division_magic(hidden: int) -> tuple[int, int]:
    """``(magic, shift)`` with ``n // hidden == (n * magic) >> shift`` for ``0 <= n < 2**31`` (``hidden < 2**30``)."""
    log2_ceil = (hidden - 1).bit_length()
    shift = 31 + log2_ceil
    return -(-(1 << shift) // hidden), shift


class Nvfp4RowDequant:
    """BF16 ``[rows, H]`` from packed E2M1 data, per-16-element E4M3 scales and an FP32 global amax."""

    def __init__(self, has_row_scale: bool):
        self.has_row_scale = has_row_scale

    @cute.jit
    def __call__(
        self,
        mData: cute.Tensor,
        mScales: cute.Tensor,
        mAmax: cute.Tensor,
        mRowScale: Optional[cute.Tensor],
        mOut: cute.Tensor,
        mSmTable: cute.Tensor,
        mCounters: cute.Tensor,
        factor_inv: Float32,
        hidden: Int64,
        row_magic: Int64,
        row_shift: Int64,
        offset_elems: Int64,
        tickets_0: Int32,
        tickets_1: Int32,
        first_stripe_0: Int32,
        first_stripe_1: Int32,
        chunks_per_stripe: Int32,
        skip_0: Int32,
        skip_1: Int32,
        num_ctas: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class SharedStorage:
            tickets: cute.struct.Align[cute.struct.MemRange[Int32, 2], 16]

        self.shared_storage = SharedStorage
        self.kernel(
            mData,
            mScales,
            mAmax,
            mRowScale,
            mOut,
            mSmTable,
            mCounters,
            factor_inv,
            hidden,
            row_magic,
            row_shift,
            offset_elems,
            tickets_0,
            tickets_1,
            first_stripe_0,
            first_stripe_1,
            chunks_per_stripe,
            skip_0,
            skip_1,
        ).launch(
            grid=(num_ctas, 1, 1),
            block=(THREADS, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=CTAS_PER_SM,
        )

    @cute.kernel
    def kernel(
        self,
        mData: cute.Tensor,
        mScales: cute.Tensor,
        mAmax: cute.Tensor,
        mRowScale: Optional[cute.Tensor],
        mOut: cute.Tensor,
        mSmTable: cute.Tensor,
        mCounters: cute.Tensor,
        factor_inv: Float32,
        hidden: Int64,
        row_magic: Int64,
        row_shift: Int64,
        offset_elems: Int64,
        tickets_0: Int32,
        tickets_1: Int32,
        first_stripe_0: Int32,
        first_stripe_1: Int32,
        chunks_per_stripe: Int32,
        skip_0: Int32,
        skip_1: Int32,
    ):
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sTickets = storage.tickets.get_tensor(cute.make_layout(2))
        numel = Int64(mOut.shape[0]) * Int64(VECTOR_ELEMS)
        amax = mAmax[0]

        domain = die_queue.own_domain(mSmTable)
        claim_index = Int32(0)
        for phase in cutlass.range_constexpr(2):
            queue = domain ^ Int32(phase)
            limit = tickets_0 if queue == Int32(0) else tickets_1
            first_stripe = first_stripe_0 if queue == Int32(0) else first_stripe_1
            skip = skip_0 if queue == Int32(0) else skip_1
            ticket = die_queue.claim_ticket(mCounters, queue, sTickets, claim_index)
            claim_index = claim_index + Int32(1)
            while ticket < limit:
                lo, hi = die_queue.chunk_range(
                    ticket + skip, first_stripe, chunks_per_stripe, CHUNK_ELEMS, offset_elems, numel
                )
                self.dequant_chunk(
                    mData, mScales, mRowScale, mOut, amax, factor_inv, hidden, row_magic, row_shift, lo, hi
                )
                ticket = die_queue.claim_ticket(mCounters, queue, sTickets, claim_index)
                claim_index = claim_index + Int32(1)
        die_queue.release_queues(mCounters)

    @cute.jit
    def dequant_chunk(
        self,
        mData: cute.Tensor,
        mScales: cute.Tensor,
        mRowScale: Optional[cute.Tensor],
        mOut: cute.Tensor,
        amax: Float32,
        factor_inv: Float32,
        hidden: Int64,
        row_magic: Int64,
        row_shift: Int64,
        lo: Int64,
        hi: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        first_vector = lo // Int64(VECTOR_ELEMS)
        count = Int32(0)
        if hi > lo:
            count = Int32((hi - lo) // Int64(VECTOR_ELEMS))
        # Row of an element of the chunk: chunk_row + (chunk_col + offset) // hidden, the division done as
        # (n * row_magic) >> row_shift, exact for n < 2**31 (n < hidden + chunk length).
        chunk_row = lo // hidden
        chunk_col = lo - chunk_row * hidden
        tVr = cute.make_rmem_tensor((VECTOR_ELEMS,), Float32)
        tOr = cute.make_rmem_tensor((VECTOR_ELEMS,), BFloat16)
        for step in cutlass.range((count + Int32(THREADS * UNROLL - 1)) // Int32(THREADS * UNROLL), unroll=1):
            base = step * Int32(THREADS * UNROLL) + tidx
            # Lanes past the chunk read its last vector (in bounds) and store nothing.
            words = []
            codes = []
            row_scales = []
            for u in cutlass.range_constexpr(UNROLL):
                vector = base + Int32(u * THREADS)
                vector = vector if vector < count else count - Int32(1)
                index = first_vector + Int64(vector)
                words.append(mData[index])
                codes.append(mScales[index >> Int64(1)].to(Int32))
                if cutlass.const_expr(self.has_row_scale):
                    column = chunk_col + Int64(vector * Int32(VECTOR_ELEMS))
                    row_scales.append(mRowScale[chunk_row + ((column * row_magic) >> row_shift)])
            for u in cutlass.range_constexpr(UNROLL):
                vector = base + Int32(u * THREADS)
                scale = (e4m3_to_float(codes[u]) * amax) * factor_inv
                decoded = e2m1x8_to_float(words[u])
                for j in cutlass.range_constexpr(VECTOR_ELEMS):
                    tVr[j] = decoded[j]
                values = (tVr.load() * scale).to(BFloat16)
                if cutlass.const_expr(self.has_row_scale):
                    values = (values.to(Float32) * row_scales[u]).to(BFloat16)
                tOr.store(values)
                if vector < count:
                    cute.autovec_copy(tOr, mOut[(first_vector + Int64(vector), None)])
