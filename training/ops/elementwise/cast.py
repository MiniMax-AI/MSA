"""Exact widening cast kernel over per-domain chunk queues of the output."""

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from cuda.bindings import driver as cuda

from ops.common import die_queue

THREADS = 256
UNROLL = 4
CTAS_PER_SM = 4
VECTOR_BYTES = 16


class WideningCast:
    """``dst = src`` converted from ``src_dtype`` to the wider ``dst_dtype`` (an exact conversion).

    The source arrives as raw bytes (``Uint8``) when ``src_dtype`` is an 8-bit float. Every thread converts 16-byte
    output vectors; a CTA converts one output chunk per ticket.
    """

    def __init__(self, src_dtype: type[cutlass.Numeric], dst_dtype: type[cutlass.Numeric]):
        self.src_dtype = src_dtype
        self.dst_dtype = dst_dtype
        self.storage_dtype = cutlass.Uint8 if src_dtype.width == 8 else src_dtype
        self.vector_elems = VECTOR_BYTES * 8 // dst_dtype.width
        self.chunk_elems = die_queue.CHUNK_BYTES * 8 // dst_dtype.width

    @cute.jit
    def __call__(
        self,
        mSrc: cute.Tensor,
        mDst: cute.Tensor,
        mSmTable: cute.Tensor,
        mCounters: cute.Tensor,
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
            mSrc,
            mDst,
            mSmTable,
            mCounters,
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
        mSrc: cute.Tensor,
        mDst: cute.Tensor,
        mSmTable: cute.Tensor,
        mCounters: cute.Tensor,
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
        numel = Int64(mDst.shape[0]) * Int64(self.vector_elems)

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
                    ticket + skip, first_stripe, chunks_per_stripe, self.chunk_elems, offset_elems, numel
                )
                self.convert_chunk(mSrc, mDst, lo, hi)
                ticket = die_queue.claim_ticket(mCounters, queue, sTickets, claim_index)
                claim_index = claim_index + Int32(1)
        die_queue.release_queues(mCounters)

    @cute.jit
    def convert_chunk(self, mSrc: cute.Tensor, mDst: cute.Tensor, lo: Int64, hi: Int64):
        tidx, _, _ = cute.arch.thread_idx()
        first_vector = lo // Int64(self.vector_elems)
        count = Int32(0)
        if hi > lo:
            count = Int32((hi - lo) // Int64(self.vector_elems))
        tSr = [cute.make_rmem_tensor((self.vector_elems,), self.storage_dtype) for _ in range(UNROLL)]
        tDr = [cute.make_rmem_tensor((self.vector_elems,), self.dst_dtype) for _ in range(UNROLL)]
        for step in cutlass.range((count + Int32(THREADS * UNROLL - 1)) // Int32(THREADS * UNROLL), unroll=1):
            base = step * Int32(THREADS * UNROLL) + tidx
            # Lanes past the chunk load its last vector (in bounds) and store nothing.
            for u in cutlass.range_constexpr(UNROLL):
                vector = base + Int32(u * THREADS)
                vector = vector if vector < count else count - Int32(1)
                cute.autovec_copy(mSrc[(first_vector + Int64(vector), None)], tSr[u])
            for u in cutlass.range_constexpr(UNROLL):
                vector = base + Int32(u * THREADS)
                src = tSr[u]
                if cutlass.const_expr(self.storage_dtype is not self.src_dtype):
                    src = cute.recast_tensor(src, self.src_dtype)
                tDr[u].store(src.load().to(self.dst_dtype))
                if vector < count:
                    cute.autovec_copy(tDr[u], mDst[(first_vector + Int64(vector), None)])
