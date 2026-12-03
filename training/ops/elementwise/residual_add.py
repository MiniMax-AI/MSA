"""BF16 residual add kernel of two or three tensors over per-domain chunk queues of the output."""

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


class ResidualAdd:
    """``out = bf16(bf16(a + b) + c)`` (or ``bf16(a + b)``): FP32 adds with one BF16 rounding per add."""

    def __init__(self, three_inputs: bool):
        self.three_inputs = three_inputs

    @cute.jit
    def __call__(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: Optional[cute.Tensor],
        mOut: cute.Tensor,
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
            mA,
            mB,
            mC,
            mOut,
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
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: Optional[cute.Tensor],
        mOut: cute.Tensor,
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
        numel = Int64(mOut.shape[0]) * Int64(VECTOR_ELEMS)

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
                self.add_chunk(mA, mB, mC, mOut, lo, hi)
                ticket = die_queue.claim_ticket(mCounters, queue, sTickets, claim_index)
                claim_index = claim_index + Int32(1)
        die_queue.release_queues(mCounters)

    @cute.jit
    def add_chunk(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: Optional[cute.Tensor],
        mOut: cute.Tensor,
        lo: Int64,
        hi: Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        first_vector = lo // Int64(VECTOR_ELEMS)
        count = Int32(0)
        if hi > lo:
            count = Int32((hi - lo) // Int64(VECTOR_ELEMS))
        tAr = [cute.make_rmem_tensor((VECTOR_ELEMS,), BFloat16) for _ in range(UNROLL)]
        tBr = [cute.make_rmem_tensor((VECTOR_ELEMS,), BFloat16) for _ in range(UNROLL)]
        tCr = [cute.make_rmem_tensor((VECTOR_ELEMS,), BFloat16) for _ in range(UNROLL if self.three_inputs else 0)]
        tOr = [cute.make_rmem_tensor((VECTOR_ELEMS,), BFloat16) for _ in range(UNROLL)]
        for step in cutlass.range((count + Int32(THREADS * UNROLL - 1)) // Int32(THREADS * UNROLL), unroll=1):
            base = step * Int32(THREADS * UNROLL) + tidx
            # Lanes past the chunk load its last vector (in bounds) and store nothing.
            for u in cutlass.range_constexpr(UNROLL):
                vector = base + Int32(u * THREADS)
                vector = vector if vector < count else count - Int32(1)
                index = first_vector + Int64(vector)
                cute.autovec_copy(mA[(index, None)], tAr[u])
                cute.autovec_copy(mB[(index, None)], tBr[u])
                if cutlass.const_expr(self.three_inputs):
                    cute.autovec_copy(mC[(index, None)], tCr[u])
            for u in cutlass.range_constexpr(UNROLL):
                vector = base + Int32(u * THREADS)
                total = (tAr[u].load().to(Float32) + tBr[u].load().to(Float32)).to(BFloat16)
                if cutlass.const_expr(self.three_inputs):
                    total = (total.to(Float32) + tCr[u].load().to(Float32)).to(BFloat16)
                tOr[u].store(total)
                if vector < count:
                    cute.autovec_copy(tOr[u], mOut[(first_vector + Int64(vector), None)])
