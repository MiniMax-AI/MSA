"""RMSNorm forward kernel: one 128-thread CTA normalizes one row at a time, rows taken from per-domain row queues.

The arithmetic repeats Transformer Engine's general RMSNorm forward kernel for 128 threads per row and 16-byte vectors
operation for operation, so the output and the saved 1/rms agree bitwise with it whenever Transformer Engine selects
that kernel: thread ``t`` owns the columns ``t * 8 + i * 1024 + j`` (``j < 8``) and accumulates their squares with a
sequential FP32 FMA chain in ``(i, j)`` order; the warp sums are a shuffle-down tree (offsets 16, 8, 4, 2, 1); the four
warp sums are added in warp order; ``rstd = rsqrt(fma(sum, 1/H, eps))`` with the hardware approximate reciprocal square
root; ``z = bf16(g * (rstd * x))`` with ``g = gamma`` or ``gamma + 1``.
"""

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64
from cuda.bindings import driver as cuda

from ops.common import die_queue

THREADS = 128
WARPS = THREADS // 32
VECTOR_ELEMS = 8
SLAB_ELEMS = THREADS * VECTOR_ELEMS
CTAS_PER_SM = 8


class RMSNormForward:
    """RMSNorm forward over rows of ``hidden_size`` BF16 values (``hidden_size % 8 == 0``, at most 8192)."""

    def __init__(self, hidden_size: int, zero_centered_gamma: bool):
        self.hidden_size = hidden_size
        self.zero_centered_gamma = zero_centered_gamma
        self.row_vectors = hidden_size // VECTOR_ELEMS
        self.thread_vectors = -(-hidden_size // SLAB_ELEMS)
        self.gamma_passes = -(-self.row_vectors // THREADS)

    @cute.jit
    def __call__(
        self,
        mX: cute.Tensor,
        mWeight: cute.Tensor,
        mZ: cute.Tensor,
        mRstd: cute.Tensor,
        mSmTable: cute.Tensor,
        mCounters: cute.Tensor,
        eps: Float32,
        inv_cols: Float32,
        offset_bytes: Int64,
        stripe_bytes: Int64,
        row_bytes: Int64,
        tickets_0: Int32,
        tickets_1: Int32,
        first_stripe_0: Int32,
        first_stripe_1: Int32,
        tickets_per_stripe: Int32,
        num_ctas: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class SharedStorage:
            gamma: cute.struct.Align[cute.struct.MemRange[BFloat16, self.hidden_size], 16]
            warp_sums: cute.struct.Align[cute.struct.MemRange[Float32, 2 * WARPS], 16]
            tickets: cute.struct.Align[cute.struct.MemRange[Int32, 2], 16]

        self.shared_storage = SharedStorage
        self.kernel(
            mX,
            mWeight,
            mZ,
            mRstd,
            mSmTable,
            mCounters,
            eps,
            inv_cols,
            offset_bytes,
            stripe_bytes,
            row_bytes,
            tickets_0,
            tickets_1,
            first_stripe_0,
            first_stripe_1,
            tickets_per_stripe,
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
        mX: cute.Tensor,
        mWeight: cute.Tensor,
        mZ: cute.Tensor,
        mRstd: cute.Tensor,
        mSmTable: cute.Tensor,
        mCounters: cute.Tensor,
        eps: Float32,
        inv_cols: Float32,
        offset_bytes: Int64,
        stripe_bytes: Int64,
        row_bytes: Int64,
        tickets_0: Int32,
        tickets_1: Int32,
        first_stripe_0: Int32,
        first_stripe_1: Int32,
        tickets_per_stripe: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sGamma = storage.gamma.get_tensor(
            cute.make_layout((self.row_vectors, VECTOR_ELEMS), stride=(VECTOR_ELEMS, 1))
        )
        sWarpSums = storage.warp_sums.get_tensor(cute.make_layout(2 * WARPS))
        sTickets = storage.tickets.get_tensor(cute.make_layout(2))

        tGrGamma = cute.make_rmem_tensor((VECTOR_ELEMS,), BFloat16)
        for p in cutlass.range_constexpr(self.gamma_passes):
            vector = Int32(p * THREADS) + tidx
            if vector < Int32(self.row_vectors):
                cute.autovec_copy(mWeight[(vector, None)], tGrGamma)
                cute.autovec_copy(tGrGamma, sGamma[(vector, None)])
        cute.arch.sync_threads()

        rows = Int64(mRstd.shape[0])
        domain = die_queue.own_domain(mSmTable)
        claim_index = Int32(0)
        reduce_index = Int32(0)
        for phase in cutlass.range_constexpr(2):
            queue = domain ^ Int32(phase)
            limit = tickets_0 if queue == Int32(0) else tickets_1
            first_stripe = first_stripe_0 if queue == Int32(0) else first_stripe_1
            ticket = die_queue.claim_ticket(mCounters, queue, sTickets, claim_index)
            claim_index = claim_index + Int32(1)
            while ticket < limit:
                r0, r1 = die_queue.row_range(
                    ticket,
                    first_stripe,
                    tickets_per_stripe,
                    die_queue.ROWS_PER_TICKET,
                    offset_bytes,
                    stripe_bytes,
                    row_bytes,
                    rows,
                )
                row = r0
                while row < r1:
                    self.normalize_row(row, mX, mZ, mRstd, sGamma, sWarpSums, eps, inv_cols, reduce_index)
                    reduce_index = reduce_index + Int32(1)
                    row = row + Int64(1)
                ticket = die_queue.claim_ticket(mCounters, queue, sTickets, claim_index)
                claim_index = claim_index + Int32(1)
        die_queue.release_queues(mCounters)

    @cute.jit
    def normalize_row(
        self,
        row: Int64,
        mX: cute.Tensor,
        mZ: cute.Tensor,
        mRstd: cute.Tensor,
        sGamma: cute.Tensor,
        sWarpSums: cute.Tensor,
        eps: Float32,
        inv_cols: Float32,
        reduce_index: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        row_base = row * Int64(self.row_vectors)

        tXrX = [cute.make_rmem_tensor((VECTOR_ELEMS,), BFloat16) for _ in range(self.thread_vectors)]
        for i in cutlass.range_constexpr(self.thread_vectors):
            vector = Int32(i * THREADS) + tidx
            if cutlass.const_expr((i + 1) * SLAB_ELEMS <= self.hidden_size):
                cute.autovec_copy(mX[(row_base + Int64(vector), None)], tXrX[i])
            else:
                # Columns past the row add fma(0, 0, acc) = acc, as in a thread without them.
                tXrX[i].fill(0.0)
                if vector < Int32(self.row_vectors):
                    cute.autovec_copy(mX[(row_base + Int64(vector), None)], tXrX[i])

        acc = Float32(0.0)
        for i in cutlass.range_constexpr(self.thread_vectors):
            x = tXrX[i].load().to(Float32)
            for j in cutlass.range_constexpr(VECTOR_ELEMS):
                acc = cute.fma(x[j], x[j], acc)
        for k in cutlass.range_constexpr(5):
            acc = acc + cute.arch.shuffle_sync_down(acc, 16 >> k)

        # Two slot sets alternate between rows, so one barrier per row suffices.
        slots = (reduce_index & Int32(1)) * Int32(WARPS)
        if lane == Int32(0):
            sWarpSums[slots + warp] = acc
        cute.arch.sync_threads()
        total = sWarpSums[slots]
        for w in cutlass.range_constexpr(1, WARPS):
            total = total + sWarpSums[slots + Int32(w)]
        rstd = cute.rsqrt(cute.fma(total, inv_cols, eps), approx=True)
        if tidx == Int32(0):
            mRstd[row] = rstd

        for i in cutlass.range_constexpr(self.thread_vectors):
            vector = Int32(i * THREADS) + tidx
            if cutlass.const_expr((i + 1) * SLAB_ELEMS <= self.hidden_size):
                self.store_output(mZ, sGamma, tXrX[i], rstd, row_base, vector)
            else:
                if vector < Int32(self.row_vectors):
                    self.store_output(mZ, sGamma, tXrX[i], rstd, row_base, vector)

    @cute.jit
    def store_output(
        self,
        mZ: cute.Tensor,
        sGamma: cute.Tensor,
        tXrX: cute.Tensor,
        rstd: Float32,
        row_base: Int64,
        vector: Int32,
    ):
        """z = bf16(g * (rstd * x)) for the 8 columns of ``vector``."""
        tGrGamma = cute.make_rmem_tensor((VECTOR_ELEMS,), BFloat16)
        cute.autovec_copy(sGamma[(vector, None)], tGrGamma)
        g = tGrGamma.load().to(Float32)
        if cutlass.const_expr(self.zero_centered_gamma):
            g = g + 1.0
        tZrZ = cute.make_rmem_tensor((VECTOR_ELEMS,), BFloat16)
        tZrZ.store((g * (tXrX.load().to(Float32) * rstd)).to(BFloat16))
        cute.autovec_copy(tZrZ, mZ[(row_base + Int64(vector), None)])
