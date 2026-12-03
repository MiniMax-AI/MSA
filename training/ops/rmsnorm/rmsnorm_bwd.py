"""RMSNorm backward kernels: input gradient per row from per-domain row queues, weight gradient as FP32 partial sums.

``RMSNormBackward`` computes, per row in FP32 with ``g = gamma`` or ``gamma + 1``::

    y = rstd * x,  dy = g * dz,  m = sum(dy * y) / H,  dx = bf16(rstd * (dy - m * y))

in a fixed summation order: one 256-thread CTA per row, thread ``t`` owning the columns ``4 * t + 1024 * i + j``
(``j < 4``). Each column accumulates ``dy * y`` over the 1024-column slabs ``i`` in order (fused multiply-add); a
thread adds its four column sums in order, a warp combines its threads with an XOR-shuffle butterfly (offsets 16, 8,
4, 2, 1), and the eight warp sums are combined as the same butterfly over offsets 4, 2, 1. Every CTA accumulates
``dz * y`` of its rows per column in FP32 and writes one partial row; ``RMSNormDgammaReduce`` sums the partial rows in
FP32 in a fixed order and rounds once to BF16. ``dy - m * y`` is one fused multiply-add: ``fma(-m, y, dy)`` with
``dy`` rounded in the first slab (where ``dy`` also feeds the column sums), ``fma(g, dz, -(m * y))`` with ``m * y``
rounded in the other slabs.
"""

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64
from cuda.bindings import driver as cuda

from ops.common import die_queue

THREADS = 256
WARPS = THREADS // 32
VECTOR_ELEMS = 4
SLAB_ELEMS = THREADS * VECTOR_ELEMS
CTAS_PER_SM = 3
PARTIAL_VECTOR_ELEMS = 4

REDUCE_WARPS = 16
REDUCE_THREADS = REDUCE_WARPS * 32
REDUCE_UNROLL = 8


def _warp_sums_tree(values: list):
    """Sum of the eight warp sums in the order of an XOR butterfly over offsets 4, 2, 1."""
    for offset in (4, 2, 1):
        values = [values[k] + values[k ^ offset] for k in range(len(values))]
    return values[0]


class RMSNormBackward:
    """dx and per-CTA FP32 dgamma partials over rows of ``hidden_size`` BF16 values."""

    def __init__(self, hidden_size: int, zero_centered_gamma: bool, deterministic: bool = False):
        self.hidden_size = hidden_size
        self.zero_centered_gamma = zero_centered_gamma
        self.deterministic = deterministic
        self.row_vectors = hidden_size // VECTOR_ELEMS
        self.partial_vectors = hidden_size // PARTIAL_VECTOR_ELEMS
        self.thread_vectors = -(-hidden_size // SLAB_ELEMS)
        self.gamma_passes = -(-self.row_vectors // THREADS)

    @cute.jit
    def __call__(
        self,
        mDz: cute.Tensor,
        mX: cute.Tensor,
        mRstd: cute.Tensor,
        mWeight: cute.Tensor,
        mDx: cute.Tensor,
        mPartials: cute.Tensor,
        mSmTable: cute.Tensor,
        mCounters: cute.Tensor,
        inv_cols: Float32,
        offset_bytes: Int64,
        stripe_bytes: Int64,
        row_bytes: Int64,
        tickets_0: Int32,
        tickets_1: Int32,
        first_stripe_0: Int32,
        first_stripe_1: Int32,
        tickets_per_stripe: Int32,
        workers_0: Int32,
        workers_1: Int32,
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
            mDz,
            mX,
            mRstd,
            mWeight,
            mDx,
            mPartials,
            mSmTable,
            mCounters,
            inv_cols,
            offset_bytes,
            stripe_bytes,
            row_bytes,
            tickets_0,
            tickets_1,
            first_stripe_0,
            first_stripe_1,
            tickets_per_stripe,
            workers_0,
            workers_1,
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
        mDz: cute.Tensor,
        mX: cute.Tensor,
        mRstd: cute.Tensor,
        mWeight: cute.Tensor,
        mDx: cute.Tensor,
        mPartials: cute.Tensor,
        mSmTable: cute.Tensor,
        mCounters: cute.Tensor,
        inv_cols: Float32,
        offset_bytes: Int64,
        stripe_bytes: Int64,
        row_bytes: Int64,
        tickets_0: Int32,
        tickets_1: Int32,
        first_stripe_0: Int32,
        first_stripe_1: Int32,
        tickets_per_stripe: Int32,
        workers_0: Int32,
        workers_1: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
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

        # dgamma accumulators of the thread's columns, one 4-column vector per slab.
        tDgr = [cute.make_rmem_tensor((VECTOR_ELEMS,), Float32) for _ in range(self.thread_vectors)]
        rows = Int64(mRstd.shape[0])
        domain = die_queue.own_domain(mSmTable)
        claim_index = Int32(0)
        reduce_index = Int32(0)
        if cutlass.const_expr(self.deterministic):
            # Fixed partial partition: each claimed worker w of domain queue d accumulates tickets
            # w, w + workers_d, ... in ascending order and writes partial row slot_offset + w.
            for phase in cutlass.range_constexpr(2):
                queue = domain ^ Int32(phase)
                limit = tickets_0 if queue == Int32(0) else tickets_1
                worker_limit = workers_0 if queue == Int32(0) else workers_1
                slot_offset = Int32(0) if queue == Int32(0) else workers_0
                first_stripe = first_stripe_0 if queue == Int32(0) else first_stripe_1
                worker = die_queue.claim_ticket(mCounters, queue, sTickets, claim_index)
                claim_index = claim_index + Int32(1)
                while worker < worker_limit:
                    for i in cutlass.range_constexpr(self.thread_vectors):
                        tDgr[i].fill(0.0)
                    ticket = worker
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
                            self.backward_row(
                                row, mDz, mX, mRstd, mDx, sGamma, sWarpSums, tDgr, inv_cols, reduce_index
                            )
                            reduce_index = reduce_index + Int32(1)
                            row = row + Int64(1)
                        ticket = ticket + worker_limit
                    partial_base = Int64(slot_offset + worker) * Int64(self.partial_vectors)
                    for i in cutlass.range_constexpr(self.thread_vectors):
                        vector = Int32(i * THREADS) + tidx
                        if cutlass.const_expr((i + 1) * SLAB_ELEMS <= self.hidden_size):
                            cute.autovec_copy(tDgr[i], mPartials[(partial_base + Int64(vector), None)])
                        else:
                            if vector < Int32(self.row_vectors):
                                cute.autovec_copy(tDgr[i], mPartials[(partial_base + Int64(vector), None)])
                    worker = die_queue.claim_ticket(mCounters, queue, sTickets, claim_index)
                    claim_index = claim_index + Int32(1)
        else:
            for i in cutlass.range_constexpr(self.thread_vectors):
                tDgr[i].fill(0.0)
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
                        self.backward_row(row, mDz, mX, mRstd, mDx, sGamma, sWarpSums, tDgr, inv_cols, reduce_index)
                        reduce_index = reduce_index + Int32(1)
                        row = row + Int64(1)
                    ticket = die_queue.claim_ticket(mCounters, queue, sTickets, claim_index)
                    claim_index = claim_index + Int32(1)

            partial_base = Int64(cta) * Int64(self.partial_vectors)
            for i in cutlass.range_constexpr(self.thread_vectors):
                vector = Int32(i * THREADS) + tidx
                if cutlass.const_expr((i + 1) * SLAB_ELEMS <= self.hidden_size):
                    cute.autovec_copy(tDgr[i], mPartials[(partial_base + Int64(vector), None)])
                else:
                    if vector < Int32(self.row_vectors):
                        cute.autovec_copy(tDgr[i], mPartials[(partial_base + Int64(vector), None)])
        die_queue.release_queues(mCounters)

    @cute.jit
    def backward_row(
        self,
        row: Int64,
        mDz: cute.Tensor,
        mX: cute.Tensor,
        mRstd: cute.Tensor,
        mDx: cute.Tensor,
        sGamma: cute.Tensor,
        sWarpSums: cute.Tensor,
        tDgr: list,
        inv_cols: Float32,
        reduce_index: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        row_base = row * Int64(self.row_vectors)
        rstd = mRstd[row]

        tXrX = [cute.make_rmem_tensor((VECTOR_ELEMS,), BFloat16) for _ in range(self.thread_vectors)]
        tDZrDZ = [cute.make_rmem_tensor((VECTOR_ELEMS,), BFloat16) for _ in range(self.thread_vectors)]
        for i in cutlass.range_constexpr(self.thread_vectors):
            vector = Int32(i * THREADS) + tidx
            if cutlass.const_expr((i + 1) * SLAB_ELEMS <= self.hidden_size):
                cute.autovec_copy(mX[(row_base + Int64(vector), None)], tXrX[i])
                cute.autovec_copy(mDz[(row_base + Int64(vector), None)], tDZrDZ[i])
            else:
                if vector < Int32(self.row_vectors):
                    cute.autovec_copy(mX[(row_base + Int64(vector), None)], tXrX[i])
                    cute.autovec_copy(mDz[(row_base + Int64(vector), None)], tDZrDZ[i])

        # Column sums of dy * y over the slabs, in slab order.
        sums = tuple(Float32(0.0) for _ in range(VECTOR_ELEMS))
        for i in cutlass.range_constexpr(self.thread_vectors):
            vector = Int32(i * THREADS) + tidx
            if cutlass.const_expr((i + 1) * SLAB_ELEMS <= self.hidden_size):
                sums = self.accumulate(sGamma, tXrX[i], tDZrDZ[i], tDgr[i], rstd, vector, sums)
            else:
                if vector < Int32(self.row_vectors):
                    sums = self.accumulate(sGamma, tXrX[i], tDZrDZ[i], tDgr[i], rstd, vector, sums)
        total = sums[0]
        for j in cutlass.range_constexpr(1, VECTOR_ELEMS):
            total = total + sums[j]
        for k in cutlass.range_constexpr(5):
            total = total + cute.arch.shuffle_sync_bfly(total, 16 >> k)

        # Two slot sets alternate between rows, so one barrier per row suffices.
        slots = (reduce_index & Int32(1)) * Int32(WARPS)
        if lane == Int32(0):
            sWarpSums[slots + warp] = total
        cute.arch.sync_threads()
        mean = _warp_sums_tree([sWarpSums[slots + Int32(w)] for w in range(WARPS)]) * inv_cols

        for i in cutlass.range_constexpr(self.thread_vectors):
            vector = Int32(i * THREADS) + tidx
            if cutlass.const_expr((i + 1) * SLAB_ELEMS <= self.hidden_size):
                self.store_dx(mDx, sGamma, tXrX[i], tDZrDZ[i], rstd, mean, row_base, vector, i == 0)
            else:
                if vector < Int32(self.row_vectors):
                    self.store_dx(mDx, sGamma, tXrX[i], tDZrDZ[i], rstd, mean, row_base, vector, i == 0)

    @cute.jit
    def gamma(self, sGamma: cute.Tensor, vector: Int32):
        tGrGamma = cute.make_rmem_tensor((VECTOR_ELEMS,), BFloat16)
        cute.autovec_copy(sGamma[(vector, None)], tGrGamma)
        g = tGrGamma.load().to(Float32)
        if cutlass.const_expr(self.zero_centered_gamma):
            g = g + 1.0
        return g

    @cute.jit
    def accumulate(
        self,
        sGamma: cute.Tensor,
        tXrX: cute.Tensor,
        tDZrDZ: cute.Tensor,
        tDgr: cute.Tensor,
        rstd: Float32,
        vector: Int32,
        sums: tuple,
    ):
        """Column sums += (g * dz) * y and dgamma += dz * y over the 4 columns of ``vector``."""
        g = self.gamma(sGamma, vector)
        x = tXrX.load().to(Float32)
        dz = tDZrDZ.load().to(Float32)
        updated = []
        for j in cutlass.range_constexpr(VECTOR_ELEMS):
            y = rstd * x[j]
            updated.append(cute.fma(g[j] * dz[j], y, sums[j]))
            tDgr[j] = cute.fma(dz[j], y, tDgr[j])
        return tuple(updated)

    @cute.jit
    def store_dx(
        self,
        mDx: cute.Tensor,
        sGamma: cute.Tensor,
        tXrX: cute.Tensor,
        tDZrDZ: cute.Tensor,
        rstd: Float32,
        mean: Float32,
        row_base: Int64,
        vector: Int32,
        first_slab: cutlass.Constexpr[bool],
    ):
        """dx = bf16(rstd * (dy - mean * y)) for the 4 columns of ``vector``.

        In the first slab ``dy = g * dz`` is rounded and the difference is ``fma(-mean, y, dy)``; in the other slabs
        ``mean * y`` is rounded and the difference is ``fma(g, dz, -(mean * y))``.
        """
        g = self.gamma(sGamma, vector)
        x = tXrX.load().to(Float32)
        dz = tDZrDZ.load().to(Float32)
        tDXrDX = cute.make_rmem_tensor((VECTOR_ELEMS,), Float32)
        for j in cutlass.range_constexpr(VECTOR_ELEMS):
            y = rstd * x[j]
            if cutlass.const_expr(first_slab):
                tDXrDX[j] = rstd * cute.fma(-mean, y, g[j] * dz[j])
            else:
                tDXrDX[j] = rstd * cute.fma(g[j], dz[j], -(mean * y))
        tDXrDXh = cute.make_rmem_tensor((VECTOR_ELEMS,), BFloat16)
        tDXrDXh.store(tDXrDX.load().to(BFloat16))
        cute.autovec_copy(tDXrDXh, mDx[(row_base + Int64(vector), None)])


class RMSNormDgammaReduce:
    """dgamma (BF16) = sum over the FP32 partial rows, summed in partial order and rounded once.

    A CTA owns 32 four-column vectors; warp ``w`` sums the partial rows ``w, w + 16, ...`` in increasing order and the
    16 warp sums are added in warp order.
    """

    @cute.jit
    def __call__(
        self,
        mPartials: cute.Tensor,
        mDgamma: cute.Tensor,
        num_partials: Int32,
        num_blocks: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class SharedStorage:
            sums: cute.struct.Align[cute.struct.MemRange[Float32, REDUCE_THREADS * PARTIAL_VECTOR_ELEMS], 16]

        self.shared_storage = SharedStorage
        self.kernel(mPartials, mDgamma, num_partials).launch(
            grid=(num_blocks, 1, 1),
            block=(REDUCE_THREADS, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
        )

    @cute.kernel
    def kernel(self, mPartials: cute.Tensor, mDgamma: cute.Tensor, num_partials: Int32):
        bid, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sSums = storage.sums.get_tensor(
            cute.make_layout((REDUCE_THREADS, PARTIAL_VECTOR_ELEMS), stride=(PARTIAL_VECTOR_ELEMS, 1))
        )
        column_vectors = Int64(mDgamma.shape[0])
        column = Int64(bid * Int32(32) + lane)

        tSrS = cute.make_rmem_tensor((PARTIAL_VECTOR_ELEMS,), Float32)
        tSrS.fill(0.0)
        tPrP = [cute.make_rmem_tensor((PARTIAL_VECTOR_ELEMS,), Float32) for _ in range(REDUCE_UNROLL)]
        if column < column_vectors:
            first = warp
            while first < num_partials:
                for u in cutlass.range_constexpr(REDUCE_UNROLL):
                    partial = first + Int32(u * REDUCE_WARPS)
                    if partial < num_partials:
                        cute.autovec_copy(mPartials[(Int64(partial) * column_vectors + column, None)], tPrP[u])
                for u in cutlass.range_constexpr(REDUCE_UNROLL):
                    if first + Int32(u * REDUCE_WARPS) < num_partials:
                        tSrS.store(tSrS.load() + tPrP[u].load())
                first = first + Int32(REDUCE_UNROLL * REDUCE_WARPS)
        cute.autovec_copy(tSrS, sSums[(warp * Int32(32) + lane, None)])
        cute.arch.sync_threads()

        if warp == Int32(0):
            if column < column_vectors:
                cute.autovec_copy(sSums[(lane, None)], tSrS)
                tTrT = cute.make_rmem_tensor((PARTIAL_VECTOR_ELEMS,), Float32)
                for w in cutlass.range_constexpr(1, REDUCE_WARPS):
                    cute.autovec_copy(sSums[(Int32(w * 32) + lane, None)], tTrT)
                    tSrS.store(tSrS.load() + tTrT.load())
                tDrD = cute.make_rmem_tensor((PARTIAL_VECTOR_ELEMS,), BFloat16)
                tDrD.store(tSrS.load().to(BFloat16))
                cute.autovec_copy(tDrD, mDgamma[(column, None)])
