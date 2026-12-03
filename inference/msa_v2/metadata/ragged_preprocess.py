"""Device-side ragged request metadata preparation."""

import cutlass
from cutlass import Int32
import cutlass.cute as cute
import cutlass.utils as utils
import cuda.bindings.driver as cuda

from inference.msa_v2.common.scan import _warp_scan_inclusive_s32


class _PrepareRaggedMetadata:
    """Device-side prefix scan and active-slot masking for ragged request batches."""

    def __init__(self) -> None:
        self.threads = 256
        self.warps = self.threads // 32

    @cute.jit
    def __call__(
        self,
        mQLens: cute.Tensor,
        mBaseLens: cute.Tensor,
        mNumReqs: cute.Tensor,
        mCuQOut: cute.Tensor,
        mSeqOut: cute.Tensor,
        mPrefixOut: cute.Tensor,
        batch: Int32,
        base_is_prefix: Int32,
        has_num_reqs: Int32,
        write_prefix: Int32,
        stream: cuda.CUstream = None,
    ):
        self.kernel(
            mQLens,
            mBaseLens,
            mNumReqs,
            mCuQOut,
            mSeqOut,
            mPrefixOut,
            batch,
            base_is_prefix,
            has_num_reqs,
            write_prefix,
        ).launch(
            grid=(1, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _block_scan(
        self,
        value: Int32,
        sScan: cute.Tensor,
        tid: Int32,
    ) -> tuple[Int32, Int32]:
        lane = tid % Int32(32)
        warp = tid // Int32(32)
        inclusive = _warp_scan_inclusive_s32(value, lane)
        if lane == Int32(31):
            sScan[warp] = inclusive
        cute.arch.barrier()
        warp_val = Int32(0)
        if lane < Int32(self.warps):
            warp_val = sScan[lane]
        warp_incl = _warp_scan_inclusive_s32(warp_val, lane)
        prior = cute.arch.shuffle_sync(warp_incl - warp_val, offset=warp)
        total = cute.arch.shuffle_sync(warp_incl, offset=Int32(self.warps - 1))
        cute.arch.barrier()
        return prior + inclusive - value, total

    @cute.kernel
    def kernel(
        self,
        mQLens: cute.Tensor,
        mBaseLens: cute.Tensor,
        mNumReqs: cute.Tensor,
        mCuQOut: cute.Tensor,
        mSeqOut: cute.Tensor,
        mPrefixOut: cute.Tensor,
        batch: Int32,
        base_is_prefix: Int32,
        has_num_reqs: Int32,
        write_prefix: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        smem = utils.SmemAllocator()
        sScan = smem.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.warps,)),
            byte_alignment=16,
        )
        n_real = batch
        if has_num_reqs != Int32(0):
            n_real = mNumReqs[0]
            if n_real < Int32(0):
                n_real = Int32(0)
            if n_real > batch:
                n_real = batch
        if tid == Int32(0):
            mCuQOut[0] = Int32(0)
        carry = Int32(0)
        num_chunks = (batch + Int32(self.threads - 1)) // Int32(self.threads)
        for chunk in cutlass.range(num_chunks, unroll=1):
            b = chunk * Int32(self.threads) + tid
            q_val = Int32(0)
            if (b < batch) & (b < n_real):
                raw_q = mQLens[b]
                if raw_q > Int32(0):
                    q_val = raw_q
            exclusive, chunk_total = self._block_scan(q_val, sScan, tid)
            if b < batch:
                mCuQOut[b + Int32(1)] = carry + exclusive + q_val
                seq_k = Int32(0)
                pref_k = Int32(0)
                if q_val > Int32(0):
                    raw_base = mBaseLens[b]
                    if base_is_prefix != Int32(0):
                        pref_k = raw_base if raw_base > Int32(0) else Int32(0)
                        seq_k = pref_k + q_val
                    else:
                        seq_k = raw_base if raw_base > q_val else q_val
                        pref_k = seq_k - q_val
                mSeqOut[b] = seq_k
                if write_prefix != Int32(0):
                    mPrefixOut[b] = pref_k
            carry = carry + chunk_total
