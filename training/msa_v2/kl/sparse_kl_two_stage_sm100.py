"""Two-stage sparse KL backward: query gradients and grouped key reduction."""

import re
from typing import Optional

import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.nvgpu import cpasync, tcgen05
import cuda.bindings.driver as cuda


@dsl_user_op
def _llvm_inline_ptx(asm, *, write_only_types=(), read_only_args=(), loc=None, ip=None):
    """Lower PTX through the LLVM interface available in CuTe DSL 4.5.2."""
    operands = []
    constraints = []
    for value in read_only_args:
        if isinstance(value, float):
            value = Float32(value)
        elif isinstance(value, int):
            value = Int32(value)
        ir_value = value.ir_value(loc=loc, ip=ip)
        operands.append(ir_value)
        kind = str(ir_value.type)
        constraints.append({"f32": "f", "i32": "r", "i64": "l"}[kind])
    outputs = [typ.mlir_type for typ in write_only_types]
    out_constraints = ["=" + {"f32": "f", "i32": "r"}[str(typ)] for typ in outputs]
    asm = re.sub(r"\{\$w(\d+)\}", lambda m: "$" + m.group(1), asm)
    asm = re.sub(
        r"\{\$r(\d+)\}", lambda m: "$" + str(len(outputs) + int(m.group(1))), asm
    )
    result_type = (
        None
        if not outputs
        else outputs[0]
        if len(outputs) == 1
        else llvm.StructType.get_literal(outputs)
    )
    result = llvm.inline_asm(
        result_type,
        operands,
        asm,
        ",".join(out_constraints + constraints + ["~{memory}"]),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    if len(outputs) == 1:
        return write_only_types[0](result)
    if outputs:
        return tuple(
            typ(llvm.extractvalue(typ.mlir_type, result, [i], loc=loc, ip=ip))
            for i, typ in enumerate(write_only_types)
        )


# Keep the native lowering when available; 4.5.2 uses the LLVM interface.
_inline_ptx = getattr(cute.arch, "inline_ptx", _llvm_inline_ptx)


# Query-centric KL backward.
# One CTA per query task (grid = Q); a running CTA takes over not-yet-launched
# query CTAs through CLC try_cancel (W_LOAD scheduler).  For each query the 128 teacher
# heads form the N=128 operand of the teacher MMA against that query's own
# gathered 128-key tiles (8 TopK blocks), so no union / cross-query waste.
#   T^T[key, head]  = K_sel  @ Q^T      (M=128 keys, N=128 heads, K=256)
#   S^T[key, head]  = KI_sel @ QI^T     (M=128 keys, N=16 heads,  K=128)
#   delta[key, h]   = bf16(p_student - mean_8(p_teacher))   (CUDA cores)
# Stage two groups delta and QI contributions by key block and computes dKI.
#   dQI^T[dim, h]  += KI^T @ delta      (M=128 dims, N=16 heads,  K=128 keys)

HQ, HI, DQ, DI = 128, 16, 256, 128
BLK = 16
CAP = 128
NB = 8  # blocks per 128-key tile
LOG2E = 1.4426950408889634
CH = 128 * 64  # bf16 elements per 16 KB chunk

NTHREADS = 512
W_LOAD = 0
W_MMA = 1
W_COPY0 = 2  # QI relayout warps 2..3
W_SM0 = 4  # softmax warps 4..11
W_EP0 = 12  # dKI / dQI epilogue warps 12..15

# barriers
B_KF = 0  # 4
B_KE = 5  # five K operand slots
B_KIF = 10  # 2
B_KIE = 12  # 2
B_QF = 32  # 4: per 16 KB Q chunk
B_QE = 36  # 4
B_QIF = 14  # 2
B_QIE = 16  # 2
B_TF = 18  # 2
B_TE = 20  # 2
B_DF = 22  # 2
B_DE = 24  # 2
B_DQF = 28  # 2
B_DQE = 30  # 2
NBARS = 40

# CLC query scheduler: the loader warp cancels pending query CTAs (one request
# in flight) and publishes their queries through a ring read once, in order,
# by every other warp. Barriers: CLC response x CLC_DEPTH, then one ring full
# barrier per ring slot.
CLC_DEPTH = 1
# Each role runs a bounded per-query loop (a dynamic `while` around these
# warp-specialized bodies lowers to much larger, divergent code). A CTA
# therefore takes at most this many queries; when it stops cancelling, pending
# query CTAs simply launch.
CLC_CTA_QUERIES = 128
# one ring slot, with its own full barrier, per query a CTA can take plus
# the terminating -1: slots and barriers are used once, so the loader never
# waits for consumers (as in a persistent loop, roles only couple through
# the pipeline barriers)
CLC_RING = CLC_CTA_QUERIES + 1
NWARPS = NTHREADS // 32
META_THREADS = 256  # query metadata kernel: one thread per query

# CSR chunking: the main kernel also counts selections per SCAN_CHUNK rows so
# that every scan CTA derives its base offset without waiting on other CTAs
SCAN_T = 256
SCAN_V = 4
SCAN_CHUNK = SCAN_T * SCAN_V
SCAN_LOG2 = 10
assert SCAN_CHUNK == 1 << SCAN_LOG2
# Each chunk count is split over SCAN_SUB counters (selected by query & 31),
# each sub-array on its own 128 B lines: a single counter per chunk would be
# one hot L2 address receiving every selection of SCAN_CHUNK rows.
SCAN_SUB = 32


def scan_sub_stride(chunks):
    # ints between sub-arrays: the chunk count rounded up to a 128 B line
    return (chunks + 31) // 32 * 32

# TMEM columns
T_T = 0  # 2 x 128
T_S = 256  # 2 x 16
T_DQ = 416  # 2 x 16


def _regs(n):
    return ", ".join("{$w" + str(i) + "}" for i in range(n))


def tmem_ld(taddr, n):
    return _inline_ptx(
        "tcgen05.ld.sync.aligned.32x32b.x"
        + str(n)
        + ".b32 {"
        + _regs(n)
        + "}, [{$r0}];",
        write_only_types=[Float32] * n,
        read_only_args=[taddr],
    )


def tmem_wait_ld():
    _inline_ptx("tcgen05.wait::ld.sync.aligned;")


def tc_fence_before():
    _inline_ptx("tcgen05.fence::before_thread_sync;")


def tc_fence_after():
    _inline_ptx("tcgen05.fence::after_thread_sync;")


def fence_proxy_async_smem():
    _inline_ptx("fence.proxy.async.shared::cta;")


def prefetch_l2(addr, nbytes):
    _inline_ptx(
        "cp.async.bulk.prefetch.L2.global [{$r0}], " + str(nbytes) + ";",
        read_only_args=[addr],
    )


def lds_v4(addr):
    return _inline_ptx(
        "ld.shared.v4.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Float32] * 4,
        read_only_args=[addr],
    )


def sts_v4(addr, a, b, c, d):
    _inline_ptx(
        "st.shared.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[addr, a, b, c, d],
    )


def stg_v4(addr, a, b, c, d):
    _inline_ptx(
        "st.global.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[addr, a, b, c, d],
    )


def sts_f32(addr, v):
    _inline_ptx("st.shared.f32 [{$r0}], {$r1};", read_only_args=[addr, v])


def stg_f32(addr, v):
    _inline_ptx("st.global.f32 [{$r0}], {$r1};", read_only_args=[addr, v])


def ex2(x):
    return _inline_ptx(
        "ex2.approx.ftz.f32 {$w0}, {$r0};",
        write_only_types=[Float32],
        read_only_args=[x],
    )


def fma2(a0, a1, c0, c1, scale):
    return _inline_ptx(
        "{ .reg .b64 pa, pb, pc; .reg .f32 cc; mov.b32 cc, {$r4};"
        " mov.b64 pa, {{$r0}, {$r1}}; mov.b64 pb, {cc, cc};"
        " mov.b64 pc, {{$r2}, {$r3}}; fma.rn.f32x2 pa, pa, pb, pc; mov.b64 {{$w0}, {$w1}}, pa; }",
        write_only_types=[Float32] * 2,
        read_only_args=[a0, a1, c0, c1, scale],
    )


def add2(a0, a1, b0, b1):
    return _inline_ptx(
        "{ .reg .b64 pa, pb; mov.b64 pa, {{$r0}, {$r1}}; mov.b64 pb, {{$r2}, {$r3}};"
        " add.rn.f32x2 pa, pa, pb; mov.b64 {{$w0}, {$w1}}, pa; }",
        write_only_types=[Float32] * 2,
        read_only_args=[a0, a1, b0, b1],
    )


def exp_sum8(t, l, scale):
    e = []
    for i in range(4):
        x0, x1 = fma2(t[2 * i], t[2 * i + 1], l[2 * i], l[2 * i + 1], scale)
        e.append(ex2(x0))
        e.append(ex2(x1))
    s0, s1 = add2(e[0], e[1], e[2], e[3])
    s2, s3 = add2(e[4], e[5], e[6], e[7])
    s0, s1 = add2(s0, s1, s2, s3)
    return s0 + s1


def cvt_bf16x2(lo, hi):
    return _inline_ptx(
        "cvt.rn.bf16x2.f32 {$w0}, {$r0}, {$r1};",
        write_only_types=[Int32],
        read_only_args=[hi, lo],
    )


class SparseKlTwoStageSm100:
    def __init__(self, *, ignore_local_block: bool):
        self.ignore_local_block = ignore_local_block

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,  # (Q*128, 256) bf16
        mK: cute.Tensor,  # (K, 256) bf16
        mLse: cute.Tensor,  # (Q, 128) f32
        mQI: cute.Tensor,  # (Q*16, 128) bf16
        mKI: cute.Tensor,  # (K, 128) bf16
        mLsei: cute.Tensor,  # (Q, 16) f32
        mTopk: cute.Tensor,  # (Q, 128) i32
        mTopkLen: cute.Tensor,  # (Q,) i32
        mCuQ: cute.Tensor,  # (F+1,) i32
        mCuKV: cute.Tensor,  # (F+1,) i32
        mFrag: Optional[cute.Tensor],  # (F,) i32
        mMeta: cute.Tensor,  # (Q, 4) cached kb/vis/ln/nonlocal-ln
        mDQI: cute.Tensor,  # (Q*16, 128) f32
        mDelta: cute.Tensor,  # (Q*128*16, 16) bf16  delta per (query, slot, token, head)
        mQIF: cute.Tensor,  # (Q*1024,) i32, QI in mma.sync B-fragment order
        mScratch: cute.Tensor,  # (K+SCAN_SUB*sub_stride,) i32 zeroed: row | chunk counts
        mRank: cute.Tensor,  # (Q*128,) i32 rank of each selection within its row
        mDKI: cute.Tensor,  # (K, 128) f32 output, zeroed here (per-query row slice)
        sm_scale: Float32,
        sm_scale_i: Float32,
        grad_scale: Float32,
        ki_prefetch: Int32,
        stream: cuda.CUstream,
    ):
        bf16 = BFloat16
        K_ = tcgen05.OperandMajorMode.K
        MN_ = tcgen05.OperandMajorMode.MN
        one = tcgen05.CtaGroup.ONE

        mma_t = sm100_utils.make_trivial_tiled_mma(
            bf16, bf16, K_, K_, Float32, one, (128, 128)
        )
        mma_s = sm100_utils.make_trivial_tiled_mma(
            bf16, bf16, K_, K_, Float32, one, (128, 16)
        )
        mma_q = sm100_utils.make_trivial_tiled_mma(
            bf16, bf16, MN_, MN_, Float32, one, (128, 16)
        )
        # accumulate-enabled twins (ACCUMULATE is never mutated inside dynamic control flow)
        mma_t1 = sm100_utils.make_trivial_tiled_mma(
            bf16, bf16, K_, K_, Float32, one, (128, 128)
        )
        mma_s1 = sm100_utils.make_trivial_tiled_mma(
            bf16, bf16, K_, K_, Float32, one, (128, 16)
        )
        mma_q1 = sm100_utils.make_trivial_tiled_mma(
            bf16, bf16, MN_, MN_, Float32, one, (128, 16)
        )

        lay_kA = sm100_utils.make_smem_layout_a(mma_t, (128, 128, 64), bf16, 5)
        lay_qB = sm100_utils.make_smem_layout_b(mma_t, (128, 128, 64), bf16, 4)
        lay_kiA = sm100_utils.make_smem_layout_a(mma_s, (128, 16, 64), bf16, 4)
        lay_qiB = sm100_utils.make_smem_layout_b(mma_s, (128, 16, 64), bf16, 4)
        lay_kiT = sm100_utils.make_smem_layout_a(mma_q, (128, 16, 128), bf16, 2)
        lay_dQ = sm100_utils.make_smem_layout_b(mma_q, (128, 16, 128), bf16, 2)

        lay_tq = sm100_utils.make_smem_layout(K_, (128, 64), bf16, 4)
        lay_tk = sm100_utils.make_smem_layout(K_, (16, 64), bf16, 5 * NB)
        lay_tki = sm100_utils.make_smem_layout(K_, (16, 64), bf16, 4 * NB)
        lay_tqi = sm100_utils.make_smem_layout(K_, (16, 64), bf16, 4)
        lay128 = cute.select(lay_tq, mode=[0, 1])
        lay16 = cute.select(lay_tk, mode=[0, 1])

        g2s = cpasync.CopyBulkTensorTileG2SOp()
        tma_q, tq_q = cpasync.make_tiled_tma_atom(g2s, mQ, lay128, (128, 64))
        tma_k, tq_k = cpasync.make_tiled_tma_atom(g2s, mK, lay16, (16, 64))
        tma_ki, tq_ki = cpasync.make_tiled_tma_atom(g2s, mKI, lay16, (16, 64))
        tma_qi, tq_qi = cpasync.make_tiled_tma_atom(g2s, mQI, lay16, (16, 64))

        @cute.struct
        class SharedStorage:
            bars: cute.struct.MemRange[Int64, NBARS]
            tmem_hold: cute.struct.MemRange[Int32, 4]
            lse2: cute.struct.Align[cute.struct.MemRange[Float32, HQ], 16]
            lsei2: cute.struct.Align[cute.struct.MemRange[Float32, HI], 16]
            sQ: cute.struct.Align[cute.struct.MemRange[BFloat16, 4 * CH], 1024]
            sK: cute.struct.Align[cute.struct.MemRange[BFloat16, 5 * CH], 1024]
            sKI: cute.struct.Align[cute.struct.MemRange[BFloat16, 4 * CH], 1024]
            sQI: cute.struct.Align[cute.struct.MemRange[BFloat16, 4 * 16 * 64], 1024]
            sD: cute.struct.Align[cute.struct.MemRange[BFloat16, 2 * 128 * 16], 1024]
            # CLC scheduler state, after the operand buffers (no realignment)
            clc_resp: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]
            clc_bars: cute.struct.Align[
                cute.struct.MemRange[Int64, CLC_DEPTH + CLC_RING], 8
            ]
            ring_q: cute.struct.MemRange[Int32, CLC_RING]

        self.shared_storage = SharedStorage

        nq = mLse.shape[0]
        # Query metadata rows (one thread per query) precede the main kernel,
        # so the scheduler only publishes query ids on its critical path; the
        # same launch zeroes the CSR count scratch the main kernel adds to.
        self.meta_kernel(mCuQ, mCuKV, mFrag, mTopk, mTopkLen, mMeta, mScratch).launch(
            grid=(cute.ceil_div(nq, META_THREADS), 1, 1),
            block=[META_THREADS, 1, 1],
            stream=stream,
        )
        # one CTA per query task; CLC hands pending tasks to running CTAs
        self.kernel(
            mma_t,
            mma_s,
            mma_q,
            mma_t1,
            mma_s1,
            mma_q1,
            lay_kA,
            lay_qB,
            lay_kiA,
            lay_qiB,
            lay_kiT,
            lay_dQ,
            lay_tq,
            lay_tk,
            lay_tki,
            lay_tqi,
            tma_q,
            tq_q,
            tma_k,
            tq_k,
            tma_ki,
            tq_ki,
            tma_qi,
            tq_qi,
            mQ,
            mLse,
            mLsei,
            mTopk,
            mTopkLen,
            mCuQ,
            mCuKV,
            mFrag,
            mMeta,
            mQI,
            mDQI,
            mDelta,
            mQIF,
            mScratch,
            mRank,
            mDKI,
            sm_scale,
            sm_scale_i,
            grad_scale,
            mKI,
            ki_prefetch,
        ).launch(grid=(nq, 1, 1), block=[NTHREADS, 1, 1], stream=stream)

    @cute.jit
    def qmeta(
        self,
        q,
        mCuQ: cute.Tensor,
        mCuKV: cute.Tensor,
        mFrag: Optional[cute.Tensor],
        mTopk: cute.Tensor,
        mTopkLen: cute.Tensor,
    ):
        nf = mCuQ.shape[0] - 1
        lo = Int32(0)
        hi = Int32(nf)
        while hi - lo > 1:
            mid = (lo + hi) >> 1
            if mCuQ[mid] <= q:
                lo = mid
            else:
                hi = mid
        qb = mCuQ[lo]
        qe = mCuQ[lo + 1]
        root = lo
        if cutlass.const_expr(mFrag is not None):
            root = mFrag[lo]
        kb = mCuKV[root]
        kvlen = mCuKV[lo + 1] - kb
        vis = kvlen - (qe - qb) + (q - qb) + 1
        ln = mTopkLen[q]
        ln = cutlass.max(cutlass.min(ln, Int32(CAP)), Int32(0))
        # ignore_local_block: the current block, when selected, is the last
        # valid item; dropping it from the slot count keeps every role's tile
        # count on the nonlocal support (any other local slot is masked below).
        lnx = ln
        if cutlass.const_expr(self.ignore_local_block):
            if ln > 0:
                if mTopk[q, ln - 1] == (vis - 1) // BLK:
                    lnx = ln - 1
        return kb, kvlen, vis, ln, lnx

    @cute.jit
    def qmeta_cached(self, q, mMeta: cute.Tensor):
        kb = mMeta[q, 0]
        vis = mMeta[q, 1]
        ln = mMeta[q, 2]
        lnx = mMeta[q, 3]
        return kb, Int32(0), vis, ln, lnx

    @cute.kernel
    def meta_kernel(
        self,
        mCuQ: cute.Tensor,
        mCuKV: cute.Tensor,
        mFrag: Optional[cute.Tensor],
        mTopk: cute.Tensor,
        mTopkLen: cute.Tensor,
        mMeta: cute.Tensor,
        mScratch: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gsz, _, _ = cute.arch.grid_dim()
        q = bidx * META_THREADS + tidx
        a_scratch = mScratch.iterator.toint()
        for v in cutlass.range(q, mScratch.shape[0], gsz * META_THREADS, unroll=4):
            stg_i32(a_scratch + Int64(v) * 4, Int32(0))
        if q < mMeta.shape[0]:
            mkb, _mkv, mvis, mln, mlnx = self.qmeta(
                q, mCuQ, mCuKV, mFrag, mTopk, mTopkLen
            )
            mMeta[q, 0] = mkb
            mMeta[q, 1] = mvis
            mMeta[q, 2] = mln
            mMeta[q, 3] = mlnx

    @cute.jit
    def ring_publish(self, clc_bars, a_ring, n, q):
        # Loader warp: publish query q in ring slot n (q < 0 ends the
        # sequence). Every slot and its full barrier are used once per CTA.
        with cute.arch.elect_one():
            sts_i32_(a_ring + n * 4, q)
            cute.arch.mbarrier_arrive(clc_bars + CLC_DEPTH + n)

    @cute.jit
    def ring_read(self, clc_bars, a_ring, n):
        # Consumer warp: wait for slot n (its barrier's only phase) and read it.
        cute.arch.mbarrier_wait(clc_bars + CLC_DEPTH + n, 0)
        return cute.arch.make_warp_uniform(lds_i32_(a_ring + n * 4))

    @cute.jit
    def clc_next(self, clc_bars, clc_resp, k, qb):
        # Loader warp (all lanes): wait for cancellation response k. On
        # success the cancelled query CTA's query is ours and, below the
        # per-CTA cap, request k + 1 is issued by one elected lane (no request
        # follows an observed failure). Every lane decodes the same response;
        # the values are marked warp-uniform so TMA coordinates and the loop
        # control derived from them stay in uniform registers.
        qn = Int32(-1)
        # request k exists only below the cap (slot k + 1 < CLC_CTA_QUERIES);
        # at k = CLC_CTA_QUERIES - 1 there is nothing to wait for
        if k + 1 < CLC_CTA_QUERIES:
            cute.arch.mbarrier_wait(clc_bars, k & 1)
            cta, _cy, _cz, ok = cute.arch.clc_response(clc_resp)
            ok = cute.arch.make_warp_uniform(ok)
            if ok != 0:
                qn = cute.arch.make_warp_uniform(cta + qb)
                # request k + 1 fills ring slot k + 2
                if k + 2 < CLC_CTA_QUERIES:
                    # the generic read of this response precedes the next async
                    # write into the same buffer
                    fence_proxy_async_smem()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(clc_bars, 16)
                        cute.arch.issue_clc_query(clc_bars, clc_resp, multicast=False)
        return qn

    @cute.jit
    def blkinfo(self, mTopk: cute.Tensor, q, s, kb, kvlen, vis, ln):
        # absolute first token row of slot s and number of valid tokens in it
        # on the nonlocal causal support (local block and negative IDs -> 0)
        # Every block strictly before the current (local) block is fully
        # visible; the local block, future blocks and negative IDs are not.
        # The ID is range-checked before scaling, so huge IDs cannot overflow.
        sc = cutlass.max(cutlass.min(s, ln - 1), Int32(0))
        raw = mTopk[q, sc]
        nv = Int32(0)
        if s < ln:
            if raw >= 0:
                if cutlass.const_expr(self.ignore_local_block):
                    if raw < (vis - 1) // BLK:
                        nv = Int32(BLK)
                else:
                    if raw <= (vis - 1) // BLK:
                        nv = cutlass.min(Int32(BLK), vis - raw * BLK)
        return kb + cutlass.max(raw, Int32(0)) * BLK, nv

    @cute.kernel
    def kernel(
        self,
        mma_t: cute.TiledMma,
        mma_s: cute.TiledMma,
        mma_q: cute.TiledMma,
        mma_t1: cute.TiledMma,
        mma_s1: cute.TiledMma,
        mma_q1: cute.TiledMma,
        lay_kA: cute.ComposedLayout,
        lay_qB: cute.ComposedLayout,
        lay_kiA: cute.ComposedLayout,
        lay_qiB: cute.ComposedLayout,
        lay_kiT: cute.ComposedLayout,
        lay_dQ: cute.ComposedLayout,
        lay_tq: cute.ComposedLayout,
        lay_tk: cute.ComposedLayout,
        lay_tki: cute.ComposedLayout,
        lay_tqi: cute.ComposedLayout,
        tma_q: cute.CopyAtom,
        tq_q: cute.Tensor,
        tma_k: cute.CopyAtom,
        tq_k: cute.Tensor,
        tma_ki: cute.CopyAtom,
        tq_ki: cute.Tensor,
        tma_qi: cute.CopyAtom,
        tq_qi: cute.Tensor,
        mQ: cute.Tensor,
        mLse: cute.Tensor,
        mLsei: cute.Tensor,
        mTopk: cute.Tensor,
        mTopkLen: cute.Tensor,
        mCuQ: cute.Tensor,
        mCuKV: cute.Tensor,
        mFrag: Optional[cute.Tensor],
        mMeta: cute.Tensor,
        mQIRaw: cute.Tensor,
        mDQI: cute.Tensor,
        mDelta: cute.Tensor,
        mQIF: cute.Tensor,
        mScratch: cute.Tensor,
        mRank: cute.Tensor,
        mDKI: cute.Tensor,
        sm_scale: Float32,
        sm_scale_i: Float32,
        grad_scale: Float32,
        mKIRaw: cute.Tensor,
        ki_prefetch: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        nq = mLse.shape[0]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        bars = storage.bars.data_ptr()
        tmem_hold_ptr = storage.tmem_hold.data_ptr()
        tmem_hold = storage.tmem_hold.get_tensor(cute.make_layout(4))
        lse2 = storage.lse2.get_tensor(cute.make_layout(HQ))
        lsei2 = storage.lsei2.get_tensor(cute.make_layout(HI))

        sQ_t = storage.sQ.get_tensor(lay_tq.outer, swizzle=lay_tq.inner)
        sK_t = storage.sK.get_tensor(lay_tk.outer, swizzle=lay_tk.inner)
        sKI_t = storage.sKI.get_tensor(lay_tki.outer, swizzle=lay_tki.inner)
        sQI_t = storage.sQI.get_tensor(lay_tqi.outer, swizzle=lay_tqi.inner)

        sK_a = storage.sK.get_tensor(lay_kA.outer, swizzle=lay_kA.inner)
        sQ_b = storage.sQ.get_tensor(lay_qB.outer, swizzle=lay_qB.inner)
        sKI_a = storage.sKI.get_tensor(lay_kiA.outer, swizzle=lay_kiA.inner)
        sQI_b = storage.sQI.get_tensor(lay_qiB.outer, swizzle=lay_qiB.inner)
        sKI_mn = storage.sKI.get_tensor(lay_kiT.outer, swizzle=lay_kiT.inner)
        sD_mn = storage.sD.get_tensor(lay_dQ.outer, swizzle=lay_dQ.inner)

        a_lse2 = lse2.iterator.toint()
        a_lsei2 = lsei2.iterator.toint()
        a_sD = storage.sD.data_ptr().toint()
        clc_bars = storage.clc_bars.data_ptr()
        clc_resp = storage.clc_resp.data_ptr()
        a_ring = storage.ring_q.data_ptr().toint()

        mma_t.set(tcgen05.Field.ACCUMULATE, False)
        mma_s.set(tcgen05.Field.ACCUMULATE, False)
        mma_q.set(tcgen05.Field.ACCUMULATE, False)
        mma_t1.set(tcgen05.Field.ACCUMULATE, True)
        mma_s1.set(tcgen05.Field.ACCUMULATE, True)
        mma_q1.set(tcgen05.Field.ACCUMULATE, True)

        if warp == W_LOAD:
            cpasync.prefetch_descriptor(tma_q)
            cpasync.prefetch_descriptor(tma_k)
            cpasync.prefetch_descriptor(tma_ki)
            cpasync.prefetch_descriptor(tma_qi)

        if warp == W_MMA:
            cute.arch.alloc_tmem(512, tmem_hold_ptr)

        if tidx == 0:
            for i in cutlass.range_constexpr(NBARS):
                cnt = 1
                if i in (B_TE, B_TE + 1, B_DF, B_DF + 1):
                    cnt = 8
                if i in (B_DQE, B_DQE + 1):
                    cnt = 4
                cute.arch.mbarrier_init(bars + i, cnt)
            for i in cutlass.range_constexpr(CLC_DEPTH):
                cute.arch.mbarrier_init(clc_bars + i, 1)
            for i in cutlass.range_constexpr(CLC_RING):
                cute.arch.mbarrier_init(clc_bars + CLC_DEPTH + i, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        # Query metadata rows were written by the preceding metadata kernel.

        tmem_base = tmem_hold[0]
        scale_out = grad_scale

        # Timed per-query preparation for the later dKI reduction, hidden under
        # the teacher/student mainloop by the two otherwise idle warps: CSR
        # counts of the nonlocal selections per key-block row and per
        # SCAN_CHUNK rows, QI relayout to mma.sync fragments and this query's
        # slice of the dKI zeroing.  Scan and fill are separate launches.
        if warp == W_COPY0:
            t64 = tidx - W_COPY0 * 32
            nk = mDKI.shape[0]
            a_cnt = mScratch.iterator.toint()
            a_csum = a_cnt + Int64(nk) * 4
            sub_stride = scan_sub_stride((nk + SCAN_CHUNK - 1) // SCAN_CHUNK)
            a_qi = mQIRaw.iterator.toint()
            a_qif = mQIF.iterator.toint()
            a_dki = mDKI.iterator.toint()
            a_rank = mRank.iterator.toint()
            zrows = (nk + nq - 1) // nq
            z = Int32(0)
            ring_n = Int32(0)
            q = self.ring_read(clc_bars, a_ring, ring_n)
            for _query_iter in cutlass.range(CLC_CTA_QUERIES, unroll=1):
                if q >= 0:
                    # ---- CSR counts per key-block start row and per row chunk
                    kb, kvlen, vis, ln, lnx = self.qmeta_cached(q, mMeta)
                    # the row count returns each selection's rank in its row,
                    # so the fill needs no atomics (hot sink rows serialize
                    # here, hidden under the mainloop)
                    ranks = []
                    for ss in cutlass.range_constexpr(4):
                        s = t64 + ss * 32
                        row0, nv = self.blkinfo(mTopk, q, s, kb, kvlen, vis, ln)
                        rank = Int32(-1)
                        if nv > 0:
                            rank = atom_add_g(a_cnt + Int64(row0) * 4, Int32(1))
                            red_add_g(
                                a_csum
                                + Int64((q & (SCAN_SUB - 1)) * sub_stride
                                        + (row0 >> SCAN_LOG2)) * 4,
                                Int32(1),
                            )
                        ranks.append(rank)
                    for ss in cutlass.range_constexpr(4):
                        if ranks[ss] >= 0:
                            stg_i32(
                                a_rank + (Int64(q) * CAP + t64 + ss * 32) * 4, ranks[ss]
                            )

                    # ---- QI relayout, four adjacent dimensions per load
                    for dim_part in cutlass.range_constexpr(4):
                        dim_group = dim_part
                        first_dim = 32 * dim_group + 4 * (lane >> 2)
                        head_pair = lane & 3
                        base = a_qi + (Int64(q) * (HI * DI) + first_dim) * 2
                        low_words = ld_qi_four_dims(
                            base + (2 * head_pair) * (DI * 2),
                            base + (2 * head_pair + 1) * (DI * 2))
                        high_words = ld_qi_four_dims(
                            base + (2 * head_pair + 8) * (DI * 2),
                            base + (2 * head_pair + 9) * (DI * 2))
                        for component in cutlass.range_constexpr(4):
                            dim = first_dim + component
                            tile = dim >> 3
                            fragment_lane = 4 * (dim & 7) + head_pair
                            dst = a_qif + (Int64(q) * 1024
                                + ((tile >> 1) * 32 + fragment_lane) * 4
                                + 2 * (tile & 1)) * 4
                            stg_v2_i32(dst, low_words[component], high_words[component])
                    # ---- this query's slice of the dKI zeroing (the reduction
                    # kernel is a later launch; every query is processed once)
                    r0 = cutlass.min(nk, q * zrows)
                    r1 = cutlass.min(nk, r0 + zrows)
                    for v in cutlass.range(
                        r0 * (DI // 4) + t64, r1 * (DI // 4), 32, unroll=4
                    ):
                        stg_v4(a_dki + Int64(v) * 16, z, z, z, z)
                    ring_n = ring_n + 1
                    q = self.ring_read(clc_bars, a_ring, ring_n)

        # ------------------------------------------------------------------
        # TMA loader warp
        # ------------------------------------------------------------------
        # Also the CLC scheduler (all 32 lanes): it owns the query sequence of
        # this CTA and publishes each query id one query ahead on the ring
        # (CLC_RING slots) that every other warp reads once, in order.
        if warp == W_LOAD:
            g = Int32(0)
            jj = Int32(0)
            a_q = mQ.iterator.toint()
            a_qi = mQIRaw.iterator.toint()
            a_lse = mLse.iterator.toint()
            a_lsei = mLsei.iterator.toint()
            a_tk = mTopk.iterator.toint()
            raw_cur = cute.make_rmem_tensor(cute.make_layout(NB), Int32)
            raw_nxt = cute.make_rmem_tensor(cute.make_layout(NB), Int32)
            raw_n2 = cute.make_rmem_tensor(cute.make_layout(NB), Int32)
            # This CTA's own query is published first; the cancellation
            # request for the next one runs while it is processed.
            q = bid
            ring_n = Int32(0)
            self.ring_publish(clc_bars, a_ring, ring_n, q)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(clc_bars, 16)
                cute.arch.issue_clc_query(clc_bars, clc_resp, multicast=False)
            for _query_iter in cutlass.range(CLC_CTA_QUERIES, unroll=1):
                if q >= 0:
                    # Publish the next query one query ahead, so every role can
                    # look ahead across the query boundary.
                    qn = self.clc_next(clc_bars, clc_resp, ring_n, Int32(0))
                    self.ring_publish(clc_bars, a_ring, ring_n + 1, qn)
                    # warm L2 with the next query's activations / metadata so the
                    # single-buffered Q reload at the query boundary is an L2 hit
                    if qn >= 0:
                        if lane == 0:
                            for c in cutlass.range_constexpr(4):
                                prefetch_l2(
                                    a_q + Int64(qn) * (HQ * DQ * 2) + c * 16384,
                                    16384,
                                )
                            prefetch_l2(
                                a_qi + Int64(qn) * (HI * DI * 2), HI * DI * 2
                            )
                            prefetch_l2(a_lse + Int64(qn) * (HQ * 4), HQ * 4)
                            prefetch_l2(a_lsei + Int64(qn) * (HI * 4), HI * 4)
                            prefetch_l2(a_tk + Int64(qn) * (CAP * 4), CAP * 4)
                    kb, kvlen, vis, ln, lnx = self.qmeta_cached(q, mMeta)
                    # last fully visible nonlocal block; IDs outside [0, lb) are
                    # masked by blkinfo, so never dereference them: load a visible
                    # block of the same document instead
                    lb = (vis - 1) // BLK
                    if cutlass.const_expr(self.ignore_local_block):
                        lb = lb - 1
                    lb = cutlass.max(lb, Int32(0))
                    n = (lnx + NB - 1) // NB
                    if n > 0:
                        jb = jj & 1
                        if jj >= 2:
                            cute.arch.mbarrier_wait(bars + B_QIE + jb, ((jj >> 1) - 1) & 1)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                bars + B_QIF + jb, 2 * 16 * 64 * 2
                            )
                        for c in cutlass.range_constexpr(2):
                            self.tma_tile(
                                tma_qi,
                                cute.local_tile(tq_qi, (16, 64), (q, c)),
                                sQI_t[(None, None, jb * 2 + c)],
                                bars + B_QIF + jb,
                            )
                        for b in cutlass.range_constexpr(NB):
                            raw_cur[b] = mTopk[q, cutlass.min(Int32(b), ln - 1)]
                            raw_nxt[b] = mTopk[q, cutlass.min(Int32(NB + b), ln - 1)]
                            raw_n2[b] = Int32(0)
                        for i in cutlass.range(n, unroll=1):
                            rows = []
                            for b in cutlass.range_constexpr(NB):
                                blk = cutlass.min(cutlass.max(raw_cur[b], Int32(0)), lb)
                                rows.append(kb + blk * BLK)
                            if i + 2 < n:
                                for b in cutlass.range_constexpr(NB):
                                    raw_n2[b] = mTopk[q, cutlass.min((i + 2) * NB + b, ln - 1)]
                            for c in cutlass.range_constexpr(4):
                                if i == 0:
                                    # Q chunk c of the previous query is released by
                                    # its last teacher MMA on that chunk, so the reload
                                    # overlaps the remaining chunks of that tile
                                    if jj >= 1:
                                        cute.arch.mbarrier_wait(
                                            bars + B_QE + c, (jj - 1) & 1
                                        )
                                    with cute.arch.elect_one():
                                        cute.arch.mbarrier_arrive_and_expect_tx(
                                            bars + B_QF + c, CH * 2
                                        )
                                    self.tma_tile(
                                        tma_q,
                                        cute.local_tile(tq_q, (128, 64), (q, c)),
                                        sQ_t[(None, None, c)],
                                        bars + B_QF + c,
                                    )
                                kseq = 4 * g + c
                                ks = kseq % 5
                                if kseq >= 5:
                                    cute.arch.mbarrier_wait(bars + B_KE + ks, ((kseq // 5) - 1) & 1)
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(
                                        bars + B_KF + ks, CH * 2
                                    )
                                for b in cutlass.range_constexpr(NB):
                                    self.tma_tile(
                                        tma_k,
                                        cute.local_tile(
                                            cute.domain_offset((rows[b], 0), tq_k),
                                            (16, 64),
                                            (0, c),
                                        ),
                                        sK_t[(None, None, ks * NB + b)],
                                        bars + B_KF + ks,
                                    )
                            for b in cutlass.range_constexpr(NB):
                                raw_cur[b] = raw_nxt[b]
                                raw_nxt[b] = raw_n2[b]
                            g = g + 1
                        jj = jj + 1
                    q = qn
                    ring_n = ring_n + 1

        # Independent KI producer. The query-task grid and CLC ownership are
        # unchanged; this warp follows the same write-once query publication.
        # Separating the two gather streams keeps KI prefetch and TMA issue
        # from delaying the teacher K chunks on the loader's critical path.
        if warp == W_COPY0 + 1:
            cpasync.prefetch_descriptor(tma_ki)
            g = Int32(0)
            ring_n = Int32(0)
            q = self.ring_read(clc_bars, a_ring, ring_n)
            a_kiraw = mKIRaw.iterator.toint()
            pf_last = mKIRaw.shape[0] - BLK
            if ki_prefetch == 0:
                pf_last = Int32(-1)
            for _query_iter in cutlass.range(CLC_CTA_QUERIES, unroll=1):
                if q >= 0:
                    kb, kvlen, vis, ln, lnx = self.qmeta_cached(q, mMeta)
                    lb = (vis - 1) // BLK
                    if cutlass.const_expr(self.ignore_local_block):
                        lb = lb - 1
                    lb = cutlass.max(lb, Int32(0))
                    n = (lnx + NB - 1) // NB
                    for i in cutlass.range(n, unroll=1):
                        rows = []
                        for block in cutlass.range_constexpr(NB):
                            raw = mTopk[q, cutlass.min(i * NB + block, ln - 1)]
                            blk = cutlass.min(cutlass.max(raw, Int32(0)), lb)
                            rows.append(kb + blk * BLK)
                        if i + 1 < n and pf_last >= 0:
                            for block in cutlass.range_constexpr(NB):
                                next_raw = mTopk[q, cutlass.min((i + 1) * NB + block, ln - 1)]
                                next_row = kb + cutlass.min(cutlass.max(next_raw, Int32(0)), lb) * BLK
                                next_row = cutlass.min(next_row, pf_last)
                                prefetch_line_l2(a_kiraw + Int64(next_row) * (DI * 2) + lane * 128)
                        stage = g & 1
                        if g >= 2:
                            cute.arch.mbarrier_wait(bars + B_KIE + stage, ((g >> 1) - 1) & 1)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(bars + B_KIF + stage, 2 * CH * 2)
                        for chunk in cutlass.range_constexpr(2):
                            for block in cutlass.range_constexpr(NB):
                                self.tma_tile(
                                    tma_ki,
                                    cute.local_tile(
                                        cute.domain_offset((rows[block], 0), tq_ki),
                                        (16, 64), (0, chunk),
                                    ),
                                    sKI_t[(None, None, (stage * 2 + chunk) * NB + block)],
                                    bars + B_KIF + stage,
                                )
                        g = g + 1
                    ring_n = ring_n + 1
                    q = self.ring_read(clc_bars, a_ring, ring_n)

        # ------------------------------------------------------------------
        # MMA warp
        # ------------------------------------------------------------------
        if warp == W_MMA:
            tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_hold_ptr)
            acc_t = mma_t.make_fragment_C(mma_t.partition_shape_C((128, 128)))
            acc_s = mma_s.make_fragment_C(mma_s.partition_shape_C((128, 16)))
            acc_q = mma_q.make_fragment_C(mma_q.partition_shape_C((128, 16)))

            fK = mma_t.make_fragment_A(sK_a)
            fQ = mma_t.make_fragment_B(sQ_b)
            fKI = mma_s.make_fragment_A(sKI_a)
            fQI = mma_s.make_fragment_B(sQI_b)
            fKIT = mma_q.make_fragment_A(sKI_mn)
            fDq = mma_q.make_fragment_B(sD_mn)

            g = Int32(0)
            jj = Int32(0)
            hp = Int32(0)
            pg = Int32(0)
            pjj = Int32(0)
            pf = Int32(0)
            pl = Int32(0)
            # Only the nonlocal slot count is needed here; it is read one
            # query ahead so a query boundary never stalls the MMA issue on
            # a metadata round trip (slot 0 is this CTA's own query).
            ring_n = Int32(0)
            q = self.ring_read(clc_bars, a_ring, ring_n)
            lnx_next = mMeta[q, 3]
            for _query_iter in cutlass.range(CLC_CTA_QUERIES, unroll=1):
                if q >= 0:
                    lnx = lnx_next
                    qn = self.ring_read(clc_bars, a_ring, ring_n + 1)
                    if qn >= 0:
                        lnx_next = mMeta[qn, 3]
                    n = (lnx + NB - 1) // NB
                    if n > 0:
                        jb = jj & 1
                        cute.arch.mbarrier_wait(bars + B_QIF + jb, (jj >> 1) & 1)
                        for i in cutlass.range(n, unroll=1):
                            b = g & 1
                            if g >= 2:
                                cute.arch.mbarrier_wait(bars + B_TE + b, ((g >> 1) - 1) & 1)
                            tc_fence_after()
                            tT = cute.make_tensor(tmem_ptr + T_T + b * 128, acc_t.layout)
                            for c in cutlass.range_constexpr(4):
                                if i == 0:
                                    cute.arch.mbarrier_wait(bars + B_QF + c, jj & 1)
                                kseq = 4 * g + c
                                ks = kseq % 5
                                cute.arch.mbarrier_wait(bars + B_KF + ks, (kseq // 5) & 1)
                                for kk in cutlass.range_constexpr(4):
                                    mt = mma_t1 if (c != 0 or kk != 0) else mma_t
                                    cute.gemm(
                                        mt,
                                        tT,
                                        fK[(None, None, kk, ks)],
                                        fQ[(None, None, kk, c)],
                                        tT,
                                    )
                                with cute.arch.elect_one():
                                    tcgen05.commit(bars + B_KE + ks)
                                if i == n - 1:
                                    with cute.arch.elect_one():
                                        tcgen05.commit(bars + B_QE + c)
                            cute.arch.mbarrier_wait(bars + B_KIF + b, (g >> 1) & 1)
                            tS = cute.make_tensor(tmem_ptr + T_S + b * 16, acc_s.layout)
                            for c in cutlass.range_constexpr(2):
                                for kk in cutlass.range_constexpr(4):
                                    ms = mma_s1 if (c != 0 or kk != 0) else mma_s
                                    cute.gemm(
                                        ms,
                                        tS,
                                        fKI[(None, None, kk, b * 2 + c)],
                                        fQI[(None, None, kk, jb * 2 + c)],
                                        tS,
                                    )
                            with cute.arch.elect_one():
                                tcgen05.commit(bars + B_TF + b)
                            if hp != 0:
                                self.grads(
                                    mma_q,
                                    mma_q1,
                                    tmem_ptr,
                                    acc_q,
                                    fKIT,
                                    fDq,
                                    bars,
                                    pg,
                                    pjj,
                                    pf,
                                    pl,
                                )
                            hp = Int32(1)
                            pg = g
                            pjj = jj
                            pf = Int32(0)
                            if i == 0:
                                pf = Int32(1)
                            pl = Int32(0)
                            if i == n - 1:
                                pl = Int32(1)
                            g = g + 1
                        jj = jj + 1
                    q = qn
                    ring_n = ring_n + 1
            if hp != 0:
                self.grads(
                    mma_q, mma_q1, tmem_ptr, acc_q, fKIT, fDq, bars, pg, pjj, pf, pl
                )

        # ------------------------------------------------------------------
        # softmax warps: one key per thread, 64 teacher / 8 student heads per warp
        # ------------------------------------------------------------------
        if warp >= W_SM0 and warp < W_EP0:
            half = (warp - W_SM0) // 4
            qd = warp % 4
            m = qd * 32 + lane
            tl = tmem_base + ((qd * 32) << 16)
            c2 = sm_scale_i * Float32(LOG2E)
            stid = tidx - W_SM0 * 32
            mrow = a_sD + m * 32 + ((half ^ ((m >> 2) & 1)) << 4)
            dl_base = mDelta.iterator.toint() + half * 16
            g = Int32(0)
            # this thread's LSE (teacher head stid or student head stid - 128)
            # is loaded one query ahead, keeping the global round trip off the
            # query boundary (slot 0 is this CTA's own query)
            ring_n = Int32(0)
            q = self.ring_read(clc_bars, a_ring, ring_n)
            lse_next = Float32(0.0)
            if stid < HQ:
                lse_next = mLse[q, stid]
            elif stid < HQ + HI:
                lse_next = mLsei[q, stid - HQ]
            for _query_iter in cutlass.range(CLC_CTA_QUERIES, unroll=1):
                if q >= 0:
                    kb, kvlen, vis, ln, lnx = self.qmeta_cached(q, mMeta)
                    n = (lnx + NB - 1) // NB
                    if n > 0:
                        cute.arch.barrier(barrier_id=1, number_of_threads=256)
                        if stid < HQ:
                            sts_f32(a_lse2 + stid * 4, lse_next * Float32(-LOG2E))
                        elif stid < HQ + HI:
                            sts_f32(
                                a_lsei2 + (stid - HQ) * 4,
                                lse_next * Float32(-LOG2E),
                            )
                        cute.arch.barrier(barrier_id=1, number_of_threads=256)
                    qn = self.ring_read(clc_bars, a_ring, ring_n + 1)
                    if qn >= 0:
                        if stid < HQ:
                            lse_next = mLse[qn, stid]
                        elif stid < HQ + HI:
                            lse_next = mLsei[qn, stid - HQ]
                    if n > 0:
                        for i in cutlass.range(n, unroll=1):
                            b = g & 1
                            s = i * NB + (m >> 4)
                            _row, nv = self.blkinfo(mTopk, q, s, kb, kvlen, vis, ln)
                            okr = (m & 15) < nv
                            cute.arch.mbarrier_wait(bars + B_TF + b, (g >> 1) & 1)
                            tc_fence_after()
                            ta = tmem_ld(tl + (T_T + b * 128 + 64 * half), 32)
                            tb = tmem_ld(tl + (T_T + b * 128 + 64 * half + 32), 32)
                            sv = tmem_ld(tl + (T_S + b * 16 + 8 * half), 8)
                            tmem_wait_ld()
                            tc_fence_before()
                            cute.arch.sync_warp()
                            if lane == 0:
                                cute.arch.mbarrier_arrive(bars + B_TE + b)
                            tv = list(ta) + list(tb)
                            la = a_lse2 + (64 * half) * 4
                            li = a_lsei2 + (8 * half) * 4
                            i0 = lds_v4(li)
                            i1 = lds_v4(li + 16)
                            iv = list(i0) + list(i1)
                            dv = []
                            for h in cutlass.range_constexpr(8):
                                l0 = lds_v4(la + (8 * h) * 4)
                                l1 = lds_v4(la + (8 * h + 4) * 4)
                                pt = exp_sum8(
                                    tv[8 * h : 8 * h + 8],
                                    list(l0) + list(l1),
                                    sm_scale * Float32(LOG2E),
                                )
                                d = ex2(sv[h] * c2 + iv[h]) - pt * Float32(0.125)
                                if not okr:
                                    d = Float32(0.0)
                                dv.append(d)
                            w0 = cvt_bf16x2(dv[0], dv[1])
                            w1 = cvt_bf16x2(dv[2], dv[3])
                            w2 = cvt_bf16x2(dv[4], dv[5])
                            w3 = cvt_bf16x2(dv[6], dv[7])
                            if g >= 2:
                                cute.arch.mbarrier_wait(bars + B_DE + b, ((g >> 1) - 1) & 1)
                            sts_v4(mrow + b * 4096, w0, w1, w2, w3)
                            stg_v4(
                                dl_base
                                + (Int64(q) * (CAP * BLK) + i * (NB * BLK) + m) * 32,
                                w0,
                                w1,
                                w2,
                                w3,
                            )
                            fence_proxy_async_smem()
                            cute.arch.sync_warp()
                            if lane == 0:
                                cute.arch.mbarrier_arrive(bars + B_DF + b)
                            g = g + 1
                    q = qn
                    ring_n = ring_n + 1

        # ------------------------------------------------------------------
        # epilogue warps: dQI store (lane = dim)
        # ------------------------------------------------------------------
        if warp >= W_EP0:
            qd = warp % 4
            dm = qd * 32 + lane
            tl = tmem_base + ((qd * 32) << 16)
            dqi_base = mDQI.iterator.toint()
            g = Int32(0)
            jj = Int32(0)
            ring_n = Int32(0)
            q = self.ring_read(clc_bars, a_ring, ring_n)
            for _query_iter in cutlass.range(CLC_CTA_QUERIES, unroll=1):
                if q >= 0:
                    kb, kvlen, vis, ln, lnx = self.qmeta_cached(q, mMeta)
                    n = (lnx + NB - 1) // NB
                    ga = dqi_base + (Int64(q) * (HI * DI) + dm) * 4
                    if n > 0:
                        jb = jj & 1
                        cute.arch.mbarrier_wait(bars + B_DQF + jb, (jj >> 1) & 1)
                        tc_fence_after()
                        qa = tmem_ld(tl + (T_DQ + 16 * jb), 16)
                        tmem_wait_ld()
                        tc_fence_before()
                        cute.arch.sync_warp()
                        if lane == 0:
                            cute.arch.mbarrier_arrive(bars + B_DQE + jb)
                        for h in cutlass.range_constexpr(HI):
                            stg_f32(ga + h * (DI * 4), qa[h] * scale_out)
                        jj = jj + 1
                    else:
                        for h in cutlass.range_constexpr(HI):
                            mDQI[q * HI + h, dm] = Float32(0.0)
                    ring_n = ring_n + 1
                    q = self.ring_read(clc_bars, a_ring, ring_n)

        cute.arch.barrier()
        if warp == W_MMA:
            tc_fence_after()
            tmem_ptr2 = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_hold_ptr)
            cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.dealloc_tmem(tmem_ptr2, 512)

    @cute.jit
    def grads(self, mma_q, mma_q1, tmem_ptr, acc_q, fKIT, fDq, bars, pg, pjj, pf, pl):
        b = pg & 1
        jb = pjj & 1
        cute.arch.mbarrier_wait(bars + B_DF + b, (pg >> 1) & 1)
        if pf != 0:
            if pjj >= 2:
                cute.arch.mbarrier_wait(bars + B_DQE + jb, ((pjj >> 1) - 1) & 1)
        tc_fence_after()
        tDQ = cute.make_tensor(tmem_ptr + T_DQ + jb * 16, acc_q.layout)
        if pf != 0:
            cute.gemm(
                mma_q, tDQ, fKIT[(None, None, 0, b)], fDq[(None, None, 0, b)], tDQ
            )
        else:
            cute.gemm(
                mma_q1, tDQ, fKIT[(None, None, 0, b)], fDq[(None, None, 0, b)], tDQ
            )
        for kk in cutlass.range_constexpr(1, 8):
            cute.gemm(
                mma_q1, tDQ, fKIT[(None, None, kk, b)], fDq[(None, None, kk, b)], tDQ
            )
        with cute.arch.elect_one():
            tcgen05.commit(bars + B_DE + b)
            tcgen05.commit(bars + B_KIE + b)
        if pl != 0:
            with cute.arch.elect_one():
                tcgen05.commit(bars + B_QIE + jb)
                tcgen05.commit(bars + B_DQF + jb)

    @cute.jit
    def tma_tile(self, atom, gblk, sblk, bar):
        ts, tg = cpasync.tma_partition(
            atom,
            0,
            cute.make_layout(1),
            cute.group_modes(sblk, 0, 2),
            cute.group_modes(gblk, 0, 2),
        )
        cute.copy(atom, tg, ts, tma_bar_ptr=bar)


def atom_add_g(addr, v):
    return _inline_ptx(
        "atom.global.add.u32 {$w0}, [{$r0}], {$r1};",
        write_only_types=[Int32],
        read_only_args=[addr, v],
    )


def red_add_g(addr, v):
    _inline_ptx("red.global.add.u32 [{$r0}], {$r1};", read_only_args=[addr, v])


def ldg_i32(addr):
    return _inline_ptx(
        "ld.global.b32 {$w0}, [{$r0}];", write_only_types=[Int32], read_only_args=[addr]
    )


def stg_i32(addr, v):
    _inline_ptx("st.global.b32 [{$r0}], {$r1};", read_only_args=[addr, v])


def sts_i32_(addr, v):
    _inline_ptx("st.shared.b32 [{$r0}], {$r1};", read_only_args=[addr, v])


def lds_i32_(addr):
    return _inline_ptx(
        "ld.shared.b32 {$w0}, [{$r0}];", write_only_types=[Int32], read_only_args=[addr]
    )



def mma16816(c, a, b0, b1):
    return _inline_ptx(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{{$w0}, {$w1}, {$w2}, {$w3}}, {{$r0}, {$r1}, {$r2}, {$r3}}, {{$r4}, {$r5}}, "
        "{{$r6}, {$r7}, {$r8}, {$r9}};",
        write_only_types=[Float32] * 4,
        read_only_args=[a[0], a[1], a[2], a[3], b0, b1, c[0], c[1], c[2], c[3]],
    )


def ldg_v2_i32(addr):
    return _inline_ptx(
        "ld.global.v2.b32 {{$w0}, {$w1}}, [{$r0}];",
        write_only_types=[Int32] * 2,
        read_only_args=[addr],
    )


def stg_v2_i32(addr, a, b):
    _inline_ptx(
        "st.global.v2.b32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[addr, a, b]
    )


def red_v2_f32(addr, a, b):
    _inline_ptx(
        "red.global.add.v2.f32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[addr, a, b]
    )


class SparseKlCsrScanSm100:
    """Exclusive scan of the per-row selection counts into CSR offsets and fill
    cursors.  Per-task grid: one CTA per SCAN_CHUNK rows.  A CTA's base offset is
    the sum of the per-chunk counts the main kernel accumulated next to the row
    counts, so no CTA reads anything produced by another CTA of this launch."""

    @cute.jit
    def __call__(
        self,
        mScratch: cute.Tensor,  # (K+SCAN_SUB*sub_stride,) i32: row | chunk counts
        mOff: cute.Tensor,  # (K+1,) i32 CSR offsets
        mCur: cute.Tensor,  # (K+1,) i32 CSR fill cursors
        stream: cuda.CUstream,
    ):
        @cute.struct
        class ScanSmem:
            red: cute.struct.Align[cute.struct.MemRange[Int32, 2 * (SCAN_T // 32)], 16]

        self.smem_t = ScanSmem
        nk = mOff.shape[0] - 1
        nblk = cutlass.max((nk + SCAN_CHUNK - 1) // SCAN_CHUNK, Int32(1))
        self.kernel(mScratch, mOff, mCur).launch(
            grid=(nblk, 1, 1), block=[SCAN_T, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(self, mScratch: cute.Tensor, mOff: cute.Tensor, mCur: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        gsz, _, _ = cute.arch.grid_dim()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        nk = mOff.shape[0] - 1
        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(self.smem_t)
        a_red = st.red.data_ptr().toint()
        a_cnt = mScratch.iterator.toint()
        a_csum = a_cnt + Int64(nk) * 4
        sub_stride = scan_sub_stride((nk + SCAN_CHUNK - 1) // SCAN_CHUNK)
        a_off = mOff.iterator.toint()
        a_cur = mCur.iterator.toint()
        # SCAN_V consecutive rows per thread
        r0 = bid * SCAN_CHUNK + tidx * SCAN_V
        cv = []
        for j in cutlass.range_constexpr(SCAN_V):
            c = Int32(0)
            if r0 + j < nk:
                c = ldg_i32(a_cnt + Int64(r0 + j) * 4)
            cv.append(c)
        # selections in all earlier chunks: SCAN_SUB partial counts per chunk;
        # each warp sums SUBS_PER_WARP sub-arrays (independent loads), its
        # lanes reading consecutive chunks (coalesced)
        subs_per_warp = SCAN_SUB // (SCAN_T // 32)
        sub_base = a_csum + Int64(warp * subs_per_warp * sub_stride) * 4
        pre = Int32(0)
        for i in cutlass.range(lane, bid, 32, unroll=2):
            for k in cutlass.range_constexpr(subs_per_warp):
                pre = pre + ldg_i32(sub_base + (Int64(k * sub_stride) + Int64(i)) * 4)
        loc = cv[0]
        for j in cutlass.range_constexpr(1, SCAN_V):
            loc = loc + cv[j]
        incl = loc
        for d in cutlass.range_constexpr(5):
            o = cute.arch.shuffle_sync_up(incl, 1 << d, mask_and_clamp=0)
            if lane >= (1 << d):
                incl = incl + o
        for d in cutlass.range_constexpr(5):
            pre = pre + cute.arch.shuffle_sync_bfly(pre, 1 << d)
        if lane == 31:
            sts_i32_(a_red + warp * 4, incl)
        if lane == 0:
            sts_i32_(a_red + (SCAN_T // 32 + warp) * 4, pre)
        cute.arch.barrier()
        base = Int32(0)
        woff = Int32(0)
        tot = Int32(0)
        for w in cutlass.range_constexpr(SCAN_T // 32):
            wt = lds_i32_(a_red + w * 4)
            base = base + lds_i32_(a_red + (SCAN_T // 32 + w) * 4)
            if warp > w:
                woff = woff + wt
            tot = tot + wt
        run_ = base + woff + incl - loc
        for j in cutlass.range_constexpr(SCAN_V):
            if r0 + j < nk:
                stg_i32(a_off + Int64(r0 + j) * 4, run_)
                stg_i32(a_cur + Int64(r0 + j) * 4, run_)
            run_ = run_ + cv[j]
        if bid == gsz - 1:
            if tidx == 0:
                stg_i32(a_off + Int64(nk) * 4, base + tot)


FILL_Q = 8  # queries per CTA (one warp per query)


class SparseKlCsrFillSm100(SparseKlTwoStageSm100):
    """CSR fill: every nonlocal (query, slot) selection goes to its key-block
    row offset plus the rank its count returned in the main kernel (no fill
    atomics, so hot sink rows do not serialize here). Per-task grid of
    FILL_Q queries per CTA, one warp per query."""

    @cute.jit
    def __call__(
        self,
        mTopk: cute.Tensor,  # (Q, 128) i32
        mMeta: cute.Tensor,  # (Q, 4) i32 metadata rows
        mOff: cute.Tensor,  # (K+1,) i32 CSR offsets
        mRank: cute.Tensor,  # (Q*128,) i32 rank of each selection within its row
        # (2*Q*128,) i32 CSR entries grouped by key block: (selection, row)
        # pairs, one 8 B store per entry
        mList: cute.Tensor,
        stream: cuda.CUstream,
    ):
        nq = mMeta.shape[0]
        self.fill_kernel(mTopk, mMeta, mOff, mRank, mList).launch(
            grid=((nq + FILL_Q - 1) // FILL_Q, 1, 1),
            block=[FILL_Q * 32, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def fill_kernel(
        self,
        mTopk: cute.Tensor,
        mMeta: cute.Tensor,
        mOff: cute.Tensor,
        mRank: cute.Tensor,
        mList: cute.Tensor,
    ):
        bid, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        q = bid * FILL_Q + warp
        if q < mMeta.shape[0]:
            a_off = mOff.iterator.toint()
            a_rank = mRank.iterator.toint()
            a_list = mList.iterator.toint()
            kb, kvlen, vis, ln, lnx = self.qmeta_cached(q, mMeta)
            # same selection test and row as the count; all loads of the
            # lane's slots are issued before any store
            rows = []
            valid = []
            for ss in cutlass.range_constexpr(CAP // 32):
                row0, nv = self.blkinfo(mTopk, q, lane + ss * 32, kb, kvlen, vis, ln)
                rows.append(row0)
                valid.append(nv)
            positions = []
            for ss in cutlass.range_constexpr(CAP // 32):
                p = Int32(0)
                if valid[ss] > 0:
                    p = ldg_i32(a_off + Int64(rows[ss]) * 4) + ldg_i32(
                        a_rank + (Int64(q) * CAP + lane + ss * 32) * 4
                    )
                positions.append(p)
            for ss in cutlass.range_constexpr(CAP // 32):
                if valid[ss] > 0:
                    stg_v2_i32(
                        a_list + Int64(positions[ss]) * 8,
                        q * CAP + lane + ss * 32,
                        rows[ss],
                    )


DKI_S = 3  # cp.async stages per warp
DKI_STAGE = 4096 + 512  # QI fragments + delta block
# Reduce tasks: one warp per CTA, one task per DKI_UNIT entries of the host
# bound Q * 128. The actual selection count S is split evenly over the tasks
# (task t owns [t * S / T, (t + 1) * S / T), read in 32-entry metadata
# windows). A running warp takes over the tasks of not-yet-launched CTAs
# through CLC try_cancel and keeps its cp.async stream running across task
# boundaries.
DKI_UNIT = 128
DKI_RESIDENT = 15  # one-warp CTAs per SM (shared memory bound), <= 136 regs


def cp_async16(dst, src):
    _inline_ptx(
        "cp.async.cg.shared.global [{$r0}], [{$r1}], 16;", read_only_args=[dst, src]
    )


def cp_commit():
    _inline_ptx("cp.async.commit_group;")


def lds_v4_i32(addr):
    return _inline_ptx(
        "ld.shared.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Int32] * 4,
        read_only_args=[addr],
    )


class SparseKlDkiReduceSm100:
    """dKI[row0 + t, :] += delta^T(16 tok x 16 h) @ QI (16 h x 128) streamed over the
    row0-sorted selection list in equal contiguous tasks (one warp per CTA,
    tasks handed over by CLC try_cancel)."""

    def __init__(self, stages=DKI_S):
        self.S = stages

    @cute.jit
    def __call__(
        self,
        mOff: cute.Tensor,
        mList: cute.Tensor,  # (2*Q*128,) i32 (selection, row) pairs
        mDelta: cute.Tensor,
        mQIF: cute.Tensor,
        mDKI: cute.Tensor,
        grad_scale: Float32,
        stream: cuda.CUstream,
    ):
        ntask = (mList.shape[0] // 2 + DKI_UNIT - 1) // DKI_UNIT

        @cute.struct
        class DkiSmem:
            buf: cute.struct.Align[
                cute.struct.MemRange[Int32, self.S * DKI_STAGE // 4], 128
            ]
            clc_resp: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]
            clc_bar: cute.struct.Align[cute.struct.MemRange[Int64, 1], 8]

        self.smem_t = DkiSmem
        self.kernel(mOff, mList, mDelta, mQIF, mDKI, grad_scale).launch(
            grid=(ntask, 1, 1),
            block=[32, 1, 1],
            stream=stream,
            min_blocks_per_mp=DKI_RESIDENT,
        )

    @cute.jit
    def issue(self, sbase, a_qif, a_dl, ent, lane):
        q = ent >> 7
        src = a_qif + Int64(q) * 4096 + lane * 16
        for v in cutlass.range_constexpr(8):
            cp_async16(sbase + v * 512 + lane * 16, src + v * 512)
        cp_async16(sbase + 4096 + lane * 16, a_dl + Int64(ent) * 512 + lane * 16)

    @cute.jit
    def flush(self, acc, row, a_dki, nk, gq, tq, scale_out):
        ra = row + gq
        for jt in cutlass.range_constexpr(16):
            col = 8 * jt + 2 * tq
            if ra < nk:
                red_v2_f32(
                    a_dki + (Int64(ra) * DI + col) * 4,
                    acc[4 * jt] * scale_out,
                    acc[4 * jt + 1] * scale_out,
                )
            if ra + 8 < nk:
                red_v2_f32(
                    a_dki + (Int64(ra + 8) * DI + col) * 4,
                    acc[4 * jt + 2] * scale_out,
                    acc[4 * jt + 3] * scale_out,
                )
            for u in cutlass.range_constexpr(4):
                acc[4 * jt + u] = Float32(0.0)

    @cute.jit
    def task_range(self, task, selection_count, task_count):
        # task t owns entries [t * S / T, (t + 1) * S / T) of the sorted list
        begin = Int32((Int64(task) * Int64(selection_count)) // Int64(task_count))
        end = Int32((Int64(task + 1) * Int64(selection_count)) // Int64(task_count))
        return begin, end

    @cute.jit
    def window(self, a_list, begin, end, lane):
        # up to 32 (selection, row) pairs of [begin, end), one per lane
        entry = Int32(0)
        row = Int32(0)
        if begin + lane < end:
            pair = ldg_v2_i32(a_list + Int64(begin + lane) * 8)
            entry = pair[0]
            row = pair[1]
        return entry, row, cutlass.min(end - begin, Int32(32))

    @cute.kernel
    def kernel(
        self,
        mOff: cute.Tensor,
        mList: cute.Tensor,
        mDelta: cute.Tensor,
        mQIF: cute.Tensor,
        mDKI: cute.Tensor,
        grad_scale: Float32,
    ):
        bid, _, _ = cute.arch.block_idx()
        task_count, _, _ = cute.arch.grid_dim()
        lane = cute.arch.lane_idx()
        nk = mOff.shape[0] - 1
        smem = cutlass.utils.SmemAllocator()
        st = smem.allocate(self.smem_t)
        a_s = st.buf.data_ptr().toint()
        clc_bar = st.clc_bar.data_ptr()
        clc_resp = st.clc_resp.data_ptr()
        a_list = mList.iterator.toint()
        a_dl = mDelta.iterator.toint()
        a_qif = mQIF.iterator.toint()
        a_dki = mDKI.iterator.toint()
        scale_out = grad_scale
        gq = lane >> 2
        tq = lane & 3
        if lane == 0:
            cute.arch.mbarrier_init(clc_bar, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_warp()
        # request k + 1 is issued as soon as response k succeeded, so exactly
        # one request is in flight until the first failure (the CTA never
        # exits with a pending request)
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(clc_bar, 16)
            cute.arch.issue_clc_query(clc_bar, clc_resp, multicast=False)
        ntot = ldg_i32(mOff.iterator.toint() + Int64(nk) * 4)
        # metadata windows of at most 32 entries: A (being consumed) and B
        # (next); (frontier, frontier_end) is the rest of B's task
        task_begin, task_end = self.task_range(bid, ntot, task_count)
        ent_a, row_a, cnt_a = self.window(a_list, task_begin, task_end, lane)
        frontier = task_begin + cnt_a
        frontier_end = task_end
        ent_b = Int32(0)
        row_b = Int32(0)
        cnt_b = Int32(0)
        alive = Int32(1)
        responses = Int32(0)
        # the own task's first stages are in flight while the first CLC
        # response is awaited
        issued = Int32(0)
        for stage_index in cutlass.range_constexpr(self.S - 1):
            if stage_index < cnt_a:
                self.issue(
                    a_s + stage_index * DKI_STAGE,
                    a_qif,
                    a_dl,
                    cute.arch.shuffle_sync(ent_a, stage_index),
                    lane,
                )
                cp_commit()
                issued = issued + 1
        if frontier < frontier_end:
            ent_b, row_b, cnt_b = self.window(a_list, frontier, frontier_end, lane)
            frontier = frontier + cnt_b
        while alive != 0 and cnt_b == 0:
            cute.arch.mbarrier_wait(clc_bar, responses & 1)
            cta, _cy, _cz, ok = cute.arch.clc_response(clc_resp)
            ok = cute.arch.make_warp_uniform(ok)
            responses = responses + 1
            if ok != 0:
                # the generic read of this response precedes the next async
                # write into the same buffer
                fence_proxy_async_smem()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(clc_bar, 16)
                    cute.arch.issue_clc_query(clc_bar, clc_resp, multicast=False)
                task_begin, task_end = self.task_range(
                    cute.arch.make_warp_uniform(cta), ntot, task_count
                )
                ent_b, row_b, cnt_b = self.window(a_list, task_begin, task_end, lane)
                frontier = task_begin + cnt_b
                frontier_end = task_end
            else:
                alive = Int32(0)
        acc = cute.make_rmem_tensor(cute.make_layout(64), Float32)
        for k in cutlass.range_constexpr(64):
            acc[k] = Float32(0.0)
        cur_row = Int32(-1)
        # global cp.async stream counters: issued, consumed, and the stream
        # index of task A's first entry (stage = stream index % stages)
        consumed = Int32(0)
        base_a = Int32(0)
        while cnt_a > 0 or cnt_b > 0:
            for i in cutlass.range(cnt_a, unroll=1):
                # keep S - 1 entries ahead, from tasks A and B only
                for _ahead in cutlass.range_constexpr(self.S - 1):
                    rel = issued - base_a
                    if issued < consumed + self.S and rel < cnt_a + cnt_b:
                        # task B's window is only touched once A is exhausted,
                        # so its load never stalls A's entries
                        ent_pf = Int32(0)
                        if rel < cnt_a:
                            ent_pf = cute.arch.shuffle_sync(ent_a, rel)
                        else:
                            ent_pf = cute.arch.shuffle_sync(ent_b, rel - cnt_a)
                        self.issue(
                            a_s + (issued % self.S) * DKI_STAGE, a_qif, a_dl, ent_pf, lane
                        )
                        cp_commit()
                        issued = issued + 1
                row = cute.arch.shuffle_sync(row_a, i)
                if row != cur_row:
                    if cur_row >= 0:
                        self.flush(acc, cur_row, a_dki, nk, gq, tq, scale_out)
                    cur_row = row
                # groups committed after this entry's group
                pending = issued - consumed - 1
                if pending >= 2:
                    _inline_ptx("cp.async.wait_group 2;")
                elif pending == 1:
                    _inline_ptx("cp.async.wait_group 1;")
                else:
                    _inline_ptx("cp.async.wait_group 0;")
                cute.arch.sync_warp()
                sb = a_s + (consumed % self.S) * DKI_STAGE
                da = sb + 4096 + gq * 32 + tq * 4
                av = [
                    lds_i32_(da),
                    lds_i32_(da + 256),
                    lds_i32_(da + 16),
                    lds_i32_(da + 272),
                ]
                bv = []
                for v in cutlass.range_constexpr(8):
                    bv = bv + list(lds_v4_i32(sb + v * 512 + lane * 16))
                for jt in cutlass.range_constexpr(16):
                    d = mma16816(
                        [
                            acc[4 * jt],
                            acc[4 * jt + 1],
                            acc[4 * jt + 2],
                            acc[4 * jt + 3],
                        ],
                        av,
                        bv[2 * jt],
                        bv[2 * jt + 1],
                    )
                    for u in cutlass.range_constexpr(4):
                        acc[4 * jt + u] = d[u]
                # every lane has read the stage before it is refilled
                cute.arch.sync_warp()
                consumed = consumed + 1
            # B becomes the current window; the next one continues its task or
            # comes from the next non-empty task
            base_a = base_a + cnt_a
            ent_a = ent_b
            row_a = row_b
            cnt_a = cnt_b
            cnt_b = Int32(0)
            if frontier < frontier_end:
                ent_b, row_b, cnt_b = self.window(a_list, frontier, frontier_end, lane)
                frontier = frontier + cnt_b
            while alive != 0 and cnt_b == 0:
                cute.arch.mbarrier_wait(clc_bar, responses & 1)
                cta, _cy, _cz, ok = cute.arch.clc_response(clc_resp)
                ok = cute.arch.make_warp_uniform(ok)
                responses = responses + 1
                if ok != 0:
                    fence_proxy_async_smem()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(clc_bar, 16)
                        cute.arch.issue_clc_query(clc_bar, clc_resp, multicast=False)
                    task_begin, task_end = self.task_range(
                        cute.arch.make_warp_uniform(cta), ntot, task_count
                    )
                    ent_b, row_b, cnt_b = self.window(
                        a_list, task_begin, task_end, lane
                    )
                    frontier = task_begin + cnt_b
                    frontier_end = task_end
                else:
                    alive = Int32(0)
        if cur_row >= 0:
            self.flush(acc, cur_row, a_dki, nk, gq, tq, scale_out)
        _inline_ptx("cp.async.wait_group 0;")


def ld_qi_four_dims(a0, a1):
    return _inline_ptx(
        "{ .reg .b32 a, b, c, d;"
        " ld.global.nc.v2.b32 {a, b}, [{$r0}];"
        " ld.global.nc.v2.b32 {c, d}, [{$r1}];"
        " prmt.b32 {$w0}, a, c, 0x5410;"
        " prmt.b32 {$w1}, a, c, 0x7632;"
        " prmt.b32 {$w2}, b, d, 0x5410;"
        " prmt.b32 {$w3}, b, d, 0x7632; }",
        write_only_types=[Int32] * 4, read_only_args=[a0, a1])


def prefetch_line_l2(addr):
    _inline_ptx("prefetch.global.L2 [{$r0}];", read_only_args=[addr])
