"""Compact KL probabilities, delta, dQI and CSR counting on SM100/SM103.

One CTA per query task (grid = queries of the tile); a running CTA takes up
to CLC_CTA_QUERIES queries through CLC try_cancel (notes/clc_pattern.md,
MEASURED LESSONS). Per-query metadata comes from a separate per-query kernel
launched just before; the loader warp (all lanes) publishes query ids one
query ahead through write-once CTA-local publication slots.
Either two CSR warps or one CSR warp plus a dQI warp count CSR rows per query
with warp-local register pairing. The CSR scan, fill and everything else that needs
grid-wide order are separate launches.
"""

"""Compact-center sparse KL backward and grouped center-gradient reduction."""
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
    asm = re.sub("\\{\\$w(\\d+)\\}", lambda m: "$" + m.group(1), asm)
    asm = re.sub(
        "\\{\\$r(\\d+)\\}", lambda m: "$" + str(len(outputs) + int(m.group(1))), asm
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
            (
                typ(llvm.extractvalue(typ.mlir_type, result, [i], loc=loc, ip=ip))
                for i, typ in enumerate(write_only_types)
            )
        )


_inline_ptx = getattr(cute.arch, "inline_ptx", _llvm_inline_ptx)
HQ, HI, DQ, DI = (128, 16, 256, 128)
BLK = 16
CAP = 128
NB = 8
LOG2E = 1.4426950408889634
CH = 128 * 64
NTHREADS = 512
R_SM = 184
R_OTHER = 72
W_LOAD = 0
W_MMA = 1
W_COPY0 = 2
W_DQI = 3
W_SM0 = 4
W_EP0 = 12
# Barrier slots, packed (the pipeline uses 44; unused slots were removed to
# make room for the CLC scheduler in the 227 KB SMEM budget).
B_KIF = 0  # 3
B_KIE = 3  # 3
B_QIF = 6
B_QIE = 7
B_TF = 8  # 2
B_TE = 10  # 2
B_DF = 12  # 2
B_DE = 14  # 2
B_DQF = 16  # 2
B_DQE = 18  # 2
B_QF = 20  # 4
B_QE = 24  # 4
B_KF = 28  # 8
B_KE = 36  # 8
# Full query grids supply independent tasks. CLC only cancels pending CTAs;
# finite write-once publication slots need no consumer arrival or slot reuse.
# With the warp-local CSR map, 89 slots fit the same 2048-byte prelude.
CLC_DEPTH = 1
CLC_CTA_QUERIES = 88
CLC_RING = CLC_CTA_QUERIES + 1
B_CLC = 44
NBARS = B_CLC + CLC_DEPTH + CLC_RING
META_THREADS = 256  # query metadata kernel: one thread per query
T_T = 0
T_S = 256
T_DQ = 416


def _regs(n):
    return ", ".join(("{$w" + str(i) + "}" for i in range(n)))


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


def tmem_ld_16x256b(taddr):
    return _inline_ptx(
        "tcgen05.ld.sync.aligned.16x256b.x1.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Float32] * 4,
        read_only_args=[taddr],
    )


def lds_v2(addr):
    return _inline_ptx(
        "ld.shared.v2.f32 {{$w0}, {$w1}}, [{$r0}];",
        write_only_types=[Float32] * 2,
        read_only_args=[addr],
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


def ldg_v4_i32(addr):
    return _inline_ptx(
        "ld.global.nc.v4.b32 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Int32] * 4,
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
        "{ .reg .b64 pa, pb, pc; .reg .f32 cc; mov.b32 cc, {$r4}; mov.b64 pa, {{$r0}, {$r1}}; mov.b64 pb, {cc, cc}; mov.b64 pc, {{$r2}, {$r3}}; fma.rn.f32x2 pa, pa, pb, pc; mov.b64 {{$w0}, {$w1}}, pa; }",
        write_only_types=[Float32] * 2,
        read_only_args=[a0, a1, c0, c1, scale],
    )


def add2(a0, a1, b0, b1):
    return _inline_ptx(
        "{ .reg .b64 pa, pb; mov.b64 pa, {{$r0}, {$r1}}; mov.b64 pb, {{$r2}, {$r3}}; add.rn.f32x2 pa, pa, pb; mov.b64 {{$w0}, {$w1}}, pa; }",
        write_only_types=[Float32] * 2,
        read_only_args=[a0, a1, b0, b1],
    )


def add_delta_pair(left_values, right_values):
    if hasattr(cute.arch, "add_packed_f32x2"):
        return cute.arch.add_packed_f32x2(left_values, right_values)
    return add2(left_values[0], left_values[1], right_values[0], right_values[1])


def sub_delta_pair(left_values, right_values):
    if hasattr(cute.arch, "sub_packed_f32x2"):
        return cute.arch.sub_packed_f32x2(left_values, right_values)
    return (left_values[0] - right_values[0], left_values[1] - right_values[1])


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


def unpack_bf16x2(packed):
    return _inline_ptx(
        "{ .reg .b16 low, high; mov.b32 {low, high}, {$r0}; cvt.f32.bf16 {$w0}, low; cvt.f32.bf16 {$w1}, high; }",
        write_only_types=[Float32, Float32],
        read_only_args=[packed],
    )


class SparseKlCompactPrepareSm100:
    def __init__(self, *, ignore_local_block: bool, dedicated_dqi=False):
        self.ignore_local_block = ignore_local_block
        self.dedicated_dqi = dedicated_dqi

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mLse: cute.Tensor,
        mQI: cute.Tensor,
        mKI: cute.Tensor,
        mLsei: cute.Tensor,
        mTopk: cute.Tensor,
        mTopkLen: cute.Tensor,
        mCuQ: cute.Tensor,
        mCuKV: cute.Tensor,
        mFrag: Optional[cute.Tensor],
        mCuKI: cute.Tensor,
        mMeta: cute.Tensor,
        mDQI: cute.Tensor,
        mDelta: cute.Tensor,
        mQIF: cute.Tensor,
        mScratch: cute.Tensor,
        mOff: cute.Tensor,
        mPair: cute.Tensor,
        mRank: cute.Tensor,
        mDKI: cute.Tensor,
        sm_scale: Float32,
        sm_scale_i: Float32,
        grad_scale: Float32,
        query_base: Int32,
        clear_dki: Int32,
        center_begin: Int32,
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
            bf16, bf16, K_, K_, Float32, one, (64, 16)
        )
        mma_q = sm100_utils.make_trivial_tiled_mma(
            bf16, bf16, MN_, MN_, Float32, one, (128, 32)
        )
        mma_t1 = sm100_utils.make_trivial_tiled_mma(
            bf16, bf16, K_, K_, Float32, one, (128, 128)
        )
        mma_s1 = sm100_utils.make_trivial_tiled_mma(
            bf16, bf16, K_, K_, Float32, one, (64, 16)
        )
        mma_q1 = sm100_utils.make_trivial_tiled_mma(
            bf16, bf16, MN_, MN_, Float32, one, (128, 32)
        )
        lay_kA = sm100_utils.make_smem_layout_a(mma_t, (128, 128, 64), bf16, 8)
        lay_qB = sm100_utils.make_smem_layout_b(mma_t, (128, 128, 64), bf16, 4)
        lay_kiA = sm100_utils.make_smem_layout_a(mma_s, (64, 16, 64), bf16, 4)
        lay_qiB = sm100_utils.make_smem_layout_b(mma_s, (64, 16, 64), bf16, 2)
        lay_kiT = sm100_utils.make_smem_layout_a(mma_q, (128, 32, 32), bf16, 3)
        lay_dQ = sm100_utils.make_smem_layout_b(mma_q, (128, 32, 32), bf16, 2)
        lay_tq = sm100_utils.make_smem_layout(K_, (128, 64), bf16, 4)
        lay_tk = sm100_utils.make_smem_layout(K_, (16, 64), bf16, 8 * NB)
        lay_kiS = cute.make_composed_layout(
            lay_kiA.inner,
            0,
            cute.make_layout(
                (((8, 8), 16), 1, 4, 6), stride=(((64, 256), 1), 0, 16, 2048)
            ),
        )
        lay_tqi = sm100_utils.make_smem_layout(K_, (16, 64), bf16, 2)
        lay128 = cute.select(lay_tq, mode=[0, 1])
        lay16 = cute.select(lay_tk, mode=[0, 1])
        g2s = cpasync.CopyBulkTensorTileG2SOp()
        tma_q, tq_q = cpasync.make_tiled_tma_atom(g2s, mQ, lay128, (128, 64))
        tma_k, tq_k = cpasync.make_tiled_tma_atom(g2s, mK, lay16, (16, 64))
        tma_qi, tq_qi = cpasync.make_tiled_tma_atom(g2s, mQI, lay16, (16, 64))

        @cute.struct
        class SharedStorage:
            bars: cute.struct.MemRange[Int64, NBARS]
            tmem_hold: cute.struct.MemRange[Int32, 4]
            lse2: cute.struct.Align[cute.struct.MemRange[Float32, HQ], 16]
            lsei2: cute.struct.Align[cute.struct.MemRange[Float32, HI], 16]
            # CLC scheduler state (its barriers are bars[B_CLC:NBARS])
            clc_resp: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]
            ring_q: cute.struct.Align[cute.struct.MemRange[Int32, CLC_RING], 16]
            sQ: cute.struct.Align[cute.struct.MemRange[BFloat16, 4 * CH], 1024]
            sK: cute.struct.Align[cute.struct.MemRange[BFloat16, 8 * CH], 1024]
            sQI: cute.struct.Align[cute.struct.MemRange[BFloat16, 2 * 16 * 64], 1024]
            sD: cute.struct.Align[cute.struct.MemRange[BFloat16, 2 * 64 * 16], 1024]
            sKIc: cute.struct.Align[
                cute.struct.MemRange[BFloat16, 3 * 32 * DI + 512], 1024
            ]

        self.shared_storage = SharedStorage
        nq = mLse.shape[0]
        # Query metadata rows (one thread per tile-local query) precede the
        # main kernel, so the scheduler only publishes query ids on its
        # critical path.
        # the metadata launch also zeroes the CSR row counts of this tile
        self.meta_kernel(
            mCuQ, mCuKV, mFrag, mCuKI, mTopk, mTopkLen, mMeta, query_base, mScratch
        ).launch(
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
            lay_kiS,
            lay_qiB,
            lay_kiT,
            lay_dQ,
            lay_tq,
            lay_tk,
            lay_tqi,
            tma_q,
            tq_q,
            tma_k,
            tq_k,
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
            mCuKI,
            mMeta,
            mQI,
            mKI,
            mDQI,
            mDelta,
            mQIF,
            mScratch,
            mOff,
            mPair,
            mRank,
            mDKI,
            sm_scale,
            sm_scale_i,
            grad_scale,
            query_base,
            clear_dki,
            center_begin,
        ).launch(grid=(nq, 1, 1), block=[NTHREADS, 1, 1], stream=stream)

    @cute.jit
    def qmeta(
        self,
        q,
        mCuQ: cute.Tensor,
        mCuKV: cute.Tensor,
        mFrag: Optional[cute.Tensor],
        mCuKI: cute.Tensor,
        mTopk: cute.Tensor,
        mTopkLen: cute.Tensor,
        query_base: Int32,
    ):
        global_q = q + query_base
        nf = mCuQ.shape[0] - 1
        lo = Int32(0)
        hi = Int32(nf)
        while hi - lo > 1:
            mid = lo + hi >> 1
            if mCuQ[mid] <= global_q:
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
        vis = kvlen - (qe - qb) + (global_q - qb) + 1
        ln = mTopkLen[q]
        ln = cutlass.max(cutlass.min(ln, Int32(CAP)), Int32(0))
        lnx = ln
        if cutlass.const_expr(self.ignore_local_block):
            if ln > 0:
                if mTopk[q, ln - 1] == (vis - 1) // BLK:
                    lnx = ln - 1
        return (kb, kvlen, vis, ln, lnx, mCuKI[root])

    @cute.kernel
    def meta_kernel(
        self,
        mCuQ: cute.Tensor,
        mCuKV: cute.Tensor,
        mFrag: Optional[cute.Tensor],
        mCuKI: cute.Tensor,
        mTopk: cute.Tensor,
        mTopkLen: cute.Tensor,
        mMeta: cute.Tensor,
        query_base: Int32,
        mScratch: cute.Tensor,
    ):
        # tile-local query q; query_base is applied inside qmeta only
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gsz, _, _ = cute.arch.grid_dim()
        q = bidx * META_THREADS + tidx
        a_scratch = mScratch.iterator.toint()
        for v in cutlass.range(q, mScratch.shape[0], gsz * META_THREADS, unroll=4):
            stg_i32(a_scratch + Int64(v) * 4, Int32(0))
        if q < mMeta.shape[0]:
            mkb, _mkv, mvis, mln, mlnx, center_base = self.qmeta(
                q, mCuQ, mCuKV, mFrag, mCuKI, mTopk, mTopkLen, query_base
            )
            mMeta[q, 0] = mkb
            mMeta[q, 1] = mvis
            mMeta[q, 2] = mln
            mMeta[q, 3] = mlnx
            mMeta[q, 4] = center_base

    @cute.jit
    def ring_publish(self, clc_bars, a_ring, n, q):
        with cute.arch.elect_one():
            sts_i32_(a_ring + n * 4, q)
            cute.arch.mbarrier_arrive(clc_bars + CLC_DEPTH + n)

    @cute.jit
    def ring_read(self, clc_bars, a_ring, n):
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
        # Requests stop at k = CLC_CTA_QUERIES - 2 (slot CLC_CTA_QUERIES - 1),
        # so response CLC_CTA_QUERIES - 1 does not exist: the last loop
        # iteration publishes -1 without waiting (the reference version
        # waits here and would hang on a CTA's 128th query).
        qn = Int32(-1)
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
                        cute.arch.issue_clc_query(
                            clc_bars, clc_resp, multicast=False
                        )
        return qn

    @cute.jit
    def zero_dki_chunk(self, mDKI: cute.Tensor, q, nq, t, nthreads: cutlass.Constexpr):
        # first tile only: query task q zeroes its fixed 1/nq share of dKI
        total = mDKI.shape[0] * (DI // 4)
        chunk = (total + nq - 1) // nq
        v0 = q * chunk
        v1 = cutlass.min(total, v0 + chunk)
        a_dki = mDKI.iterator.toint()
        z = Int32(0)
        for v in cutlass.range(v0 + t, v1, nthreads, unroll=1):
            stg_v4(a_dki + Int64(v) * 16, z, z, z, z)

    @cute.jit
    def csr_count(
        self,
        mTopk: cute.Tensor,
        mMeta: cute.Tensor,
        q,
        t,
        nthreads: cutlass.Constexpr,
        a_pair,
        a_rank,
        a_cnt,
        nk,
        center_begin,
        blocks,
        firsts,
        partners,
    ):
        # Each CSR warp reads the complete slot map into four registers per
        # lane. Warp shuffles scan it in slot order, so pairing has no shared
        # table or cross-warp rendezvous and preserves the minimum-slot rule.
        per = CAP // nthreads
        lane = cute.arch.lane_idx()
        own_warp = t // 32
        kb, kvlen, vis, ln, lnx = self.qmeta_cached(q, mMeta)
        slot_blocks = cute.make_rmem_tensor(cute.make_layout(4), Int32)
        for group in cutlass.range_constexpr(4):
            slot = lane + group * 32
            row, nv = self.blkinfo(mTopk, q, slot, kb, kvlen, vis, ln)
            blk = Int32(-1)
            if nv > 0:
                blk = (row - kb) // BLK
            slot_blocks[group] = blk
        for ss in cutlass.range_constexpr(per):
            if cutlass.const_expr(nthreads == 32):
                blocks[ss] = slot_blocks[ss]
            else:
                blk = slot_blocks[2 * ss]
                if own_warp != 0:
                    blk = slot_blocks[2 * ss + 1]
                blocks[ss] = blk
            firsts[ss] = Int32(CAP)
            partners[ss] = Int32(CAP)
        for group in cutlass.range_constexpr(4):
            for source_lane in cutlass.range(32, unroll=4):
                other = cute.arch.shuffle_sync(slot_blocks[group], source_lane)
                j = group * 32 + source_lane
                for ss in cutlass.range_constexpr(per):
                    if other == blocks[ss]:
                        firsts[ss] = cutlass.min(firsts[ss], j)
                    if other == (blocks[ss] ^ 1):
                        partners[ss] = cutlass.min(partners[ss], j)
        for ss in cutlass.range_constexpr(per):
            s = t + ss * nthreads
            first = Int32(0)
            if firsts[ss] == s:
                first = Int32(1)
            firsts[ss] = first
        center_base = mMeta[q, 4]
        for ss in cutlass.range_constexpr(per):
            s = t + ss * nthreads
            blk = blocks[ss]
            first = firsts[ss]
            partner = partners[ss]
            code = Int32(0)
            if blk >= 0:
                paired = Int32(0)
                if first != 0:
                    if partner < CAP:
                        paired = Int32(1)
                if blk & 1 == 0:
                    code = s + 1
                    if paired != 0:
                        code = s + 1 | partner + 1 << 8
                elif paired == 0:
                    code = s + 1 << 8
            stg_i32(a_pair + (Int64(q) * CAP + s) * 4, code)
            # the count returns the entry's rank within its row; the fill
            # places it at the row offset plus this rank (no fill atomics)
            if code != 0:
                pair_row = center_base + (blk - (blk & 1)) * 4 - center_begin
                if pair_row >= 0 and pair_row < nk:
                    rank = atom_add_g(a_cnt + Int64(pair_row) * 16, Int32(1))
                    stg_i32(a_rank + (Int64(q) * CAP + s) * 4, rank)

    @cute.jit
    def qmeta_cached(self, q, mMeta: cute.Tensor):
        kb = mMeta[q, 0]
        vis = mMeta[q, 1]
        ln = mMeta[q, 2]
        lnx = mMeta[q, 3]
        return (kb, Int32(0), vis, ln, lnx)

    @cute.jit
    def lse_load(self, a_lse, a_lsei, q, col):
        address = a_lsei + (Int64(q) * HI + (col - HQ)) * 4
        if col < HQ:
            address = a_lse + (Int64(q) * HQ + col) * 4
        return ldg_f32(address)

    @cute.jit
    def slot_tokens(self, raw, s, vis, ln):
        nv = Int32(0)
        if s < ln:
            if raw >= 0:
                if cutlass.const_expr(self.ignore_local_block):
                    if raw < (vis - 1) // BLK:
                        nv = Int32(BLK)
                elif raw <= (vis - 1) // BLK:
                    nv = cutlass.min(Int32(BLK), vis - raw * BLK)
        return nv

    @cute.jit
    def blkinfo(self, mTopk: cute.Tensor, q, s, kb, kvlen, vis, ln):
        sc = cutlass.max(cutlass.min(s, ln - 1), Int32(0))
        raw = mTopk[q, sc]
        nv = Int32(0)
        if s < ln:
            if raw >= 0:
                if cutlass.const_expr(self.ignore_local_block):
                    if raw < (vis - 1) // BLK:
                        nv = Int32(BLK)
                elif raw <= (vis - 1) // BLK:
                    nv = cutlass.min(Int32(BLK), vis - raw * BLK)
        return (kb + cutlass.max(raw, Int32(0)) * BLK, nv)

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
        lay_kiS: cute.ComposedLayout,
        lay_qiB: cute.ComposedLayout,
        lay_kiT: cute.ComposedLayout,
        lay_dQ: cute.ComposedLayout,
        lay_tq: cute.ComposedLayout,
        lay_tk: cute.ComposedLayout,
        lay_tqi: cute.ComposedLayout,
        tma_q: cute.CopyAtom,
        tq_q: cute.Tensor,
        tma_k: cute.CopyAtom,
        tq_k: cute.Tensor,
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
        mCuKI: cute.Tensor,
        mMeta: cute.Tensor,
        mQIRaw: cute.Tensor,
        mKIRaw: cute.Tensor,
        mDQI: cute.Tensor,
        mDelta: cute.Tensor,
        mQIF: cute.Tensor,
        mScratch: cute.Tensor,
        mOff: cute.Tensor,
        mPair: cute.Tensor,
        mRank: cute.Tensor,
        mDKI: cute.Tensor,
        sm_scale: Float32,
        sm_scale_i: Float32,
        grad_scale: Float32,
        query_base: Int32,
        clear_dki: Int32,
        center_begin: Int32,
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
        sQI_t = storage.sQI.get_tensor(lay_tqi.outer, swizzle=lay_tqi.inner)
        sK_a = storage.sK.get_tensor(lay_kA.outer, swizzle=lay_kA.inner)
        sQ_b = storage.sQ.get_tensor(lay_qB.outer, swizzle=lay_qB.inner)
        sKI_a = storage.sKIc.get_tensor(lay_kiS.outer, swizzle=lay_kiS.inner)
        sQI_b = storage.sQI.get_tensor(lay_qiB.outer, swizzle=lay_qiB.inner)
        sKI_mn = storage.sKIc.get_tensor(lay_kiT.outer, swizzle=lay_kiT.inner)
        sD_mn = storage.sD.get_tensor(lay_dQ.outer, swizzle=lay_dQ.inner)
        a_lse2 = lse2.iterator.toint()
        a_lsei2 = lsei2.iterator.toint()
        a_skic = storage.sKIc.data_ptr().toint()
        a_sD = storage.sD.data_ptr().toint()
        clc_bars = bars + B_CLC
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
            cpasync.prefetch_descriptor(tma_qi)
        if warp == W_MMA:
            cute.arch.alloc_tmem(512, tmem_hold_ptr)
        if tidx == 0:
            for i in cutlass.range_constexpr(NBARS):
                cnt = 1
                if i in (B_TE, B_TE + 1, B_DF, B_DF + 1):
                    cnt = 8
                if i in (B_DQE, B_DQE + 1, B_KIF, B_KIF + 1, B_KIF + 2):
                    cnt = 4
                cute.arch.mbarrier_init(bars + i, cnt)
            cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        tmem_base = tmem_hold[0]
        scale_out = grad_scale
        # one dedicated CSR warp (+ dQI warp) or two CSR warps
        csr_threads = 32 if self.dedicated_dqi else 64
        if warp >= W_COPY0 and warp < W_COPY0 + csr_threads // 32:
            cute.arch.setmaxregister_decrease(R_OTHER)
            # CSR counting per query task. Scan and fill need grid-wide order
            # and are separate launches (kernel boundary = grid order).
            t_csr = tidx - W_COPY0 * 32
            nk = mOff.shape[0] - 1
            a_cnt = mScratch.iterator.toint()
            a_pair = mPair.iterator.toint()
            a_rank = mRank.iterator.toint()
            blocks = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            firsts = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            partners = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            ring_n = Int32(0)
            q = self.ring_read(clc_bars, a_ring, ring_n)
            for _query_iter in cutlass.range(CLC_CTA_QUERIES, unroll=1):
                if q >= 0:
                    self.csr_count(
                        mTopk,
                        mMeta,
                        q,
                        t_csr,
                        csr_threads,
                        a_pair,
                        a_rank,
                        a_cnt,
                        nk,
                        center_begin,
                        blocks,
                        firsts,
                        partners,
                    )
                    if clear_dki != 0:
                        self.zero_dki_chunk(mDKI, q, nq, t_csr, csr_threads)
                    ring_n = ring_n + 1
                    q = self.ring_read(clc_bars, a_ring, ring_n)
        if warp == W_LOAD:
            cute.arch.setmaxregister_decrease(R_OTHER)
            g = Int32(0)
            jj = Int32(0)
            a_q = mQ.iterator.toint()
            a_qi = mQIRaw.iterator.toint()
            a_lse = mLse.iterator.toint()
            a_lsei = mLsei.iterator.toint()
            a_tk = mTopk.iterator.toint() & Int64(-16)
            raw_cur = cute.make_rmem_tensor(cute.make_layout(NB), Int32)
            raw_nxt = cute.make_rmem_tensor(cute.make_layout(NB), Int32)
            raw_first = cute.make_rmem_tensor(cute.make_layout(NB), Int32)
            meta_next = cute.make_rmem_tensor(cute.make_layout(4), Int32)
            # This CTA's own (tile-local) query is published first; the
            # cancellation request for the next one runs while it is
            # processed. Query ids are tile-local (tensors are tile slices,
            # query_base is applied only in the metadata kernel).
            q = bid
            ring_n = Int32(0)
            for b in cutlass.range_constexpr(NB):
                raw_first[b] = mTopk[q, b]
                raw_nxt[b] = Int32(0)
            for k in cutlass.range_constexpr(4):
                meta_next[k] = mMeta[q, k]
            self.ring_publish(clc_bars, a_ring, ring_n, q)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(clc_bars, 16)
                cute.arch.issue_clc_query(clc_bars, clc_resp, multicast=False)
            for _query_iter in cutlass.range(CLC_CTA_QUERIES, unroll=1):
                if q >= 0:
                    kb = meta_next[0]
                    vis = meta_next[1]
                    ln = meta_next[2]
                    lnx = meta_next[3]
                    for b in cutlass.range_constexpr(NB):
                        raw_cur[b] = raw_first[b]
                    # Publish the next query one query ahead (top of the
                    # iteration, before this query's loads), so every role can
                    # look ahead across the query boundary as with q + gsz.
                    qn = self.clc_next(clc_bars, clc_resp, ring_n, Int32(0))
                    self.ring_publish(clc_bars, a_ring, ring_n + 1, qn)
                    if qn >= 0:
                        for k in cutlass.range_constexpr(4):
                            meta_next[k] = mMeta[qn, k]
                        for b in cutlass.range_constexpr(NB):
                            raw_first[b] = mTopk[qn, b]
                        if lane == 0:
                            for c in cutlass.range_constexpr(4):
                                prefetch_l2(
                                    a_q + Int64(qn) * (HQ * DQ * 2) + c * 16384, 16384
                                )
                            prefetch_l2(a_qi + Int64(qn) * (HI * DI * 2), HI * DI * 2)
                            prefetch_l2(a_lse + Int64(qn) * (HQ * 4), HQ * 4)
                            prefetch_l2(a_lsei + Int64(qn) * (HI * 4), HI * 4)
                            prefetch_l2(a_tk + Int64(qn) * (CAP * 4), CAP * 4)
                    lb = (vis - 1) // BLK
                    if cutlass.const_expr(self.ignore_local_block):
                        lb = lb - 1
                    lb = cutlass.max(lb, Int32(0))
                    n = (lnx + NB - 1) // NB
                    if n > 0:
                        for i in cutlass.range(n, unroll=1):
                            if i + 1 < n:
                                for b in cutlass.range_constexpr(NB):
                                    raw_nxt[b] = mTopk[q, (i + 1) * NB + b]
                            rows = []
                            for b in cutlass.range_constexpr(NB):
                                raw = raw_cur[b]
                                if i * NB + b >= ln:
                                    raw = Int32(0)
                                blk = cutlass.min(cutlass.max(raw, Int32(0)), lb)
                                rows.append(kb + blk * BLK)
                            ks = g & 1
                            for c in cutlass.range_constexpr(4):
                                if g >= 2:
                                    cute.arch.mbarrier_wait(
                                        bars + B_KE + ks * 4 + c, (g >> 1) - 1 & 1
                                    )
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(
                                        bars + B_KF + ks * 4 + c, CH * 2
                                    )
                                for b in cutlass.range_constexpr(NB):
                                    self.tma_tile(
                                        tma_k,
                                        cute.local_tile(
                                            cute.domain_offset((rows[b], 0), tq_k),
                                            (16, 64),
                                            (0, c),
                                        ),
                                        sK_t[None, None, (ks * 4 + c) * NB + b],
                                        bars + B_KF + ks * 4 + c,
                                    )
                            if i == 0:
                                for c in cutlass.range_constexpr(4):
                                    if jj >= 1:
                                        cute.arch.mbarrier_wait(bars + B_QE + c, jj - 1 & 1)
                                    with cute.arch.elect_one():
                                        cute.arch.mbarrier_arrive_and_expect_tx(
                                            bars + B_QF + c, CH * 2
                                        )
                                    self.tma_tile(
                                        tma_q,
                                        cute.local_tile(tq_q, (128, 64), (q, c)),
                                        sQ_t[None, None, c],
                                        bars + B_QF + c,
                                    )
                                if jj >= 1:
                                    cute.arch.mbarrier_wait(bars + B_QIE, jj - 1 & 1)
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(
                                        bars + B_QIF, 2 * 16 * 64 * 2
                                    )
                                for c in cutlass.range_constexpr(2):
                                    self.tma_tile(
                                        tma_qi,
                                        cute.local_tile(tq_qi, (16, 64), (q, c)),
                                        sQI_t[None, None, c],
                                        bars + B_QIF,
                                    )
                            for b in cutlass.range_constexpr(NB):
                                raw_cur[b] = raw_nxt[b]
                            g = g + 1
                        jj = jj + 1
                    q = qn
                    ring_n = ring_n + 1
        if cutlass.const_expr(self.dedicated_dqi):
            if warp == W_MMA:
                cute.arch.setmaxregister_decrease(R_OTHER)
                tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_hold_ptr)
                acc_t = mma_t.make_fragment_C(mma_t.partition_shape_C((128, 128)))
                acc_s = mma_s.make_fragment_C(mma_s.partition_shape_C((64, 16)))
                fK = mma_t.make_fragment_A(sK_a)
                fQ = mma_t.make_fragment_B(sQ_b)
                fKI = mma_s.make_fragment_A(sKI_a)
                fQI = mma_s.make_fragment_B(sQI_b)
                g = Int32(0)
                jj = Int32(0)
                ring_n = Int32(0)
                q = self.ring_read(clc_bars, a_ring, ring_n)
                lnx_next = mMeta[q, 3]
                for _query_iter in cutlass.range(CLC_CTA_QUERIES, unroll=1):
                    if q >= 0:
                        lnx = lnx_next
                        # look-ahead: next query (ring slot n + 1) and its tile count
                        qn = self.ring_read(clc_bars, a_ring, ring_n + 1)
                        if qn >= 0:
                            lnx_next = mMeta[qn, 3]
                        n = (lnx + NB - 1) // NB
                        if n > 0:
                            for i in cutlass.range(n, unroll=1):
                                b = g & 1
                                if g >= 2:
                                    cute.arch.mbarrier_wait(
                                        bars + B_TE + b, (g >> 1) - 1 & 1
                                    )
                                tc_fence_after()
                                tT = cute.make_tensor(
                                    tmem_ptr + T_T + b * 128, acc_t.layout
                                )
                                for c in cutlass.range_constexpr(4):
                                    if i == 0:
                                        cute.arch.mbarrier_wait(bars + B_QF + c, jj & 1)
                                    cute.arch.mbarrier_wait(
                                        bars + B_KF + b * 4 + c, g >> 1 & 1
                                    )
                                    for kk in cutlass.range_constexpr(4):
                                        mt = mma_t1 if c != 0 or kk != 0 else mma_t
                                        cute.gemm(
                                            mt,
                                            tT,
                                            fK[None, None, kk, b * 4 + c],
                                            fQ[None, None, kk, c],
                                            tT,
                                        )
                                    with cute.arch.elect_one():
                                        tcgen05.commit(bars + B_KE + b * 4 + c)
                                    if i == n - 1:
                                        with cute.arch.elect_one():
                                            tcgen05.commit(bars + B_QE + c)
                                ki_stage = g % 3
                                cute.arch.mbarrier_wait(bars + B_KIF + ki_stage, g // 3 & 1)
                                if i == 0:
                                    cute.arch.mbarrier_wait(bars + B_QIF, jj & 1)
                                tS = cute.make_tensor(tmem_ptr + T_S + b * 16, acc_s.layout)
                                for c in cutlass.range_constexpr(2):
                                    for kk in cutlass.range_constexpr(4):
                                        ms = mma_s1 if c != 0 or kk != 0 else mma_s
                                        cute.gemm(
                                            ms,
                                            tS,
                                            fKI[None, None, kk, ki_stage * 2 + c],
                                            fQI[None, None, kk, c],
                                            tS,
                                        )
                                with cute.arch.elect_one():
                                    tcgen05.commit(bars + B_TF + b)
                                if i == n - 1:
                                    with cute.arch.elect_one():
                                        tcgen05.commit(bars + B_QIE)
                                g = g + 1
                            jj = jj + 1
                        q = qn
                        ring_n = ring_n + 1
            if warp == W_DQI:
                cute.arch.setmaxregister_decrease(R_OTHER)
                tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_hold_ptr)
                acc_q = mma_q.make_fragment_C(mma_q.partition_shape_C((128, 32)))
                fKIT = mma_q.make_fragment_A(sKI_mn)
                fDq = mma_q.make_fragment_B(sD_mn)
                g = Int32(0)
                jj = Int32(0)
                ring_n = Int32(0)
                q = self.ring_read(clc_bars, a_ring, ring_n)
                lnx_next = mMeta[q, 3]
                for _query_iter in cutlass.range(CLC_CTA_QUERIES, unroll=1):
                    if q >= 0:
                        lnx = lnx_next
                        # look-ahead: next query (ring slot n + 1) and its tile count
                        qn = self.ring_read(clc_bars, a_ring, ring_n + 1)
                        if qn >= 0:
                            lnx_next = mMeta[qn, 3]
                        n = (lnx + NB - 1) // NB
                        if n > 0:
                            for i in cutlass.range(n, unroll=1):
                                first = Int32(0)
                                last = Int32(0)
                                if i == 0:
                                    first = Int32(1)
                                if i == n - 1:
                                    last = Int32(1)
                                self.grads(
                                    mma_q,
                                    mma_q1,
                                    tmem_ptr,
                                    acc_q,
                                    fKIT,
                                    fDq,
                                    bars,
                                    g,
                                    jj,
                                    first,
                                    last,
                                )
                                g = g + 1
                            jj = jj + 1
                        q = qn
                        ring_n = ring_n + 1
        elif warp == W_MMA:
            cute.arch.setmaxregister_decrease(R_OTHER)
            tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_hold_ptr)
            acc_t = mma_t.make_fragment_C(mma_t.partition_shape_C((128, 128)))
            acc_s = mma_s.make_fragment_C(mma_s.partition_shape_C((64, 16)))
            acc_q = mma_q.make_fragment_C(mma_q.partition_shape_C((128, 32)))
            fK = mma_t.make_fragment_A(sK_a)
            fQ = mma_t.make_fragment_B(sQ_b)
            fKI = mma_s.make_fragment_A(sKI_a)
            fQI = mma_s.make_fragment_B(sQI_b)
            fKIT = mma_q.make_fragment_A(sKI_mn)
            fDq = mma_q.make_fragment_B(sD_mn)
            g = Int32(0)
            jj = Int32(0)
            hp1 = Int32(0)
            pg1 = Int32(0)
            pjj1 = Int32(0)
            pf1 = Int32(0)
            pl1 = Int32(0)
            hp2 = Int32(0)
            pg2 = Int32(0)
            pjj2 = Int32(0)
            pf2 = Int32(0)
            pl2 = Int32(0)
            ring_n = Int32(0)
            q = self.ring_read(clc_bars, a_ring, ring_n)
            lnx_next = mMeta[q, 3]
            for _query_iter in cutlass.range(CLC_CTA_QUERIES, unroll=1):
                if q >= 0:
                    lnx = lnx_next
                    # look-ahead: next query (ring slot n + 1) and its tile count
                    qn = self.ring_read(clc_bars, a_ring, ring_n + 1)
                    if qn >= 0:
                        lnx_next = mMeta[qn, 3]
                    n = (lnx + NB - 1) // NB
                    if n > 0:
                        for i in cutlass.range(n, unroll=1):
                            b = g & 1
                            if g >= 2:
                                cute.arch.mbarrier_wait(bars + B_TE + b, (g >> 1) - 1 & 1)
                            tc_fence_after()
                            tT = cute.make_tensor(tmem_ptr + T_T + b * 128, acc_t.layout)
                            for c in cutlass.range_constexpr(4):
                                if i == 0:
                                    cute.arch.mbarrier_wait(bars + B_QF + c, jj & 1)
                                cute.arch.mbarrier_wait(bars + B_KF + b * 4 + c, g >> 1 & 1)
                                for kk in cutlass.range_constexpr(4):
                                    mt = mma_t1 if c != 0 or kk != 0 else mma_t
                                    cute.gemm(
                                        mt,
                                        tT,
                                        fK[None, None, kk, b * 4 + c],
                                        fQ[None, None, kk, c],
                                        tT,
                                    )
                                with cute.arch.elect_one():
                                    tcgen05.commit(bars + B_KE + b * 4 + c)
                                if i == n - 1:
                                    with cute.arch.elect_one():
                                        tcgen05.commit(bars + B_QE + c)
                            ki_stage = g % 3
                            cute.arch.mbarrier_wait(bars + B_KIF + ki_stage, g // 3 & 1)
                            if i == 0:
                                cute.arch.mbarrier_wait(bars + B_QIF, jj & 1)
                            tS = cute.make_tensor(tmem_ptr + T_S + b * 16, acc_s.layout)
                            for c in cutlass.range_constexpr(2):
                                for kk in cutlass.range_constexpr(4):
                                    ms = mma_s1 if c != 0 or kk != 0 else mma_s
                                    cute.gemm(
                                        ms,
                                        tS,
                                        fKI[None, None, kk, ki_stage * 2 + c],
                                        fQI[None, None, kk, c],
                                        tS,
                                    )
                            with cute.arch.elect_one():
                                tcgen05.commit(bars + B_TF + b)
                            if i == n - 1:
                                with cute.arch.elect_one():
                                    tcgen05.commit(bars + B_QIE)
                            if hp2 != 0:
                                self.grads(
                                    mma_q,
                                    mma_q1,
                                    tmem_ptr,
                                    acc_q,
                                    fKIT,
                                    fDq,
                                    bars,
                                    pg2,
                                    pjj2,
                                    pf2,
                                    pl2,
                                )
                            hp2 = hp1
                            pg2 = pg1
                            pjj2 = pjj1
                            pf2 = pf1
                            pl2 = pl1
                            hp1 = Int32(1)
                            pg1 = g
                            pjj1 = jj
                            pf1 = Int32(0)
                            if i == 0:
                                pf1 = Int32(1)
                            pl1 = Int32(0)
                            if i == n - 1:
                                pl1 = Int32(1)
                            g = g + 1
                        jj = jj + 1
                    q = qn
                    ring_n = ring_n + 1
            if hp2 != 0:
                self.grads(
                    mma_q, mma_q1, tmem_ptr, acc_q, fKIT, fDq, bars, pg2, pjj2, pf2, pl2
                )
            if hp1 != 0:
                self.grads(
                    mma_q, mma_q1, tmem_ptr, acc_q, fKIT, fDq, bars, pg1, pjj1, pf1, pl1
                )
        if warp >= W_SM0 and warp < W_EP0:
            cute.arch.setmaxregister_increase(R_SM)
            half = (warp - W_SM0) // 4
            qd = warp % 4
            m = qd * 32 + lane
            tl = tmem_base + (qd * 32 << 16)
            c2 = sm_scale_i * Float32(LOG2E)
            stid = tidx - W_SM0 * 32
            lse_r = cute.make_rmem_tensor(cute.make_layout(64), Float32)
            a_lse_g = mLse.iterator.toint()
            a_lsei_g = mLsei.iterator.toint()
            lse_col = cutlass.min(stid, Int32(HQ + HI - 1))
            ring_n = Int32(0)
            q = self.ring_read(clc_bars, a_ring, ring_n)
            lse_next = self.lse_load(a_lse_g, a_lsei_g, q, lse_col)
            vis_next = mMeta[q, 1]
            ln_next = mMeta[q, 2]
            lnx_next = mMeta[q, 3]
            raw_first_next = mTopk[q, m >> 4]
            g = Int32(0)
            for _query_iter in cutlass.range(CLC_CTA_QUERIES, unroll=1):
                if q >= 0:
                    lse_value = lse_next
                    vis = vis_next
                    ln = ln_next
                    lnx = lnx_next
                    raw_first = raw_first_next
                    # look-ahead loads for the next query (ring slot n + 1)
                    qn = self.ring_read(clc_bars, a_ring, ring_n + 1)
                    if qn >= 0:
                        lse_next = self.lse_load(a_lse_g, a_lsei_g, qn, lse_col)
                        vis_next = mMeta[qn, 1]
                        ln_next = mMeta[qn, 2]
                        lnx_next = mMeta[qn, 3]
                        raw_first_next = mTopk[qn, m >> 4]
                    n = (lnx + NB - 1) // NB
                    if n > 0:
                        cute.arch.barrier(barrier_id=1, number_of_threads=256)
                        if stid < HQ:
                            sts_f32(a_lse2 + stid * 4, lse_value * Float32(-LOG2E))
                        elif stid < HQ + HI:
                            sts_f32(a_lsei2 + (stid - HQ) * 4, lse_value * Float32(-LOG2E))
                        cute.arch.barrier(barrier_id=1, number_of_threads=256)
                        la = a_lse2 + 64 * half * 4
                        li = a_lsei2 + 8 * half * 4
                        for v in cutlass.range_constexpr(16):
                            lv = lds_v4(la + v * 16)
                            for k in cutlass.range_constexpr(4):
                                lse_r[4 * v + k] = lv[k]
                        normalizers = lds_v2(li + (lane & 3) * 8)
                        normalizer_low = normalizers[0]
                        normalizer_high = normalizers[1]
                        raw_next = raw_first
                        for i in cutlass.range(n, unroll=1):
                            b = g & 1
                            s = i * NB + (m >> 4)
                            raw = raw_next
                            if i + 1 < n:
                                raw_next = mTopk[q, s + NB]
                            nv = self.slot_tokens(raw, s, vis, ln)
                            okr = m & 15 < nv
                            cute.arch.mbarrier_wait(bars + B_TF + b, g >> 1 & 1)
                            tc_fence_after()
                            ta = tmem_ld(tl + (T_T + b * 128 + 64 * half), 32)
                            tb = tmem_ld(tl + (T_T + b * 128 + 64 * half + 32), 32)
                            sv = tmem_ld_16x256b(tl + (T_S + b * 16 + 8 * half))
                            tmem_wait_ld()
                            tc_fence_before()
                            cute.arch.sync_warp()
                            if lane == 0:
                                cute.arch.mbarrier_arrive(bars + B_TE + b)
                            tv = list(ta) + list(tb)
                            probability_low = ex2(sv[0] * c2 + normalizer_low)
                            probability_high = ex2(sv[1] * c2 + normalizer_high)
                            dv = []
                            for h in cutlass.range_constexpr(8):
                                pt = exp_sum8(
                                    tv[8 * h : 8 * h + 8],
                                    [lse_r[8 * h + k] for k in range(8)],
                                    sm_scale * Float32(LOG2E),
                                )
                                probability_pair = probability_low
                                if cutlass.const_expr(h % 2 != 0):
                                    probability_pair = probability_high
                                student_probability = cute.arch.shuffle_sync(
                                    probability_pair, (lane & 28) + h // 2
                                )
                                d = student_probability - pt * Float32(0.125)
                                if not okr:
                                    d = Float32(0.0)
                                dv.append(d)
                            # Accumulate the center's four FP32 token deltas before
                            # splitting into BF16 hi/lo words so opposing token
                            # deltas within a 4-token window do not cancel in BF16.
                            bit0 = lane & 1
                            bit1 = lane >> 1 & 1
                            send0 = dv[4] if bit0 == 0 else dv[0]
                            send1 = dv[5] if bit0 == 0 else dv[1]
                            send2 = dv[6] if bit0 == 0 else dv[2]
                            send3 = dv[7] if bit0 == 0 else dv[3]
                            keep0 = dv[0] if bit0 == 0 else dv[4]
                            keep1 = dv[1] if bit0 == 0 else dv[5]
                            keep2 = dv[2] if bit0 == 0 else dv[6]
                            keep3 = dv[3] if bit0 == 0 else dv[7]
                            recv0 = cute.arch.shuffle_sync_bfly(send0, 1)
                            recv1 = cute.arch.shuffle_sync_bfly(send1, 1)
                            recv2 = cute.arch.shuffle_sync_bfly(send2, 1)
                            recv3 = cute.arch.shuffle_sync_bfly(send3, 1)
                            s0, s1 = add_delta_pair((keep0, keep1), (recv0, recv1))
                            s2, s3 = add_delta_pair((keep2, keep3), (recv2, recv3))
                            send_c = s2 if bit1 == 0 else s0
                            send_d = s3 if bit1 == 0 else s1
                            keep_c = s0 if bit1 == 0 else s2
                            keep_d = s1 if bit1 == 0 else s3
                            recv_c = cute.arch.shuffle_sync_bfly(send_c, 2)
                            recv_d = cute.arch.shuffle_sync_bfly(send_d, 2)
                            t0, t1 = add_delta_pair((keep_c, keep_d), (recv_c, recv_d))
                            high_word = cvt_bf16x2(t0, t1)
                            h0, h1 = unpack_bf16x2(high_word)
                            l0, l1 = sub_delta_pair((t0, t1), (h0, h1))
                            low_word = cvt_bf16x2(l0, l1)
                            piece = bit0 * 8 + bit1 * 4
                            center = m >> 2
                            if g >= 2:
                                cute.arch.mbarrier_wait(bars + B_DE + b, (g >> 1) - 1 & 1)
                            smem_row = a_sD + b * 2048 + center * 64 + piece
                            chunk_swizzle = center >> 1 & 3
                            sts_i32_(smem_row + ((half ^ chunk_swizzle) << 4), high_word)
                            sts_i32_(smem_row + ((2 + half ^ chunk_swizzle) << 4), low_word)
                            fence_proxy_async_smem()
                            cute.arch.sync_warp()
                            if lane == 0:
                                cute.arch.mbarrier_arrive(bars + B_DF + b)
                            center_in_block = center & 3
                            center_address = (
                                mDelta.iterator.toint()
                                + (Int64(q) * CAP + s) * 256
                                + center_in_block * 64
                                + piece
                                + (half ^ center_in_block >> 1) * 16
                            )
                            stg_i32(center_address, high_word)
                            stg_i32(center_address + 32, low_word)
                            g = g + 1
                    q = qn
                    ring_n = ring_n + 1
        if warp >= W_EP0:
            cute.arch.setmaxregister_decrease(R_OTHER)
            qd = warp % 4
            dm = qd * 32 + lane
            tl = tmem_base + (qd * 32 << 16)
            dqi_base = mDQI.iterator.toint()
            piece_index = lane & 7
            center_index = lane >> 3
            first_block = warp - W_EP0
            ki_values = cute.make_rmem_tensor(cute.make_layout(16), Int32)
            a_ki = mKIRaw.iterator.toint()
            center_count = mKIRaw.shape[0]
            g = Int32(0)
            jj = Int32(0)
            pending_a = Int32(0)
            query_a = Int32(0)
            stage_a = Int32(0)
            ready_a = Int32(0)
            pending_b = Int32(0)
            query_b = Int32(0)
            stage_b = Int32(0)
            ready_b = Int32(0)
            ring_n = Int32(0)
            q = self.ring_read(clc_bars, a_ring, ring_n)
            for _query_iter in cutlass.range(CLC_CTA_QUERIES, unroll=1):
                if q >= 0:
                    kb, kvlen, vis, ln, lnx = self.qmeta_cached(q, mMeta)
                    n = (lnx + NB - 1) // NB
                    if n > 0:
                        lb = (vis - 1) // BLK
                        if cutlass.const_expr(self.ignore_local_block):
                            lb = lb - 1
                        lb = cutlass.max(lb, Int32(0))
                        center_base = mMeta[q, 4]
                        self.ki_load(
                            ki_values,
                            mTopk,
                            q,
                            Int32(0),
                            ln,
                            lb,
                            center_base,
                            first_block,
                            center_index,
                            piece_index,
                            a_ki,
                            center_count,
                        )
                        for i in cutlass.range(n, unroll=1):
                            st = g % 3
                            if g >= 3:
                                cute.arch.mbarrier_wait(bars + B_KIE + st, g // 3 - 1 & 1)
                            for block_half in cutlass.range_constexpr(2):
                                compact_center = (
                                    first_block + 4 * block_half
                                ) * 4 + center_index
                                for dimension_chunk in cutlass.range_constexpr(2):
                                    destination = (
                                        a_skic
                                        + (st * 2 + dimension_chunk) * 4096
                                        + compact_center * 128
                                        + (piece_index ^ compact_center & 7) * 16
                                    )
                                    sts_v4(
                                        destination,
                                        ki_values[(block_half * 2 + dimension_chunk) * 4],
                                        ki_values[
                                            (block_half * 2 + dimension_chunk) * 4 + 1
                                        ],
                                        ki_values[
                                            (block_half * 2 + dimension_chunk) * 4 + 2
                                        ],
                                        ki_values[
                                            (block_half * 2 + dimension_chunk) * 4 + 3
                                        ],
                                    )
                            fence_proxy_async_smem()
                            cute.arch.sync_warp()
                            if lane == 0:
                                cute.arch.mbarrier_arrive(bars + B_KIF + st)
                            stored_tile = g
                            g = g + 1
                            if i + 1 < n:
                                self.ki_load(
                                    ki_values,
                                    mTopk,
                                    q,
                                    i + 1,
                                    ln,
                                    lb,
                                    center_base,
                                    first_block,
                                    center_index,
                                    piece_index,
                                    a_ki,
                                    center_count,
                                )
                            if pending_a != 0:
                                if stored_tile >= ready_a:
                                    self.dqi_store(
                                        bars,
                                        tl,
                                        dqi_base,
                                        dm,
                                        lane,
                                        query_a,
                                        stage_a,
                                        scale_out,
                                    )
                                    pending_a = pending_b
                                    query_a = query_b
                                    stage_a = stage_b
                                    ready_a = ready_b
                                    pending_b = Int32(0)
                        if pending_a != 0:
                            pending_b = Int32(1)
                            query_b = q
                            stage_b = jj
                            ready_b = g + 1
                        else:
                            pending_a = Int32(1)
                            query_a = q
                            stage_a = jj
                            ready_a = g + 1
                        jj = jj + 1
                    else:
                        for h in cutlass.range_constexpr(HI):
                            mDQI[q * HI + h, dm] = Float32(0.0)
                    ring_n = ring_n + 1
                    q = self.ring_read(clc_bars, a_ring, ring_n)
            if pending_a != 0:
                self.dqi_store(
                    bars, tl, dqi_base, dm, lane, query_a, stage_a, scale_out
                )
            if pending_b != 0:
                self.dqi_store(
                    bars, tl, dqi_base, dm, lane, query_b, stage_b, scale_out
                )
        cute.arch.barrier()
        if warp == W_MMA:
            tc_fence_after()
            tmem_ptr2 = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_hold_ptr)
            cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.dealloc_tmem(tmem_ptr2, 512)

    @cute.jit
    def ki_load(
        self,
        ki_values,
        mTopk,
        q,
        i,
        ln,
        lb,
        center_base,
        first_block,
        center_index,
        piece_index,
        a_ki,
        center_count,
    ):
        for block_half in cutlass.range_constexpr(2):
            sc = cutlass.min(i * NB + first_block + 4 * block_half, ln - 1)
            blk = cutlass.min(cutlass.max(mTopk[q, sc], Int32(0)), lb)
            center = cutlass.min(center_base + blk * 4 + center_index, center_count - 1)
            address = a_ki + Int64(center) * (DI * 2) + piece_index * 16
            for dimension_chunk in cutlass.range_constexpr(2):
                values = ldg_v4_i32(address + dimension_chunk * 128)
                for value_index in cutlass.range_constexpr(4):
                    ki_values[(block_half * 2 + dimension_chunk) * 4 + value_index] = (
                        values[value_index]
                    )

    @cute.jit
    def dqi_store(self, bars, tl, dqi_base, dm, lane, q, jj, scale_out):
        jb = jj & 1
        cute.arch.mbarrier_wait(bars + B_DQF + jb, jj >> 1 & 1)
        tc_fence_after()
        ga = dqi_base + (Int64(q) * (HI * DI) + dm) * 4
        for head_half in cutlass.range_constexpr(2):
            qa = tmem_ld(tl + (T_DQ + 32 * jb + 8 * head_half), 8)
            qb = tmem_ld(tl + (T_DQ + 32 * jb + 16 + 8 * head_half), 8)
            tmem_wait_ld()
            if cutlass.const_expr(head_half == 1):
                tc_fence_before()
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(bars + B_DQE + jb)
            for h in cutlass.range_constexpr(8):
                stg_f32(
                    ga + (8 * head_half + h) * (DI * 4), (qa[h] + qb[h]) * scale_out
                )

    @cute.jit
    def grads(self, mma_q, mma_q1, tmem_ptr, acc_q, fKIT, fDq, bars, pg, pjj, pf, pl):
        b = pg & 1
        jb = pjj & 1
        cute.arch.mbarrier_wait(bars + B_DF + b, pg >> 1 & 1)
        if pf != 0:
            if pjj >= 2:
                cute.arch.mbarrier_wait(bars + B_DQE + jb, (pjj >> 1) - 1 & 1)
        tc_fence_after()
        ki_stage = pg % 3
        tDQ = cute.make_tensor(tmem_ptr + T_DQ + jb * 32, acc_q.layout)
        if pf != 0:
            cute.gemm(
                mma_q, tDQ, fKIT[None, None, 0, ki_stage], fDq[None, None, 0, b], tDQ
            )
        else:
            cute.gemm(
                mma_q1, tDQ, fKIT[None, None, 0, ki_stage], fDq[None, None, 0, b], tDQ
            )
        cute.gemm(
            mma_q1, tDQ, fKIT[None, None, 1, ki_stage], fDq[None, None, 1, b], tDQ
        )
        with cute.arch.elect_one():
            tcgen05.commit(bars + B_DE + b)
            tcgen05.commit(bars + B_KIE + ki_stage)
        if pl != 0:
            with cute.arch.elect_one():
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


def ldg_f32(addr):
    return _inline_ptx(
        "ld.global.nc.f32 {$w0}, [{$r0}];",
        write_only_types=[Float32],
        read_only_args=[addr],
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
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{$w0}, {$w1}, {$w2}, {$w3}}, {{$r0}, {$r1}, {$r2}, {$r3}}, {{$r4}, {$r5}}, {{$r6}, {$r7}, {$r8}, {$r9}};",
        write_only_types=[Float32] * 4,
        read_only_args=[a[0], a[1], a[2], a[3], b0, b1, c[0], c[1], c[2], c[3]],
    )


def red_v2_f32(addr, a, b):
    _inline_ptx(
        "red.global.add.v2.f32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[addr, a, b]
    )


DKI_WARPS = 16
DKI_S = 3
DKI_STAGE = 4096 + 512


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


DKI_STAGE = 4096 + 512


def ldmatrix_a_trans(addr):
    return _inline_ptx(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{$w0}, {$w1}, {$w2}, {$w3}}, [{$r0}];",
        write_only_types=[Int32] * 4,
        read_only_args=[Int32(addr)],
    )


class CompactDeltaLoaderSm100:
    def __init__(self, warps=DKI_WARPS, stages=DKI_S):
        self.warps = warps
        self.stages = stages

    @cute.jit
    def flush(self, acc, row, a_dki, nc, gq, tq, scale_out):
        # accumulator (dim, n): n = 2 * center + part, so c0 + c1 / c2 + c3 are
        # center tq at dims gq / gq + 8; pair neighbouring dims across lane ^ 4
        center_row = row + tq
        for row_tile in cutlass.range_constexpr(8):
            value_low = acc[4 * row_tile] + acc[4 * row_tile + 1]
            value_high = acc[4 * row_tile + 2] + acc[4 * row_tile + 3]
            send = value_low
            if (gq & 1) == 0:
                send = value_high
            received = cute.arch.shuffle_sync_bfly(send, 4)
            if center_row < nc:
                if (gq & 1) == 0:
                    red_v2_f32(
                        a_dki + (Int64(center_row) * DI + 16 * row_tile + gq) * 4,
                        value_low * scale_out,
                        received * scale_out,
                    )
                else:
                    red_v2_f32(
                        a_dki + (Int64(center_row) * DI + 16 * row_tile + gq + 7) * 4,
                        received * scale_out,
                        value_high * scale_out,
                    )
            for component in cutlass.range_constexpr(4):
                acc[4 * row_tile + component] = Float32(0.0)

    @cute.jit
    def issue(self, sbase, a_qif, a_dl, ent, code, lane):
        query_index = ent >> 7
        source = a_qif + Int64(query_index) * 4096
        for vector_index in cutlass.range_constexpr(8):
            offset = vector_index * 512 + lane * 16
            swizzled_offset = offset ^ (offset >> 8 & 7) << 4
            cp_async16(sbase + swizzled_offset, source + offset)
        slot = (code & 255) - 1
        if lane >= 16:
            slot = (code >> 8 & 255) - 1
        if slot >= 0:
            cp_async16(
                sbase + 4096 + lane * 16,
                a_dl + (Int64(ent) + slot) * 256 + (lane & 15) * 16,
            )
