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
# One CTA per query task; a running CTA keeps its pipelines warm by taking over
# not-yet-launched query CTAs through cluster launch control (CLC).  For each query the 128 teacher
# heads form the N=128 operand of the teacher MMA against that query's own
# gathered 128-key tiles (8 TopK blocks), so no union / cross-query waste.
#   T^T[key, head]    = K_sel  @ Q^T      (M=128 keys, N=128 heads, K=256)
#   S^T[key, head]    = KI_sel @ QI^T     (M=128 keys, N=16 heads,  K=128)
#   delta[center, h]  = bf16_hi_lo(sum_4(p_student - mean_8(p_teacher)))  (CUDA cores)
# Stage two groups delta and QI contributions by key block and computes dKI.
#   dQI^T[dim, h]  += KI^T @ delta      (M=128 dims, N=16 heads,  K=128 keys)

HQ, HI, DQ, DI = 128, 16, 256, 128
BLK = 16
CAP = 128
NB = 8  # blocks per 128-key tile
LOG2E = 1.4426950408889634
CH = 128 * 128  # bf16 elements per 32 KB teacher chunk

NTHREADS = 512
R_SM = 128  # 32 streamed teacher logits plus the query's LSE bank
R_OTHER = 128  # whole first warpgroup, including the two dKI consumers
R_EP = 128  # 128*R_OTHER + 256*R_SM + 128*R_EP == 65536
W_LOAD = 0
W_MMA = 1
W_COPY0 = 2  # dKI zeroing warps 2..3 (grid-wide, before any flush)
W_SM0 = 4  # softmax warps 4..11
W_EP0 = 12  # KI staging / dKI flush / dQI store epilogue warps 12..15

# barriers
B_KF = 40  # 8: two K stages x four 16 KB chunks
B_KE = 48  # 8
B_KIF = 8  # 3: KI tile stages
B_KIE = 11  # 3
B_QF = 32  # 4: per 16 KB Q chunk
B_QE = 36  # 4
B_QIF = 14  # 1: single QI buffer
B_QIE = 16  # 1
B_TF = 18  # 2
B_TE = 20  # 2
B_DF = 22  # 2
B_DE = 24  # 2
B_DQF = 28  # 2
B_DQE = 30  # 2
B_DKF = 0  # 2: dKI accumulator full (MMA -> epilogue)
B_DKE = 2  # 2: dKI accumulator drained (epilogue -> MMA)
B_ZERO = 4  # 1: grid-wide dKI zeroing complete (warps 2..3 -> epilogue)
B_DKI_E = 26  # 2: mma.sync dKI consumer has read the delta buffer
NBARS = 56
# CLC scheduler: the full per-query launch grid supplies independent tasks.
# The loader cancels pending query CTAs and publishes their ids in write-once
# CTA-local slots. Each slot has one full barrier; consumers only wait/read,
# so publication never waits for consumer arrivals or reuses a barrier phase.
# After the finite cancellation cap, untouched query CTAs launch normally.
CLC_CTA_QUERIES = 64
CLC_RING = CLC_CTA_QUERIES + 1
RING_BARS = CLC_RING  # one publication barrier per write-once query slot
META_THREADS = 256  # query metadata kernel: one thread per query

# TMEM columns
T_T = 0  # 2 x 128
T_S = 256  # 2 x 32 (lo-dim heads | hi-dim heads)
T_DK = 320  # 2 x 32 (dKI^T: dims x the tile's 32 centers)
T_DQ = 416  # 2 x 32 (hi heads | lo heads)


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


def tmem_ld_16x256b(taddr):
    # lane t of the warp receives TMEM lane (t >> 2) (r0, r1) and lane
    # (t >> 2) + 8 (r2, r3), columns 2 * (t & 3) and 2 * (t & 3) + 1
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


def stg_cs_v4(addr, a, b, c, d):
    # Partial gradients are written once and read once by the combine: stream
    # them (evict-first) so they do not displace K/KI/Q lines in L2.
    _inline_ptx(
        "st.global.cs.v4.b32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[addr, a, b, c, d],
    )


def stg_cs_f32(addr, v):
    _inline_ptx("st.global.cs.f32 [{$r0}], {$r1};", read_only_args=[addr, v])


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


def add_delta_pair(left_values, right_values):
    if hasattr(cute.arch, "add_packed_f32x2"):
        return cute.arch.add_packed_f32x2(left_values, right_values)
    return add2(left_values[0], left_values[1], right_values[0], right_values[1])


def sub_delta_pair(left_values, right_values):
    if hasattr(cute.arch, "sub_packed_f32x2"):
        return cute.arch.sub_packed_f32x2(left_values, right_values)
    return left_values[0] - right_values[0], left_values[1] - right_values[1]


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
        "{ .reg .b16 low, high; mov.b32 {low, high}, {$r0};"
        " cvt.f32.bf16 {$w0}, low; cvt.f32.bf16 {$w1}, high; }",
        write_only_types=[Float32, Float32],
        read_only_args=[packed],
    )


class SparseKlCompactFusedSm100:
    def __init__(self, *, ignore_local_block: bool, deterministic: bool = False):
        self.ignore_local_block = ignore_local_block
        self.deterministic = deterministic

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
        mCuKI: cute.Tensor,
        mMeta: cute.Tensor,  # (Q, 4) cached kb/vis/ln/nonlocal-ln
        mDQI: cute.Tensor,  # (Q*16, 128) f32
        mDKI: cute.Tensor,  # (K, 128) f32 output, zeroed before launch
        query_begin: Int32,
        query_end: Int32,
        sm_scale: Float32,
        sm_scale_i: Float32,
        grad_scale: Float32,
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
            bf16, bf16, K_, K_, Float32, one, (64, 32)
        )
        mma_q = sm100_utils.make_trivial_tiled_mma(
            bf16, bf16, MN_, MN_, Float32, one, (128, 32)
        )
        # accumulate-enabled twins (ACCUMULATE is never mutated inside dynamic control flow)
        mma_t1 = sm100_utils.make_trivial_tiled_mma(
            bf16, bf16, K_, K_, Float32, one, (128, 128)
        )
        mma_s1 = sm100_utils.make_trivial_tiled_mma(
            bf16, bf16, K_, K_, Float32, one, (64, 32)
        )
        mma_q1 = sm100_utils.make_trivial_tiled_mma(
            bf16, bf16, MN_, MN_, Float32, one, (128, 32)
        )
        # dKI^T[dim, center] = sum_(part, h) QI^T[dim, h] part[center, h]
        # (M = 128 dims, N = 32 centers, K = 32: k-step 0 = hi, 1 = lo heads)
        mma_k = sm100_utils.make_trivial_tiled_mma(
            bf16, bf16, MN_, K_, Float32, one, (128, 32)
        )
        mma_k1 = sm100_utils.make_trivial_tiled_mma(
            bf16, bf16, MN_, K_, Float32, one, (128, 32)
        )

        lay_kA = sm100_utils.make_smem_layout_a(mma_t, (128, 128, 128), bf16, 4)
        lay_qB = sm100_utils.make_smem_layout_b(mma_t, (128, 128, 128), bf16, 2)
        lay_kiA = sm100_utils.make_smem_layout_a(mma_s, (64, 32, 64), bf16, 4)
        # Student B (N = 32, K = 64): rows 0..15 are the QI heads' dimensions
        # 0..63 and rows 16..31 their dimensions 64..127, i.e. the two 2 KB
        # TMA chunks of sQI read as one 32-row SW128 K-major operand.
        lay_qiB = sm100_utils.make_smem_layout_b(mma_s, (64, 32, 64), bf16, 1)
        # dQI^T[dim, (part, h)] = sum_center KI^T[dim, c] part[c, h]: A = the
        # tile's 32 unique KI centers (read once), B = one 64 B row per center
        # holding the 16 hi heads then the 16 lo heads (N = 32, SW64); the
        # epilogue adds the hi and lo columns
        lay_kiT = sm100_utils.make_smem_layout_a(mma_q, (128, 32, 32), bf16, 3)
        # Each KI stage owns8192B of data and a512B private guard. Keep the
        # swizzle attached to the entire1024-aligned allocation, so stage1's
        # 512B offset is included in the absolute SW128 pointer phase.
        # Each 8 KB KI stage interleaves the two 64-dimension chunks per group
        # of eight centers: center c, chunk h at (c >> 3) * 2 KB + h * 1 KB +
        # (c & 7) * 128 B. As the MN-major dQI A operand the dimension blocks
        # are 1 KB apart and the 8-center K groups 2 KB apart.
        lay_kiT = cute.make_composed_layout(
            lay_kiT.inner,
            0,
            cute.make_layout(
                (((64, 2), (8, 2)), 1, 2, 3),
                stride=(((1, 512), (64, 1024)), 0, 2048, 4096),
            ),
        )
        lay_dQ = sm100_utils.make_smem_layout_b(mma_q, (128, 32, 32), bf16, 2)
        # dKI operands are views of buffers that already exist:
        # A = the query's QI as MN-major (M = dims, K = heads); the helper's
        # (((64, 2), 16)) : (((1, 1024), 64)) SW128 layout is exactly the
        # two 16 x 64 K-major TMA chunks of sQI (rows 128 B, chunks 2 KB).
        # B = the delta buffer as K-major (N = centers, K = (part, head)):
        # ((32, 16), 1, 2, 2) : ((32, 1), 0, 16, 1024) SW64 is the same 64 B
        # center rows the dQI MMA reads as its MN-major B operand.
        lay_qiT = sm100_utils.make_smem_layout_a(mma_k, (128, 32, 16), bf16, 1)
        lay_dK = sm100_utils.make_smem_layout_b(mma_k, (128, 32, 32), bf16, 2)

        lay_tq = sm100_utils.make_smem_layout(K_, (128, 128), bf16, 2)
        lay_tk = sm100_utils.make_smem_layout(K_, (16, 128), bf16, 4 * NB)
        # A teacher MMA chunk is128 rows x128 BF16 dimensions.  Its
        # canonical SW128 layout stores all128 rows of the first K64
        # plane before the second plane.  Gathered16-row blocks must
        # preserve that plane stride rather than packing their halves.
        # The nested stage is(block_in_tile, chunk_and_K_stage).
        # TMA partitions each strided16x128 view into two16x64 copies.
        lay_tk = cute.make_composed_layout(
            lay_tk.inner,
            0,
            cute.make_layout(
                (16, (64, 2), (NB, 4)),
                stride=(64, (1, 8192), (1024, 16384)),
            ),
        )
        # student A operand (M = 64, K = 64) read straight from the compact
        # 32-center tile: rows 16 * qd + j (j < 8) are centers 8 * qd + j,
        # dimensions 0..63, and rows 16 * qd + 8 + j the same centers'
        # dimensions 64..127 (eight-row groups 1 KB apart). The M = 64
        # datapath places them in TMEM lanes 32 * qd + j and 32 * qd + 8 + j,
        # so each softmax quadrant reads both partial logits of its own eight
        # centers; with N = 32 (B rows = lo-dim | hi-dim QI heads) the lo
        # partials are columns 0..15 of lanes 0..7 and the hi partials columns
        # 16..31 of lanes 8..15.
        lay_kiS = cute.make_composed_layout(
            lay_kiA.inner,
            0,
            cute.make_layout(
                (((8, 8), 16), 1, 4, 3),
                stride=(((64, 512), 1), 0, 16, 4096),
            ),
        )
        lay_tqi = sm100_utils.make_smem_layout(K_, (16, 64), bf16, 2)
        lay128 = cute.select(lay_tq, mode=[0, 1])
        lay16 = cute.select(lay_tk, mode=[0, 1])

        g2s = cpasync.CopyBulkTensorTileG2SOp()
        tma_q, tq_q = cpasync.make_tiled_tma_atom(g2s, mQ, lay128, (128, 128))
        tma_k, tq_k = cpasync.make_tiled_tma_atom(g2s, mK, lay16, (16, 128))
        tma_qi, tq_qi = cpasync.make_tiled_tma_atom(
            g2s, mQI, cute.select(lay_tqi, mode=[0, 1]), (16, 64)
        )

        @cute.struct
        class SharedStorage:
            bars: cute.struct.MemRange[Int64, NBARS]
            lse2: cute.struct.Align[cute.struct.MemRange[Float32, HQ], 16]
            lsei2: cute.struct.Align[cute.struct.MemRange[Float32, HI], 16]
            sQ: cute.struct.Align[cute.struct.MemRange[BFloat16, 2 * CH], 1024]
            sK: cute.struct.Align[cute.struct.MemRange[BFloat16, 4 * CH], 1024]
            sQI: cute.struct.Align[cute.struct.MemRange[BFloat16, 2 * 16 * 64], 1024]
            sD: cute.struct.Align[cute.struct.MemRange[BFloat16, 2 * 64 * 16], 1024]
            # Three KI stages: 32 centers x 128 dims, chunk-interleaved.
            sKIc: cute.struct.Align[cute.struct.MemRange[BFloat16, 3 * 4096], 1024]
            # CLC scheduler state, after the operand buffers (no realignment)
            clc_resp: cute.struct.Align[cute.struct.MemRange[Int32, 4], 16]
            clc_full: cute.struct.Align[cute.struct.MemRange[Int64, 1], 8]
            ring_bars: cute.struct.Align[
                cute.struct.MemRange[Int64, RING_BARS], 8
            ]
            ring_q: cute.struct.MemRange[Int32, CLC_RING]

        self.shared_storage = SharedStorage

        # Query metadata rows (one thread per query) precede the main kernel,
        # so the scheduler only publishes query ids on its critical path. In
        # the atomic (non-deterministic) mode the same launch zeroes dKI.
        meta_grid = cute.ceil_div(query_end - query_begin, META_THREADS)
        if cutlass.const_expr(not self.deterministic):
            meta_grid = cutlass.max(
                meta_grid, cute.ceil_div(mDKI.shape[0] * (DI // 4), META_THREADS * 4)
            )
        self.meta_kernel(
            mCuQ,
            mCuKV,
            mFrag,
            mCuKI,
            mTopk,
            mTopkLen,
            mMeta,
            mDKI,
            query_begin,
            query_end,
        ).launch(
            grid=(meta_grid, 1, 1),
            block=[META_THREADS, 1, 1],
            stream=stream,
        )
        # one CTA per query task; CLC hands pending tasks to running CTAs
        grid = query_end - query_begin
        self.kernel(
            mma_t,
            mma_s,
            mma_q,
            mma_t1,
            mma_s1,
            mma_q1,
            mma_k,
            mma_k1,
            lay_kA,
            lay_qB,
            lay_kiS,
            lay_qiB,
            lay_kiT,
            lay_dQ,
            lay_qiT,
            lay_dK,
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
            mDKI,
            query_begin,
            query_end,
            sm_scale,
            sm_scale_i,
            grad_scale,
        ).launch(
            grid=(grid, 1, 1),
            block=[NTHREADS, 1, 1],
            stream=stream,
            cooperative=False,
        )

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
        return kb, kvlen, vis, ln, lnx, mCuKI[root]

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
        mCuKI: cute.Tensor,
        mTopk: cute.Tensor,
        mTopkLen: cute.Tensor,
        mMeta: cute.Tensor,
        mDKI: cute.Tensor,
        query_begin: Int32,
        query_end: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gsz, _, _ = cute.arch.grid_dim()
        if cutlass.const_expr(not self.deterministic):
            # dKI (16 B vectors) is zeroed before the main kernel's flushes
            a_dki = mDKI.iterator.toint()
            z = Int32(0)
            for v in cutlass.range(
                bidx * META_THREADS + tidx,
                mDKI.shape[0] * (DI // 4),
                gsz * META_THREADS,
                unroll=4,
            ):
                stg_v4(a_dki + Int64(v) * 16, z, z, z, z)
        q = query_begin + bidx * META_THREADS + tidx
        if q < query_end:
            mkb, _mkv, mvis, mln, mlnx, center_base = self.qmeta(
                q, mCuQ, mCuKV, mFrag, mCuKI, mTopk, mTopkLen
            )
            mMeta[q - query_begin, 0] = mkb
            mMeta[q - query_begin, 1] = mvis
            mMeta[q - query_begin, 2] = mln
            mMeta[q - query_begin, 3] = mlnx
            mMeta[q - query_begin, 4] = center_base

    @cute.jit
    def ring_publish(self, ring_bars, a_ring, n, q):
        # Each query id and its publication barrier are written once by
        # this CTA.  A release arrival makes the slot visible to all roles;
        # no consumer-to-producer handshake or barrier reuse is needed.
        with cute.arch.elect_one():
            sts_i32_(a_ring + n * 4, q)
            cute.arch.mbarrier_arrive(ring_bars + n)

    @cute.jit
    def ring_read(self, ring_bars, a_ring, n):
        cute.arch.mbarrier_wait(ring_bars + n, 0)
        q = lds_i32_(a_ring + n * 4)
        return cute.arch.make_warp_uniform(q)

    @cute.jit
    def clc_next(self, clc_bars, clc_resp, k, qb):
        # Loader warp (all lanes): wait for cancellation response k. On
        # success the cancelled query CTA's query is ours and, below the
        # per-CTA cap, request k + 1 is issued by one elected lane (no request
        # follows an observed failure). Every lane decodes the same response;
        # the values are marked warp-uniform so TMA coordinates and the loop
        # control derived from them stay in uniform registers.
        qn = Int32(-1)
        # request k fills ring slot k + 1; none is issued at the cap
        if k + 1 < CLC_CTA_QUERIES:
            cute.arch.mbarrier_wait(clc_bars, k & 1)
            cta, _cy, _cz, ok = cute.arch.clc_response(clc_resp)
            ok = cute.arch.make_warp_uniform(ok)
            if ok != 0:
                qn = cute.arch.make_warp_uniform(cta + qb)
                if k + 2 < CLC_CTA_QUERIES:
                    # the generic read of this response precedes the next
                    # async write into the same buffer
                    fence_proxy_async_smem()
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(clc_bars, 16)
                        cute.arch.issue_clc_query(
                            clc_bars, clc_resp, multicast=False
                        )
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
        mma_k: cute.TiledMma,
        mma_k1: cute.TiledMma,
        lay_kA: cute.ComposedLayout,
        lay_qB: cute.ComposedLayout,
        lay_kiS: cute.ComposedLayout,
        lay_qiB: cute.ComposedLayout,
        lay_kiT: cute.ComposedLayout,
        lay_dQ: cute.ComposedLayout,
        lay_qiT: cute.ComposedLayout,
        lay_dK: cute.ComposedLayout,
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
        mDKI: cute.Tensor,
        query_begin: Int32,
        query_end: Int32,
        sm_scale: Float32,
        sm_scale_i: Float32,
        grad_scale: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        bid = bid + query_begin
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        bars = storage.bars.data_ptr()
        # Barrier slot7 is never used by any pipeline handoff. Reserve its
        # eight bytes for the TMEM allocation word (only four bytes written).
        # Removing the unused cred field and separate tmem_hold field shrinks
        # the prelude from1056B to1024B, saving1024B of alignment padding.
        tmem_hold_ptr = cute.recast_ptr(bars + 7, dtype=Int32)
        tmem_hold = cute.make_tensor(tmem_hold_ptr, cute.make_layout(1))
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
        sQI_k = storage.sQI.get_tensor(lay_qiT.outer, swizzle=lay_qiT.inner)
        sD_k = storage.sD.get_tensor(lay_dK.outer, swizzle=lay_dK.inner)

        a_lse2 = lse2.iterator.toint()
        a_lsei2 = lsei2.iterator.toint()
        a_skic = storage.sKIc.data_ptr().toint()
        a_sD = storage.sD.data_ptr().toint()
        clc_bars = storage.clc_full.data_ptr()
        ring_bars = storage.ring_bars.data_ptr()
        clc_resp = storage.clc_resp.data_ptr()
        a_ring = storage.ring_q.data_ptr().toint()

        mma_t.set(tcgen05.Field.ACCUMULATE, False)
        mma_s.set(tcgen05.Field.ACCUMULATE, False)
        mma_q.set(tcgen05.Field.ACCUMULATE, False)
        mma_t1.set(tcgen05.Field.ACCUMULATE, True)
        mma_s1.set(tcgen05.Field.ACCUMULATE, True)
        mma_q1.set(tcgen05.Field.ACCUMULATE, True)
        mma_k.set(tcgen05.Field.ACCUMULATE, False)
        mma_k1.set(tcgen05.Field.ACCUMULATE, True)

        if warp == W_LOAD:
            cpasync.prefetch_descriptor(tma_q)
            cpasync.prefetch_descriptor(tma_k)
            cpasync.prefetch_descriptor(tma_qi)

        if warp == W_MMA:
            cute.arch.alloc_tmem(512, tmem_hold_ptr)

        if tidx == 0:
            for i in cutlass.range_constexpr(NBARS):
                cnt = 1
                # delta-buffer handoffs: every writing lane arrives itself
                # (release per thread, no reliance on __syncwarp)
                if i in (B_DKI_E, B_DKI_E + 1):
                    cnt = 64
                if i in (B_TE, B_TE + 1):
                    cnt = 8
                if i in (B_DF, B_DF + 1):
                    cnt = 256
                if i in (
                    B_DQE,
                    B_DQE + 1,
                    B_DKE,
                    B_DKE + 1,
                    B_KIF,
                    B_KIF + 1,
                    B_KIF + 2,
                ):
                    cnt = 4
                # alloc_tmem from W_MMA can run concurrently with this loop;
                # slot7 must not be initialized as a mbarrier and overwritten.
                if cutlass.const_expr(i != 7):
                    cute.arch.mbarrier_init(bars + i, cnt)
            cute.arch.mbarrier_init(clc_bars, 1)
            for i in cutlass.range_constexpr(RING_BARS):
                cute.arch.mbarrier_init(ring_bars + i, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        # Query metadata rows were written by the preceding metadata kernel.

        tmem_base = tmem_hold[0]
        scale_out = grad_scale

        # Uniform register redistribution across each whole warpgroup.

        # Two warp-MMA consumers read the on-chip delta. Output zeroing is
        # a separate timed auxiliary operation ordered before this kernel.
        if warp >= W_COPY0 and warp < W_SM0:
            cw = warp - W_COPY0
            a_dki = mDKI.iterator.toint()
            a_qi = mQIRaw.iterator.toint()
            gq = lane >> 2
            tq = lane & 3
            qi_fragment = cute.make_rmem_tensor(cute.make_layout(32), Int32)
            acc = cute.make_rmem_tensor(cute.make_layout(32), Float32)
            g = Int32(0)
            ring_n = Int32(0)
            q = self.ring_read(ring_bars, a_ring, ring_n)
            for _query_iter in cutlass.range(CLC_CTA_QUERIES, unroll=1):
                if q >= 0:
                    kb, kvlen, vis, ln, lnx = self.qmeta_cached(q - query_begin, mMeta)
                    n = (lnx + NB - 1) // NB
                    if n > 0:
                        # A-operand rows permuted over dims: row tile pair p, rows
                        # gq / gq + 8 of tiles 2p / 2p + 1 hold dims 32p + 4gq + 0..3,
                        # so each lane accumulates four consecutive dims of a center
                        for dim_group in cutlass.range_constexpr(4):
                            dcol = 32 * dim_group + 4 * gq
                            base = a_qi + (Int64(q) * (HI * DI) + dcol) * 2
                            low_heads = ld_qi_four_dims(
                                base + (2 * tq) * (DI * 2),
                                base + (2 * tq + 1) * (DI * 2),
                            )
                            high_heads = ld_qi_four_dims(
                                base + (2 * tq + 8) * (DI * 2),
                                base + (2 * tq + 9) * (DI * 2),
                            )
                            for component in cutlass.range_constexpr(4):
                                j = 4 * dim_group + component
                                qi_fragment[2 * j] = low_heads[component]
                                qi_fragment[2 * j + 1] = high_heads[component]
                        center_base = mMeta[q - query_begin, 4]
                        # last valid nonlocal block ID (same mask as blkinfo)
                        lbx = (vis - 1) // BLK
                        if cutlass.const_expr(self.ignore_local_block):
                            lbx = lbx - 1
                        lnm = ln - 1
                        # TopK IDs of this warp's four blocks are loaded one tile
                        # ahead, so their latency hides behind the MMA / RED work
                        # instead of serializing with it (the asm memory clobbers
                        # keep the compiler from hoisting them on its own).
                        raw0 = mTopk[q, cutlass.max(cutlass.min(cw * 4 + 0, lnm), Int32(0))]
                        raw1 = mTopk[q, cutlass.max(cutlass.min(cw * 4 + 1, lnm), Int32(0))]
                        raw2 = mTopk[q, cutlass.max(cutlass.min(cw * 4 + 2, lnm), Int32(0))]
                        raw3 = mTopk[q, cutlass.max(cutlass.min(cw * 4 + 3, lnm), Int32(0))]
                        for tile in cutlass.range(n, unroll=1):
                            b = g & 1
                            cur_raw = [raw0, raw1, raw2, raw3]
                            next_slot = (tile + 1) * NB + cw * 4
                            raw0 = mTopk[
                                q, cutlass.max(cutlass.min(next_slot + 0, lnm), Int32(0))
                            ]
                            raw1 = mTopk[
                                q, cutlass.max(cutlass.min(next_slot + 1, lnm), Int32(0))
                            ]
                            raw2 = mTopk[
                                q, cutlass.max(cutlass.min(next_slot + 2, lnm), Int32(0))
                            ]
                            raw3 = mTopk[
                                q, cutlass.max(cutlass.min(next_slot + 3, lnm), Int32(0))
                            ]
                            cute.arch.mbarrier_wait(bars + B_DF + b, (g >> 1) & 1)
                            # Only the query's last two tiles are this role's:
                            # the others' dKI is a tcgen05 MMA (see grads).  The
                            # wait / arrive pair still runs every tile, keeping
                            # the delta-buffer phases in lockstep with softmax.
                            # Copy this warp's 4 x 2 delta words to registers and
                            # release the delta buffer before the MMA / RED work,
                            # so the softmax producer never waits on the flush.
                            delta_words = []
                            for block_step in cutlass.range_constexpr(4):
                                center = (cw * 4 + block_step) * 4 + (gq >> 1)
                                part = gq & 1
                                delta_address = a_sD + b * 2048 + center * 64 + tq * 4
                                delta_words.append(
                                    lds_i32_(
                                        delta_address
                                        + ((part * 2) ^ ((center >> 1) & 3)) * 16
                                    )
                                )
                                delta_words.append(
                                    lds_i32_(
                                        delta_address
                                        + ((part * 2 + 1) ^ ((center >> 1) & 3)) * 16
                                    )
                                )
                            cute.arch.mbarrier_arrive(bars + B_DKI_E + b)
                            for block_step in cutlass.range_constexpr(4):
                                block_in_tile = cw * 4 + block_step
                                slot = tile * NB + block_in_tile
                                raw = cur_raw[block_step]
                                nv = Int32(0)
                                mine = Int32(tile & 1)
                                if tile + 2 >= n:
                                    mine = Int32(1)
                                if mine != 0:
                                    if slot < ln:
                                        if raw >= 0:
                                            if raw <= lbx:
                                                nv = Int32(BLK)
                                if nv > 0:
                                    delta_low = delta_words[2 * block_step]
                                    delta_high = delta_words[2 * block_step + 1]
                                    for row_tile in cutlass.range_constexpr(8):
                                        result = mma16816(
                                            [
                                                Float32(0.0),
                                                Float32(0.0),
                                                Float32(0.0),
                                                Float32(0.0),
                                            ],
                                            [
                                                qi_fragment[4 * row_tile],
                                                qi_fragment[4 * row_tile + 2],
                                                qi_fragment[4 * row_tile + 1],
                                                qi_fragment[4 * row_tile + 3],
                                            ],
                                            delta_low,
                                            delta_high,
                                        )
                                        for component in cutlass.range_constexpr(4):
                                            acc[4 * row_tile + component] = result[
                                                component
                                            ]
                                    center_row = center_base + raw * 4
                                    if cutlass.const_expr(self.deterministic):
                                        center_row = ((q - query_begin) * CAP + slot) * 4
                                    self.flush_dki(
                                        acc,
                                        center_row,
                                        a_dki,
                                        mDKI.shape[0],
                                        gq,
                                        tq,
                                        scale_out,
                                    )
                            g = g + 1
                    ring_n = ring_n + 1
                    q = self.ring_read(ring_bars, a_ring, ring_n)

        # ------------------------------------------------------------------
        # TMA loader warp
        # ------------------------------------------------------------------
        if warp == W_LOAD:
            g = Int32(0)
            jj = Int32(0)
            a_q = mQ.iterator.toint()
            a_qi = mQIRaw.iterator.toint()
            a_lse = mLse.iterator.toint()
            a_lsei = mLsei.iterator.toint()
            # Bulk prefetch requires a 16-byte address. The hint can start
            # earlier in the same allocation; scalar TopK loads keep the
            # original element-aligned pointer and do not change addressing.
            a_tk = mTopk.iterator.toint() & Int64(-16)
            # This CTA's own query is published first; the cancellation
            # request for the next one runs while it is processed.
            q = bid
            ring_n = Int32(0)
            self.ring_publish(ring_bars, a_ring, ring_n, q)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(clc_bars, 16)
                cute.arch.issue_clc_query(clc_bars, clc_resp, multicast=False)
            for _query_iter in cutlass.range(CLC_CTA_QUERIES, unroll=1):
                if q >= 0:
                    # Publish the next query one query ahead, so every role can
                    # look ahead across the query boundary as before.
                    qn = self.clc_next(clc_bars, clc_resp, ring_n, query_begin)
                    self.ring_publish(ring_bars, a_ring, ring_n + 1, qn)
                    # warm L2 with the next query's activations / metadata so the
                    # single-buffered Q reload at the query boundary is an L2 hit
                    if qn >= 0:
                        if lane == 0:
                            for c in cutlass.range_constexpr(4):
                                prefetch_l2(
                                    a_q + Int64(qn) * (HQ * DQ * 2) + c * 16384, 16384
                                )
                            prefetch_l2(a_qi + Int64(qn) * (HI * DI * 2), HI * DI * 2)
                            prefetch_l2(a_lse + Int64(qn) * (HQ * 4), HQ * 4)
                            prefetch_l2(a_lsei + Int64(qn) * (HI * 4), HI * 4)
                            prefetch_l2(a_tk + Int64(qn) * (CAP * 4), CAP * 4)
                    kb, kvlen, vis, ln, lnx = self.qmeta_cached(q - query_begin, mMeta)
                    # last fully visible nonlocal block; IDs outside [0, lb) are
                    # masked by blkinfo, so never dereference them: load a visible
                    # block of the same document instead
                    lb = (vis - 1) // BLK
                    if cutlass.const_expr(self.ignore_local_block):
                        lb = lb - 1
                    lb = cutlass.max(lb, Int32(0))
                    n = (lnx + NB - 1) // NB
                    if n > 0:
                        for i in cutlass.range(n, unroll=1):
                            rows = []
                            for b in cutlass.range_constexpr(NB):
                                sc = cutlass.min(i * NB + b, ln - 1)
                                blk = cutlass.min(cutlass.max(mTopk[q, sc], Int32(0)), lb)
                                rows.append(kb + blk * BLK)
                            # two K stages: tile g reuses the stage of tile g - 2,
                            # so its gather is issued a whole tile ahead of the MMA
                            ks = g & 1
                            for c in cutlass.range_constexpr(2):
                                if g >= 2:
                                    cute.arch.mbarrier_wait(
                                        bars + B_KE + ks * 2 + c, ((g >> 1) - 1) & 1
                                    )
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(
                                        bars + B_KF + ks * 2 + c, CH * 2
                                    )
                                for b in cutlass.range_constexpr(NB):
                                    self.tma_tile(
                                        tma_k,
                                        cute.local_tile(
                                            cute.domain_offset((rows[b], 0), tq_k),
                                            (16, 128),
                                            (0, c),
                                        ),
                                        sK_t[(None, None, (b, ks * 2 + c))],
                                        bars + B_KF + ks * 2 + c,
                                    )
                            if i == 0:
                                for c in cutlass.range_constexpr(2):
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
                                        cute.local_tile(tq_q, (128, 128), (q, c)),
                                        sQ_t[(None, None, c)],
                                        bars + B_QF + c,
                                    )
                                # single QI buffer: released by the previous
                                # query's last student MMA
                                if jj >= 1:
                                    cute.arch.mbarrier_wait(bars + B_QIE, (jj - 1) & 1)
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(
                                        bars + B_QIF, 2 * 16 * 64 * 2
                                    )
                                for c in cutlass.range_constexpr(2):
                                    self.tma_tile(
                                        tma_qi,
                                        cute.local_tile(tq_qi, (16, 64), (q, c)),
                                        sQI_t[(None, None, c)],
                                        bars + B_QIF,
                                    )
                            g = g + 1
                        jj = jj + 1
                    q = qn
                    ring_n = ring_n + 1

        # ------------------------------------------------------------------
        # MMA warp
        # ------------------------------------------------------------------
        if warp == W_MMA:
            tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_hold_ptr)
            acc_t = mma_t.make_fragment_C(mma_t.partition_shape_C((128, 128)))
            acc_s = mma_s.make_fragment_C(mma_s.partition_shape_C((64, 32)))
            acc_q = mma_q.make_fragment_C(mma_q.partition_shape_C((128, 32)))
            acc_k = mma_k.make_fragment_C(mma_k.partition_shape_C((128, 32)))

            fK = mma_t.make_fragment_A(sK_a)
            fQ = mma_t.make_fragment_B(sQ_b)
            fKI = mma_s.make_fragment_A(sKI_a)
            fQI = mma_s.make_fragment_B(sQI_b)
            fKIT = mma_q.make_fragment_A(sKI_mn)
            fDq = mma_q.make_fragment_B(sD_mn)
            fQIT = mma_k.make_fragment_A(sQI_k)
            fDk = mma_k.make_fragment_B(sD_k)

            g = Int32(0)
            jj = Int32(0)
            # dQI / dKI MMAs lag two tiles behind (tile g - 2 after tile g's
            # student MMA), so the next teacher MMA is never held behind the
            # softmax of the previous tile; slot 1 = g - 1, slot 2 = g - 2.
            # The dKI MMA reads the query's QI buffer, so the lag is drained
            # at the end of every query before that buffer is released.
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
            pk1 = Int32(0)
            pkd1 = Int32(0)
            pk2 = Int32(0)
            pkd2 = Int32(0)
            kd = Int32(0)
            # Only the nonlocal slot count is needed here; it is read one
            # query ahead so a query boundary never stalls the MMA issue on
            # a metadata round trip (slot 0 is this CTA's own query).
            ring_n = Int32(0)
            q = self.ring_read(ring_bars, a_ring, ring_n)
            lnx_next = mMeta[q - query_begin, 3]
            for _query_iter in cutlass.range(CLC_CTA_QUERIES, unroll=1):
                if q >= 0:
                    lnx = lnx_next
                    qn = self.ring_read(ring_bars, a_ring, ring_n + 1)
                    if qn >= 0:
                        lnx_next = mMeta[qn - query_begin, 3]
                    n = (lnx + NB - 1) // NB
                    if n > 0:
                        for i in cutlass.range(n, unroll=1):
                            b = g & 1
                            if g >= 2:
                                cute.arch.mbarrier_wait(bars + B_TE + b, ((g >> 1) - 1) & 1)
                            tc_fence_after()
                            tT = cute.make_tensor(tmem_ptr + T_T + b * 128, acc_t.layout)
                            for c in cutlass.range_constexpr(2):
                                if i == 0:
                                    cute.arch.mbarrier_wait(bars + B_QF + c, jj & 1)
                                cute.arch.mbarrier_wait(
                                    bars + B_KF + b * 2 + c, (g >> 1) & 1
                                )
                                for kk in cutlass.range_constexpr(8):
                                    mt = mma_t1 if (c != 0 or kk != 0) else mma_t
                                    cute.gemm(
                                        mt,
                                        tT,
                                        fK[(None, None, kk, b * 2 + c)],
                                        fQ[(None, None, kk, c)],
                                        tT,
                                    )
                                with cute.arch.elect_one():
                                    tcgen05.commit(bars + B_KE + b * 2 + c)
                                if i == n - 1:
                                    with cute.arch.elect_one():
                                        tcgen05.commit(bars + B_QE + c)
                            ki_stage = g % 3
                            cute.arch.mbarrier_wait(bars + B_KIF + ki_stage, (g // 3) & 1)
                            if i == 0:
                                cute.arch.mbarrier_wait(bars + B_QIF, jj & 1)
                            tS = cute.make_tensor(tmem_ptr + T_S + b * 32, acc_s.layout)
                            for kk in cutlass.range_constexpr(4):
                                ms = mma_s1 if kk != 0 else mma_s
                                cute.gemm(
                                    ms,
                                    tS,
                                    fKI[(None, None, kk, ki_stage)],
                                    fQI[(None, None, kk, 0)],
                                    tS,
                                )
                            with cute.arch.elect_one():
                                tcgen05.commit(bars + B_TF + b)
                            if hp2 != 0:
                                self.grads(
                                    mma_q,
                                    mma_q1,
                                    mma_k,
                                    mma_k1,
                                    tmem_ptr,
                                    acc_q,
                                    acc_k,
                                    fKIT,
                                    fDq,
                                    fQIT,
                                    fDk,
                                    bars,
                                    pg2,
                                    pjj2,
                                    pf2,
                                    pl2,
                                    pk2,
                                    pkd2,
                                )
                            if i == n - 1:
                                # tile n - 3's dKI MMA (just issued above) is the
                                # query's last reader of its QI buffer: tiles n - 2
                                # and n - 1 go to the mma.sync consumer warps, so
                                # no lag drain is needed at the query boundary
                                with cute.arch.elect_one():
                                    tcgen05.commit(bars + B_QIE)
                            hp2 = hp1
                            pg2 = pg1
                            pjj2 = pjj1
                            pf2 = pf1
                            pl2 = pl1
                            pk2 = pk1
                            pkd2 = pkd1
                            hp1 = Int32(1)
                            pg1 = g
                            pjj1 = jj
                            pf1 = Int32(0)
                            if i == 0:
                                pf1 = Int32(1)
                            pl1 = Int32(0)
                            if i == n - 1:
                                pl1 = Int32(1)
                            pk1 = Int32(0)
                            pkd1 = kd
                            if i + 3 <= n:
                                if (i & 1) == 0:
                                    pk1 = Int32(1)
                                    kd = kd + 1
                            g = g + 1
                        jj = jj + 1
                    q = qn
                    ring_n = ring_n + 1
            if hp2 != 0:
                self.grads(
                    mma_q,
                    mma_q1,
                    mma_k,
                    mma_k1,
                    tmem_ptr,
                    acc_q,
                    acc_k,
                    fKIT,
                    fDq,
                    fQIT,
                    fDk,
                    bars,
                    pg2,
                    pjj2,
                    pf2,
                    pl2,
                    pk2,
                    pkd2,
                )
            if hp1 != 0:
                self.grads(
                    mma_q,
                    mma_q1,
                    mma_k,
                    mma_k1,
                    tmem_ptr,
                    acc_q,
                    acc_k,
                    fKIT,
                    fDq,
                    fQIT,
                    fDk,
                    bars,
                    pg1,
                    pjj1,
                    pf1,
                    pl1,
                    pk1,
                    pkd1,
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
            lse_r = cute.make_rmem_tensor(cute.make_layout(64), Float32)
            g = Int32(0)
            # this thread's LSE (teacher head stid or student head stid - 128)
            # is loaded one query ahead, keeping the global round trip off the
            # query boundary (slot 0 is this CTA's own query)
            ring_n = Int32(0)
            q = self.ring_read(ring_bars, a_ring, ring_n)
            lse_next = Float32(0.0)
            if stid < HQ:
                lse_next = mLse[q, stid]
            elif stid < HQ + HI:
                lse_next = mLsei[q, stid - HQ]
            for _query_iter in cutlass.range(CLC_CTA_QUERIES, unroll=1):
                if q >= 0:
                    kb, kvlen, vis, ln, lnx = self.qmeta_cached(q - query_begin, mMeta)
                    n = (lnx + NB - 1) // NB
                    if n > 0:
                        cute.arch.barrier(barrier_id=1, number_of_threads=256)
                        if stid < HQ:
                            sts_f32(a_lse2 + stid * 4, lse_next * Float32(-LOG2E))
                        elif stid < HQ + HI:
                            sts_f32(a_lsei2 + (stid - HQ) * 4, lse_next * Float32(-LOG2E))
                        cute.arch.barrier(barrier_id=1, number_of_threads=256)
                    qn = self.ring_read(ring_bars, a_ring, ring_n + 1)
                    if qn >= 0:
                        if stid < HQ:
                            lse_next = mLse[qn, stid]
                        elif stid < HQ + HI:
                            lse_next = mLsei[qn, stid - HQ]
                    if n > 0:
                        # this half's 64 teacher / 8 student LSEs stay in registers
                        # for every tile of the query (no per-tile shared reloads)
                        la = a_lse2 + (64 * half) * 4
                        li = a_lsei2 + (8 * half) * 4
                        for v in cutlass.range_constexpr(16):
                            lv = lds_v4(la + v * 16)
                            for k in cutlass.range_constexpr(4):
                                lse_r[4 * v + k] = lv[k]
                        # student normalizers of this lane's head pair (lane & 3)
                        normalizers = lds_v2(li + (lane & 3) * 8)
                        normalizer_low = normalizers[0]
                        normalizer_high = normalizers[1]
                        for i in cutlass.range(n, unroll=1):
                            b = g & 1
                            s = i * NB + (m >> 4)
                            _row, nv = self.blkinfo(mTopk, q, s, kb, kvlen, vis, ln)
                            okr = (m & 15) < nv
                            cute.arch.mbarrier_wait(bars + B_TF + b, (g >> 1) & 1)
                            tc_fence_after()
                            # Keep 32 teacher logits live: two loads and waits
                            # per 64-head half. Four student-head groups consume
                            # each 32-head slice in the original arithmetic order.
                            tv = tmem_ld(tl + (T_T + b * 128 + 64 * half), 32)
                            # lo-dim partials: lane t >> 2 (r0, r1); hi-dim
                            # partials: lane (t >> 2) + 8, 16 columns on (r2, r3)
                            sv = tmem_ld_16x256b(tl + (T_S + b * 32 + 8 * half))
                            sv_hi = tmem_ld_16x256b(tl + (T_S + b * 32 + 16 + 8 * half))
                            tmem_wait_ld()
                            probability_low = ex2((sv[0] + sv_hi[2]) * c2 + normalizer_low)
                            probability_high = ex2(
                                (sv[1] + sv_hi[3]) * c2 + normalizer_high
                            )
                            dv = []
                            for teacher_chunk in cutlass.range_constexpr(2):
                                if cutlass.const_expr(teacher_chunk != 0):
                                    tv = tmem_ld(
                                        tl
                                        + (T_T + b * 128 + 64 * half + 32 * teacher_chunk),
                                        32,
                                    )
                                    tmem_wait_ld()
                                    # This is the final teacher load. Its wait
                                    # completes before the producer can reuse the
                                    # slot; remaining arithmetic uses registers.
                                    tc_fence_before()
                                    cute.arch.sync_warp()
                                    if lane == 0:
                                        cute.arch.mbarrier_arrive(bars + B_TE + b)
                                for head_pair in cutlass.range_constexpr(2):
                                    for local_head in cutlass.range_constexpr(2):
                                        pt = exp_sum8(
                                            tv[
                                                16 * head_pair + 8 * local_head : 16
                                                * head_pair
                                                + 8 * local_head
                                                + 8
                                            ],
                                            [
                                                lse_r[
                                                    32 * teacher_chunk
                                                    + 16 * head_pair
                                                    + 8 * local_head
                                                    + k
                                                ]
                                                for k in range(8)
                                            ],
                                            sm_scale * Float32(LOG2E),
                                        )
                                        probability_pair = probability_low
                                        if cutlass.const_expr(local_head != 0):
                                            probability_pair = probability_high
                                        student_probability = cute.arch.shuffle_sync(
                                            probability_pair,
                                            (lane & 28) + 2 * teacher_chunk + head_pair,
                                        )
                                        d = student_probability - pt * Float32(0.125)
                                        if not okr:
                                            d = Float32(0.0)
                                        dv.append(d)
                            # Accumulate the center's four FP32 token deltas before
                            # splitting into BF16 hi/lo words so opposing token
                            # deltas within a 4-token window do not cancel in BF16.
                            bit0 = lane & 1
                            bit1 = (lane >> 1) & 1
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
                            # byte offset of this lane's head pair inside a 16 B half
                            piece = bit0 * 8 + bit1 * 4
                            center = m >> 2
                            if g >= 2:
                                # tile g - 2's dQI and dKI MMAs (the only readers
                                # of this delta buffer) have completed
                                cute.arch.mbarrier_wait(bars + B_DE + b, ((g >> 1) - 1) & 1)
                                cute.arch.mbarrier_wait(
                                    bars + B_DKI_E + b, ((g >> 1) - 1) & 1
                                )
                            # dQI B operand: 64 B row per center, 16 B chunks
                            # (hi half 0, hi half 1, lo half 0, lo half 1)
                            # XOR-swizzled by (center >> 1) & 3 (SW64)
                            smem_row = a_sD + b * 2048 + center * 64 + piece
                            chunk_swizzle = (center >> 1) & 3
                            sts_i32_(smem_row + ((half ^ chunk_swizzle) << 4), high_word)
                            sts_i32_(
                                smem_row + (((2 + half) ^ chunk_swizzle) << 4), low_word
                            )
                            fence_proxy_async_smem()
                            cute.arch.mbarrier_arrive(bars + B_DF + b)
                            g = g + 1
                    q = qn
                    ring_n = ring_n + 1

        # ------------------------------------------------------------------
        # epilogue warps: KI staging, dKI flush and dQI store (lane = dim)
        # ------------------------------------------------------------------
        if warp >= W_EP0:
            qd = warp % 4
            dm = qd * 32 + lane
            tl = tmem_base + ((qd * 32) << 16)
            dqi_base = mDQI.iterator.toint()
            piece_index = lane & 7
            center_index = lane >> 3
            first_block = warp - W_EP0
            ki_values = cute.make_rmem_tensor(cute.make_layout(16), Int32)
            a_ki = mKIRaw.iterator.toint()
            a_dki = mDKI.iterator.toint()
            center_count = mKIRaw.shape[0]
            g = Int32(0)
            ke = Int32(0)  # tcgen05 dKI tiles flushed so far (MMA warp's kd order)
            jj = Int32(0)
            # Pending dQI stores (oldest first).  A query's dQI is complete
            # after the dQI MMA of its last tile t, which the MMA warp issues
            # after the student MMA of tile t + 2, i.e. after this role has
            # stored KI tile t + 2: only then may the store block on it.
            pending_a = Int32(0)
            query_a = Int32(0)
            stage_a = Int32(0)
            ready_a = Int32(0)
            pending_b = Int32(0)
            query_b = Int32(0)
            stage_b = Int32(0)
            ready_b = Int32(0)
            # 1 when ki_values already holds this query's first KI tile,
            # gathered during the previous query's last tile
            have_first = Int32(0)
            ring_n = Int32(0)
            q = self.ring_read(ring_bars, a_ring, ring_n)
            for _query_iter in cutlass.range(CLC_CTA_QUERIES, unroll=1):
                if q >= 0:
                    kb, kvlen, vis, ln, lnx = self.qmeta_cached(q - query_begin, mMeta)
                    n = (lnx + NB - 1) // NB
                    # this CTA's next query (-1 after the last one)
                    qn = self.ring_read(ring_bars, a_ring, ring_n + 1)
                    if n > 0:
                        lbx = (vis - 1) // BLK
                        if cutlass.const_expr(self.ignore_local_block):
                            lbx = lbx - 1
                        lb = cutlass.max(lbx, Int32(0))
                        center_base = mMeta[q - query_begin, 4]
                        if have_first == 0:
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
                        # This CTA's next query: its metadata is read now and
                        # its first KI tile is gathered during this query's last
                        # tile, so the query boundary does not serialize the
                        # metadata -> TopK -> KI round trips before staging.
                        # (rows of other CTAs are never read: past the end the
                        # index falls back to this query's own row, unused)
                        next_q = qn
                        next_c = q
                        if next_q >= 0:
                            next_c = next_q
                        next_vis = mMeta[next_c - query_begin, 1]
                        next_ln = mMeta[next_c - query_begin, 2]
                        next_lnx = mMeta[next_c - query_begin, 3]
                        next_base = mMeta[next_c - query_begin, 4]
                        next_has = Int32(0)
                        if next_q >= 0:
                            if next_lnx > 0:
                                next_has = Int32(1)
                        # TopK IDs are prefetched one tile (KI gather) or one
                        # flush (dKI) ahead, distributed over lanes and broadcast
                        # by shuffles, so neither the next KI gather nor the dKI
                        # flush waits on a dependent global TopK round trip.
                        # ki_pre: lane & 1 = block half of the next KI tile
                        # (the next query's first tile after this query's last).
                        # flush_pre: lane & 7 = block of the next flushed tile.
                        lnm = ln - 1
                        ki_pre = Int32(0)
                        if n > 1:
                            ki_pre = mTopk[
                                q,
                                cutlass.max(
                                    cutlass.min(NB + first_block + 4 * (lane & 1), lnm),
                                    Int32(0),
                                ),
                            ]
                        else:
                            ki_pre = mTopk[
                                next_c,
                                cutlass.max(
                                    cutlass.min(first_block + 4 * (lane & 1), next_ln - 1),
                                    Int32(0),
                                ),
                            ]
                        flush_pre = mTopk[
                            q, cutlass.max(cutlass.min(lane & 7, lnm), Int32(0))
                        ]
                        for i in cutlass.range(n, unroll=1):
                            st = g % 3
                            if g >= 3:
                                cute.arch.mbarrier_wait(
                                    bars + B_KIE + st, ((g // 3) - 1) & 1
                                )
                            for block_half in cutlass.range_constexpr(2):
                                compact_center = (
                                    first_block + 4 * block_half
                                ) * 4 + center_index
                                for dimension_chunk in cutlass.range_constexpr(2):
                                    destination = (
                                        a_skic
                                        + st * 8192
                                        + (compact_center >> 3) * 2048
                                        + dimension_chunk * 1024
                                        + (compact_center & 7) * 128
                                        + (piece_index ^ (compact_center & 7)) * 16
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
                                self.ki_load_pre(
                                    ki_values,
                                    ki_pre,
                                    lb,
                                    center_base,
                                    center_index,
                                    piece_index,
                                    a_ki,
                                    center_count,
                                )
                                if i + 2 < n:
                                    ki_pre = mTopk[
                                        q,
                                        cutlass.max(
                                            cutlass.min(
                                                (i + 2) * NB + first_block + 4 * (lane & 1),
                                                lnm,
                                            ),
                                            Int32(0),
                                        ),
                                    ]
                                else:
                                    ki_pre = mTopk[
                                        next_c,
                                        cutlass.max(
                                            cutlass.min(
                                                first_block + 4 * (lane & 1), next_ln - 1
                                            ),
                                            Int32(0),
                                        ),
                                    ]
                            else:
                                if next_has != 0:
                                    next_lbx = (next_vis - 1) // BLK
                                    if cutlass.const_expr(self.ignore_local_block):
                                        next_lbx = next_lbx - 1
                                    self.ki_load_pre(
                                        ki_values,
                                        ki_pre,
                                        cutlass.max(next_lbx, Int32(0)),
                                        next_base,
                                        center_index,
                                        piece_index,
                                        a_ki,
                                        center_count,
                                    )
                            # tiles 0 .. n - 3 have a tcgen05 dKI accumulator.  Tile
                            # i - 3's completed with the same commit that freed this
                            # tile's KI stage (waited above), so the flush never
                            # blocks the next KI tile; the KI gather is in flight.
                            if i >= 3:
                                if ((i - 3) & 1) == 0:
                                    self.dki_flush_pre(
                                        bars,
                                        tl,
                                        flush_pre,
                                        i - 3,
                                        ke,
                                        ln,
                                        lbx,
                                        center_base,
                                        a_dki,
                                        center_count,
                                        dm,
                                        lane,
                                        scale_out,
                                        q - query_begin,
                                    )
                                    ke = ke + 1
                                    # the next flushed tile is i - 1 (two tiles on)
                                    flush_pre = mTopk[
                                        q,
                                        cutlass.max(
                                            cutlass.min((i - 1) * NB + (lane & 7), lnm),
                                            Int32(0),
                                        ),
                                    ]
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
                        if n >= 3:
                            if ((n - 3) & 1) == 0:
                                self.dki_flush_pre(
                                    bars,
                                    tl,
                                    flush_pre,
                                    n - 3,
                                    ke,
                                    ln,
                                    lbx,
                                    center_base,
                                    a_dki,
                                    center_count,
                                    dm,
                                    lane,
                                    scale_out,
                                    q - query_begin,
                                )
                                ke = ke + 1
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
                        have_first = next_has
                    else:
                        for h in cutlass.range_constexpr(HI):
                            mDQI[q * HI + h, dm] = Float32(0.0)
                        have_first = Int32(0)
                    q = qn
                    ring_n = ring_n + 1
            if pending_a != 0:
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
            if pending_b != 0:
                self.dqi_store(
                    bars,
                    tl,
                    dqi_base,
                    dm,
                    lane,
                    query_b,
                    stage_b,
                    scale_out,
                )

        cute.arch.barrier()
        if warp == W_MMA:
            tc_fence_after()
            tmem_ptr2 = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_hold_ptr)
            cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.dealloc_tmem(tmem_ptr2, 512)

    @cute.jit
    def dki_flush_pre(
        self,
        bars,
        tl,
        flush_pre,
        ti,
        kt,
        ln,
        lbx,
        center_base,
        a_dki,
        nc,
        dm,
        lane,
        scale_out,
        query_local,
    ):
        # Broadcast the tile's prefetched TopK IDs (lane j & 7 holds block j).
        raws = []
        for j in cutlass.range_constexpr(NB):
            raws.append(cute.arch.shuffle_sync(flush_pre, j))
        kb2 = kt & 1
        cute.arch.mbarrier_wait(bars + B_DKF + kb2, (kt >> 1) & 1)
        tc_fence_after()
        for half in cutlass.range_constexpr(4):
            values = tmem_ld(tl + (T_DK + 32 * kb2 + 8 * half), 8)
            tmem_wait_ld()
            if cutlass.const_expr(half == 3):
                tc_fence_before()
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(bars + B_DKE + kb2)
            for jj in cutlass.range_constexpr(NB // 4):
                # Lane = dimension: each center row is one coalesced 128 B
                # scalar RED per warp, so no register transpose is needed.
                # Every predicate below is warp-uniform.
                j = 2 * half + jj
                raw = raws[j]
                if ti * NB + j < ln:
                    if raw >= 0:
                        if raw <= lbx:
                            if cutlass.const_expr(self.deterministic):
                                row = (query_local * CAP + ti * NB + j) * 4
                                block_address = a_dki + (Int64(row) * DI + dm) * 4
                                for c in cutlass.range_constexpr(4):
                                    stg_cs_f32(
                                        block_address + c * DI * 4,
                                        values[4 * jj + c] * scale_out,
                                    )
                            else:
                                row = center_base + raw * 4
                                block_address = a_dki + (Int64(row) * DI + dm) * 4
                                if row + 3 < nc:
                                    for c in cutlass.range_constexpr(4):
                                        red_f32_off(
                                            block_address,
                                            values[4 * jj + c] * scale_out,
                                            c * DI * 4,
                                        )
                                else:
                                    for c in cutlass.range_constexpr(4):
                                        if row + c < nc:
                                            red_f32_off(
                                                block_address,
                                                values[4 * jj + c] * scale_out,
                                                c * DI * 4,
                                            )

    @cute.jit
    def ki_load_pre(
        self,
        ki_values,
        ki_pre,
        lb,
        center_base,
        center_index,
        piece_index,
        a_ki,
        center_count,
    ):
        # ki_load with the tile's TopK IDs prefetched (lane & 1 = block half)
        for block_half in cutlass.range_constexpr(2):
            raw = cute.arch.shuffle_sync(ki_pre, block_half)
            blk = cutlass.min(cutlass.max(raw, Int32(0)), lb)
            center = cutlass.min(center_base + blk * 4 + center_index, center_count - 1)
            address = a_ki + Int64(center) * (DI * 2) + piece_index * 16
            for dimension_chunk in cutlass.range_constexpr(2):
                values = ldg_v4_i32(address + dimension_chunk * 128)
                for value_index in cutlass.range_constexpr(4):
                    ki_values[(block_half * 2 + dimension_chunk) * 4 + value_index] = (
                        values[value_index]
                    )

    @cute.jit
    def flush_dki(self, acc, row, a_dki, nc, gq, tq, scale_out):
        # accumulator (dim, n): n = 2 * center + part, so c0 + c1 / c2 + c3 are
        # the hi + lo sums of center tq at the dims of rows gq / gq + 8.  With
        # the permuted A rows, row tiles 2p / 2p + 1 give dims 32p + 4gq + 0..3:
        # one 16-byte RED per lane and pair, no lane exchange.
        center_row = row + tq
        if center_row < nc:
            for pair in cutlass.range_constexpr(4):
                values = []
                for half in cutlass.range_constexpr(2):
                    row_tile = 2 * pair + half
                    values.append(
                        (acc[4 * row_tile] + acc[4 * row_tile + 1]) * scale_out
                    )
                    values.append(
                        (acc[4 * row_tile + 2] + acc[4 * row_tile + 3]) * scale_out
                    )
                if cutlass.const_expr(self.deterministic):
                    stg_cs_v4(
                        a_dki + (Int64(center_row) * DI + 32 * pair + 4 * gq) * 4,
                        values[0],
                        values[1],
                        values[2],
                        values[3],
                    )
                else:
                    red_v4_f32(
                        a_dki + (Int64(center_row) * DI + 32 * pair + 4 * gq) * 4,
                        values[0],
                        values[1],
                        values[2],
                        values[3],
                    )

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
        cute.arch.mbarrier_wait(bars + B_DQF + jb, (jj >> 1) & 1)
        tc_fence_after()
        # columns 0..15 hold the hi-delta part, 16..31 the lo-delta part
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
                    ga + (8 * head_half + h) * (DI * 4),
                    (qa[h] + qb[h]) * scale_out,
                )

    @cute.jit
    def grads(
        self,
        mma_q,
        mma_q1,
        mma_k,
        mma_k1,
        tmem_ptr,
        acc_q,
        acc_k,
        fKIT,
        fDq,
        fQIT,
        fDk,
        bars,
        pg,
        pjj,
        pf,
        pl,
        pk,
        pkd,
    ):
        b = pg & 1
        jb = pjj & 1
        cute.arch.mbarrier_wait(bars + B_DF + b, (pg >> 1) & 1)
        if pf != 0:
            if pjj >= 2:
                cute.arch.mbarrier_wait(bars + B_DQE + jb, ((pjj >> 1) - 1) & 1)
        # the epilogue has flushed this dKI accumulator's previous tile
        kb2 = pkd & 1
        if pk != 0:
            if pkd >= 2:
                cute.arch.mbarrier_wait(bars + B_DKE + kb2, ((pkd >> 1) - 1) & 1)
        tc_fence_after()
        ki_stage = pg % 3
        tDQ = cute.make_tensor(tmem_ptr + T_DQ + jb * 32, acc_q.layout)
        if pf != 0:
            cute.gemm(
                mma_q,
                tDQ,
                fKIT[(None, None, 0, ki_stage)],
                fDq[(None, None, 0, b)],
                tDQ,
            )
        else:
            cute.gemm(
                mma_q1,
                tDQ,
                fKIT[(None, None, 0, ki_stage)],
                fDq[(None, None, 0, b)],
                tDQ,
            )
        cute.gemm(
            mma_q1, tDQ, fKIT[(None, None, 1, ki_stage)], fDq[(None, None, 1, b)], tDQ
        )
        # dKI^T[dim, center] = sum_h QI^T[dim, h] (hi + lo)[center, h]: the same
        # QI^T operand for k-step 0 (hi heads) and k-step 1 (lo heads)
        if pk != 0:
            tDK = cute.make_tensor(tmem_ptr + T_DK + kb2 * 32, acc_k.layout)
            cute.gemm(
                mma_k, tDK, fQIT[(None, None, 0, 0)], fDk[(None, None, 0, b)], tDK
            )
            cute.gemm(
                mma_k1, tDK, fQIT[(None, None, 0, 0)], fDk[(None, None, 1, b)], tDK
            )
        # the commits cover every MMA above (both readers of the delta buffer)
        with cute.arch.elect_one():
            tcgen05.commit(bars + B_DE + b)
            tcgen05.commit(bars + B_KIE + ki_stage)
        if pk != 0:
            with cute.arch.elect_one():
                tcgen05.commit(bars + B_DKF + kb2)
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


def stg_i32(addr, v):
    _inline_ptx("st.global.b32 [{$r0}], {$r1};", read_only_args=[addr, v])


def sts_i32_(addr, v):
    _inline_ptx("st.shared.b32 [{$r0}], {$r1};", read_only_args=[addr, v])


def lds_i32_(addr):
    return _inline_ptx(
        "ld.shared.b32 {$w0}, [{$r0}];", write_only_types=[Int32], read_only_args=[addr]
    )


def ld_qi_four_dims(a0, a1):
    # Each head contributes four adjacent dimensions. Read aligned 64-bit
    # vectors, then pack corresponding BF16 values from the two heads into
    # the warp-MMA operand order without floating-point conversion.
    return _inline_ptx(
        "{ .reg .b32 a, b, c, d;"
        " ld.global.nc.v2.b32 {a, b}, [{$r0}];"
        " ld.global.nc.v2.b32 {c, d}, [{$r1}];"
        " prmt.b32 {$w0}, a, c, 0x5410;"
        " prmt.b32 {$w1}, a, c, 0x7632;"
        " prmt.b32 {$w2}, b, d, 0x5410;"
        " prmt.b32 {$w3}, b, d, 0x7632; }",
        write_only_types=[Int32] * 4,
        read_only_args=[a0, a1],
    )


def mma16816(c, a, b0, b1):
    # DSL 4.7.0's native inline_ptx lowering of this mma.sync breaks libNVVM
    # inside the tcgen05 kernel; the explicit LLVM inline-asm path compiles.
    return _llvm_inline_ptx(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{{$w0}, {$w1}, {$w2}, {$w3}}, {{$r0}, {$r1}, {$r2}, {$r3}}, {{$r4}, {$r5}}, "
        "{{$r6}, {$r7}, {$r8}, {$r9}};",
        write_only_types=[Float32] * 4,
        read_only_args=[a[0], a[1], a[2], a[3], b0, b1, c[0], c[1], c[2], c[3]],
    )


def red_v4_f32(addr, a, b, c, d):
    _llvm_inline_ptx(
        "red.global.add.v4.f32 [{$r0}], {{$r1}, {$r2}, {$r3}, {$r4}};",
        read_only_args=[addr, a, b, c, d],
    )


def red_f32_off(addr, value, offset):
    _llvm_inline_ptx(
        "red.global.add.f32 [{$r0}+" + str(offset) + "], {$r1};",
        read_only_args=[addr, value],
    )


def red_v2_f32(addr, a, b):
    _inline_ptx(
        "red.global.add.v2.f32 [{$r0}], {{$r1}, {$r2}};", read_only_args=[addr, a, b]
    )


DKI_WARPS = 16
DKI_S = 3  # cp.async stages per warp
DKI_STAGE = 4096 + 512  # QI fragments + delta block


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


# Per (query, slot) stage: QI in mma.sync fragment order (4 KB) followed by the
# block's four center deltas as BF16 hi/lo rows (8 rows x 16 heads = 256 B).
DKI_STAGE = 4096 + 256
