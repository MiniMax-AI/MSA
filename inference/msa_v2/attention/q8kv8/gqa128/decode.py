"""TP1 sparse attention for FP8 Q/KV on SM100/SM103.

Each CTA processes one query-token/split tile, except the multi-row decode
variants, whose CTAs (up to one per SM) each serve several query rows of the
plan. Two KV sources share the kernel:

* paged decode serves any rows: it takes each row's request and local-valid
  length from the plan's per-row tables, translates its logical TopK block IDs
  through that request's page-table row and gathers the blocks in place from
  a page pool of any page stride (variants 1, 2, the (2, 2) / (4, 2) /
  (4, 4) / (8, 4) KV-split x head-group clusters and the multi-row variants;
  SM100 uses register max reduction, SM103 also uses TMEM load-reduce for
  unmasked tiles);
* small-Q flat-varlen prefill consumes request-local block IDs and translates
  flat request metadata on device (split counts 1 and 4; SM103 only).

Split variants exchange FP32 partial numerators and softmax statistics through
distributed shared memory, without a global workspace or a separate reduction
launch.
"""

import enum
import math
from typing import Optional, Tuple

import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.tcgen05 as tcgen05
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Uint32
from cutlass.cute.typing import Float32, Int32, Int64
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
import cuda.bindings.driver as cuda

from inference.msa_v2.common.copy_utils import tma_get_copy_fn
from inference.msa_v2.attention.common.barrier import WarpRoleBarrier
from inference.msa_v2.attention.common.dsmem import map_cluster_smem_ptr
from inference.msa_v2.common.mask import mask_r2p_lambda
from inference.msa_v2.common.tile_scheduler import (
    SM100_TMEM_CAPACITY_COLUMNS,
    make_sm100_thread_cooperative_group as make_thread_cooperative_group,
)
from inference.msa_v2.common.utils import (
    cvt_fp8x4_e4m3_f32,
    fabs_f32 as _fabs_f32,
    fmax,
    round_bf16_f32x2 as _round_bf16_f32x2,
)
from inference.msa_v2.attention.q8kv8.gqa128.decode_policy import (
    TP1_DECODE_SPLIT8_GROUPS4,
    tp1_decode_variant_multi_row,
    tp1_decode_variant_shape,
)


@dsl_user_op
def _tmem_ld_pair_f32(
    taddr0: Int32,
    taddr1: Int32,
    shape: str,
    num: int,
    regs_each: int,
    *,
    loc=None,
    ip=None,
):
    """Two tcgen05.ld ``shape.x<num>`` loads and their wait::ld in one block,
    so no consumer of the destination registers can be scheduled before the
    wait."""
    n = 2 * regs_each
    regs0 = ", ".join(f"${i}" for i in range(regs_each))
    regs1 = ", ".join(f"${i}" for i in range(regs_each, n))
    asm = (
        f"tcgen05.ld.sync.aligned.{shape}.x{num}.b32 {{{regs0}}}, [${n}];\n\t"
        f"tcgen05.ld.sync.aligned.{shape}.x{num}.b32 {{{regs1}}}, [${n + 1}];\n\t"
        "tcgen05.wait::ld.sync.aligned;"
    )
    struct_ty = ir.Type.parse("!llvm.struct<(" + ",".join(["f32"] * n) + ")>")
    res = llvm.inline_asm(
        struct_ty,
        [
            Int32(taddr0).ir_value(loc=loc, ip=ip),
            Int32(taddr1).ir_value(loc=loc, ip=ip),
        ],
        asm,
        ",".join(["=f"] * n) + ",r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return [
        Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip))
        for i in range(n)
    ]


@dsl_user_op
def _tmem_ld_pair_f32_zero_tail(
    taddr0: Int32,
    taddr1: Int32,
    shape: str,
    num: int,
    regs_each: int,
    st_addr0: Int32,
    st_on0: Int32,
    st_addr1: Int32,
    st_on1: Int32,
    *,
    loc=None,
    ip=None,
):
    """_tmem_ld_pair_f32 plus up to two 16-byte shared-memory zero stores
    (shared::cta addresses, issued where st_on != 0) between the TMEM loads
    and their wait::ld, so the stores overlap the load latency."""
    n = 2 * regs_each
    regs0 = ", ".join(f"${i}" for i in range(regs_each))
    regs1 = ", ".join(f"${i}" for i in range(regs_each, n))
    zero = f"${n + 6}"
    zeros = f"{{{zero}, {zero}, {zero}, {zero}}}"
    asm = (
        "{\n\t.reg .pred zt0, zt1;\n\t"
        f"setp.ne.b32 zt0, ${n + 3}, 0;\n\t"
        f"setp.ne.b32 zt1, ${n + 5}, 0;\n\t"
        f"tcgen05.ld.sync.aligned.{shape}.x{num}.b32 {{{regs0}}}, [${n}];\n\t"
        f"tcgen05.ld.sync.aligned.{shape}.x{num}.b32 {{{regs1}}}, [${n + 1}];\n\t"
        f"@zt0 st.shared.v4.b32 [${n + 2}], {zeros};\n\t"
        f"@zt1 st.shared.v4.b32 [${n + 4}], {zeros};\n\t"
        "tcgen05.wait::ld.sync.aligned;\n\t}"
    )
    struct_ty = ir.Type.parse("!llvm.struct<(" + ",".join(["f32"] * n) + ")>")
    res = llvm.inline_asm(
        struct_ty,
        [
            Int32(x).ir_value(loc=loc, ip=ip)
            for x in (taddr0, taddr1, st_addr0, st_on0, st_addr1, st_on1, 0)
        ],
        asm,
        ",".join(["=f"] * n) + ",r,r,r,r,r,r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return [
        Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip))
        for i in range(n)
    ]


@dsl_user_op
def _tmem_ld_f32(
    taddr: Int32,
    shape: str,
    num: int,
    regs: int,
    *,
    loc=None,
    ip=None,
):
    """One tcgen05.ld ``shape.x<num>`` load and its wait::ld in one block."""
    regs_s = ", ".join(f"${i}" for i in range(regs))
    asm = (
        f"tcgen05.ld.sync.aligned.{shape}.x{num}.b32 {{{regs_s}}}, [${regs}];\n\t"
        "tcgen05.wait::ld.sync.aligned;"
    )
    struct_ty = ir.Type.parse("!llvm.struct<(" + ",".join(["f32"] * regs) + ")>")
    res = llvm.inline_asm(
        struct_ty,
        [Int32(taddr).ir_value(loc=loc, ip=ip)],
        asm,
        ",".join(["=f"] * regs) + ",r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return [
        Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip))
        for i in range(regs)
    ]


@dsl_user_op
def _tmem_st_16x64b_x8(taddr: Int32, words, *, loc=None, ip=None) -> None:
    """tcgen05.st.16x64b.x8 of eight packed words followed by its wait::st."""
    regs = ", ".join(f"${i + 1}" for i in range(8))
    llvm.inline_asm(
        None,
        [Int32(taddr).ir_value(loc=loc, ip=ip)]
        + [Int32(w).ir_value(loc=loc, ip=ip) for w in words],
        f"tcgen05.st.sync.aligned.16x64b.x8.b32 [$0], {{{regs}}};\n\t"
        "tcgen05.wait::st.sync.aligned;",
        ",".join(["r"] * 9),
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tcgen05_cp_128x256b(
    taddr: Int32, desc_lo: Int32, desc_hi: Int32, *, loc=None, ip=None
) -> None:
    """tcgen05.cp.cta_group::1.128x256b of one 128-row x 32-byte shared
    memory matrix (64-bit UMMA descriptor given as two words) into TMEM
    lanes 0-127, eight columns from ``taddr``."""
    llvm.inline_asm(
        None,
        [
            Int32(taddr).ir_value(loc=loc, ip=ip),
            Int32(desc_lo).ir_value(loc=loc, ip=ip),
            Int32(desc_hi).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .b64 qdesc;\n\t"
        "mov.b64 qdesc, {$1, $2};\n\t"
        "tcgen05.cp.cta_group::1.128x256b [$0], qdesc;\n\t}",
        "r,r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tcgen05_fence_after_thread_sync(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "tcgen05.fence::after_thread_sync;",
        "",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _prefetch_l2_line(addr: Int64, *, loc=None, ip=None) -> None:
    """prefetch.global.L2 of the cache line holding global address ``addr``
    (the LSU path: no TMA-unit work, no completion tracking)."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "prefetch.global.L2 [$0];",
        "l",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _prefetch_l1_line(addr: Int64, *, loc=None, ip=None) -> None:
    """prefetch.global.L1 of the cache line holding global address ``addr``
    (the LSU path into this SM's L1: no TMA-unit work, no completion
    tracking)."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "prefetch.global.L1 [$0];",
        "l",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _prmt_b32(a: Int32, b: Int32, sel: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int32(a).ir_value(loc=loc, ip=ip),
                Int32(b).ir_value(loc=loc, ip=ip),
                Int32(sel).ir_value(loc=loc, ip=ip),
            ],
            "prmt.b32 $0, $1, $2, $3;",
            "=r,r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_async_f32(dst_addr: Int32, mbar_addr: Int32, vals, *, loc=None, ip=None) -> None:
    """st.async of two or four FP32 values to a peer CTA's shared memory
    (shared::cluster addresses of the data and of the peer's mbarrier); the
    stored bytes complete_tx on that mbarrier (release, cluster scope)."""
    n = len(vals)
    regs = ", ".join(f"${i + 2}" for i in range(n))
    llvm.inline_asm(
        None,
        [
            Int32(dst_addr).ir_value(loc=loc, ip=ip),
            Int32(mbar_addr).ir_value(loc=loc, ip=ip),
        ]
        + [Float32(v).ir_value(loc=loc, ip=ip) for v in vals],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes"
        f".v{n}.f32 [$0], {{{regs}}}, [$1];",
        "r,r," + ",".join(["f"] * n),
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cvt_bf16x2_f32(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Int32:
    """Round two FP32 values to BF16 (RN) and pack them, ``lo`` in the low
    half (the lower address of a little-endian pair)."""
    out = llvm.inline_asm(
        T.i32(),
        [
            Float32(hi).ir_value(loc=loc, ip=ip),
            Float32(lo).ir_value(loc=loc, ip=ip),
        ],
        "cvt.rn.bf16x2.f32 $0, $1, $2;",
        "=r,f,f",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Int32(out)


@dsl_user_op
def _st_global_v4_b32(addr: Int64, v0: Int32, v1: Int32, v2: Int32, v3: Int32, *, loc=None, ip=None) -> None:
    """One 16-byte global store of four packed words."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(v0).ir_value(loc=loc, ip=ip),
            Int32(v1).ir_value(loc=loc, ip=ip),
            Int32(v2).ir_value(loc=loc, ip=ip),
            Int32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ue8m0_exp_and_inv(
    amax: Float32, *, loc=None, ip=None
) -> Tuple[Int32, Float32]:
    """Compute (ue8m0_exp_byte, inv_scale_f32) for group-32 E4M3 quantization."""
    struct_ty = ir.Type.parse("!llvm.struct<(i32,f32)>")
    res = llvm.inline_asm(
        struct_ty,
        [
            Float32(amax).ir_value(loc=loc, ip=ip),
            Float32(1e-10).ir_value(loc=loc, ip=ip),
            Float32(1.0 / 448.0).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .f32 am, raw;\n\t"
        ".reg .u32 u, exp, mant, bump, inv_u;\n\t"
        ".reg .pred p;\n\t"
        "max.f32 am, $2, $3;\n\t"
        "mul.rn.f32 raw, am, $4;\n\t"
        "mov.b32 u, raw;\n\t"
        "shr.u32 exp, u, 23;\n\t"
        "and.b32 exp, exp, 255;\n\t"
        "and.b32 mant, u, 8388607;\n\t"
        "setp.ne.u32 p, mant, 0;\n\t"
        "selp.u32 bump, 1, 0, p;\n\t"
        "add.u32 exp, exp, bump;\n\t"
        "min.u32 exp, exp, 254;\n\t"
        "sub.u32 inv_u, 254, exp;\n\t"
        "shl.b32 inv_u, inv_u, 23;\n\t"
        "mov.b32 $0, exp;\n\t"
        "mov.b32 $1, inv_u;\n\t}",
        "=r,=f,f,f,f",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


def _mxfp8_scale_offset(g: Int64, row: Int64, aligned_mn: Int64, swizzled: bool) -> Int64:
    """Byte offset of the UE8M0 scale of group ``g`` of output row ``row``.

    Column-major storage holds ``aligned_mn`` int32 words per group quad, one
    word per row, with group ``g`` in byte ``g % 4`` of its word. The 128x4
    block-scale layout stores each 128-row by 4-group tile in 512 bytes, row
    tiles first and then the 192 group quads of a row tile; inside a tile row
    ``r`` sits at ``(r % 32) * 16 + (r % 128) // 32 * 4``.
    """
    if swizzled:
        tile = row >> Int64(7)
        quarter = (row & Int64(127)) >> Int64(5)
        lane = row & Int64(31)
        quad = g >> Int64(2)
        return (
            (((tile * Int64(192) + quad) << Int64(7)) + (lane << Int64(2)) + quarter)
            << Int64(2)
        ) + (g & Int64(3))
    return ((g >> Int64(2)) * aligned_mn + row) * Int64(4) + (g & Int64(3))


@dsl_user_op
def _st_global_u8(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(val).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .u16 b;\n\tcvt.u16.u32 b, $1;\n\tst.global.u8 [$0], b;\n\t}",
        "l,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbarrier_arrive_expect_tx_local(
    mbar_addr: Int32, tx_bytes: Int32, *, loc=None, ip=None
) -> None:
    """mbarrier.arrive.expect_tx (release, CTA scope) on this CTA's mbarrier."""
    llvm.inline_asm(
        None,
        [
            Int32(mbar_addr).ir_value(loc=loc, ip=ip),
            Int32(tx_bytes).ir_value(loc=loc, ip=ip),
        ],
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;",
        "r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbarrier_wait_acquire_cluster(
    mbar_addr: Int32, phase: Int32, *, loc=None, ip=None
) -> None:
    """Wait for the given phase parity of this CTA's mbarrier with cluster-scope
    acquire, pairing with peers' st.async complete_tx releases."""
    llvm.inline_asm(
        None,
        [
            Int32(mbar_addr).ir_value(loc=loc, ip=ip),
            Int32(phase).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred P1;\n\t"
        "LAB_WAIT:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [$0], $1;\n\t"
        "@P1 bra DONE;\n\t"
        "bra LAB_WAIT;\n\t"
        "DONE:\n\t}",
        "r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbarrier_test_wait_parity(
    mbar_addr: Int32, phase: Int32, *, loc=None, ip=None
) -> Int32:
    """Non-blocking test (1/0) whether the given phase parity of this CTA's
    mbarrier completed; never suspends the issuing thread."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int32(mbar_addr).ir_value(loc=loc, ip=ip),
                Int32(phase).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .pred P1;\n\t"
            "mbarrier.test_wait.parity.shared::cta.b64 P1, [$1], $2;\n\t"
            "selp.b32 $0, 1, 0, P1;\n\t}",
            "=r,r,r",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_s32_if(
    addr: Int64, fallback: Int32, do_load: Int32, *, loc=None, ip=None
) -> Int32:
    """``*addr`` (one global int32) when do_load != 0, else ``fallback``. The
    load is predicated inside the asm block, so a skipped load issues no
    memory request (it cannot be speculated ahead of the predicate)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Int32(fallback).ir_value(loc=loc, ip=ip),
                Int32(do_load).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .pred p;\n\tsetp.ne.s32 p, $3, 0;\n\t"
            "mov.b32 $0, $2;\n\t@p ld.global.s32 $0, [$1];\n\t}",
            "=&r,l,r,r",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mbarrier_try_wait_parity_hint(
    mbar_addr: Int32, phase: Int32, hint_ns: int, *, loc=None, ip=None
) -> Int32:
    """Test (1/0) whether the given phase parity of this CTA's mbarrier
    completed, suspending the issuing thread for at most about hint_ns
    nanoseconds while it has not (no issue slots spent spinning)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int32(mbar_addr).ir_value(loc=loc, ip=ip),
                Int32(phase).ir_value(loc=loc, ip=ip),
                Int32(hint_ns).ir_value(loc=loc, ip=ip),
            ],
            "{\n\t.reg .pred P1;\n\t"
            "mbarrier.try_wait.parity.shared::cta.b64 P1, [$1], $2, $3;\n\t"
            "selp.b32 $0, 1, 0, P1;\n\t}",
            "=r,r,r,r",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _clock_lo(*, loc=None, ip=None) -> Int32:
    """Low 32 bits of the SM cycle counter (wrapping differences are exact
    for intervals below 2^31 cycles)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [],
            "mov.u32 $0, %clock;",
            "=r",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


# (sequence size k, compare distance j) of a bitonic sort of 128 keys.
_BITONIC_STAGES_128 = tuple(
    (1 << kb, 1 << jb) for kb in range(1, 8) for jb in range(kb - 1, -1, -1)
)


class _BatchInitMbarrierArray(pipeline.MbarrierArray):
    """An mbarrier array that the kernel initializes in one batch.

    The DSL pipeline factories initialize every barrier array in its own
    warp-0 elect block: about 28 serialized blocks for this kernel's
    pipelines, ahead of every warp's first barrier wait. The kernel
    builds its CTA-local pipelines from these arrays (_cta_pipeline) and
    initializes all of them in a single elect block (_init_mbarrier_batch)
    ahead of the usual init fence."""

    def mbarrier_init(self, *args, **kwargs):
        return None


def _cta_pipeline(
    kind,
    mbar_batch: list,
    *,
    num_stages: int,
    producer_group,
    consumer_group,
    barrier_storage,
    tx_count: int = 0,
    init: bool = True,
):
    """The CTA-local (one-CTA cluster layout) pipeline ``kind.create`` would
    build, with its barriers queued in ``mbar_batch`` for
    _init_mbarrier_batch (``init=False`` leaves an unused pipeline's barriers
    uninitialized)."""

    if kind is pipeline.PipelineTmaUmma:
        ops = (pipeline.PipelineOp.TmaLoad, pipeline.PipelineOp.TCGen05Mma)
    elif kind is pipeline.PipelineUmmaAsync:
        ops = (pipeline.PipelineOp.TCGen05Mma, pipeline.PipelineOp.AsyncThread)
    elif kind is pipeline.PipelineAsyncUmma:
        ops = (pipeline.PipelineOp.AsyncThread, pipeline.PipelineOp.TCGen05Mma)
    else:
        assert kind is pipeline.PipelineAsync
        ops = (pipeline.PipelineOp.AsyncThread, pipeline.PipelineOp.AsyncThread)
    base = barrier_storage.align(min_align=8)
    full = _BatchInitMbarrierArray(
        barrier_storage=base,
        num_stages=num_stages,
        agent=(ops[0], producer_group),
        tx_count=tx_count,
    )
    empty = _BatchInitMbarrierArray(
        barrier_storage=base + num_stages,
        num_stages=num_stages,
        agent=(ops[1], consumer_group),
    )
    if init:
        mbar_batch.append(full)
        mbar_batch.append(empty)
    if kind is pipeline.PipelineTmaUmma:
        return kind(
            sync_object_full=full,
            sync_object_empty=empty,
            num_stages=num_stages,
            producer_mask=None,
            consumer_mask=None,
            is_leader_cta=True,
            cta_group=tcgen05.CtaGroup.ONE,
        )
    if kind is pipeline.PipelineAsync:
        return kind(
            sync_object_full=full,
            sync_object_empty=empty,
            num_stages=num_stages,
            producer_mask=None,
            consumer_mask=None,
        )
    return kind(
        sync_object_full=full,
        sync_object_empty=empty,
        num_stages=num_stages,
        producer_mask=None,
        consumer_mask=None,
        cta_group=tcgen05.CtaGroup.ONE,
    )


def _init_mbarrier_batch(mbar_batch: list, extra_barriers: list) -> None:
    """Initialize every queued barrier array and the extra (pointer, arrive
    count) barriers back to back; the caller runs it on one elected thread."""

    for barriers in mbar_batch:
        for stage in range(barriers.num_stages):
            cute.arch.mbarrier_init(
                barriers.get_barrier(stage), barriers.arrive_count
            )
    for barrier_ptr, arrive_count in extra_barriers:
        cute.arch.mbarrier_init(barrier_ptr, arrive_count)


@cute.jit
def decode_head_group_tile(
    tile_idx: Int32, num_splits: cutlass.Constexpr, head_groups: cutlass.Constexpr
) -> Tuple[Int32, Int32, Int32]:
    """Decode tile (query row * head_groups + head group) * splits + split."""
    group_tile, split_idx = decode_split_tile(tile_idx, num_splits)
    global_q = group_tile
    head_group = Int32(0)
    if cutlass.const_expr(head_groups == 2):
        global_q = group_tile >> Int32(1)
        head_group = group_tile & Int32(1)
    elif cutlass.const_expr(head_groups == 4):
        global_q = group_tile >> Int32(2)
        head_group = group_tile & Int32(3)
    return global_q, head_group, split_idx


@cute.jit
def decode_split_tile(
    tile_idx: Int32, num_splits: cutlass.Constexpr
) -> Tuple[Int32, Int32]:
    """Decode the supported fixed split caps without integer division."""
    global_q = tile_idx
    split_idx = Int32(0)
    if cutlass.const_expr(num_splits == 2):
        global_q = tile_idx >> Int32(1)
        split_idx = tile_idx & Int32(1)
    elif cutlass.const_expr(num_splits == 4):
        global_q = tile_idx >> Int32(2)
        split_idx = tile_idx & Int32(3)
    elif cutlass.const_expr(num_splits == 8):
        global_q = tile_idx >> Int32(3)
        split_idx = tile_idx & Int32(7)
    return global_q, split_idx


class NamedBarrierDecodeSm100(enum.IntEnum):
    """Named-barrier IDs retained from the shared SM100 attention layout."""

    TmemPtr = 2
    SoftmaxStats = 3
    KvIssue = 5
    KvInit = 7
    StoreEpilogue = 12


class SparseAttentionDecodeTp1Q8Kv8Sm100:
    """TP1 Q8KV8 paged decode and small-Q prefill on the SM100 instruction family."""

    def __init__(
        self,
        head_dim: int,
        head_dim_v: int = 192,
        qhead_per_kvhead: int = 128,
        n_block_size: int = 128,
        sparse_block_size: int = 16,
        variant: int = 1,
        use_tmem_load_reduce: bool = False,
        paged_kv: bool = True,
        single_sequence_direct_map: bool = False,
        contiguous_pages: bool = True,
        *,
        single_query: bool = False,
        emit_mxfp8: bool = False,
        mxfp8_scale_layout: str = "col_major",
    ):
        assert head_dim == 256 and head_dim_v == 192, (
            "SM100 dedicated kernel requires head_dim=256 and head_dim_v=192"
        )
        assert n_block_size == 128, "SM100 TP1 attention requires tile_n=128"
        assert sparse_block_size == 16, (
            "SM100 FP8 TP1 attention requires sparse_block_size=16"
        )
        assert n_block_size % sparse_block_size == 0, (
            "sparse kv block must divide physical tile_n"
        )
        assert not single_query or (
            paged_kv and variant == TP1_DECODE_SPLIT8_GROUPS4 and use_tmem_load_reduce
        ), "single-query decode requires the paged (8, 4) variant on SM103"
        assert not emit_mxfp8 or (
            paged_kv
            and tp1_decode_variant_shape(variant) == (1, 1)
            and not single_query
        ), "MXFP8 epilogue requires an unsplit paged decode variant"
        self.single_query = single_query
        self.emit_mxfp8 = bool(emit_mxfp8)
        assert mxfp8_scale_layout in ("col_major", "swizzled_128x4"), (
            f"unsupported mxfp8_scale_layout={mxfp8_scale_layout!r}; "
            "expected 'col_major' or 'swizzled_128x4'"
        )
        self.mxfp8_scale_layout = mxfp8_scale_layout
        qk_acc_dtype = cutlass.Float32
        pv_acc_dtype = cutlass.Float32
        mma_tiler = (qhead_per_kvhead, n_block_size, head_dim)
        self.qk_acc_dtype = qk_acc_dtype
        self.pv_acc_dtype = pv_acc_dtype
        assert qhead_per_kvhead == 128, (
            "SM100 sparse TP1 attention requires qhead_per_kvhead=128"
        )
        self.qhead_per_kvhead = qhead_per_kvhead
        self.n_block_size = n_block_size
        self.sparse_block_size = sparse_block_size
        self.gather_blocks_per_tile = n_block_size // sparse_block_size
        self.head_dim = head_dim
        self.head_dim_v = head_dim_v
        self.partial_o_padding = 4
        # Four FP32 padding elements skew successive partial-numerator rows by
        # four bank words during the distributed shared-memory reduction.
        self.partial_o_pitch = head_dim_v + self.partial_o_padding
        # DSMEM partial pushes load this many staged 16-byte vectors per
        # thread back to back before their st.async stores.
        self.push_load_batch = 7
        self.mma_tiler = mma_tiler
        self.cluster_shape_mn = (1, 1)
        self.tmem_warp_shape_mn = (4, 1)
        self.v_major_mode = cute.nvgpu.OperandMajorMode.MN
        self.softmax_tmem_load_repetition = 64
        self.tmem_load_reduce_repetition = 64
        # The flat small-Q schedules are SM103-only and always reduce unmasked
        # tile maxima with TMEM load-reduce.
        assert paged_kv or use_tmem_load_reduce, (
            "flat small-Q prefill requires TMEM load-reduce (SM103)"
        )
        self.use_tmem_load_reduce = use_tmem_load_reduce
        self.epilog_tmem_load_repetition = 16
        # Stream the in-place P tile to PV in two chunks. The explicit split is
        # expressed in PV-K elements (64 elements); the first-chunk handoff uses an
        # AsyncUmma pipe, while the S-stage release remains the tail-ready and
        # full-stage ownership handoff.
        self.pv_stream_split_k = 64
        self.pv_stream_ready_events = 1
        # 32-column exp2 fragments of the dense softmax whose FP32 row-sum
        # adds run after the step's P stores and stage release instead of
        # inside the exp2/E4M3 stream: the S -> P handoff (which gates the
        # PV trains) then carries only the scale FMA, exp2 and E4M3
        # conversion of those fragments. Every sum chain receives the same
        # pairs in the same order either way, so the deferral leaves the row
        # sum bit-identical.
        self.deferred_sum_fragments = (1, 2, 3)
        # Lazy softmax rebase: the running max only
        # moves when a tile max exceeds it by this log2 margin. The bias base
        # is 8.6 (slightly under log2(448)=8.807): the extra ~0.2 bit
        # of headroom also absorbs the lag-1 relay staleness.
        self.rebase_log2_margin = 4.6
        self.p_log2_bias = 8.6 - self.rebase_log2_margin
        self.softmax_stats_warps = 4
        # Always 16 warps — two 4-warp softmax groups own S stage 0/1
        # (even/odd steps), correction 8-11, MMA 12, load 13, page 14, empty 15.
        self.softmax_warp_ids = (0, 1, 2, 3, 4, 5, 6, 7)
        self.correction_warp_ids = (8, 9, 10, 11)
        # A one-row CTA owns exactly one query-token/split tile and a
        # multi-row CTA hands its rows over one at a time, so the page
        # producer and load consumer need one plan slot.
        self.topk_prefetch_stages = 1
        self.tmem_alloc_cols = SM100_TMEM_CAPACITY_COLUMNS
        self.threads_per_warp = 32
        self.tmem_s_offset = 0
        # The TMEM map is fixed: S stages 0-127/128-255 (stats cols 0-1 and P
        # cols 32-63 alias in place), O 256-447, 448-511 unused.
        self.tmem_o_offset = 256
        self.sparse_meta_stages = 16
        # One lane-resident register image of the full static-capacity TopK
        # row (128 entries over 32 lanes) lets the page warp overlap the row
        # read with the length/boundary loads.
        self.raw_topk_entries_per_lane = 4
        # A CTA works on one row at a time, so step-count and mask metadata
        # need one slot.
        self.sparse_work_slots = 1
        self.sparse_mask_chunks = n_block_size // 32
        head_groups = 1
        # Multi-row unsplit: one CTA per SM of the device the variant key
        # names (multi_row_sms), at most one per row (SM103), or ceil(rows /
        # 2) (ceil(rows / 4)) CTAs for a two-wave (four-wave) plan that keeps
        # at least 4/5 of the SMs (SM100) (_launch); CTA b serves one virtual
        # slot per wave of the grid
        # (_mr_slot), keeping TMEM, barriers and pipelines across its rows.
        # Rows after the first stream their Q through the KV ring and
        # translate pages through global memory. Slot v is the v-th row of the
        # plan in decreasing TopK step count (ties by row index), an order
        # every CTA derives after the PDL wait from all rows' TopK lengths
        # (_mr_build_schedule), so the snake of slots balances the CTAs'
        # actual work across the whole plan.
        self.multi_row_sms, mr_order_rows = (
            tp1_decode_variant_multi_row(variant) if paged_kv else (0, 0)
        )
        self.multi_row = self.multi_row_sms > 0
        if self.multi_row:
            # Multi-row CTAs keep every row-sum add in the exp2/E4M3 stream.
            self.deferred_sum_fragments = ()
        # SM103 multi-row startup and epilogue (gated like the other SM103-only
        # paths; SM100 multi-row builds keep the base order): no provisional
        # page-table staging ahead of the row-order reads (slot zero's row is
        # staged once, right after the order), and one output slab per
        # 64-column panel.
        self.mr_sm103 = self.multi_row and use_tmem_load_reduce
        # SM103 multi-row softmax row ends: group 1 arrives at the row-end
        # rendezvous right after it read the row's last group-0 relay (ahead
        # of its last softmax step), and only group 0 waits there (before it
        # publishes the next row's step-zero max), so group 0 starts the next
        # row without waiting for group 1's last softmax step. Every relay
        # write still follows the other group's read of the previous value.
        # SM100 keeps the full rendezvous.
        self.mr_relay_early = self.mr_sm103
        # Step-count keys of the row order (a row runs 1..16 steps) and its
        # row capacity (the variant's order, 1024 or 2048 rows) in 32-row
        # chunks.
        self.mr_sort_keys = 16
        self.mr_sort_chunks = mr_order_rows // 32
        self.mr_max_rows_per_cta = (
            -(-mr_order_rows // self.multi_row_sms) if self.multi_row else 1
        )
        if paged_kv:
            # The paged variant key carries (KV split ranks, head groups).
            max_splits, head_groups = tp1_decode_variant_shape(variant)
            assert not self.multi_row or (
                max_splits == 1 and head_groups == 1
            ), "the multi-row order is an unsplit variant"
            assert max_splits in (1, 2, 4, 8), (
                "decode supports split counts 1, 2, 4, and 8"
            )
            assert head_groups in (1, 2, 4) and (
                head_groups == 1 or max_splits > 1
            ), "head groups require a split decode variant"
            assert max_splits != 4 or head_groups > 1, (
                "split-4 decode requires head groups"
            )
            assert max_splits != 8 or head_groups == 4, (
                "split-8 decode runs four strided head groups"
            )
            assert not single_sequence_direct_map, "paged decode has no batch search"
        else:
            # The flat schedules run one head group, so their variant code is
            # the KV split count.
            max_splits = variant
            assert max_splits in (1, 4), "prefill supports split counts 1 and 4"
        self.max_splits = max_splits
        self.split_kv = max_splits > 1
        # Each (query row, head group) cluster merges and stores only its
        # qhead_per_kvhead / head_groups heads.
        self.head_groups = head_groups
        self.paged_kv = paged_kv
        # Paged split decode (head groups, or split 2) pushes every group
        # row's FP32 partial and (max, sum) pair into its owner rank's
        # dedicated receive slot. The owner's receive mbarrier
        # (async_push_merge below) publishes the slots, owners merge from local
        # shared memory, and no peer access follows, so no exit rendezvous is
        # needed.
        # Rank r owns group heads [r * owner_heads, (r + 1) * owner_heads).
        self.group_push_merge = paged_kv and (head_groups > 1 or max_splits == 2)
        if self.group_push_merge:
            group_heads = qhead_per_kvhead // head_groups
            assert group_heads % 32 == 0 and group_heads % max_splits == 0, (
                "head-group push merge needs warp-aligned groups"
            )
            self.push_owner_heads = group_heads // max_splits
            # Split-2 groups spread the single remote span over all four
            # correction warps and merge their own rows in place; wider
            # clusters keep one owner span per correction warp.
            self.push_skip_self = max_splits == 2
            assert not self.push_skip_self or max_splits == 2
            # Owned heads spread over the softmax warps (split-8 owners
            # hold four heads: one per warp of the first softmax warpgroup).
            self.push_merge_warps = min(
                len(self.softmax_warp_ids), self.push_owner_heads
            )
            assert self.push_owner_heads % self.push_merge_warps == 0 and (
                self.push_merge_warps % 4 == 0
            ), "head-group push merge spreads owned heads over whole warpgroups"
        # Strided head groups: group g owns, in every 32-lane TMEM quadrant q,
        # the lanes [g * group_lanes, (g + 1) * group_lanes), i.e. heads
        # 32 q + g * group_lanes + j. All four softmax warps then hold owned
        # rows, and 16-lane TMEM loads spread each owned row over two (two
        # groups, .16x64b) or four (four groups, .16x256b) threads, so a
        # softmax thread exponentiates only owned scores (64 or 32 per step
        # instead of 128). Rows outside the group are never read back: their
        # P is left stale and their correction delta is published as zero.
        # With split 4, owner rank q's heads are exactly quadrant q's group
        # lanes, so every push span stays contiguous. With split 2, owner rank
        # r owns the group lanes of quadrants 2r and 2r + 1; each quadrant's
        # lanes then form one contiguous half of that owner's receive slot.
        self.strided_groups = self.group_push_merge and (
            max_splits in (4, 8) or (max_splits == 2 and head_groups > 1)
        )
        # Split-8 (four groups): owner rank r owns half (r / 4) of quadrant
        # (r % 4)'s 8 group lanes, so each quadrant's group lanes are split
        # over two owners and correction warp q pushes owners q and q + 4.
        self.owners_per_quadrant = 1
        if self.strided_groups:
            self.group_lanes = 32 // head_groups
            # Quadrants whose group lanes one owner rank merges.
            self.quadrants_per_owner = self.push_owner_heads // self.group_lanes
            if max_splits == 8:
                self.owners_per_quadrant = max_splits // 4
                assert (
                    self.owners_per_quadrant * self.push_owner_heads
                    == self.group_lanes
                )
            else:
                assert (
                    self.quadrants_per_owner * self.group_lanes
                    == self.push_owner_heads
                )
                assert self.quadrants_per_owner * max_splits == 4
        # Every paged push-merge variant (including strided split-4 with two
        # groups, which loads its own full Q tile instead of a cluster Q
        # multicast) publishes its pushes with st.async onto the owner's
        # receive mbarrier (complete_tx bytes) instead of a cluster
        # rendezvous: an owner merges as soon as every byte addressed to it
        # has landed, independent of the other ranks' remaining warps. Every
        # DSMEM access is such a push into a live owner (an owner waits for
        # all its bytes before it merges and exits), so no exit rendezvous is
        # needed either.
        self.async_push_merge = self.group_push_merge
        # Strided split-4/8 ranks push their owners' rows in two column
        # rounds right behind the two O drain rounds (columns 0-127 after the
        # first TMEM load round, 128-191 after the second), so the first
        # round's st.async pushes overlap the second TMEM load and staging.
        # Only the 192 numerator floats of a row travel (not the row pitch
        # padding), so an owner expects (head_dim_v + 2) floats per pushed
        # row. The FP32 values, their receive slots and the merge order are
        # unchanged.
        self.push_rounds = (
            self.async_push_merge
            and self.strided_groups
            and max_splits in (4, 8)
        )
        # Strided split-4 owners with two head groups merge their own rows
        # straight from the staging allocation (where correction warp q ==
        # rank staged them), like the split-2 owners: the own span never
        # travels through the cluster store path, which leaves the push loop
        # the remote spans only. Its receive slot stays allocated and unused.
        # The receive gate publishes the staged rows as it publishes the own
        # statistics. The four-group (4, 4) variant keeps its own-span copy.
        self.merge_own_in_place = (
            self.group_push_merge
            and self.strided_groups
            and max_splits == 4
            and head_groups == 2
        )
        # Strided split-8 with four head groups: when split rank zero is the
        # only rank with TopK steps (at most eight live blocks), it normalizes
        # its group's rows straight from the O drain and stores them, so no
        # partial is pushed and no rank merges (one source has nothing to
        # merge: the push merge would scale it by exp2(0) == 1 and divide by
        # the same FP32 sum; only an exact -0 numerator column keeps its sign
        # here where the merge's fma yields +0). The (4, 4) variant keeps the push merge: the
        # extra drain branch costs its full-TopK rows more than it saves.
        self.direct_single_split = (
            self.async_push_merge
            and self.strided_groups
            and self.head_groups == 4
            and self.max_splits == 8
        )
        # Strided split-8 with four head groups merges progressively: each
        # rank pushes its rows' (max, sum) pairs first, then the two column
        # rounds of the O drain, and owners hold one receive gate per round
        # (gate A: the statistics and columns 0-127, gate B: columns
        # 128-191). An owner normalizes and stores columns 0-127 once gate A
        # completed, while the round-B pushes are still in flight, and the
        # merge warps (the first softmax warpgroup) enter the merge right
        # after their softmax instead of after the correction role's whole
        # epilogue. The FP32 values, their receive slots, the merge's
        # operations and their order are unchanged.
        self.progressive_merge = (
            self.single_query
            and self.async_push_merge
            and self.strided_groups
            and self.head_groups == 4
            and self.max_splits == 8
        )
        # Paged KV pages hold 128 tokens: logical block b of a request lives at
        # block b % blocks_per_page of page page_table[request, b / blocks_per_page].
        self.blocks_per_page = 128 // sparse_block_size
        self.page_block_shift = self.blocks_per_page.bit_length() - 1
        # Every schedule issues one 4-KiB TMA per 16-token KV block (8 per
        # 128-token step instead of 32 K64 chunks) and one 32-KiB Q box; the
        # flat schedules also pre-issue the TopK row and allocate TMEM before
        # the cluster wait.
        # Peer statistics are paired (max, sum) for one 64-bit DSMEM load.
        self.paired_split_stats = self.split_kv
        # Paged decode always flushes the final pre-acquired stats slot; the
        # flat split schedules leave it uncommitted.
        self.flush_terminal_stats = paged_kv or not self.split_kv
        # Flat split-1 folds its always-true work predicate to a constant.
        self.guard_cta_work = paged_kv or self.split_kv
        self.single_sequence_direct_map = single_sequence_direct_map
        # Page-pool layout (static, chosen from the pool's page stride): pages
        # back to back (stride 128 * D bytes) gather with one flat TMA over
        # the pool's 16-token blocks; any other page stride gathers through a
        # (token-in-page, page) TMA that carries the runtime page stride. The
        # extra page dimension costs a few hundred nanoseconds of startup
        # latency on the short cluster variants, so contiguous pools keep the
        # flat descriptor.
        self.contiguous_pages = contiguous_pages
        # Contiguous-pool builds of the single-query (8, 4) variant and, on
        # SM103, of every other variant but the ungrouped split 2 (unsplit,
        # multi-row and the head-group variants (4, 4), (4, 2), (2, 2), whose
        # two-box issue spills in the (2, 2) build) gather each 16-token
        # block with one 4-D TMA box (feature-in-chunk,
        # token-in-half, K64 chunk, half): the box walks the block's 4 KiB
        # stage image in its own address order, so a block is one
        # transaction instead of one per 8-token half, which halves the load
        # warp's issue sequence on the TopK -> KV chain and in every later
        # stage. The bytes, their shared-memory placement and the
        # out-of-bounds dead block are unchanged.
        self.kv_block_tma_4d = (
            paged_kv
            and contiguous_pages
            and (
                self.single_query
                or (
                    use_tmem_load_reduce
                    and not (self.head_groups == 1 and self.max_splits == 2)
                )
            )
        )
        # Strided split-8 (four head groups): a KV stage lands as two halves
        # on two barriers (blocks 0-3 on a per-stage half barrier, blocks 4-7
        # on the pipeline's full barrier, 16 KiB each), and each QK train is
        # issued as two N=64 trains, the first as soon as its half landed.
        # The gather streams a stage in over several hundred cycles, so the
        # first half's train overlaps the second half's transfer. Same FP8
        # operands, same FP32 accumulation per score; only the issue split
        # along the token dimension changes.
        self.qk_split_n = False
        # Paged decode runs its whole launch-static prologue (barrier init,
        # TMEM allocation, descriptor prefetch, page-table staging) before
        # the PDL wait. Every schedule allocates the full TMEM capacity at
        # column zero ahead of its roles.
        # The plan-owned page-table row of the CTA's request is staged in the
        # not-yet-used KV allocation before the PDL wait. Rows wider than this
        # translate only the selected entries through global memory: a CTA
        # uses at most 128 entries, and staging a capacity-wide row (8192
        # columns at 1M) costs serialized load passes ahead of the first KV
        # gather.
        self.page_table_smem_entries = 2048
        # L2 eviction policy of the paged KV gather (TMA .L2::cache_hint
        # createpolicy encoding of evict_first, fraction 1.0). Every paged
        # variant gathers evict-first: the CTAs that read a selected block
        # (the head groups and rows of its request) gather it at about the
        # same time, so it need not outlive that burst, and evict-first keeps
        # it from displacing the TopK, length, page-table and Q lines the
        # other CTAs' startup chains still read.
        self.kv_l2_cache_policy = 0x12F0000000000000
        self.kv_l2_evict_first = paged_kv
        # Register pressure of the (2, 2) variant (the only spilling
        # one): holding the early block IDs in its load warp across the
        # prologue pushes it past the earlier spill baseline, so it translates
        # in its load loop; its strided-page build (which also carries the
        # runtime page stride) keeps the TopK reads after the common PDL wait
        # as well.
        self.early_kv_translate_ok = not (
            paged_kv and self.max_splits == 2 and self.head_groups == 2
        )
        self.early_topk_read = self.early_kv_translate_ok or contiguous_pages
        # The unsplit one-row variant (no cluster wait to translate behind)
        # issues the page-table loads of its early TopK row in the prologue,
        # as soon as the row lands; the translation in load_loop consumes
        # them instead of starting its own dependent DRAM round trip after the
        # prologue. The clustered one-row variants translate the row
        # completely before their cluster wait (early_kv_translate).
        self.early_page_loads = (
            paged_kv and max_splits == 1 and self.multi_row_sms == 0
        )
        # One-row paged variants: the otherwise idle spare warp prefetches the
        # plan's whole page table into L2 at CTA entry (each CTA of the grid
        # one contiguous slice of its lines), so the load warp's dependent
        # page-table reads, issued once its TopK row lands, hit L2 instead
        # of DRAM. It reads only plan-owned data (allowed before the PDL wait),
        # touches no TopK value and loads nothing into registers. Plans whose
        # table exceeds this many 128-byte lines per CTA skip it.
        self.page_table_l2_prefetch = paged_kv and (
            not self.multi_row or use_tmem_load_reduce
        )
        self.page_table_l2_prefetch_max_lines = 128
        # The same spare warp also prefetches the table's first lines (one per
        # lane: 1024 page columns, 128K tokens of the first request) into its
        # SM's L1, so a TopK row whose pages lie there translates with L1 hits
        # instead of an L2 round trip once it lands. Plan-owned data only;
        # wider tables read their remaining columns from L2 as before.
        self.page_table_l1_prefetch_lines = 32
        # SM103 one-row variants other than the single-query (8, 4) one take
        # the same L1 prefetch on single-request plans (runtime: a one-row
        # page table).
        self.page_table_l1_prefetch_one_row = (
            paged_kv
            and use_tmem_load_reduce
            and not self.multi_row
            and not single_query
        )
        # One-row (8, 4) variant: QK reads, through the M=64 TS MMA, only the
        # 32 Q rows of the CTA's head group that matter (heads 32 q + 8 g + j);
        # the other TMEM A rows feed only non-owned S / P / O lanes, which are
        # never read back. Its Q TMA therefore loads just those rows: one
        # 2-KiB box (8 rows x 256 B) per quadrant instead of the 32-KiB tile,
        # into Q staging whose 8-row SW128 atoms keep their two K halves
        # adjacent (Q -> TMEM copy descriptor SBO 2048 B, K half at +1 KiB).
        # The FP8 Q values each owned row's QK consumes are unchanged.
        self.q_owned_rows = (
            self.single_query
            and paged_kv
            and not self.multi_row
            and self.max_splits == 8
            and self.head_groups == 4
        )
        # No per-row insertion choice keyed on the TopK length on the
        # contiguous-pool builds: a short length says nothing about the
        # context length (only topk_length is authoritative), so every row
        # gathers evict-first like the other variants. The SM103
        # strided-pool split-2 build (which also carries the runtime page
        # stride through its gathers, and whose static evict-first issue form
        # exceeds the 64-register load role and spills) gathers every row
        # with normal L2 insertion instead: the same rule for every TopK
        # length. The SM100 build keeps the per-row choice.
        strided_split2 = (
            paged_kv
            and not self.multi_row
            and max_splits == 2
            and head_groups == 1
            and not contiguous_pages
        )
        self.kv_gather_normal_l2 = strided_split2 and use_tmem_load_reduce
        self.kv_l2_policy_per_row = strided_split2 and not use_tmem_load_reduce
        # Q tiles and output stores are read / written once per row by the
        # row's CTAs, so they stream evict-first at every row count (the
        # threshold stays a row count: it depends only on the call's rows).
        self.stream_q_o_min_rows = 1
        # Paged decode runs QK as a TS MMA: Q is copied once from shared to
        # tensor memory (tcgen05.cp, columns 448-511 that the TMEM map leaves
        # unused) so every QK train reads only K from shared memory instead
        # of both operands. The FP8 values and FP32 accumulation are unchanged.
        # The ungrouped variants and the strided head-group variants take it.
        self.qk_a_tmem = paged_kv and (head_groups == 1 or self.strided_groups)
        self.tmem_q_offset = 448
        # Strided head groups own rows only in one 16-lane half of every
        # 32-lane TMEM subpartition (half = group // 2 with four groups, the
        # group itself with two). A 1-CTA M=64 UMMA keeps rows in exactly
        # those half-subpartitions (row r -> lane 32 (r / 16) + r % 16, plus
        # a 16-lane address offset for the upper half), with the TMEM A
        # operand at the same lanes. So the strided variants issue their QK
        # and PV trains as M=64 TS MMAs on the owned half: half the MMA work
        # of M=128, while S, P and O of every owned row keep their TMEM lane
        # and column, so the softmax, correction and epilogue are unchanged.
        # The FP8 operands and FP32 accumulation are unchanged.
        self.mma_m64 = self.strided_groups
        self.mma_issue_m = 64 if self.mma_m64 else qhead_per_kvhead
        if (
            paged_kv
            and not self.strided_groups
            and max_splits == 1
            and not self.multi_row
        ):
            # Unsplit one-row dense paged softmax: publish P for the first 96
            # tokens of a step, so the PV train streams three K32 phases
            # behind the softmax and only one remains after the full P lands.
            # Split 2 keeps the 64-token halves: its PV trains are shorter
            # than its softmax, so the earlier full-P handoff of the halves
            # wins there. The multi-row variant (compute bound, many rows per
            # CTA) keeps the 64-token halves as well. (The strided softmax
            # publishes fixed 64-token halves.)
            self.pv_stream_split_k = 96
        # Multi-row row prestart poll: longest suspension (ns) of the MMA
        # warp between polls of the next row's KV0 stage and this row's last
        # P-ready event, and the poll window (SM cycles after this row's
        # next-to-last PV issue) within which a landed next row still
        # prestarts: a later Q copy and QK0 would run into this row's last PV
        # (and hold its KV stage release) instead of hiding under its softmax.
        self.prestart_poll_ns = 64
        self.prestart_poll_cycles = 512
        # SM103 one-row unsplit CTAs stagger the fresh-ring
        # burst of their first row: every deeper stage is issued this many
        # SM cycles after the previous one, so the first stage of every CTA
        # of the wave reaches memory ahead of the deeper stages of the
        # others and lands sooner. The gathered blocks, their order and
        # their stages are unchanged; later stages issue as ring slots free.
        self.kv_burst_pace_cycles = (
            400
            if (
                paged_kv
                and use_tmem_load_reduce
                and max_splits == 1
                and not self.multi_row
            )
            else 0
        )
        # SM103 ungrouped split 2 over back-to-back pages: each rank sweeps
        # its own full history steps in ascending physical block order (as
        # the unsplit one-row variant sweeps the whole row), sorted once its
        # first two stages are issued. The rows of a request run in one wave,
        # so a block they share is gathered by their ranks at about the same
        # time and the later gathers hit L2. Each rank permutes only blocks of
        # its own step range (exact for any TopK order).
        self.split2_sort_history = (
            paged_kv
            and use_tmem_load_reduce
            and contiguous_pages
            and self.max_splits == 2
            and self.head_groups == 1
        )
        # SM103 multi-row CTAs over back-to-back pages sweep their first row's
        # history steps in ascending physical block order (the one-row
        # unsplit sweep, sorted while that row's first two stages land);
        # later rows keep TopK order, so no row change waits on a sort.
        self.mr_sort_first_row = (
            self.multi_row and use_tmem_load_reduce and contiguous_pages
        )

    def _setup_attributes(self):
        # The masked step-zero softmax path consumes kv16 mask metadata;
        # other sparse configurations are not implemented by this kernel.
        assert self.sparse_block_size == 16 and self.topk_capacity == 128, (
            "SM100 FP8 TP1 attention requires sparse_block_size=16 and "
            "topk_capacity=128 (kv16 step-reorder bitmask path)"
        )
        warp_base = self.correction_warp_ids[-1] + 1
        self.mma_warp_id = warp_base
        self.load_warp_id = warp_base + 1
        self.page_warp_id = warp_base + 2
        self.spare_warp_id = warp_base + 3
        self.threads_per_cta = self.threads_per_warp * (warp_base + 4)
        # Epilogue: all 4 correction warps stage sO (or publish the split
        # partial output), then one warp issues a coalesced TMA bulk store.
        self.epilog_barrier = WarpRoleBarrier(
            barrier_id=int(NamedBarrierDecodeSm100.StoreEpilogue),
            num_threads=self.threads_per_warp * 4,
        )
        # SM103 one-row unsplit CTAs stage each of the three 64-column output
        # panels in its own slab (as the SM103 multi-row CTAs do), with the
        # final (m_g, sum_g) statistics in a dedicated slot instead of the tail
        # of the Q/O allocation: the last panel does not wait for the first
        # panel's bulk store to finish reading its slab before the correction
        # warps stage it. Same FP32 scale, BF16 rounding and output bytes.
        self.o_slab_per_panel = (
            self.paged_kv
            and self.use_tmem_load_reduce
            and not self.split_kv
            and not self.multi_row
        )
        # The relay uses one rendezvous after both softmax groups finish the
        # work tile and needs no per-step empty credits.
        self.relay_tile_barrier = WarpRoleBarrier(
            barrier_id=int(NamedBarrierDecodeSm100.SoftmaxStats),
            num_threads=self.threads_per_warp * len(self.softmax_warp_ids),
        )
        # Paged decode: right after the PDL wait the softmax and correction
        # warps hold at this barrier until the load warp has issued its
        # first KV stage, so their role setup does not compete for issue
        # slots with the TopK -> block-ID -> TMA chain that gates every CTA.
        # None of them has work before that stage lands. With TS QK the MMA
        # warp does have such work (the Q copy into TMEM, gated only by the
        # Q TMA) and reads nothing the barrier publishes, so it proceeds.
        self.kv_issue_mma_free = self.paged_kv and self.qk_a_tmem
        # One-row clustered paged CTAs issue their (fresh-ring) KV stages
        # right after the TopK row is translated, ahead of the entry cluster
        # rendezvous: the KV gather is CTA-local (this CTA's stages, this
        # CTA's barriers), and only the DSMEM merge needs the cluster wait.
        # Warp 0's mbarrier initialization (fenced by pipeline_init_arrive)
        # is published to the load warp by this two-warp named barrier.
        # On SM103 the (4, 4) one-row variant (which translates its TopK
        # before the rendezvous) issues the same way: its first KV stages do
        # not wait for the slowest cluster peer's prologue. The (4, 2)
        # build keeps the rendezvous (its early load role spills), and so
        # does split 2.
        self.early_kv_issue = (
            (
                self.single_query
                or (
                    self.use_tmem_load_reduce
                    and self.max_splits == 4
                    and self.head_groups == 4
                )
            )
            and self.paged_kv
            and not self.multi_row
            and self.split_kv
            and self.early_topk_read
            and self.early_kv_translate_ok
            and not self.early_page_loads
        )
        self.kv_init_barrier = WarpRoleBarrier(
            barrier_id=int(NamedBarrierDecodeSm100.KvInit),
            num_threads=self.threads_per_warp * 2,
        )
        # Early-issue CTAs of a single-request plan (a one-row page table,
        # so every row's request is row 0) load page-table columns 0..127
        # beside their TopK row at entry, four per load-warp thread, and
        # translate the TopK entries on those pages through register
        # shuffles instead of a dependent page-table round trip; entries
        # on other pages (and other plans) read the table as before.
        self.page_table_head = (
            self.early_kv_issue and self.strided_groups and self.single_query
        )
        # The unsplit one-row page-table register head (single-request plans
        # translating TopK entries on the row's first 128 pages through
        # shuffles) stays off: its per-entry shuffles and predicated loads,
        # compiled into every unsplit build, put multi-request unsplit rows
        # behind the base path by more than they save on single-request rows.
        self.unsplit_page_table_head = False
        # Split-8 early-issue CTAs run at most two plan steps (16 TopK
        # entries): lane 8 j + seg translates segment seg of the CTA's j-th
        # plan step (one entry per lane instead of four entries of the whole
        # row), and the stage gathers read those lanes.
        self.rank_translate = self.page_table_head and self.max_splits == 8
        # Split-8 ranks run at most two steps (one per softmax group), so
        # group 1 runs at most its step 1. It loads that step's S tile and
        # reduces the tile maximum before it waits for group 0's step-zero
        # running max (the relay only enters the rebase decision), so the
        # relay hand-off does not serialize group 1's TMEM load behind
        # group 0's step. The values and their order are unchanged.
        self.defer_wg1_relay = (
            self.single_query and self.strided_groups and self.max_splits == 8
        )
        # Split-8 progressive pushes stage and push each round in 64-column
        # sub-blocks, so the first DSMEM pushes leave right after the O drain
        # instead of behind the whole round's staging. Same bytes, slots,
        # gates and values.
        self.push_sub_chunks = 8
        self.kv_issue_barrier = WarpRoleBarrier(
            barrier_id=int(NamedBarrierDecodeSm100.KvIssue),
            num_threads=self.threads_per_warp
            * (warp_base + (1 if self.kv_issue_mma_free else 2)),
        )
        self.tmem_alloc_barrier = WarpRoleBarrier(
            barrier_id=int(NamedBarrierDecodeSm100.TmemPtr),
            num_threads=self.threads_per_warp
            * (1 + len(self.softmax_warp_ids) + len(self.correction_warp_ids)),
        )
        # Flat small-Q per-SMSP register budget: 200+200+64+48 = 512 exactly
        # (paged variants rebalance below).  Native P packing
        # and the single-delta handoff make the always-hot softmax role a
        # better owner of these 16 registers than the lazy-rebase correction
        # role; the 48-reg load/page budget remains unchanged.
        self.num_regs_softmax = 200
        self.num_regs_correction = 64
        self.num_regs_other = 48
        if self.paged_kv:
            # Paged dense steps fit 192 softmax registers; the freed 16 per
            # SMSP go to the MMA/load/page roles: 192+192+64+64 = 512.
            self.num_regs_softmax = 192
            self.num_regs_other = 64
            if self.max_splits == 2 and self.head_groups == 1:
                # Ungrouped split-2 correction warps also run the DSMEM push
                # merge and the O drain: 176+176+96+64 = 512.
                self.num_regs_softmax = 176
                self.num_regs_correction = 96
        if self.paged_kv and not self.split_kv:
            # Unsplit CTAs (one row per CTA, or the multi-row grid of up to
            # one CTA per SM) take the whole register file like the split
            # variants (no .maxnreg cap) and spend the extra 16 registers
            # per thread on the softmax, correction and single-thread-issue
            # roles.
            if self.multi_row and self.use_tmem_load_reduce:
                # SM103 multi-row CTAs drain each row's O in 32-column TMEM
                # loads (one load pair per 64-column output panel), so the
                # next row's PV0 gets O back sooner: 176+176+96+64 = 512.
                self.num_regs_softmax = 176
                self.num_regs_correction = 96
                self.num_regs_other = 64
                self.epilog_tmem_load_repetition = 32
            elif self.multi_row:
                # The compute-bound multi-row grid keeps the softmax-heavy
                # budget and the 16-column unit-end O drain:
                # 192+192+64+64 = 512 per SMSP (no spills).
                self.num_regs_softmax = 192
                self.num_regs_correction = 64
                self.num_regs_other = 64
            else:
                # The one-row unit-end epilogue drains O in 32-column TMEM
                # loads (one load pair per 64-column output panel): half the
                # TMEM round trips of 16-column chunks, and the last panel's
                # pair lands before any slab-reuse wait, so O is released
                # without waiting on an earlier panel's bulk store:
                # 168+168+112+64 = 512 per SMSP.
                self.num_regs_softmax = 168
                self.num_regs_correction = 112
                self.num_regs_other = 64
                self.epilog_tmem_load_repetition = 32
        # TMEM columns per partial-epilogue drain load (loads are paired).
        self.partial_epilog_tmem_cols = self.epilog_tmem_load_repetition
        if self.strided_groups:
            # Strided head groups hold at most 64 owned scores per softmax
            # thread, so the softmax role cedes registers per SMSP to the
            # single-thread-issue roles (MMA, load, page) and the correction
            # epilogue, whose paired 32-column O drain needs three TMEM load
            # round trips instead of six: 168+168+96+80 = 512.
            self.num_regs_softmax = 168
            self.num_regs_correction = 96
            self.num_regs_other = 80
            if self.max_splits == 2 and self.contiguous_pages:
                # The (2, 2) contiguous-pool build drains eight steps of O
                # per rank through its correction epilogue (O drain, push
                # merge): 8 more registers per SMSP move there from each
                # softmax warpgroup, 160+160+112+80 = 512, which keeps that
                # role out of local memory.
                self.num_regs_softmax = 160
                self.num_regs_correction = 112
            self.partial_epilog_tmem_cols = 32
        # Split-4 merge runs on the two high-register softmax warpgroups.
        # Preloading every peer row lets DSMEM latency overlap the statistics
        # shuffle chain instead of serializing one load behind every FMA.
        self.k_tile = 64
        self.mma_tiler_qk = (
            self.mma_tiler[0],
            self.mma_tiler[1],
            self.k_tile,
        )
        self.iterations_qk = self.head_dim // self.k_tile
        self.kv_chunks_per_stage = self.iterations_qk
        # Shared-memory K stages covered by one KV pipeline barrier: one
        # block-contiguous stage image.
        self.kv_barrier_k_stages = 1
        self.half_block_tokens = 8
        self.mma_tiler_pv = (
            self.mma_tiler[0],
            self.head_dim_v,
            self.mma_tiler[1],
        )
        self.block_tiler_pv = self.mma_tiler_pv
        self.iterations_pv = self.head_dim_v // self.mma_tiler_pv[1]
        self.tma_sparse_block_size = self.sparse_block_size
        self.tma_blocks_per_tile = self.n_block_size // self.tma_sparse_block_size
        # The full 128x256 FP8 Q tile is one legal 32 KiB TMA box.  A single
        # stage removes the second TMA issue/readiness handshake while every
        # QK K64 chunk continues to read the same shared-memory image.
        self.q_load_tiler = (
            self.mma_tiler_qk[0],
            self.mma_tiler_qk[1],
            self.head_dim,
        )
        self.q_data_stages = 1
        self.q_stage = 1
        # FP8 K and V share one physical SMEM tile and one TMA pipeline.
        # Q and the epilogue output tile have disjoint lifetimes in this
        # one-token CTA. Two 64-column output slabs plus temporal
        # final-stat aliasing keep their allocation at Q's 32 KiB footprint,
        # funding a sixth 32 KiB unified-KV stage while overlapping output
        # staging with the first TMA store.
        # Match the stage ring to each split train. The unsplit path may
        # traverse the complete decode sequence; five stages keep 160 KiB of
        # gather cover and fund the SMEM correction-delta ring. Split-2 trades
        # its sixth stage for the same two-stage FP32 correction-delta ring.
        # SM103 ungrouped split-2 CTAs land their Q tile in KV ring stage 0
        # (armed on the stage's full barrier like a gather): Q is dead once
        # copied into TMEM, so the stage returns to the ring and the Q/O
        # allocation becomes a fifth KV stage at the same shared-memory
        # footprint (one more step of gather cover on the eight-step train).
        # The split mailbox still aliases the ring after the last PV (every
        # gather landed and was consumed), and the final statistics take
        # their own slot (stage 0 may still hold the last step's V).
        self.q_in_ring = (
            self.paged_kv
            and self.use_tmem_load_reduce
            and self.qk_a_tmem
            and not self.multi_row
            and self.max_splits == 2
            and self.head_groups == 1
            and not self.single_query
        )
        if self.paged_kv:
            # The unsplit paged path may traverse the complete decode sequence.
            self.kv_stage = 4 if self.max_splits in (2, 4, 8) else 5
            if self.q_in_ring:
                self.kv_stage = 5
            # Split-2 with two head groups runs eight steps per rank but holds
            # only a one-source, 32-head receive buffer, so it funds a fifth
            # stage: one more step of gather cover on its eight-step train.
            if self.max_splits == 2 and self.head_groups == 2:
                self.kv_stage = 5
        else:
            self.kv_stage = 4 if self.max_splits == 4 else 5
        self.qk_acc_stage = 2
        # Per-stream stats pipeline depth (2 keeps softmax ahead of correction).
        self.s_corr_stage = 2
        self.mma_corr_stage = 1
        # All variants publish the per-step correction delta through the SMEM
        # ring: it replaces the unsplit path's per-step TMEM delta store and
        # its blocking wait::st in the softmax body (plus the TMEM load and
        # its wait in correction). The unsplit variant funds the 2-KiB ring
        # by running five 32-KiB KV stages instead of six.
        self.corr_delta_smem_elems = 2 * self.s_corr_stage * self.qhead_per_kvhead
        # Repetition is restricted to powers of two. Split and paged variants
        # keep Rep8 for their asymmetric per-CTA ranges; the flat unsplit
        # variant publishes two aligned 16-column halves with Rep16.
        self.p_store_repetition = 8 if self.split_kv or self.paged_kv else 16
        self.qk_split_n = (
            self.kv_block_tma_4d
            and self.qk_a_tmem
            and self.strided_groups
            and self.max_splits == 8
        )
        self.qk_split_tokens = self.n_block_size // 2

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mKV: cute.Tensor,
        mLogicalTopkIndices: cute.Tensor,
        mTopkLength: cute.Tensor,
        mLocalValidTokens: cute.Tensor,
        mRowRequest: cute.Tensor,
        mPageTable: cute.Tensor,
        mO: cute.Tensor,
        softmax_scale: Float32,
        stream: cuda.CUstream = None,
    ):
        """Launch paged decode; flat small-Q prefill enters through
        ``SmallQPrefillTp1Q8Kv8Entry``.

        Every query row is an independent 128-head problem: ``mRowRequest``
        names the request (page-table row) of each row and
        ``mLocalValidTokens`` its live tokens in the local block, so rows of
        one launch may belong to requests of any query count. ``mKV`` is the
        ``[pages, 128, D]`` page pool with a runtime page stride.
        """
        if cutlass.const_expr(not self.paged_kv):
            raise RuntimeError("flat small-Q prefill uses SmallQPrefillTp1Q8Kv8Entry")
        if cutlass.const_expr(self.emit_mxfp8):
            raise RuntimeError("MXFP8 paged decode uses Mxfp8DecodeTp1Q8Kv8Entry")
        self._launch(
            mQ,
            mKV,
            mLogicalTopkIndices,
            mTopkLength,
            None,
            None,
            mLocalValidTokens,
            mO,
            softmax_scale,
            stream,
            mPageTable,
            mRowRequest,
        )

    @cute.jit
    def _launch(
        self,
        mQ: cute.Tensor,
        mKV: cute.Tensor,
        mTopkIndices: cute.Tensor,
        mTopkLength: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mLocalValidTokens: Optional[cute.Tensor],
        mO: cute.Tensor,
        softmax_scale: Float32,
        stream: cuda.CUstream,
        mPageTable: Optional[cute.Tensor] = None,
        mRowRequest: Optional[cute.Tensor] = None,
        mScale: Optional[cute.Tensor] = None,
    ):
        """Shared launch: paged KV passes ``mLocalValidTokens``,
        ``mPageTable`` and ``mRowRequest`` and flat KV passes
        ``mCuSeqlensQ``/``mCuSeqlensK``; the unused operands are ``None`` and
        occupy no kernel parameter."""
        q_tensor, o_tensor = mQ, mO

        q_rank = len(mQ.shape)
        k_rank = len(mKV.shape)
        if cutlass.const_expr(q_rank == 3):
            d = mQ.shape[2]
        else:
            raise RuntimeError(
                f"SM100 TP1 attention expects q rank 3, got rank {q_rank}"
            )

        if cutlass.const_expr(self.paged_kv):
            # One KV head: the page pool is [pages, 128 tokens, D].
            if cutlass.const_expr(k_rank == 3):
                h_k = 1
            else:
                raise RuntimeError(f"paged KV expects rank 3, got rank {k_rank}")
        else:
            if cutlass.const_expr(k_rank == 3):
                h_k = mKV.shape[1]
            else:
                raise RuntimeError(f"flat KV expects rank 3, got rank {k_rank}")
        # Batch is translated to flat Q/K offsets by the page warp (flat) or
        # flattened into global_q by the host plan (paged).  The attention
        # tensor layouts keep their broadcast batch axis at one.
        b = 1

        scale_softmax_log2 = softmax_scale * math.log2(math.exp(1.0))
        h_r = self.qhead_per_kvhead
        # The public wrapper fixes Hkv=1 and validates Hq=128.
        d64 = cute.assume(Int64(d), divby=128)
        d_v = mO.shape[2]
        d_v64 = cute.assume(Int64(d_v), divby=16)
        h_r64 = Int64(h_r)
        h_k64 = Int64(h_k)
        s_q_total = q_tensor.shape[0]
        if cutlass.const_expr(self.paged_kv and self.contiguous_pages):
            # Back-to-back pages flatten to [total_k, D]: physical block b is
            # the pool's flat 16-token block b.
            kv_tokens = mKV.shape[0] * Int64(self.n_block_size)
            kv_token_stride = d64
        elif cutlass.const_expr(self.paged_kv):
            # A strided pool keeps its page layout: token t of physical page p
            # is (t, p) with the runtime page stride (any multiple of 16
            # bytes, e.g. a K component inside wider per-page rows), so the
            # cache is read in place. Physical block b is (b % 8, b / 8) of the
            # (blocks-in-page, page) mode of the 16-token block tiling below.
            kv_tokens = (self.n_block_size, mKV.shape[0])
            kv_token_stride = (d64, mKV.stride[0])
        else:
            kv_tokens = mKV.shape[0]
            kv_token_stride = d64 * h_k64

        # Q is [total_q, Hkv * 128, 256].  Reinterpret it as
        # (q_head_in_group, d, ((global_q, h_k), b)) so the MMA M dimension is
        # the 128 Q heads belonging to one KV head and one query token.
        q_layout = cute.make_layout(
            (h_r, d, ((s_q_total, h_k), b)),
            stride=(d64, 1, ((d64 * h_r64 * h_k64, d64 * h_r64), 0)),
        )
        q = cute.make_tensor(q_tensor.iterator, q_layout)
        # Flat KV is [total_k, Hkv, D]. V is the Dv suffix; unified FP8 loads
        # use K and reinterpret its SMEM bytes as V.
        k_layout = cute.make_layout(
            (kv_tokens, d, (h_k, b)),
            stride=(kv_token_stride, 1, (d64, 0)),
        )
        k = cute.make_tensor(mKV.iterator, k_layout)
        v_storage_dim = self.head_dim_v
        v_dim_offset = self.head_dim - self.head_dim_v
        v_iterator = mKV.iterator + Int64(v_dim_offset)
        v_layout = cute.make_layout(
            (v_storage_dim, kv_tokens, (h_k, b)),
            stride=(1, kv_token_stride, (d64, 0)),
        )
        v = cute.make_tensor(v_iterator, v_layout)
        # O has the same logical heads as Q, but the V/O dimension may be
        # smaller than the QK storage dimension.
        o_layout = cute.make_layout(
            (h_r, d_v, ((s_q_total, h_k), b)),
            stride=(d_v64, 1, ((d_v64 * h_r64 * h_k64, d_v64 * h_r64), 0)),
        )
        o = cute.make_tensor(o_tensor.iterator, o_layout)
        # setup static attributes before smem/grid/tma computation
        self.q_dtype = q.element_type
        self.k_dtype = k.element_type
        self.v_dtype = v.element_type
        self.o_dtype = o.element_type
        self.topk_capacity = mTopkIndices.shape[2]
        self._setup_attributes()
        # msa_v2 uses head-major sparse metadata:
        # topK indices [Hkv, total_q, 128], lengths [Hkv, total_q].
        if cutlass.const_expr(self.q_dtype != cutlass.Float8E4M3FN):
            raise TypeError(
                f"FP8 TP1 attention requires Float8E4M3FN, got {self.q_dtype}"
            )
        # The prefetch record carries the live-prefix length and, for flat KV,
        # the request's KV start. Sparse block IDs and the score mask use
        # dedicated rings.
        self.topk_prefetch_entries = 2 if not self.paged_kv else 1
        # The page warp builds the reordered block IDs in shared memory; the
        # load warp consumes them without touching the index tensor.
        self.kv_meta_ring_stages = self.topk_prefetch_stages
        if cutlass.const_expr(d != self.head_dim):
            raise RuntimeError("SM100 TP1 attention requires QK head_dim=256")
        if cutlass.const_expr(d_v != self.head_dim_v):
            raise RuntimeError("SM100 decode O head_dim_v does not match kernel config")
        self.tile_p_like_fp32 = (
            self.mma_tiler_qk[1] // Float32.width * self.q_dtype.width
        )

        grid = (s_q_total * self.max_splits * self.head_groups, 1, 1)
        if cutlass.const_expr(self.multi_row and self.use_tmem_load_reduce):
            # SM103: min(rows, SMs) CTAs at every row count. The
            # longest-first order snaked over every SM of the variant balances
            # a mixed-length plan better than an equal-waves grid of
            # ceil(rows / 2) (ceil(rows / 4)) CTAs, whose CTAs all serve the
            # full two (four) rows even when the order's tail rows are short.
            # The grid is a runtime function of the row count; the compiled
            # variant does not depend on it.
            mr_rows = Int32(s_q_total)
            grid = (cutlass.min(mr_rows, Int32(self.multi_row_sms)), 1, 1)
        elif cutlass.const_expr(self.multi_row):
            # min(rows, SMs) CTAs, except that a two-wave (four-wave) plan
            # runs its equal-waves grid of ceil(rows / 2) (ceil(rows / 4))
            # CTAs, two (four) rows each, when that grid keeps at least 4/5
            # of the SMs: the same makespan in rows with fewer CTAs streaming
            # KV at once. Every other plan keeps min(rows, SMs) CTAs (a
            # mixed-length order balances better over every SM). The grid is
            # a runtime function of the row count; the compiled variant does
            # not depend on it.
            mr_sms = self.multi_row_sms
            mr_rows = Int32(s_q_total)
            mr_full = cutlass.min(mr_rows, Int32(mr_sms))
            mr_half = (mr_rows + Int32(1)) // Int32(2)
            mr_two_waves = cutlass.min(
                cutlass.max(mr_rows - Int32(mr_sms), Int32(0)), Int32(1)
            ) * cutlass.min(
                cutlass.max(Int32(2 * mr_sms + 1) - mr_rows, Int32(0)), Int32(1)
            )
            mr_keeps_sms = cutlass.min(
                cutlass.max(mr_half * Int32(5) - Int32(4 * mr_sms - 1), Int32(0)),
                Int32(1),
            )
            mr_quarter = (mr_rows + Int32(3)) // Int32(4)
            mr_four_waves = cutlass.min(
                cutlass.max(mr_rows - Int32(3 * mr_sms), Int32(0)), Int32(1)
            ) * cutlass.min(
                cutlass.max(Int32(4 * mr_sms + 1) - mr_rows, Int32(0)), Int32(1)
            )
            mr_keeps_sms_four = cutlass.min(
                cutlass.max(
                    mr_quarter * Int32(5) - Int32(4 * mr_sms - 1), Int32(0)
                ),
                Int32(1),
            )
            grid = (
                mr_full
                - mr_two_waves * mr_keeps_sms * (mr_full - mr_half)
                - mr_four_waves * mr_keeps_sms_four * (mr_full - mr_quarter),
                1,
                1,
            )

        self.q_major_mode = utils.LayoutEnum.from_tensor(q).mma_major_mode()
        self.k_major_mode = utils.LayoutEnum.from_tensor(k).mma_major_mode()
        self.o_layout = utils.LayoutEnum.from_tensor(o)

        if cutlass.const_expr(self.q_major_mode != cute.nvgpu.OperandMajorMode.K):
            raise RuntimeError("The layout of q is not supported")
        if cutlass.const_expr(self.k_major_mode != cute.nvgpu.OperandMajorMode.K):
            raise RuntimeError("The layout of k is not supported")
        # check type consistency
        if cutlass.const_expr(self.q_dtype != self.k_dtype):
            raise TypeError(f"Type mismatch: {self.q_dtype} != {self.k_dtype}")
        if cutlass.const_expr(self.q_dtype != self.v_dtype):
            raise TypeError(f"Type mismatch: {self.q_dtype} != {self.v_dtype}")
        if cutlass.const_expr(self.emit_mxfp8):
            if cutlass.const_expr(self.o_dtype != cutlass.Float8E4M3FN):
                raise TypeError(
                    f"MXFP8 epilogue requires Float8E4M3FN O, got {self.o_dtype}"
                )
        elif cutlass.const_expr(self.o_dtype != cutlass.BFloat16):
            raise TypeError(f"O dtype must be BF16, got {self.o_dtype}")

        cta_group = tcgen05.CtaGroup.ONE
        q_source = tcgen05.OperandSource.SMEM
        # The intermediate tensor P is k-major; it lives in TMEM.
        p_source = tcgen05.OperandSource.TMEM
        p_major_mode = cute.nvgpu.OperandMajorMode.K
        tiled_mma_qk = sm100_utils.make_trivial_tiled_mma(
            self.q_dtype,
            self.k_dtype,
            self.q_major_mode,
            self.k_major_mode,
            self.qk_acc_dtype,
            cta_group,
            self.mma_tiler_qk[:2],
            q_source,
        )
        tiled_mma_pv = sm100_utils.make_trivial_tiled_mma(
            self.q_dtype,
            self.v_dtype,
            p_major_mode,
            self.v_major_mode,
            self.pv_acc_dtype,
            cta_group,
            self.mma_tiler_pv[:2],
            p_source,
        )
        tiled_mma_qk_ts = tiled_mma_qk
        if cutlass.const_expr(self.qk_a_tmem):
            tiled_mma_qk_ts = sm100_utils.make_trivial_tiled_mma(
                self.q_dtype,
                self.k_dtype,
                cute.nvgpu.OperandMajorMode.K,
                self.k_major_mode,
                self.qk_acc_dtype,
                cta_group,
                (self.mma_issue_m, self.mma_tiler_qk[1]),
                tcgen05.OperandSource.TMEM,
            )
        tiled_mma_qk_half = tiled_mma_qk_ts
        if cutlass.const_expr(self.qk_split_n):
            tiled_mma_qk_half = sm100_utils.make_trivial_tiled_mma(
                self.q_dtype,
                self.k_dtype,
                cute.nvgpu.OperandMajorMode.K,
                self.k_major_mode,
                self.qk_acc_dtype,
                cta_group,
                (self.mma_issue_m, self.qk_split_tokens),
                tcgen05.OperandSource.TMEM,
            )
        # PV issue atom: M=64 on the owned half-subpartitions (strided head
        # groups), otherwise the M=128 PV atom itself.
        tiled_mma_pv_issue = tiled_mma_pv
        if cutlass.const_expr(self.mma_m64):
            tiled_mma_pv_issue = sm100_utils.make_trivial_tiled_mma(
                self.q_dtype,
                self.v_dtype,
                p_major_mode,
                self.v_major_mode,
                self.pv_acc_dtype,
                cta_group,
                (self.mma_issue_m, self.mma_tiler_pv[1]),
                p_source,
            )

        self.cluster_shape_mnk = (*self.cluster_shape_mn, 1)
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (tiled_mma_qk.thr_id.shape,),
        )

        self.epi_tile = self.block_tiler_pv[:2]
        self.o_full_tile = (self.block_tiler_pv[0], self.head_dim_v)
        self.o_tma_tile = (self.block_tiler_pv[0], 64)
        # SM103 multi-row CTAs stage all three 64-column output panels in
        # their own slabs: no panel waits for an earlier panel's bulk store,
        # so O is released (and the next row's PV0 may start) sooner.
        self.o_tma_stages = 3 if (self.mr_sm103 or self.o_slab_per_panel) else 2

        sQ_layout = sm100_utils.make_smem_layout_a(
            tiled_mma_qk,
            self.q_load_tiler,
            self.q_dtype,
            self.q_data_stages,
        )
        # Block-contiguous unified KV stage. A canonical one-stage layout
        # supplies the SW64 swizzle; the custom outer arranges a complete
        # 16-token x 256-D E4M3 block as one 4-KiB TMA box while retaining
        # legal K32 QK phases and the same 32-KiB bytes per stage.
        sK_layout_canon = sm100_utils.make_smem_layout_b(
            tiled_mma_qk,
            self.mma_tiler_qk,
            self.k_dtype,
            1,
        )
        sK_layout = cute.make_composed_layout(
            sK_layout_canon.inner,
            0,
            cute.make_layout(
                (
                    (
                        (
                            self.half_block_tokens,
                            self.n_block_size // self.half_block_tokens,
                        ),
                        32,
                    ),
                    1,
                    (self.k_tile // 32, self.kv_chunks_per_stage),
                    self.kv_stage,
                ),
                stride=(
                    ((self.k_tile, self.half_block_tokens * self.head_dim), 1),
                    0,
                    (32, self.half_block_tokens * self.k_tile),
                    self.n_block_size * self.head_dim,
                ),
            ),
        )
        # The step-zero tail clear (_clear_local_block_tail) writes whole
        # 64-byte K/V rows of a stage at their unswizzled offsets: the
        # SW64 swizzle permutes 16-byte units only within such a row.
        assert sK_layout_canon.inner == cute.make_swizzle(2, 4, 3), (
            "the KV stage swizzle must keep 64-byte rows in place"
        )
        if cutlass.const_expr(self.kv_block_tma_4d):
            sK_sparse_load_layout = cute.make_composed_layout(
                sK_layout.inner,
                0,
                cute.make_layout(
                    (
                        self.k_tile,
                        self.half_block_tokens,
                        self.kv_chunks_per_stage,
                        self.sparse_block_size // self.half_block_tokens,
                        (
                            self.kv_stage,
                            self.tma_blocks_per_tile,
                        ),
                    ),
                    stride=(
                        1,
                        self.k_tile,
                        self.half_block_tokens * self.k_tile,
                        self.half_block_tokens * self.head_dim,
                        (
                            self.n_block_size * self.head_dim,
                            self.sparse_block_size * self.head_dim,
                        ),
                    ),
                ),
            )
        else:
            sK_sparse_load_layout = cute.make_composed_layout(
                sK_layout.inner,
                0,
                cute.make_layout(
                    (
                        self.k_tile,
                        (
                            self.half_block_tokens,
                            self.sparse_block_size // self.half_block_tokens,
                        ),
                        self.kv_chunks_per_stage,
                        (
                            self.kv_stage,
                            self.tma_blocks_per_tile,
                        ),
                    ),
                    stride=(
                        1,
                        (self.k_tile, self.half_block_tokens * self.head_dim),
                        self.half_block_tokens * self.k_tile,
                        (
                            self.n_block_size * self.head_dim,
                            self.sparse_block_size * self.head_dim,
                        ),
                    ),
                ),
            )
        tP_layout = sm100_utils.make_smem_layout_a(
            tiled_mma_pv,
            self.mma_tiler_pv,
            self.q_dtype,
            self.qk_acc_stage,
        )
        tP_layout_one_stage = cute.select(tP_layout, mode=[0, 1, 2])
        tP_layout_issue = tP_layout_one_stage
        if cutlass.const_expr(self.mma_m64):
            tP_layout_issue = cute.select(
                sm100_utils.make_smem_layout_a(
                    tiled_mma_pv_issue,
                    (self.mma_issue_m, self.mma_tiler_pv[1], self.mma_tiler_pv[2]),
                    self.q_dtype,
                    self.qk_acc_stage,
                ),
                mode=[0, 1, 2],
            )
        sV_layout = sm100_utils.make_smem_layout_b(
            tiled_mma_pv,
            self.mma_tiler_pv,
            self.v_dtype,
            self.kv_stage,
        )
        # The tensor base is shifted by one SW64 chunk in the kernel,
        # so this N=192 view covers D=[64, 256).
        sV_layout = cute.make_composed_layout(
            sK_layout.inner,
            0,
            cute.make_layout(
                (
                    (
                        (self.k_tile, self.head_dim_v // self.k_tile),
                        (self.half_block_tokens, 32 // self.half_block_tokens),
                    ),
                    1,
                    self.n_block_size // 32,
                    self.kv_stage,
                ),
                stride=(
                    (
                        (1, self.half_block_tokens * self.k_tile),
                        (self.k_tile, self.half_block_tokens * self.head_dim),
                    ),
                    0,
                    32 * self.head_dim,
                    self.n_block_size * self.head_dim,
                ),
            ),
        )
        # TMA load for Q
        tma_load_op = cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(cta_group)

        sQ_layout_one_stage = cute.select(sQ_layout, mode=[0, 1, 2])
        tma_atom_Q, tma_tensor_Q = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op,
            q,
            sQ_layout_one_stage,
            self.q_load_tiler,
            tiled_mma_qk,
            self.cluster_layout_vmnk.shape,
        )
        if cutlass.const_expr(self.q_owned_rows):
            assert sQ_layout.inner == cute.make_swizzle(3, 4, 3), (
                "owned-row Q staging keeps the SW128 K-major atom"
            )
            # Q [rows, 128 heads, 256] as (K in half 128, row in atom 8,
            # K half 2, quadrant 4, head group 4, query row): head
            # 32 quadrant + 8 group + row.
            q_owned_view = cute.make_tensor(
                q_tensor.iterator,
                cute.make_layout(
                    (128, 8, 2, 4, self.head_groups, s_q_total),
                    stride=(
                        1,
                        self.head_dim,
                        128,
                        32 * self.head_dim,
                        8 * self.head_dim,
                        self.qhead_per_kvhead * self.head_dim,
                    ),
                ),
            )
            sQ_owned_box = cute.make_composed_layout(
                sQ_layout.inner,
                0,
                cute.make_layout((128, 8, 2), stride=(1, 128, 1024)),
            )
            tma_atom_Q, tma_tensor_Q = cute.nvgpu.cpasync.make_tiled_tma_atom(
                tma_load_op,
                q_owned_view,
                sQ_owned_box,
                (128, 8, 2),
            )

        sK_layout_one_stage = cute.select(sK_layout, mode=[0, 1, 2])
        # Sparse TMA load for K and V, which share the same input tensor. The
        # nested (8, 2) token tile stays inside the box, so each dynamic block
        # ID issues one full 16-token x 256-D, 4-KiB transaction.
        if cutlass.const_expr(self.paged_kv and not self.contiguous_pages):
            kv_gather_token_stride = (Int64(self.head_dim), mKV.stride[0])
        else:
            kv_gather_token_stride = Int64(self.head_dim)
        if cutlass.const_expr(self.kv_block_tma_4d):
            # (feature in K64 chunk, token in 8-token half, chunk, half)
            # view of the back-to-back pool: half h of the pool's flat
            # 16-token block b is h = 2 b + {0, 1}.
            kv_halves = mKV.shape[0] * Int64(
                self.n_block_size // self.half_block_tokens
            )
            k_gather = cute.make_tensor(
                mKV.iterator,
                cute.make_layout(
                    (
                        self.k_tile,
                        self.half_block_tokens,
                        self.kv_chunks_per_stage,
                        kv_halves,
                    ),
                    stride=(
                        1,
                        d64,
                        self.k_tile,
                        Int64(self.half_block_tokens) * d64,
                    ),
                ),
            )
            tma_atom_K_sparse, tma_tensor_K_sparse = (
                cute.nvgpu.cpasync.make_tiled_tma_atom(
                    tma_load_op,
                    k_gather,
                    sK_sparse_load_layout,
                    (
                        self.k_tile,
                        self.half_block_tokens,
                        self.kv_chunks_per_stage,
                        self.sparse_block_size // self.half_block_tokens,
                    ),
                )
            )
        else:
            k_gather = cute.make_tensor(
                mKV.iterator,
                cute.make_layout(
                    (self.k_tile, kv_tokens, self.kv_chunks_per_stage),
                    stride=(1, kv_gather_token_stride, self.k_tile),
                ),
            )
            block_token_tile = cute.make_layout(
                (
                    self.half_block_tokens,
                    self.sparse_block_size // self.half_block_tokens,
                ),
                stride=(1, self.half_block_tokens),
            )
            tma_atom_K_sparse, tma_tensor_K_sparse = (
                cute.nvgpu.cpasync.make_tiled_tma_atom(
                    tma_load_op,
                    k_gather,
                    sK_sparse_load_layout,
                    (
                        self.k_tile,
                        block_token_tile,
                        self.kv_chunks_per_stage,
                    ),
                )
            )
        # Epilogue: swizzled sO staging layout + one-shot TMA bulk store
        # (per-thread strided STGs would waste most of every sector).
        sO_layout = sm100_utils.make_smem_layout_epi(
            self.o_dtype,
            self.o_layout,
            self.o_tma_tile,
            self.o_tma_stages,
        )
        tma_store_op = cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp()
        tma_atom_O, tma_tensor_O = cute.nvgpu.cpasync.make_tiled_tma_atom(
            tma_store_op,
            o,
            cute.select(sO_layout, mode=[0, 1]),
            self.o_tma_tile,
        )
        q_copy_size = cute.size_in_bytes(self.q_dtype, sQ_layout_one_stage)
        k_copy_size = cute.size_in_bytes(self.k_dtype, sK_layout_one_stage)
        # Byte stride of one unified KV ring stage (block TMA path).
        self.kv_stage_bytes = self.n_block_size * self.head_dim * self.k_dtype.width // 8
        if cutlass.const_expr(self.multi_row):
            assert self.qk_a_tmem
            assert q_copy_size == k_copy_size == self.kv_stage_bytes, (
                "multi-row Q tiles reuse one KV ring stage"
            )
        self.tma_copy_q_bytes = q_copy_size * cute.size(tiled_mma_qk.thr_id.shape)
        if cutlass.const_expr(self.q_owned_rows):
            # Four 8-row x 256-B boxes.
            self.tma_copy_q_bytes = 4 * 8 * self.head_dim * self.q_dtype.width // 8
        self.tma_copy_k_bytes = k_copy_size * cute.size(tiled_mma_qk.thr_id.shape)
        self.k_smem_alloc_bytes = max(
            cute.cosize(sK_layout.outer) * self.k_dtype.width // 8,
            cute.cosize(sK_sparse_load_layout.outer) * self.k_dtype.width // 8,
        )
        self.v_smem_alloc_bytes = cute.cosize(sV_layout.outer) * self.v_dtype.width // 8
        self.kv_smem_alloc_bytes = max(
            self.k_smem_alloc_bytes,
            self.v_smem_alloc_bytes,
            # The split mailbox aliases this allocation after the KV train:
            # one FP32 numerator row plus max/sum statistics for every head.
            (self.qhead_per_kvhead * self.partial_o_pitch + 2 * self.qhead_per_kvhead)
            * (Float32.width // 8),
        )
        self.qo_smem_alloc_bytes = max(
            cute.cosize(sQ_layout.outer) * self.q_dtype.width // 8,
            cute.cosize(sO_layout.outer) * self.o_dtype.width // 8,
        )
        if cutlass.const_expr(self.multi_row):
            # Later rows' Q tiles in KV ring stages reuse sQO's SWIZZLE_128B
            # descriptors: every stage must sit at the same offset modulo the
            # 1024-byte swizzle atom as sQO.
            assert self.kv_stage_bytes % 1024 == 0 and self.qo_smem_alloc_bytes % 1024 == 0, (
                "multi-row Q ring stages must keep the 1024-byte swizzle phase"
            )
        if cutlass.const_expr(self.group_push_merge):
            # Receive buffer [source rank][owned head] of FP32 numerator rows,
            # followed by the paired (max, sum) statistics in the same order.
            # It aliases nothing, so a peer may push into it at any time after
            # the entry cluster rendezvous.
            # Split-2 owners merge their own rows in place, so the receive
            # buffer holds only the single remote source's slot.
            self.push_recv_o_floats = (
                (self.max_splits - 1 if self.push_skip_self else self.max_splits)
                * self.push_owner_heads
                * self.partial_o_pitch
            )
            self.push_recv_bytes = (
                self.push_recv_o_floats + 2 * self.max_splits * self.push_owner_heads
            ) * (Float32.width // 8)
        self.final_stats_bytes = 2 * self.qhead_per_kvhead * 2 * (Float32.width // 8)
        assert self.qo_smem_alloc_bytes >= self.final_stats_bytes
        self.final_stats_offset_bytes = (
            self.qo_smem_alloc_bytes - self.final_stats_bytes
        )

        @cute.struct
        class SharedStorage:
            # TMA G2S load barriers: LOAD warp (producer) -> MMA warp (consumer)
            load_q_mbar_ptr: cute.struct.MemRange[
                Int64, self.q_stage * 2
            ]  # load_q_{producer,consumer}
            load_kv_mbar_ptr: cute.struct.MemRange[
                Int64, self.kv_stage * 2
            ]  # load_kv_{producer,consumer}
            # Completion of the Q SMEM -> TMEM copy (TS QK variants).
            q_tmem_mbar_ptr: cute.struct.MemRange[Int64, 1]
            if cutlass.const_expr(self.qk_split_n):
                # First-half (blocks 0-3) arrival of each KV stage.
                kv_half_mbar_ptr: cute.struct.MemRange[Int64, self.kv_stage]
            # Hosts two one-stage MMA-to-softmax ownership pipelines, with two
            # barriers per pipeline.
            mma_s_mbar_ptr: cute.struct.MemRange[Int64, self.qk_acc_stage * 2]
            # Softmax -> Correction signaling barriers (row_max/row_sum vec ready)
            s_corr_mbar_ptr: cute.struct.MemRange[
                Int64, self.s_corr_stage * 2
            ]  # s_corr_{producer,consumer}
            topk_prefetch_mbar_ptr: cute.struct.MemRange[
                Int64, self.topk_prefetch_stages * 2
            ]
            sTopkPrefetchMeta: cute.struct.MemRange[
                Int32, self.topk_prefetch_stages * self.topk_prefetch_entries
            ]
            sum_mbar_ptr: cute.struct.MemRange[Int64, 2]
            # second softmax group's stats pipe, the two max-relay
            # channels (WG0->WG1 same-trip, WG1->WG0 lag-1), the relayed
            # running-max exchange buffer [wg][row].  The final-merge stats
            # alias the dead Q tail instead of extending this prefix.
            s_corr1_mbar_ptr: cute.struct.MemRange[Int64, self.s_corr_stage * 2]
            relay_mbar_ptr: cute.struct.MemRange[Int64, 2 * 2]
            sMaxRelay: cute.struct.MemRange[Float32, 2 * self.qhead_per_kvhead]
            # Per-group correction deltas, double-buffered by the matching
            # stats-pipeline handle index. Rows are contiguous so each warp
            # reads/writes one bank-linear 128-byte span.
            sCorrDelta: cute.struct.MemRange[
                Float32,
                self.corr_delta_smem_elems,
            ]
            # MMA -> Correction ownership barriers for O_partial tokens (online rescale/finalize)
            mma_corr_mbar_ptr: cute.struct.MemRange[
                Int64, self.mma_corr_stage * 2
            ]  # mma_corr_{producer,consumer}
            # Tmem holding buffer
            tmem_holding_buf: Int32
            # Sparse q2k block-id metadata ring. The page warp publishes one
            # 128-column gather tile per step for the K/V load warp.
            sSparseKvMeta: cute.struct.Align[
                cute.struct.MemRange[
                    Int32,
                    self.kv_meta_ring_stages
                    * self.sparse_meta_stages
                    * self.gather_blocks_per_tile,
                ],
                16,
            ]
            # CTA-local work metadata consumed by both softmax warp groups.
            sNBlockSteps: cute.struct.MemRange[Int32, self.sparse_work_slots]
            # Four 32-column masks cover the reordered step-zero score tile.
            sSparseMaskMeta: cute.struct.MemRange[
                Uint32,
                self.sparse_work_slots * self.sparse_mask_chunks,
            ]
            # Softmax WG -> MMA explicit P-ready. Each slot reserves full+empty
            # storage even though one-way mode intentionally leaves empty
            # unused, keeping the standard pipeline state machinery.
            p_ready_mbar_ptr: cute.struct.MemRange[
                Int64, 4 * self.pv_stream_ready_events
            ]
            if cutlass.const_expr(self.q_in_ring):
                # Final (m_g, sum_g) of the two softmax groups (ring stage 0,
                # where they would alias the Q tail, may hold live V).
                sFinalStatsQr: cute.struct.MemRange[
                    Float32, 2 * self.qhead_per_kvhead * 2
                ]
            if cutlass.const_expr(self.o_slab_per_panel):
                # Final (m_g, sum_g) of the two softmax groups (the Q/O
                # allocation holds the three output slabs).
                sFinalStatsPs: cute.struct.MemRange[
                    Float32, 2 * self.qhead_per_kvhead * 2
                ]
            if cutlass.const_expr(self.multi_row):
                # Multi-row CTAs publish every row's final (m_g, sum_g) here:
                # the next row's softmax may finish while the output of the
                # previous row still occupies the Q/O allocation.
                sFinalStatsMr: cute.struct.MemRange[
                    Float32, 2 * self.qhead_per_kvhead * 2
                ]
                # This CTA's rows of the plan's row order, their TopK
                # lengths and their requests (_mr_build_schedule).
                sMrSched: cute.struct.MemRange[
                    Int32, 3 * self.mr_max_rows_per_cta
                ]
            if cutlass.const_expr(self.async_push_merge):
                # Owner receive gate: one arrive (with the expected push
                # bytes) by the merge, one per correction thread after its
                # staging, plus the complete_tx bytes of every st.async push.
                merge_recv_mbar_ptr: cute.struct.MemRange[
                    Int64, 3 if self.progressive_merge else 1
                ]

        self.shared_storage = SharedStorage

        grid = cute.round_up(grid, self.cluster_shape_mnk)
        # Submit the selected fixed-split variant to the caller's stream.
        launcher = self.kernel(
            tiled_mma_qk,
            tiled_mma_pv,
            tiled_mma_qk_ts,
            tiled_mma_pv_issue,
            tiled_mma_qk_half,
            tma_atom_Q,
            tma_tensor_Q,
            tma_atom_K_sparse,
            tma_tensor_K_sparse,
            tma_atom_O,
            tma_tensor_O,
            mTopkIndices,
            mTopkLength,
            mCuSeqlensQ,
            mCuSeqlensK,
            mLocalValidTokens,
            mPageTable,
            mRowRequest,
            mKV,
            o,
            mScale,
            scale_softmax_log2,
            self.cluster_layout_vmnk,
            sQ_layout,
            sK_layout,
            tP_layout_one_stage,
            tP_layout_issue,
            sV_layout,
            sK_sparse_load_layout,
            sO_layout,
        )
        launcher.launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(self.max_splits, 1, 1) if self.split_kv else None,
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=True,
        )

    @cute.jit
    def _prefetch_page_table_l2(
        self, mPageTable: cute.Tensor, block_x: Int32
    ) -> None:
        """prefetch.global.L2 of this CTA's slice of the plan's page table:
        the table's 128-byte lines split into one contiguous slice per CTA of
        the grid, one line per lane per round. Fire-and-forget (no register
        result, no completion tracking)."""
        lane_idx = cute.arch.lane_idx()
        grid_x, _, _ = cute.arch.grid_dim()
        n_ctas = Int32(grid_x)
        pt_base = mPageTable.iterator.toint()
        pt_bytes = (
            Int64(mPageTable.shape[0]) * Int64(mPageTable.shape[1]) * Int64(4)
        )
        first_line = pt_base >> Int64(7)
        n_lines = Int32(
            ((pt_base + pt_bytes - Int64(1)) >> Int64(7)) - first_line + Int64(1)
        )
        lines_per_cta = (n_lines + n_ctas - Int32(1)) // n_ctas
        if cutlass.const_expr(self.single_query):
            if lane_idx < cutlass.min(n_lines, Int32(self.page_table_l1_prefetch_lines)):
                _prefetch_l1_line((first_line + Int64(lane_idx)) << Int64(7))
        elif cutlass.const_expr(self.page_table_l1_prefetch_one_row):
            # A single-request plan (one page-table row: every row's request
            # is row 0): the table's first lines are this CTA's own request's
            # columns, so its TopK translation hits L1 once the row lands.
            if Int32(mPageTable.shape[0]) == Int32(1):
                if lane_idx < cutlass.min(
                    n_lines, Int32(self.page_table_l1_prefetch_lines)
                ):
                    _prefetch_l1_line((first_line + Int64(lane_idx)) << Int64(7))
        if lines_per_cta <= Int32(self.page_table_l2_prefetch_max_lines):
            line_lo = Int32(block_x) * lines_per_cta
            line_hi = cutlass.min(line_lo + lines_per_cta, n_lines)
            for line in cutlass.range(
                line_lo + lane_idx, line_hi, self.threads_per_warp, unroll=1
            ):
                _prefetch_l2_line((first_line + Int64(line)) << Int64(7))

    @cute.jit
    def _prefetch_topk_rows_l2(
        self, mTopkIndices: cute.Tensor, block_x: Int32
    ) -> None:
        """prefetch.global.L2 of this CTA's slice of the call's TopK rows
        (multi-row CTAs, after the PDL wait): the rows' 128-byte lines split
        into one contiguous slice per CTA of the grid, one line per lane per
        round, so the TopK row of whichever row the order assigns to a CTA
        is an L2 hit by the time the order is built."""
        lane_idx = cute.arch.lane_idx()
        grid_x, _, _ = cute.arch.grid_dim()
        n_ctas = Int32(grid_x)
        tk_base = mTopkIndices.iterator.toint()
        tk_bytes = (
            Int64(mTopkIndices.shape[1]) * Int64(self.topk_capacity) * Int64(4)
        )
        first_line = tk_base >> Int64(7)
        n_lines = Int32(
            ((tk_base + tk_bytes - Int64(1)) >> Int64(7)) - first_line + Int64(1)
        )
        lines_per_cta = (n_lines + n_ctas - Int32(1)) // n_ctas
        line_lo = Int32(block_x) * lines_per_cta
        line_hi = cutlass.min(line_lo + lines_per_cta, n_lines)
        for line in cutlass.range(
            line_lo + lane_idx, line_hi, self.threads_per_warp, unroll=1
        ):
            _prefetch_l2_line((first_line + Int64(line)) << Int64(7))

    @cute.jit
    def _stage_page_table_row(
        self,
        mPageTable: cute.Tensor,
        request: Int32,
        sPageTable: cute.Tensor,
        page_table_cols: Int32,
        tidx: Int32,
    ) -> None:
        """Copy page-table row ``request`` into shared memory (every thread of
        the CTA, four columns per thread per pass, all loads of a pass issued
        before its stores). The caller fences and publishes the row."""
        stage_unroll: cutlass.Constexpr[int] = 4
        stage_chunk: cutlass.Constexpr[int] = stage_unroll * self.threads_per_cta
        for col_base in cutlass.range(0, page_table_cols, stage_chunk, unroll=1):
            rPageRow = cute.make_rmem_tensor((stage_unroll,), Int32)
            for u in cutlass.range_constexpr(stage_unroll):
                col = col_base + Int32(u * self.threads_per_cta) + tidx
                rPageRow[u] = mPageTable[
                    request,
                    cutlass.min(col, page_table_cols - Int32(1)),
                ]
            for u in cutlass.range_constexpr(stage_unroll):
                col = col_base + Int32(u * self.threads_per_cta) + tidx
                if col < page_table_cols:
                    sPageTable[col] = rPageRow[u]

    @cute.jit
    def _locate_query(
        self,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        global_q: Int32,
        total_q: Int32 = None,
    ) -> Tuple[Int32, Int32, Int32]:
        """Return request-local Q row, flat KV start, and local visibility.

        Without ``total_q`` the proportional pivot divides by the request end
        read from ``mCuSeqlensQ``.
        """
        batch_idx = Int32(0)
        if cutlass.const_expr(not self.single_sequence_direct_map):
            if cutlass.const_expr(total_q is None):
                ballot_lane = cute.arch.lane_idx()
            batch = Int32(mCuSeqlensQ.shape[0] - 1)
            if batch <= Int32(self.threads_per_warp):
                # One lane reads each request end, then one ballot gives every
                # lane the common owner. Empty segments are counted correctly.
                if cutlass.const_expr(total_q is None):
                    lane_idx = ballot_lane
                else:
                    lane_idx = cute.arch.lane_idx()
                before_or_at_q = cutlass.Boolean(False)
                if lane_idx < batch:
                    before_or_at_q = mCuSeqlensQ[lane_idx + Int32(1)] <= global_q
                ended_mask = Uint32(cute.arch.vote_ballot_sync(before_or_at_q))
                batch_idx = Int32(cute.arch.popc(ended_mask))
            else:
                # Start from the proportional owner estimate, which is exact
                # for uniform batches, then lower-bound-search request ends for
                # arbitrary ragged and empty segments. Runtime metadata never
                # enters the compile key.
                batch_begin = Int32(0)
                batch_end = batch
                if cutlass.const_expr(total_q is None):
                    pivot_total_q = mCuSeqlensQ[batch]
                else:
                    pivot_total_q = total_q
                batch_guess = Int32(
                    (Int64(global_q) * Int64(batch)) // Int64(pivot_total_q)
                )
                batch_guess = cutlass.min(batch_guess, batch - Int32(1))
                guess_start = mCuSeqlensQ[batch_guess]
                guess_end = mCuSeqlensQ[batch_guess + Int32(1)]
                guess_matches = guess_start <= global_q and global_q < guess_end
                if guess_matches:
                    batch_begin = batch_guess
                    batch_end = batch_guess
                elif global_q < guess_start:
                    batch_end = batch_guess
                else:
                    batch_begin = batch_guess + Int32(1)
                while batch_begin < batch_end:
                    batch_mid = batch_begin + (batch_end - batch_begin) // Int32(2)
                    if mCuSeqlensQ[batch_mid + Int32(1)] <= global_q:
                        batch_begin = batch_mid + Int32(1)
                    else:
                        batch_end = batch_mid
                batch_idx = batch_begin
        q_start = mCuSeqlensQ[batch_idx]
        q_len = mCuSeqlensQ[batch_idx + Int32(1)] - q_start
        k_start = mCuSeqlensK[batch_idx]
        k_len = mCuSeqlensK[batch_idx + Int32(1)] - k_start
        q_local = global_q - q_start
        causal_position = k_len - q_len + q_local
        local_valid = (causal_position & Int32(self.sparse_block_size - 1)) + Int32(1)
        return q_local, k_start, local_valid

    @cute.jit
    def _get_topk_len(
        self,
        mTopkLength: cute.Tensor,
        head_kv_coord: Int32,
        global_q: Int32,
    ) -> Int32:
        return mTopkLength[head_kv_coord, global_q]

    @cute.jit
    def _build_kv16_step_order_and_meta_single_pass(
        self,
        sSparseKvMeta: cute.Tensor,
        sSparseMaskMeta: cute.Tensor,
        topk_source: cute.Tensor,
        local_valid_tokens: Int32,
        topk_len: Int32,
        n_block_steps: Int32,
        split_idx: Int32,
        mPageTable: Optional[cute.Tensor],
    ) -> None:
        # The contract guarantees that the final live entry is the local
        # causal block and all earlier entries are fully valid history.
        # Move the final source step to step zero so only one score tile needs
        # a mask. The transformation depends only on structural length metadata.
        # Sources come from the pre-issued full-capacity row image (4 entries
        # per lane) through warp-uniform index shuffles; each target keeps the
        # exact step/length validity guards of the original gather, so stale or
        # padded entries never reach the meta ring.
        lane_idx = cute.arch.lane_idx()
        step_begin, step_count, _ = self._get_step_partition(
            topk_len, split_idx, self.max_splits
        )
        max_steps_per_split: cutlass.Constexpr[int] = (
            self.sparse_meta_stages + self.max_splits - 1
        ) // self.max_splits
        max_local_entries: cutlass.Constexpr[int] = (
            max_steps_per_split * self.gather_blocks_per_tile
        )
        entries_per_lane: cutlass.Constexpr[int] = (
            max_local_entries + self.threads_per_warp - 1
        ) // self.threads_per_warp
        raw_entries_per_lane: cutlass.Constexpr[int] = (
            self.raw_topk_entries_per_lane
        )
        rKvBlock = cute.make_rmem_tensor((entries_per_lane,), Int32)
        for entry_iter in cutlass.range_constexpr(entries_per_lane):
            local_entry = lane_idx * Int32(entries_per_lane) + Int32(entry_iter)
            local_step = local_entry >> Int32(3)
            entry_in_step = local_entry & Int32(self.gather_blocks_per_tile - 1)
            # Source coordinates are computed unconditionally so every lane
            # participates in the shuffles; validity is applied to the result.
            target_step = step_begin + local_step
            source_step = target_step - Int32(1)
            if target_step == Int32(0):
                source_step = n_block_steps - Int32(1)
            source_entry = (
                source_step * Int32(self.gather_blocks_per_tile) + entry_in_step
            )
            source_valid = local_step < step_count and source_entry < topk_len
            source_clamped = cutlass.min(
                source_entry, Int32(self.topk_capacity - 1)
            )
            source_lane = source_clamped >> Int32(2)
            source_slot = source_clamped & Int32(3)
            kv_block = Int32(0)
            for raw_slot in cutlass.range_constexpr(raw_entries_per_lane):
                gathered = cute.arch.shuffle_sync(
                    topk_source[raw_slot], source_lane
                )
                if source_valid and source_slot == Int32(raw_slot):
                    kv_block = gathered
            rKvBlock[entry_iter] = kv_block

        target_base = lane_idx * Int32(entries_per_lane)
        target_base_aligned = cute.assume(target_base, divby=entries_per_lane)
        dst_ptr = cute.make_ptr(
            Int32,
            sSparseKvMeta.iterator.toint()
            + Int64(target_base_aligned) * Int64(Int32.width // 8),
            mem_space=sSparseKvMeta.iterator.memspace,
            assumed_align=entries_per_lane * (Int32.width // 8),
        )
        dst_vec = cute.make_tensor(
            dst_ptr,
            cute.make_layout((entries_per_lane,), stride=(1,)),
        )
        r2s_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            Int32,
            num_bits_per_copy=entries_per_lane * Int32.width,
        )
        cute.copy(r2s_atom, rKvBlock, dst_vec)

        # Four lanes materialize the four 32-column masks for reordered step
        # zero.  Every historical entry is full, the final live entry uses
        # local_valid_tokens, and padded entries are zeroed exactly.
        if lane_idx < Int32(self.sparse_mask_chunks):
            first_local_mask = Uint32(0xFFFFFFFF)
            if split_idx == Int32(0):
                source_base = (n_block_steps - Int32(1)) * Int32(
                    self.gather_blocks_per_tile
                )
                entry0 = source_base + lane_idx * Int32(2)
                entry1 = entry0 + Int32(1)
                last_live = topk_len - Int32(1)
                local_valid = local_valid_tokens
                valid0 = Int32(0)
                valid1 = Int32(0)
                if entry0 < last_live:
                    valid0 = Int32(self.sparse_block_size)
                elif entry0 == last_live:
                    valid0 = local_valid
                if entry1 < last_live:
                    valid1 = Int32(self.sparse_block_size)
                elif entry1 == last_live:
                    valid1 = local_valid
                mask0 = (Uint32(1) << Uint32(valid0)) - Uint32(1)
                mask1 = (Uint32(1) << Uint32(valid1)) - Uint32(1)
                first_local_mask = mask0 | (mask1 << Uint32(self.sparse_block_size))
            sSparseMaskMeta[lane_idx] = first_local_mask
        cute.arch.fence_view_async_shared()
        cute.arch.sync_warp()

    @cute.jit
    def _translate_paged_kv16_lane(
        self,
        rLogical: cute.Tensor,
        topk_len: Int32,
        request: Int32,
        mPageTable: cute.Tensor,
        sPageTable: cute.Tensor,
        page_table_in_smem,
        dead_block: Int32,
        rPagePre=None,
        rPtHead=None,
        pt_head_ok=None,
    ) -> cute.Tensor:
        """Physical 16-token block IDs of this lane's TopK entries 4l..4l+3.

        Dead entries (past topk_len, negative, or outside the page table) and
        unmapped pages resolve to ``dead_block``, the first block past the
        page pool: its TMA box lies entirely out of bounds, so it lands as
        zeros without reading memory (no stale page, whose bytes may be NaN,
        reaches the PV product through the zero probabilities), and the
        step-zero mask clears its scores. The page loads are independent, so
        their latencies overlap instead of serializing behind per-entry
        branches.
        """
        lane_idx = cute.arch.lane_idx()
        entries: cutlass.Constexpr[int] = self.raw_topk_entries_per_lane
        logical_blocks = Int32(mPageTable.shape[1]) * Int32(self.blocks_per_page)
        rValid = cute.make_rmem_tensor((entries,), Int32)
        rCol = cute.make_rmem_tensor((entries,), Int32)
        rPage = cute.make_rmem_tensor((entries,), Int32)
        rKvBlock = cute.make_rmem_tensor((entries,), Int32)
        # The page column depends only on the TopK entry, so the page loads
        # issue as soon as the row lands; the length test joins afterwards.
        for e in cutlass.range_constexpr(entries):
            logical = rLogical[e]
            in_range = Int32(1) if logical >= Int32(0) else Int32(0)
            in_range = in_range if logical < logical_blocks else Int32(0)
            rCol[e] = (
                (logical >> Int32(self.page_block_shift))
                if in_range != Int32(0)
                else Int32(0)
            )
            source_entry = lane_idx * Int32(entries) + Int32(e)
            rValid[e] = in_range if source_entry < topk_len else Int32(0)
        if page_table_in_smem:
            for e in cutlass.range_constexpr(entries):
                rPage[e] = sPageTable[rCol[e]]
        else:
            if cutlass.const_expr(rPagePre is not None):
                # Loaded in the prologue by _issue_page_table_loads (same
                # columns: they depend only on the TopK entries).
                for e in cutlass.range_constexpr(entries):
                    rPage[e] = rPagePre[e]
            elif cutlass.const_expr(rPtHead is not None):
                # Columns 0..127 of the (single) page-table row were loaded
                # at CTA entry, four per thread: those entries translate with
                # register shuffles, every other column with its own load.
                for e in cutlass.range_constexpr(entries):
                    col = rCol[e]
                    src_lane = (col >> Int32(2)) & Int32(31)
                    h0 = cute.arch.shuffle_sync(rPtHead[0], offset=src_lane)
                    h1 = cute.arch.shuffle_sync(rPtHead[1], offset=src_lane)
                    h2 = cute.arch.shuffle_sync(rPtHead[2], offset=src_lane)
                    h3 = cute.arch.shuffle_sync(rPtHead[3], offset=src_lane)
                    sel = col & Int32(3)
                    h01 = h1 if sel == Int32(1) else h0
                    h23 = h3 if sel == Int32(3) else h2
                    head_page = h23 if sel >= Int32(2) else h01
                    use_head = pt_head_ok if col < Int32(128) else Int32(0)
                    # Only entries outside the register head read the table:
                    # a predicated load, so head entries issue no request.
                    pt_addr = mPageTable.iterator.toint() + Int64(
                        cute.crd2idx((request, col), mPageTable.layout)
                    ) * Int64(4)
                    rPage[e] = _ld_global_s32_if(
                        pt_addr, head_page, Int32(1) - use_head
                    )
            else:
                for e in cutlass.range_constexpr(entries):
                    rPage[e] = mPageTable[request, rCol[e]]
        for e in cutlass.range_constexpr(entries):
            page = rPage[e]
            kv_block = (page << Int32(self.page_block_shift)) + (
                rLogical[e] & Int32(self.blocks_per_page - 1)
            )
            live = rValid[e] if page >= Int32(0) else Int32(0)
            rKvBlock[e] = kv_block if live != Int32(0) else dead_block
        return rKvBlock

    @cute.jit
    def _translate_rank_lane(
        self,
        rLogical: cute.Tensor,
        topk_len: Int32,
        split_idx: Int32,
        request: Int32,
        mPageTable: cute.Tensor,
        dead_block: Int32,
        rPtHead: cute.Tensor,
        pt_head_ok: Int32,
    ) -> Int32:
        """Physical 16-token block ID of segment (lane & 7) of this CTA's
        plan step (lane >> 3), with _translate_paged_kv16_lane's validity,
        page lookup and dead-block rules (lanes past the CTA's steps return
        values nobody gathers)."""
        lane_idx = cute.arch.lane_idx()
        logical_blocks = Int32(mPageTable.shape[1]) * Int32(self.blocks_per_page)
        n_total_steps = self._get_n_block_steps(topk_len)
        step_begin, _, _ = self._get_step_partition(
            topk_len, split_idx, self.max_splits
        )
        plan_step = step_begin + (lane_idx >> Int32(3))
        seg = lane_idx & Int32(7)
        # Reordered plan step r holds source step r - 1 (r = 0: the final
        # source step); source step s is TopK entries 8 s .. 8 s + 7.
        source_step = (
            n_total_steps - Int32(1) if plan_step == Int32(0) else plan_step - Int32(1)
        )
        source_step = cutlass.min(source_step, Int32(self.topk_capacity // 8 - 1))
        src_lane = source_step * Int32(2) + (seg >> Int32(2))
        reg = seg & Int32(3)
        v0 = cute.arch.shuffle_sync(rLogical[0], offset=src_lane)
        v1 = cute.arch.shuffle_sync(rLogical[1], offset=src_lane)
        v2 = cute.arch.shuffle_sync(rLogical[2], offset=src_lane)
        v3 = cute.arch.shuffle_sync(rLogical[3], offset=src_lane)
        v01 = v1 if reg == Int32(1) else v0
        v23 = v3 if reg == Int32(3) else v2
        logical = v23 if reg >= Int32(2) else v01
        in_range = Int32(1) if logical >= Int32(0) else Int32(0)
        in_range = in_range if logical < logical_blocks else Int32(0)
        col = (logical >> Int32(self.page_block_shift)) if in_range != Int32(0) else Int32(0)
        source_entry = source_step * Int32(8) + seg
        valid = in_range if source_entry < topk_len else Int32(0)
        head_lane = (col >> Int32(2)) & Int32(31)
        h0 = cute.arch.shuffle_sync(rPtHead[0], offset=head_lane)
        h1 = cute.arch.shuffle_sync(rPtHead[1], offset=head_lane)
        h2 = cute.arch.shuffle_sync(rPtHead[2], offset=head_lane)
        h3 = cute.arch.shuffle_sync(rPtHead[3], offset=head_lane)
        sel = col & Int32(3)
        h01 = h1 if sel == Int32(1) else h0
        h23 = h3 if sel == Int32(3) else h2
        head_page = h23 if sel >= Int32(2) else h01
        use_head = pt_head_ok if col < Int32(128) else Int32(0)
        pt_addr = mPageTable.iterator.toint() + Int64(
            cute.crd2idx((request, col), mPageTable.layout)
        ) * Int64(4)
        page = _ld_global_s32_if(pt_addr, head_page, Int32(1) - use_head)
        kv_block = (page << Int32(self.page_block_shift)) + (
            logical & Int32(self.blocks_per_page - 1)
        )
        live = valid if page >= Int32(0) else Int32(0)
        return kv_block if live != Int32(0) else dead_block

    @cute.jit
    def _gather_rank_step_blocks(
        self, rKvBlock: cute.Tensor, rank_step: Int32, rStepBlocks: cute.Tensor
    ) -> None:
        for tma_segment in cutlass.range_constexpr(self.tma_blocks_per_tile):
            rStepBlocks[tma_segment] = cute.arch.make_warp_uniform(
                cute.arch.shuffle_sync(
                    rKvBlock[0],
                    offset=rank_step * Int32(self.tma_blocks_per_tile)
                    + Int32(tma_segment),
                )
            )

    @cute.jit
    def _dead_kv_block(self, mKSparse_kdl: cute.Tensor) -> Int32:
        """The first 16-token block past the page pool (its TMA box lies
        entirely out of bounds and lands as zeros) in the gather tensor's
        block numbering."""
        if cutlass.const_expr(self.kv_block_tma_4d):
            return Int32(
                cute.size(mKSparse_kdl, mode=[3])
                // (self.sparse_block_size // self.half_block_tokens)
            )
        return Int32(cute.size(mKSparse_kdl, mode=[1]) // self.sparse_block_size)

    @cute.jit
    def _page_table_col(self, logical: Int32, logical_blocks: Int32) -> Int32:
        """The page-table column _translate_paged_kv16_lane reads for one
        TopK entry (column 0 for an entry outside the table)."""
        in_range = Int32(1) if logical >= Int32(0) else Int32(0)
        in_range = in_range if logical < logical_blocks else Int32(0)
        return (
            (logical >> Int32(self.page_block_shift))
            if in_range != Int32(0)
            else Int32(0)
        )

    @cute.jit
    def _issue_page_table_loads(
        self,
        rLogical: cute.Tensor,
        request: Int32,
        mPageTable: cute.Tensor,
        rPagePre: cute.Tensor,
        rPtHead=None,
    ) -> None:
        """Global page-table entries of this lane's TopK entries 4l..4l+3,
        the loads of _translate_paged_kv16_lane on an unstaged row (same
        columns), issued ahead of their use. With ``rPtHead`` (columns
        0..127 of a single-request table, four per lane) entries on those
        columns come from register shuffles and only the others load."""
        entries: cutlass.Constexpr[int] = self.raw_topk_entries_per_lane
        logical_blocks = Int32(mPageTable.shape[1]) * Int32(self.blocks_per_page)
        for e in cutlass.range_constexpr(entries):
            col = self._page_table_col(rLogical[e], logical_blocks)
            if cutlass.const_expr(rPtHead is None):
                rPagePre[e] = mPageTable[request, col]
            else:
                src_lane = (col >> Int32(2)) & Int32(31)
                h0 = cute.arch.shuffle_sync(rPtHead[0], offset=src_lane)
                h1 = cute.arch.shuffle_sync(rPtHead[1], offset=src_lane)
                h2 = cute.arch.shuffle_sync(rPtHead[2], offset=src_lane)
                h3 = cute.arch.shuffle_sync(rPtHead[3], offset=src_lane)
                sel = col & Int32(3)
                h01 = h1 if sel == Int32(1) else h0
                h23 = h3 if sel == Int32(3) else h2
                head_page = h23 if sel >= Int32(2) else h01
                use_head = Int32(1) if col < Int32(128) else Int32(0)
                pt_addr = mPageTable.iterator.toint() + Int64(
                    cute.crd2idx((request, col), mPageTable.layout)
                ) * Int64(4)
                rPagePre[e] = _ld_global_s32_if(
                    pt_addr, head_page, Int32(1) - use_head
                )

    @cute.jit
    def _build_paged_step0_mask(
        self,
        sSparseMaskMeta: cute.Tensor,
        local_valid: Int32,
        topk_len: Int32,
        n_block_steps: Int32,
        split_idx: Int32,
    ) -> None:
        # Four lanes materialize the four 32-column masks for reordered step
        # zero.  Every historical entry is full, the final live entry uses
        # local_valid, and padded entries are zeroed exactly.
        lane_idx = cute.arch.lane_idx()
        if lane_idx < Int32(self.sparse_mask_chunks):
            first_local_mask = Uint32(0xFFFFFFFF)
            if split_idx == Int32(0):
                source_base = (n_block_steps - Int32(1)) * Int32(
                    self.gather_blocks_per_tile
                )
                entry0 = source_base + lane_idx * Int32(2)
                entry1 = entry0 + Int32(1)
                last_live = topk_len - Int32(1)
                valid0 = Int32(0)
                valid1 = Int32(0)
                if entry0 < last_live:
                    valid0 = Int32(self.sparse_block_size)
                elif entry0 == last_live:
                    valid0 = local_valid
                if entry1 < last_live:
                    valid1 = Int32(self.sparse_block_size)
                elif entry1 == last_live:
                    valid1 = local_valid
                mask0 = (Uint32(1) << Uint32(valid0)) - Uint32(1)
                mask1 = (Uint32(1) << Uint32(valid1)) - Uint32(1)
                first_local_mask = mask0 | (mask1 << Uint32(self.sparse_block_size))
            sSparseMaskMeta[lane_idx] = first_local_mask

    @cute.jit
    def _sort_paged_history_blocks(
        self,
        rKvBlock: cute.Tensor,
        n_total_steps: Int32,
        sorted_lo_entry=None,
        sorted_hi_entry=None,
    ) -> None:
        # Ascending physical block order of the entries of source steps
        # 1 .. n - 2 (plan steps 2 .. n - 1, all full history blocks): the
        # final source step (plan step zero: the local block under the
        # step-zero mask) and source step zero (plan step one, issued before
        # this sort) keep their entries. The q_len rows of one request then
        # sweep their overlapping blocks in the same order on neighbouring
        # CTAs, so a block one row gathers is still in L2 when the others
        # gather it. Warp bitonic sort of the 128 lane entries (lane l:
        # entries 4l..4l+3): entries below the range take key -1 (block IDs
        # are non-negative), entries above it the maximum key, and both keep
        # their own block IDs.
        lane = cute.arch.lane_idx()
        entries: cutlass.Constexpr[int] = self.raw_topk_entries_per_lane
        assert entries * self.threads_per_warp == 128
        # Default range: source steps 1 .. n - 2 of a whole row. A split
        # rank passes its own entry range (sorted_lo_entry, sorted_hi_entry).
        sorted_lo = Int32(self.gather_blocks_per_tile)
        sorted_hi = (n_total_steps - Int32(1)) * Int32(self.gather_blocks_per_tile)
        if cutlass.const_expr(sorted_lo_entry is not None):
            sorted_lo = sorted_lo_entry
            sorted_hi = sorted_hi_entry
        rKey = cute.make_rmem_tensor((entries,), Int32)
        for e in cutlass.range_constexpr(entries):
            entry = lane * Int32(entries) + Int32(e)
            rKey[e] = rKvBlock[e]
            if entry < sorted_lo:
                rKey[e] = Int32(-1)
            if entry >= sorted_hi:
                rKey[e] = Int32(0x7FFFFFFF)
        for stage in cutlass.range_constexpr(len(_BITONIC_STAGES_128)):
            seq: cutlass.Constexpr[int] = _BITONIC_STAGES_128[stage][0]
            dist: cutlass.Constexpr[int] = _BITONIC_STAGES_128[stage][1]
            seq_bit: cutlass.Constexpr[int] = seq.bit_length() - 1
            if cutlass.const_expr(dist >= entries):
                # Partner entry e of lane l ^ (dist / entries): keep the
                # minimum when this entry's direction bit equals its
                # lower/upper bit, the maximum otherwise.
                lane_bit: cutlass.Constexpr[int] = (dist // entries).bit_length() - 1
                for e in cutlass.range_constexpr(entries):
                    partner = cute.arch.shuffle_sync_bfly(
                        rKey[e], offset=dist // entries
                    )
                    flip = (
                        (lane >> Int32(seq_bit - 2)) ^ (lane >> Int32(lane_bit))
                    ) & Int32(1)
                    rKey[e] = (
                        cutlass.min(rKey[e], partner)
                        if flip == Int32(0)
                        else cutlass.max(rKey[e], partner)
                    )
            else:
                for e in cutlass.range_constexpr(entries):
                    if cutlass.const_expr((e & dist) == 0):
                        e_hi: cutlass.Constexpr[int] = e ^ dist
                        key_lo = cutlass.min(rKey[e], rKey[e_hi])
                        key_hi = cutlass.max(rKey[e], rKey[e_hi])
                        descending = (
                            ((lane * Int32(entries) + Int32(e)) >> Int32(seq_bit))
                            & Int32(1)
                        )
                        rKey[e] = key_lo if descending == Int32(0) else key_hi
                        rKey[e_hi] = key_hi if descending == Int32(0) else key_lo
        for e in cutlass.range_constexpr(entries):
            entry = lane * Int32(entries) + Int32(e)
            if entry >= sorted_lo and entry < sorted_hi:
                rKvBlock[e] = rKey[e]

    @cute.jit
    def _gather_paged_step_blocks(
        self,
        rKvBlock: cute.Tensor,
        plan_step: Int32,
        n_total_steps: Int32,
        rStepBlocks: cute.Tensor,
    ) -> None:
        # Reordered plan step r holds source step r - 1 (r = 0: the final
        # source step, whose tail the step-zero mask covers); lanes 2s and
        # 2s + 1 translated source step s.
        source_step = (
            n_total_steps - Int32(1) if plan_step == Int32(0) else plan_step - Int32(1)
        )
        lane_base = source_step * Int32(2)
        entries: cutlass.Constexpr[int] = self.raw_topk_entries_per_lane
        for tma_segment in cutlass.range_constexpr(self.tma_blocks_per_tile):
            rStepBlocks[tma_segment] = cute.arch.make_warp_uniform(
                cute.arch.shuffle_sync(
                    rKvBlock[tma_segment % entries],
                    offset=lane_base + Int32(tma_segment // entries),
                )
            )

    @cute.jit
    def _issue_paged_kv_stage(
        self,
        tma_atom_K_sparse: cute.CopyAtom,
        tKgK: cute.Tensor,
        tKsK: cute.Tensor,
        rStepBlocks: cute.Tensor,
        stage_index: Int32,
        tma_bar_ptr,
        kv_evict_first_rt=None,
        kv_half_mbar_ptr=None,
    ) -> None:
        if cutlass.const_expr(self.qk_split_n):
            # Blocks 0-3 (the stage's first 64 tokens) complete on the
            # stage's half barrier, armed here with their bytes; blocks 4-7
            # complete on the pipeline's full barrier (armed with the other
            # half's bytes by the producer acquire).
            half_bar = kv_half_mbar_ptr + stage_index
            with cute.arch.elect_one():
                _mbarrier_arrive_expect_tx_local(
                    Int32(half_bar.toint()),
                    Int32(self.tma_copy_k_bytes * self.kv_barrier_k_stages // 2),
                )
        for tma_segment in cutlass.range_constexpr(self.tma_blocks_per_tile):
            tma_kv_block = rStepBlocks[tma_segment]
            if cutlass.const_expr(self.kv_block_tma_4d):
                block_bar = tma_bar_ptr
                if cutlass.const_expr(
                    self.qk_split_n
                    and tma_segment < self.tma_blocks_per_tile // 2
                ):
                    block_bar = half_bar
                # One 4-D box per block: (half-pair) tile index = block ID.
                cute.copy(
                    tma_atom_K_sparse,
                    tKgK[None, 0, 0, 0, tma_kv_block],
                    tKsK[None, (stage_index, Int32(tma_segment))],
                    tma_bar_ptr=block_bar,
                    cache_policy=Int64(self.kv_l2_cache_policy),
                )
            else:
                kv_block_coord = tma_kv_block
                if cutlass.const_expr(not self.contiguous_pages):
                    # (block in page, page) of a strided pool's block mode, given
                    # explicitly: a flat index into the mode would be decomposed
                    # with a modulo by the runtime page count on every issue.
                    kv_block_coord = (
                        tma_kv_block & Int32(self.blocks_per_page - 1),
                        tma_kv_block >> Int32(self.page_block_shift),
                    )
                if cutlass.const_expr(
                    self.kv_l2_evict_first
                    and kv_evict_first_rt is None
                    and not self.kv_gather_normal_l2
                ):
                    # Each gathered KV block is consumed once per call, so the
                    # large ungrouped gathers are inserted into L2 as evict-first.
                    cute.copy(
                        tma_atom_K_sparse,
                        tKgK[None, 0, kv_block_coord, 0],
                        tKsK[None, (stage_index, Int32(tma_segment))],
                        tma_bar_ptr=tma_bar_ptr,
                        cache_policy=Int64(self.kv_l2_cache_policy),
                    )
                elif cutlass.const_expr(
                    self.kv_l2_evict_first and not self.kv_gather_normal_l2
                ):
                    # Per-row insertion (kv_l2_policy_per_row): warp-uniform.
                    if kv_evict_first_rt:
                        cute.copy(
                            tma_atom_K_sparse,
                            tKgK[None, 0, kv_block_coord, 0],
                            tKsK[None, (stage_index, Int32(tma_segment))],
                            tma_bar_ptr=tma_bar_ptr,
                            cache_policy=Int64(self.kv_l2_cache_policy),
                        )
                    else:
                        cute.copy(
                            tma_atom_K_sparse,
                            tKgK[None, 0, kv_block_coord, 0],
                            tKsK[None, (stage_index, Int32(tma_segment))],
                            tma_bar_ptr=tma_bar_ptr,
                        )
                else:
                    cute.copy(
                        tma_atom_K_sparse,
                        tKgK[None, 0, kv_block_coord, 0],
                        tKsK[None, (stage_index, Int32(tma_segment))],
                        tma_bar_ptr=tma_bar_ptr,
                    )

    @cute.jit
    def _get_n_block_steps(self, topk_len: Int32) -> Int32:
        loop_steps = (topk_len + Int32(7)) >> Int32(3)
        return cutlass.max(loop_steps, Int32(1))

    @cute.jit
    def _get_step_partition(
        self,
        topk_len: Int32,
        split_idx: Int32,
        num_splits: cutlass.Constexpr,
    ) -> Tuple[Int32, Int32, Int32]:
        total_steps = self._get_n_block_steps(topk_len)
        active_splits = Int32(1)
        step_begin = Int32(0)
        step_count = total_steps
        if cutlass.const_expr(num_splits == 2):
            active_splits = cutlass.min(total_steps, Int32(2))
            steps_per_split = total_steps >> Int32(1)
            remainder = total_steps & Int32(1)
            extra_before = split_idx if split_idx < remainder else remainder
            step_begin = split_idx * steps_per_split + extra_before
            step_count = steps_per_split + (
                Int32(1) if split_idx < remainder else Int32(0)
            )
        elif cutlass.const_expr(num_splits == 4):
            active_splits = cutlass.min(total_steps, Int32(4))
            steps_per_split = total_steps >> Int32(2)
            remainder = total_steps & Int32(3)
            extra_before = split_idx if split_idx < remainder else remainder
            step_begin = split_idx * steps_per_split + extra_before
            step_count = steps_per_split + (
                Int32(1) if split_idx < remainder else Int32(0)
            )
        elif cutlass.const_expr(num_splits == 8):
            active_splits = cutlass.min(total_steps, Int32(8))
            steps_per_split = total_steps >> Int32(3)
            remainder = total_steps & Int32(7)
            extra_before = split_idx if split_idx < remainder else remainder
            step_begin = split_idx * steps_per_split + extra_before
            step_count = steps_per_split + (
                Int32(1) if split_idx < remainder else Int32(0)
            )
        return step_begin, step_count, active_splits

    @cute.jit
    def _sparse_meta_slot(self, step: Int32, segment: Int32) -> Int32:
        return (step & Int32(self.sparse_meta_stages - 1)) * Int32(
            self.gather_blocks_per_tile
        ) + segment

    @cute.jit
    def _sparse_score_bitmask(
        self,
        sSparseMaskMeta: cute.Tensor,
        chunk: int,
    ) -> Uint32:
        return sSparseMaskMeta[Int32(chunk)]

    @cute.jit
    def _load_sparse_k_stage(
        self,
        tma_atom_K_sparse: cute.CopyAtom,
        tKgK: cute.Tensor,
        tKsK: cute.Tensor,
        sSparseKvMeta: cute.Tensor,
        step: Int32,
        stage_index: Int32,
        tma_bar_ptr,
    ) -> None:
        for tma_segment in cutlass.range_constexpr(self.tma_blocks_per_tile):
            # Flat KV uses request-local and paged KV page-resolved block IDs.
            # Padding entries use block zero and are excluded by the step-zero
            # score mask.
            kv_block = sSparseKvMeta[self._sparse_meta_slot(step, Int32(tma_segment))]
            tma_kv_block = cute.arch.make_warp_uniform(kv_block)
            cute.copy(
                tma_atom_K_sparse,
                tKgK[None, 0, tma_kv_block, 0],
                tKsK[None, (stage_index, Int32(tma_segment))],
                tma_bar_ptr=tma_bar_ptr,
            )

    #  GPU device kernel
    @cute.kernel
    def kernel(
        self,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        tiled_mma_qk_ts: cute.TiledMma,
        tiled_mma_pv_issue: cute.TiledMma,
        tiled_mma_qk_half: cute.TiledMma,
        tma_atom_Q: cute.CopyAtom,
        mQ_qdl: cute.Tensor,
        tma_atom_K_sparse: cute.CopyAtom,
        mKSparse_kdl: cute.Tensor,
        tma_atom_O: cute.CopyAtom,
        mO_tma_qdl: cute.Tensor,
        mTopkIndices: cute.Tensor,
        mTopkLength: cute.Tensor,
        mCuSeqlensQ: Optional[cute.Tensor],
        mCuSeqlensK: Optional[cute.Tensor],
        mLocalValidTokens: Optional[cute.Tensor],
        mPageTable: Optional[cute.Tensor],
        mRowRequest: Optional[cute.Tensor],
        mKVPool: cute.Tensor,
        mO_qdl: cute.Tensor,
        mScale: Optional[cute.Tensor],
        scale_softmax_log2: Float32,
        cluster_layout_vmnk: cute.Layout,
        sQ_layout: cute.ComposedLayout,
        sK_layout: cute.ComposedLayout,
        tP_layout: cute.ComposedLayout,
        tP_layout_issue: cute.ComposedLayout,
        sV_layout: cute.ComposedLayout,
        sK_sparse_load_layout: cute.ComposedLayout,
        sO_layout: cute.ComposedLayout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if cutlass.const_expr(not self.paged_kv):
            # PDL: the TopK producer releases this grid early; every global
            # read below may depend on it or on earlier stream work.
            cute.arch.griddepcontrol_wait()
        block_x, _, _ = cute.arch.block_idx()
        global_q_for_cta, head_group_for_cta, split_for_cta = decode_head_group_tile(
            block_x, self.max_splits, self.head_groups
        )
        mr_grid = Int32(1)
        mr_n_rows = Int32(1)
        mr_sched = None
        if cutlass.const_expr(self.multi_row):
            # Launch-static slot schedule (see __init__): every wave but the
            # last is full; the last wave's slots below the row count exist.
            mr_grid_x, _, _ = cute.arch.grid_dim()
            mr_grid = Int32(mr_grid_x)
            mr_rows = Int32(mTopkIndices.shape[1])
            mr_waves = (mr_rows + mr_grid - Int32(1)) // mr_grid
            mr_last_count = mr_rows - (mr_waves - Int32(1)) * mr_grid
            # The last wave's slots go to CTAs 0 .. last_count - 1 (_mr_slot),
            # which serve one more row.
            mr_n_rows = mr_waves - Int32(1) + (
                Int32(1) if block_x < mr_last_count else Int32(0)
            )
            mr_sched = (
                block_x,
                mr_grid,
                mr_waves,
                mr_last_count,
            )
            # Slot zero's row is known only after the PDL wait (the order
            # depends on every row's TopK length). The provisional row is the
            # slot's index-order row, exact when all rows have the same step
            # count; its request's page table is staged meanwhile.
            global_q_for_cta = self._mr_slot(Int32(0), mr_sched)
        if cutlass.const_expr(self.paged_kv):
            # The plan-owned request of this CTA's (first) row, issued first so
            # its latency overlaps the barrier and pipeline setup below; the
            # page-table staging is its first use.
            if cutlass.const_expr(self.page_table_l2_prefetch):
                if warp_idx == self.spare_warp_id:
                    self._prefetch_page_table_l2(mPageTable, block_x)
            # The plan-owned row request and local valid-token count are read
            # only by the warps that consume them: a global load still in
            # flight when a warp releases registers (setmaxregister_decrease)
            # holds that warp until it lands, so the other warps issue no plan
            # read before their release.
            request_for_cta = Int32(0)
            local_valid_for_cta = Int32(0)
            if cutlass.const_expr(self.mr_sm103):
                # SM103 multi-row CTAs stage no provisional page-table row:
                # its request -> row round trips would precede every warp's
                # row-order reads, and with mixed TopK step counts slot zero
                # rarely names the index-order row anyway. Row zero's request
                # comes with the row order (slot zero's row is staged right
                # after it), so no plan request matches this placeholder.
                request_for_cta = Int32(-1)
            elif cutlass.const_expr(self.multi_row):
                # Multi-row CTAs read the provisional row's request before
                # their register release only when every warp stages its
                # page-table row (a row no wider than the staging threshold);
                # otherwise row zero's request comes with the row order.
                if Int32(mPageTable.shape[1]) <= Int32(self.page_table_smem_entries):
                    request_for_cta = mRowRequest[global_q_for_cta]
            # Paged decode reads only launch-static and plan-owned data until
            # its PDL wait below; the work predicate is derived after it.
            # The load warp alone takes its PDL wait here, at entry, and
            # issues the head of the TopK -> page-table -> KV chain (its TopK
            # row and the row's length) while the other warps run the
            # launch-static prologue, so that chain starts one dependent memory
            # round trip earlier than behind the prologue. The other warps keep
            # their wait below; nothing they read before it changes.
            rTopkRow = cute.make_rmem_tensor((4,), Int32)
            rPagePre = cute.make_rmem_tensor((self.raw_topk_entries_per_lane,), Int32)
            topk_len_early = Int32(0)
            rPtHead = None
            if cutlass.const_expr(
                self.page_table_head or self.unsplit_page_table_head
            ):
                rPtHead = cute.make_rmem_tensor((4,), Int32)
                # Narrow tables use the global-load fallback; keep its
                # unused shuffle operands defined as well.
                rPtHead.fill(Int32(0))
            pt_head_ok = Int32(0)
            if warp_idx == self.load_warp_id:
                if cutlass.const_expr(not self.multi_row):
                    request_for_cta = mRowRequest[global_q_for_cta]
                    local_valid_for_cta = mLocalValidTokens[global_q_for_cta]
                if cutlass.const_expr(self.page_table_head):
                    # Plan-owned (readable before the PDL wait); with one
                    # page-table row the request is row 0.
                    if Int32(mPageTable.shape[0]) == Int32(1):
                        if Int32(mPageTable.shape[1]) >= Int32(128):
                            pt_head_ok = Int32(1)
                            mPtHeadVec = cute.tiled_divide(
                                mPageTable[Int32(0), None], (4,)
                            )
                            cute.autovec_copy(
                                mPtHeadVec[None, cute.arch.lane_idx()], rPtHead
                            )
                if cutlass.const_expr(self.unsplit_page_table_head):
                    # Same plan-owned head for the unsplit early page loads.
                    if Int32(mPageTable.shape[0]) == Int32(1):
                        if Int32(mPageTable.shape[1]) >= Int32(128):
                            pt_head_ok = Int32(1)
                            mPtHeadVecU = cute.tiled_divide(
                                mPageTable[Int32(0), None], (4,)
                            )
                            cute.autovec_copy(
                                mPtHeadVecU[None, cute.arch.lane_idx()], rPtHead
                            )
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_Q)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_K_sparse)
                if cutlass.const_expr(not self.split_kv):
                    cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_O)
                if cutlass.const_expr(self.early_topk_read):
                    cute.arch.griddepcontrol_wait()
                    mTopkRowVec = cute.tiled_divide(
                        mTopkIndices[Int32(0), global_q_for_cta, None], (4,)
                    )
                    cute.autovec_copy(
                        mTopkRowVec[None, cute.arch.lane_idx()], rTopkRow
                    )
                    if cutlass.const_expr(not self.multi_row):
                        topk_len_early = mTopkLength[Int32(0), global_q_for_cta]
        else:
            if cutlass.const_expr(self.guard_cta_work):
                topk_len_for_cta = mTopkLength[Int32(0), global_q_for_cta]
                active_splits_for_cta = cutlass.min(
                    self._get_n_block_steps(topk_len_for_cta),
                    Int32(self.max_splits),
                )
                cta_has_work = split_for_cta < active_splits_for_cta
            else:
                # Flat split-1 runs one CTA per query row: _get_n_block_steps
                # clamps to >= 1, so min(steps, max_splits=1) == 1 and split rank 0
                # always has work. Folding that to a compile-time constant removes a
                # dependent topk_length global read from every warp's startup
                # path (it gated the TMA descriptor prefetches, the TMEM
                # allocation, and all role branches).
                active_splits_for_cta = Int32(1)
                cta_has_work = True

            #
            # Prefetch tma desc
            #
            if cta_has_work and warp_idx == self.load_warp_id:
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_Q)
                cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_K_sparse)
                if cutlass.const_expr(not self.split_kv):
                    cute.nvgpu.cpasync.prefetch_descriptor(tma_atom_O)

        mma_tile_coord_v = Int32(0)
        cta_rank_in_cluster = Int32(0)
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(
            cta_rank_in_cluster
        )

        # Alloc
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        assert cute.size(cluster_layout_vmnk) == 1, "the pipelines are CTA-local"
        # Every pipeline's barriers are queued here and initialized in one
        # warp-0 elect block below (_init_mbarrier_batch).
        mbar_batch = []
        load_q_pipeline = _cta_pipeline(
            pipeline.PipelineTmaUmma,
            mbar_batch,
            num_stages=self.q_stage,
            producer_group=make_thread_cooperative_group(1),
            consumer_group=make_thread_cooperative_group(1),
            tx_count=self.tma_copy_q_bytes,
            barrier_storage=storage.load_q_mbar_ptr.data_ptr(),
        )
        load_q_producer, load_q_consumer = load_q_pipeline.make_participants()
        load_k_pipeline = _cta_pipeline(
            pipeline.PipelineTmaUmma,
            mbar_batch,
            num_stages=self.kv_stage,
            producer_group=make_thread_cooperative_group(1),
            consumer_group=make_thread_cooperative_group(1),
            tx_count=(
                self.tma_copy_k_bytes * self.kv_barrier_k_stages
                // (2 if self.qk_split_n else 1)
            ),
            barrier_storage=storage.load_kv_mbar_ptr.data_ptr(),
        )
        _, load_k_consumer = load_k_pipeline.make_participants()
        # S stage s is statically owned by softmax group s. Each pipe is
        # a plain two-party 1-stage ring (MMA producer, one 128-thread
        # warpgroup consumer) — sequential parity on both sides, no shared-
        # buffer phase coupling. "S released" doubles as the
        # implicit P-written signal (release happens after the P store),
        # which orders PV(i) against QK(i+2) on the same stage.
        mma_s0_producer, mma_s0_consumer = _cta_pipeline(
            pipeline.PipelineUmmaAsync,
            mbar_batch,
            num_stages=1,
            producer_group=make_thread_cooperative_group(1),
            consumer_group=make_thread_cooperative_group(
                self.softmax_stats_warps
                * self.threads_per_warp
                * self.cluster_shape_mnk[0],
            ),
            barrier_storage=storage.mma_s_mbar_ptr.data_ptr(),
        ).make_participants()
        mma_s1_producer, mma_s1_consumer = _cta_pipeline(
            pipeline.PipelineUmmaAsync,
            mbar_batch,
            num_stages=1,
            producer_group=make_thread_cooperative_group(1),
            consumer_group=make_thread_cooperative_group(
                self.softmax_stats_warps
                * self.threads_per_warp
                * self.cluster_shape_mnk[0],
            ),
            barrier_storage=storage.mma_s_mbar_ptr.data_ptr() + 2,
        ).make_participants()
        s_corr_producer, s_corr_consumer = _cta_pipeline(
            pipeline.PipelineAsync,
            mbar_batch,
            num_stages=self.s_corr_stage,
            # Stats pipe of softmax group 0 (its owned steps 0,2,4,...).
            # Group 1 publishes through s_corr1 below; correction alternates.
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.softmax_stats_warps
            ),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.correction_warp_ids)
            ),
            barrier_storage=storage.s_corr_mbar_ptr.data_ptr(),
        ).make_participants()
        # Paged decode translates its TopK in the load warp: this flat-only
        # pipeline's barriers stay uninitialized there.
        topk_prefetch_producer, topk_prefetch_consumer = _cta_pipeline(
            pipeline.PipelineAsync,
            mbar_batch,
            init=not self.paged_kv,
            num_stages=self.topk_prefetch_stages,
            producer_group=make_thread_cooperative_group(self.threads_per_warp),
            consumer_group=make_thread_cooperative_group(self.threads_per_warp),
            barrier_storage=storage.topk_prefetch_mbar_ptr.data_ptr(),
        ).make_participants()
        sum_producer, sum_consumer = _cta_pipeline(
            pipeline.PipelineAsync,
            mbar_batch,
            num_stages=1,
            # Both softmax groups publish their final (m_g, sum_g) into
            # sFinalStats; correction merges and normalizes once per unit.
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.softmax_warp_ids)
            ),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.correction_warp_ids)
            ),
            barrier_storage=storage.sum_mbar_ptr.data_ptr(),
        ).make_participants()
        # The two runtime warp-group branches must not mutate the same Python
        # participant state during lowering. Both clones start at the same
        # stage and still arrive on the shared 256-thread producer barrier.
        sum0_producer = sum_producer.clone()
        sum1_producer = sum_producer.clone()
        # Softmax group 1's stats pipe (its owned steps 1,3,5,...).
        s_corr1_producer, s_corr1_consumer = _cta_pipeline(
            pipeline.PipelineAsync,
            mbar_batch,
            num_stages=self.s_corr_stage,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.softmax_stats_warps
            ),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * len(self.correction_warp_ids)
            ),
            barrier_storage=storage.s_corr1_mbar_ptr.data_ptr(),
        ).make_participants()
        # Max-relay channels over sMaxRelay[wg][row] (1-deep each).
        # relay01: WG0 publishes its running max for trip t; WG1 reads it
        # the same trip before deciding its own rebase. relay10: WG1
        # publishes at trips 0..T-2; WG0 reads it at trips 1..T-1 (lag 1).
        # The lazy-rebase margin makes the lag numerically safe: each
        # group's own tile is bounded against the max it actually used.
        relay01_producer, relay01_consumer = _cta_pipeline(
            pipeline.PipelineAsync,
            mbar_batch,
            num_stages=1,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.softmax_stats_warps
            ),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.softmax_stats_warps
            ),
            barrier_storage=storage.relay_mbar_ptr.data_ptr(),
        ).make_participants()
        relay10_producer, relay10_consumer = _cta_pipeline(
            pipeline.PipelineAsync,
            mbar_batch,
            num_stages=1,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.softmax_stats_warps
            ),
            consumer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.softmax_stats_warps
            ),
            barrier_storage=storage.relay_mbar_ptr.data_ptr() + 2,
        ).make_participants()
        mma_corr_producer, mma_corr_consumer = _cta_pipeline(
            pipeline.PipelineUmmaAsync,
            mbar_batch,
            num_stages=self.mma_corr_stage,
            producer_group=make_thread_cooperative_group(1),
            consumer_group=make_thread_cooperative_group(
                len(self.correction_warp_ids)
                * self.threads_per_warp
                * self.cluster_shape_mnk[0],
            ),
            barrier_storage=storage.mma_corr_mbar_ptr.data_ptr(),
        ).make_participants()
        # Keep CUTLASS's proven full-barrier phase/index machinery. One-way
        # mode commits/advances only the full side and waits/advances only
        # the consumer side: no empty acquire/release and therefore no
        # midpoint tcgen05.commit.
        p_ready_stages = self.pv_stream_ready_events
        p_ready0_producer, p_ready0_consumer = _cta_pipeline(
            pipeline.PipelineAsyncUmma,
            mbar_batch,
            num_stages=p_ready_stages,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.softmax_stats_warps
            ),
            consumer_group=make_thread_cooperative_group(1),
            barrier_storage=storage.p_ready_mbar_ptr.data_ptr(),
        ).make_participants()
        p_ready1_pipeline = _cta_pipeline(
            pipeline.PipelineAsyncUmma,
            mbar_batch,
            num_stages=p_ready_stages,
            producer_group=make_thread_cooperative_group(
                self.threads_per_warp * self.softmax_stats_warps
            ),
            consumer_group=make_thread_cooperative_group(1),
            barrier_storage=(storage.p_ready_mbar_ptr.data_ptr() + 2 * p_ready_stages),
        )
        p_ready1_producer, p_ready1_consumer = p_ready1_pipeline.make_participants()
        # Single-barrier (pointer, arrive count) inits of the variant, issued
        # with the pipelines' barriers below.
        mbar_extra = []
        # Tensor memory dealloc barrier init
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            # Every schedule builds its TMEM pointer (column zero) in the
            # allocator warp and orders the other roles behind it through
            # pipeline publication, so nothing retrieves the pointer through
            # this barrier; it only satisfies the constructor.
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.mma_warp_id,
            is_two_cta=False,
        )
        if cutlass.const_expr(self.group_push_merge):
            # Peers push into this CTA's receive buffer (and its receive
            # mbarrier) at any time after this rendezvous, so every rank must
            # have entered the cluster first. It completes before the PDL wait.
            entry_cluster_layout = cute.make_layout((self.max_splits, 1))
        else:
            entry_cluster_layout = cluster_layout_vmnk
        merge_recv_mbar_ptr = None
        if cutlass.const_expr(self.async_push_merge):
            # Initialized before the entry cluster rendezvous below, which
            # every peer passes before its first push.
            merge_recv_mbar_ptr = storage.merge_recv_mbar_ptr.data_ptr()
            mbar_extra.append(
                (
                    merge_recv_mbar_ptr,
                    Int32(1 + self.threads_per_warp * len(self.correction_warp_ids)),
                )
            )
            if cutlass.const_expr(self.progressive_merge):
                # Gate B (columns 128-191): same arrivals, its own bytes.
                mbar_extra.append(
                    (
                        merge_recv_mbar_ptr + 1,
                        Int32(
                            1 + self.threads_per_warp * len(self.correction_warp_ids)
                        ),
                    )
                )
                # Gate S (every source's (max, sum) pairs): same arrivals.
                mbar_extra.append(
                    (
                        merge_recv_mbar_ptr + 2,
                        Int32(
                            1 + self.threads_per_warp * len(self.correction_warp_ids)
                        ),
                    )
                )
        q_tmem_mbar_ptr = storage.q_tmem_mbar_ptr.data_ptr()
        if cutlass.const_expr(self.qk_a_tmem):
            mbar_extra.append((q_tmem_mbar_ptr, Int32(1)))
        kv_half_mbar_ptr = None
        if cutlass.const_expr(self.qk_split_n):
            kv_half_mbar_ptr = storage.kv_half_mbar_ptr.data_ptr()
            for half_stage in cutlass.range_constexpr(self.kv_stage):
                mbar_extra.append((kv_half_mbar_ptr + half_stage, Int32(1)))
        # One elect block initializes every barrier of the variant; the init
        # fence of pipeline_init_arrive below publishes them (to the cluster
        # peers too, ahead of the entry rendezvous).
        if warp_idx == Int32(0):
            with cute.arch.elect_one():
                _init_mbarrier_batch(mbar_batch, mbar_extra)
        # Publish pipeline barrier initialization before participating warps proceed.
        pipeline.pipeline_init_arrive(
            cluster_shape_mn=entry_cluster_layout, is_relaxed=True
        )
        if cutlass.const_expr(self.early_kv_issue):
            # Warp 0 initialized (and fenced) every barrier above; the load
            # warp syncs on this before its first KV stage (pre-rendezvous).
            if warp_idx == Int32(0):
                self.kv_init_barrier.arrive()

        # Q is dead after the final QK train; sO is first touched only after
        # the last PV/correction train.  Reinterpret one raw allocation with
        # each operand's independent swizzle across those disjoint lifetimes.
        if cutlass.const_expr(self.q_in_ring):
            # Ring stage 0 doubles as the Q tile and the O staging slabs.
            sK_storage = smem.allocate(self.kv_smem_alloc_bytes, byte_alignment=1024)
            sQO_storage = sK_storage
        else:
            sQO_storage = smem.allocate(self.qo_smem_alloc_bytes, byte_alignment=128)
        sQ = cute.make_tensor(
            cute.recast_ptr(sQO_storage, sQ_layout.inner, dtype=self.q_dtype),
            sQ_layout.outer,
        )
        if cutlass.const_expr(not self.q_in_ring):
            sK_storage = smem.allocate(self.kv_smem_alloc_bytes, byte_alignment=128)
        if cutlass.const_expr(self.group_push_merge):
            sRecvStorage = smem.allocate(self.push_recv_bytes, byte_alignment=128)
            sRecvF = cute.recast_ptr(sRecvStorage, dtype=Float32)
        else:
            sRecvF = None
        sV_storage = sK_storage
        sK = cute.make_tensor(
            cute.recast_ptr(sK_storage, sK_layout.inner, dtype=self.k_dtype),
            sK_layout.outer,
        )
        # After the final PV train, the unified K/V staging allocation is
        # dead. The split path reuses its prefix as an FP32 partial-numerator
        # plus per-head max/sum mailbox. Every CTA has the
        # identical SMEM offset, allowing peers in the token cluster to map
        # these tensors directly through DSMEM without global scratch.  The
        # four-word row skew avoids the power-of-two-pitch bank aliasing of
        # the native 192-column numerator while preserving its logical shape.
        sPartialBase = cute.recast_ptr(sK_storage, dtype=Float32)
        sPartialO = cute.make_tensor(
            sPartialBase,
            cute.make_layout(
                (self.qhead_per_kvhead, self.head_dim_v),
                stride=(self.partial_o_pitch, 1),
            ),
        )
        sPartialStatsBase = sPartialBase + self.qhead_per_kvhead * self.partial_o_pitch
        # Paired max and sum let peer statistics arrive in one aligned 64-bit
        # DSMEM transaction; the other variants keep separate compact arrays.
        if cutlass.const_expr(self.paired_split_stats):
            sPartialMax = cute.make_tensor(
                sPartialStatsBase,
                cute.make_layout((self.qhead_per_kvhead,), stride=(2,)),
            )
            sPartialSum = cute.make_tensor(
                sPartialStatsBase + 1,
                cute.make_layout((self.qhead_per_kvhead,), stride=(2,)),
            )
        else:
            sPartialMax = cute.make_tensor(
                sPartialStatsBase,
                cute.make_layout((self.qhead_per_kvhead,)),
            )
            sPartialSum = cute.make_tensor(
                sPartialStatsBase + self.qhead_per_kvhead,
                cute.make_layout((self.qhead_per_kvhead,)),
            )
        sV_offset = self.half_block_tokens * (self.head_dim - self.head_dim_v)
        # Two 16 KiB swizzled BF16 O slabs over the now-dead Q allocation.
        # The first store reads stage 0 while correction fills stage 1, then
        # stage 0 is reused for the final D64 panel.
        sO = cute.make_tensor(
            cute.recast_ptr(sQO_storage, sO_layout.inner, dtype=self.o_dtype),
            sO_layout.outer,
        )
        sV = cute.make_tensor(
            cute.recast_ptr(
                sV_storage + sV_offset,
                sV_layout.inner,
                dtype=self.v_dtype,
            ),
            sV_layout.outer,
        )
        sK_sparse_load = cute.make_tensor(
            cute.recast_ptr(
                sK_storage, sK_sparse_load_layout.inner, dtype=self.k_dtype
            ),
            sK_sparse_load_layout.outer,
        )
        sSparseKvMeta = storage.sSparseKvMeta.get_tensor(
            cute.make_layout(
                (
                    self.kv_meta_ring_stages,
                    self.sparse_meta_stages * self.gather_blocks_per_tile,
                ),
                stride=(self.sparse_meta_stages * self.gather_blocks_per_tile, 1),
            )
        )
        sNBlockSteps = storage.sNBlockSteps.get_tensor(
            cute.make_layout((self.sparse_work_slots,))
        )
        sSparseMaskMeta = storage.sSparseMaskMeta.get_tensor(
            cute.make_layout(
                (self.sparse_work_slots, self.sparse_mask_chunks),
                stride=(self.sparse_mask_chunks, 1),
            )
        )
        sTopkPrefetchMeta = storage.sTopkPrefetchMeta.get_tensor(
            cute.make_layout(
                (self.topk_prefetch_stages, self.topk_prefetch_entries),
                stride=(self.topk_prefetch_entries, 1),
            )
        )
        # [wg][row]: each softmax group's latest published running max.
        sMaxRelay = storage.sMaxRelay.get_tensor(
            cute.make_layout(
                (2, self.qhead_per_kvhead),
                stride=(self.qhead_per_kvhead, 1),
            )
        )
        sCorrDelta = storage.sCorrDelta.get_tensor(
            cute.make_layout(
                (2, self.s_corr_stage, self.qhead_per_kvhead),
                stride=(
                    self.s_corr_stage * self.qhead_per_kvhead,
                    self.qhead_per_kvhead,
                    1,
                ),
            )
        )
        # [wg][row][(m_g, sum_g)]: tile-end stats for the final merge. The
        # region occupies the tail of output stage 1 inside the Q/O allocation.
        # It is read before stage 0 is published; that barrier makes the later
        # stage-1 overwrite safe. The softmax
        # rendezvous below ensures every final QK has completed before either
        # group writes this alias.
        sFinalStats = cute.make_tensor(
            cute.recast_ptr(sQO_storage + self.final_stats_offset_bytes, dtype=Float32),
            cute.make_layout(
                (2, self.qhead_per_kvhead, 2),
                stride=(2 * self.qhead_per_kvhead, 2, 1),
            ),
        )
        if cutlass.const_expr(self.q_in_ring):
            sFinalStats = storage.sFinalStatsQr.get_tensor(
                cute.make_layout(
                    (2, self.qhead_per_kvhead, 2),
                    stride=(2 * self.qhead_per_kvhead, 2, 1),
                )
            )
        if cutlass.const_expr(self.o_slab_per_panel):
            sFinalStats = storage.sFinalStatsPs.get_tensor(
                cute.make_layout(
                    (2, self.qhead_per_kvhead, 2),
                    stride=(2 * self.qhead_per_kvhead, 2, 1),
                )
            )
        if cutlass.const_expr(self.multi_row):
            sFinalStats = storage.sFinalStatsMr.get_tensor(
                cute.make_layout(
                    (2, self.qhead_per_kvhead, 2),
                    stride=(2 * self.qhead_per_kvhead, 2, 1),
                )
            )
            mr_sched = mr_sched + (
                storage.sMrSched.get_tensor(
                    cute.make_layout((3 * self.mr_max_rows_per_cta,))
                ),
            )
        thr_mma_qk = tiled_mma_qk.get_slice(mma_tile_coord_v)  # default 1sm
        thr_mma_pv = tiled_mma_pv.get_slice(mma_tile_coord_v)  # default 1sm
        tSrQ = thr_mma_qk.make_fragment_A(sQ)
        tSrK = thr_mma_qk.make_fragment_B(sK)
        qk_acc_shape = thr_mma_qk.partition_shape_C(
            (self.mma_tiler_qk[0], self.mma_tiler_qk[1])
        )
        tStS = thr_mma_qk.make_fragment_C(cute.append(qk_acc_shape, self.qk_acc_stage))
        pv_acc_shape = thr_mma_pv.partition_shape_C(
            (self.mma_tiler_pv[0], self.mma_tiler_pv[1])
        )
        tOtO = thr_mma_pv.make_fragment_C(pv_acc_shape)
        tOtO_layout = cute.append(
            tOtO.layout,
            cute.make_layout(
                self.iterations_pv,
                stride=self.mma_tiler_pv[1] // self.tmem_warp_shape_mn[1],
            ),
        )
        tStS = cute.make_tensor(tStS.iterator + self.tmem_s_offset, tStS.layout)
        tOtO_staged = cute.make_tensor(tOtO.iterator + self.tmem_o_offset, tOtO_layout)
        # MMA-issue views (M=64 on the owned half-subpartition for strided
        # head groups; identical to the M=128 views otherwise). Only the MMA
        # warp issues through them; every TMEM reader keeps the M=128 views.
        issue_lane_off = Int32(0)
        if cutlass.const_expr(self.mma_m64):
            issue_half = head_group_for_cta
            if cutlass.const_expr(self.head_groups == 4):
                issue_half = head_group_for_cta // Int32(2)
            issue_lane_off = issue_half * Int32(16 << 16)
        thr_mma_pv_issue = tiled_mma_pv_issue.get_slice(mma_tile_coord_v)
        tOrV_issue = thr_mma_pv_issue.make_fragment_B(sV)
        tOtO_issue = thr_mma_pv_issue.make_fragment_C(
            thr_mma_pv_issue.partition_shape_C(
                (self.mma_issue_m, self.mma_tiler_pv[1])
            )
        )
        tOtO_issue_staged = cute.make_tensor(
            tOtO_issue.iterator + self.tmem_o_offset + issue_lane_off,
            cute.append(
                tOtO_issue.layout,
                cute.make_layout(
                    self.iterations_pv,
                    stride=self.mma_tiler_pv[1] // self.tmem_warp_shape_mn[1],
                ),
            ),
        )
        tS_issue_layout = tStS[None, None, None, 0].layout
        if cutlass.const_expr(self.qk_a_tmem):
            thr_mma_qk_issue = tiled_mma_qk_ts.get_slice(mma_tile_coord_v)
            tS_issue_layout = thr_mma_qk_issue.make_fragment_C(
                thr_mma_qk_issue.partition_shape_C(
                    (self.mma_issue_m, self.mma_tiler_qk[1])
                )
            ).layout

        if cutlass.const_expr(self.paged_kv and not self.multi_row):
            # Warp 0 initialized and fenced the Q barrier above: it takes its
            # own PDL wait and issues the one-row Q TMA right away, so Q
            # streams in beside the load warp's TopK chain instead of after
            # the TMEM allocation and the entry rendezvous. The Q tile and
            # its barrier are CTA-local (no peer is involved).
            if warp_idx == Int32(0):
                cute.arch.griddepcontrol_wait()
                if cutlass.const_expr(self.q_owned_rows):
                    self._issue_q_owned_load(
                        global_q_for_cta,
                        head_group_for_cta,
                        tma_atom_Q,
                        mQ_qdl,
                        sQO_storage,
                        sQ_layout.inner,
                        load_q_pipeline,
                        Int32(mTopkIndices.shape[1]),
                    )
                elif cutlass.const_expr(self.q_in_ring):
                    # Ring stage 0 of the fresh ring: armed with the Q bytes
                    # (one stage) on its own full barrier; the load warp's
                    # gathers start at stage 1.
                    load_k_pipeline.sync_object_full.arrive(
                        Int32(0), load_k_pipeline.producer_mask
                    )
                    self._issue_q_ring_load(
                        global_q_for_cta,
                        thr_mma_qk,
                        tma_atom_Q,
                        mQ_qdl,
                        sK_storage,
                        sQ_layout,
                        Int32(0),
                        load_k_pipeline.sync_object_full.get_barrier(Int32(0)),
                        Int32(mTopkIndices.shape[1]),
                    )
                else:
                    self.issue_q_load(
                        global_q_for_cta,
                        thr_mma_qk,
                        tma_atom_Q,
                        mQ_qdl,
                        sQ,
                        load_q_pipeline,
                        block_in_cluster_coord_vmnk,
                        cluster_layout_vmnk,
                        split_for_cta,
                        q_rows=Int32(mTopkIndices.shape[1]),
                    )
        if cutlass.const_expr(self.paged_kv):
            # Stage this request's plan-owned page-table row in the KV
            # allocation while the TopK producer still runs. The row is dead
            # once the load warp has translated the TopK row into block IDs,
            # which strictly precedes its first KV TMA into this allocation.
            page_table_cols = Int32(mPageTable.shape[1])
            if cutlass.const_expr(self.multi_row):
                page_table_in_smem = page_table_cols <= Int32(
                    self.page_table_smem_entries
                )
            else:
                # One-row CTAs stage nothing: their load warp reads its TopK
                # row at entry and translates it through the global page
                # table as soon as it lands (clustered CTAs before their entry
                # rendezvous): one dependent round trip that reads only the
                # lines the TopK selects, where a staged row adds the
                # request -> row -> CTA barrier chain and reads the whole row.
                page_table_in_smem = False
            sPageTable = cute.make_tensor(
                cute.recast_ptr(sK_storage, dtype=Int32),
                cute.make_layout((self.page_table_smem_entries,)),
            )
            if cutlass.const_expr(not self.mr_sm103):
                if page_table_in_smem:
                    self._stage_page_table_row(
                        mPageTable, request_for_cta, sPageTable, page_table_cols, tidx
                    )
                    # The load warp's first KV TMA overwrites these entries.
                    cute.arch.fence_view_async_shared()
            if cutlass.const_expr(
                cute.size(entry_cluster_layout) > 1 and self.multi_row
            ):
                # The cluster arrive above precedes the staging stores, so the
                # cluster wait does not order them for the load warp.
                cute.arch.barrier()
            if cutlass.const_expr(self.early_page_loads):
                # The load warp's TopK row (read at entry) selects the
                # page-table entries; their loads go out now (after this
                # warp's cluster arrive), ahead of the translation in
                # load_loop.
                if warp_idx == self.load_warp_id:
                    if cutlass.const_expr(self.unsplit_page_table_head):
                        if pt_head_ok != Int32(0):
                            self._issue_page_table_loads(
                                rTopkRow,
                                request_for_cta,
                                mPageTable,
                                rPagePre,
                                rPtHead,
                            )
                        else:
                            self._issue_page_table_loads(
                                rTopkRow, request_for_cta, mPageTable, rPagePre
                            )
                    else:
                        self._issue_page_table_loads(
                            rTopkRow, request_for_cta, mPageTable, rPagePre
                        )

        # Every warp starts at the common 48-register budget; role owners
        # increase their allocation immediately before entering hot code.
        cute.arch.setmaxregister_decrease(self.num_regs_other)

        if cutlass.const_expr(not self.paged_kv):
            # A full-capacity TMEM reservation necessarily starts at column zero.
            # Start it as soon as the allocator warp has published pipeline init so
            # allocation latency overlaps the remaining cluster-init skew.
            if cta_has_work and warp_idx == self.mma_warp_id:
                tmem.allocate(self.tmem_alloc_cols)
                cute.arch.sync_warp()
        else:
            # Every launched CTA reserves TMEM before the PDL wait; CTAs that
            # turn out to own no split work release it right after the wait.
            if warp_idx == self.mma_warp_id:
                tmem.allocate(self.tmem_alloc_cols)
                cute.arch.sync_warp()

        # Clustered one-row CTAs: a row wider than the staging threshold
        # translates its TopK through global memory, so the load warp issues
        # those page-table reads as soon as its TopK row lands, before its
        # own cluster wait (which no other warp waits on).
        early_kv_translate = self.paged_kv and not self.multi_row and (
            cute.size(entry_cluster_layout) > 1
        ) and self.early_topk_read and self.early_kv_translate_ok and (
            not self.early_page_loads
        )
        rKvBlockEarly = None
        if cutlass.const_expr(early_kv_translate):
            rKvBlockEarly = cute.make_rmem_tensor((4,), Int32)
            if warp_idx == self.load_warp_id:
                if not page_table_in_smem:
                    if cutlass.const_expr(self.rank_translate):
                        dead_rank = self._dead_kv_block(mKSparse_kdl)
                        rKvBlockEarly[0] = self._translate_rank_lane(
                            rTopkRow,
                            topk_len_early,
                            split_for_cta,
                            request_for_cta,
                            mPageTable,
                            dead_rank,
                            rPtHead,
                            pt_head_ok,
                        )
                        for e in cutlass.range_constexpr(1, 4):
                            rKvBlockEarly[e] = dead_rank
                    else:
                        rKvBlockGlobal = self._translate_paged_kv16_lane(
                            rTopkRow,
                            topk_len_early,
                            request_for_cta,
                            mPageTable,
                            sPageTable,
                            False,
                            self._dead_kv_block(mKSparse_kdl),
                            rPtHead=rPtHead if self.page_table_head else None,
                            pt_head_ok=pt_head_ok if self.page_table_head else None,
                        )
                        for e in cutlass.range_constexpr(4):
                            rKvBlockEarly[e] = rKvBlockGlobal[e]
                if cutlass.const_expr(self.early_kv_issue):
                    # The whole load role runs here, before the cluster
                    # rendezvous: a CTA with split work issues its KV stages
                    # as soon as the block IDs are known. The role-warp
                    # barrier, step-zero mask and step count are published
                    # from load_loop as before.
                    early_active = cutlass.min(
                        self._get_n_block_steps(topk_len_early),
                        Int32(self.max_splits),
                    )
                    self.kv_init_barrier.arrive_and_wait()
                    if split_for_cta < early_active:
                        self.load_loop(
                            global_q_for_cta,
                            split_for_cta,
                            thr_mma_qk,
                            tma_atom_Q,
                            tma_atom_K_sparse,
                            mQ_qdl,
                            mKSparse_kdl,
                            sQ,
                            sK_sparse_load,
                            sSparseKvMeta,
                            sNBlockSteps,
                            sTopkPrefetchMeta,
                            topk_prefetch_consumer,
                            load_q_producer,
                            load_k_pipeline,
                            block_in_cluster_coord_vmnk,
                            cluster_layout_vmnk,
                            (
                                rTopkRow,
                                topk_len_early,
                                local_valid_for_cta,
                                request_for_cta,
                                mPageTable,
                                sPageTable,
                                page_table_in_smem,
                                sSparseMaskMeta,
                                rKvBlockEarly,
                                None,
                            ),
                            None,
                            kv_half_mbar_ptr,
                        )

        if cutlass.const_expr(self.multi_row):
            # Every warp ranks rows of the plan's order after the entry
            # rendezvous (_mr_build_schedule); each takes its own PDL wait
            # here, after its launch-static prologue work (barrier init, TMEM
            # allocation, page-table staging), and issues its rows' length
            # and request reads so they land while the rendezvous completes.
            mr_load_chunks = self.mr_sort_chunks // (
                self.threads_per_cta // self.threads_per_warp
            )
            rMrLen = cute.make_rmem_tensor((mr_load_chunks,), Int32)
            rMrReq = cute.make_rmem_tensor((mr_load_chunks,), Int32)
            cute.arch.griddepcontrol_wait()
            self._mr_load_schedule_keys(mTopkLength, mRowRequest, rMrLen, rMrReq)
            if cutlass.const_expr(self.use_tmem_load_reduce):
                if warp_idx == self.spare_warp_id:
                    self._prefetch_topk_rows_l2(mTopkIndices, block_x)

        # Cluster wait
        pipeline.pipeline_init_wait(cluster_shape_mn=entry_cluster_layout)

        if cutlass.const_expr(self.paged_kv):
            # PDL: the TopK producer releases this grid early; TopK, its
            # lengths, Q, KV and the output are read/written only below.
            cute.arch.griddepcontrol_wait()
            # The allocator warp triggers, so this CTA already holds its TMEM
            # when a dependent that reserves TMEM before its wait launches.
            if warp_idx == self.mma_warp_id:
                cute.arch.griddepcontrol_launch_dependents()
            # Issue the dependency-free global reads before the first use of
            # topk_length: the load warp's TopK row and, on the otherwise
            # idle page warp, the one-row Q TMA (so the load warp's
            # topk_length read is not queued behind the Q TMA issue). The
            # load warp translates the row itself, so the first KV TMA
            # follows the TopK read without a cross-warp metadata handoff.
            # The Q pipeline's consumers (the MMA warp, or the load warp's
            # drain on a CTA without split work) wait on its full barrier.
            # (The load warp's TopK row was read at entry, after its own wait;
            # warp 0 issued the one-row Q TMA right after the barrier init.)
            if cutlass.const_expr(not self.early_topk_read):
                if warp_idx == self.load_warp_id:
                    mTopkRowVec = cute.tiled_divide(
                        mTopkIndices[Int32(0), global_q_for_cta, None], (4,)
                    )
                    cute.autovec_copy(
                        mTopkRowVec[None, cute.arch.lane_idx()], rTopkRow
                    )
            if cutlass.const_expr(self.multi_row):
                # Every warp takes part in ordering the plan's rows; the order
                # names this CTA's rows (_mr_build_schedule). Its scratch is
                # the last KV ring stage: the staged page-table row lies below
                # it, and the first KV TMA follows the closing barrier.
                assert (
                    self.page_table_smem_entries * 4
                    <= (self.kv_stage - 1) * self.kv_stage_bytes
                )
                assert (
                    (self.kv_stage - 1) * self.kv_stage_bytes
                    + (self.mr_sort_chunks + 1) * self.mr_sort_keys * 4
                    <= self.kv_smem_alloc_bytes
                )
                sMrScratch = cute.make_tensor(
                    cute.recast_ptr(
                        sK_storage + (self.kv_stage - 1) * self.kv_stage_bytes,
                        dtype=Int32,
                    ),
                    cute.make_layout(
                        ((self.mr_sort_chunks + 1) * self.mr_sort_keys,)
                    ),
                )
                mr_provisional = global_q_for_cta
                self._mr_build_schedule(
                    mTopkLength,
                    mRowRequest,
                    mr_sched,
                    mr_n_rows,
                    sMrScratch,
                    rMrLen,
                    rMrReq,
                )
                global_q_for_cta, topk_len_for_cta = self._mr_row(
                    Int32(0), mr_sched
                )
                if warp_idx == self.load_warp_id:
                    # The provisional row's TopK read above overlapped the
                    # order; it stands unless slot zero names another row.
                    if global_q_for_cta != mr_provisional:
                        mTopkRowVecMr = cute.tiled_divide(
                            mTopkIndices[Int32(0), global_q_for_cta, None], (4,)
                        )
                        cute.autovec_copy(
                            mTopkRowVecMr[None, cute.arch.lane_idx()], rTopkRow
                        )
                    # Plan-owned; only the load warp consumes it (in its step-
                    # zero mask, after the row's page-table round trip).
                    local_valid_for_cta = mLocalValidTokens[global_q_for_cta]
                    self.issue_q_load(
                        global_q_for_cta,
                        thr_mma_qk,
                        tma_atom_Q,
                        mQ_qdl,
                        sQ,
                        load_q_pipeline,
                        block_in_cluster_coord_vmnk,
                        cluster_layout_vmnk,
                        split_for_cta,
                        q_rows=Int32(mTopkIndices.shape[1]),
                    )
                # The staged page-table row serves row zero when that row
                # belongs to the provisional row's request. Otherwise every
                # warp restages row zero's (plan-owned) request row in the
                # same allocation while the load warp's TopK re-read is in
                # flight, so the translation reads shared memory instead of
                # adding a dependent global round trip. Writers fence, then a
                # CTA barrier publishes the row; the condition is CTA-uniform.
                mr_request0 = self._mr_row_request(Int32(0), mr_sched)
                if mr_request0 != request_for_cta:
                    if page_table_in_smem:
                        self._stage_page_table_row(
                            mPageTable, mr_request0, sPageTable, page_table_cols, tidx
                        )
                        # The load warp's first KV TMA overwrites these entries.
                        cute.arch.fence_view_async_shared()
                        cute.arch.barrier()
                request_for_cta = mr_request0
            else:
                if cutlass.const_expr(self.early_topk_read):
                    # The load warp read its length at entry.
                    topk_len_for_cta = topk_len_early
                    if warp_idx != self.load_warp_id:
                        topk_len_for_cta = mTopkLength[Int32(0), global_q_for_cta]
                else:
                    topk_len_for_cta = mTopkLength[Int32(0), global_q_for_cta]
            active_splits_for_cta = cutlass.min(
                self._get_n_block_steps(topk_len_for_cta),
                Int32(self.max_splits),
            )
            cta_has_work = split_for_cta < active_splits_for_cta
            if not cta_has_work:
                if warp_idx == self.mma_warp_id:
                    tmem.relinquish_alloc_permit()
                    cute.arch.dealloc_tmem(
                        cute.make_ptr(
                            self.qk_acc_dtype,
                            0,
                            mem_space=cute.AddressSpace.tmem,
                            assumed_align=16,
                        ),
                        self.tmem_alloc_cols,
                        is_two_cta=False,
                    )
                if warp_idx == self.load_warp_id:
                    # Q landed in this CTA's shared memory; drain it before exit.
                    if cutlass.const_expr(self.q_in_ring):
                        # Ring stage 0's full barrier tracks the Q tile.
                        load_k_pipeline.sync_object_full.wait(Int32(0), Int32(0))
                    else:
                        for q_wait_stage in cutlass.range_constexpr(self.q_stage):
                            load_q_pipeline.sync_object_full.wait(
                                Int32(q_wait_stage), Int32(0)
                            )
            elif warp_idx < Int32(
                self.mma_warp_id if self.kv_issue_mma_free else self.load_warp_id
            ):
                # The load warp arrives after issuing its first KV stage.
                self.kv_issue_barrier.arrive_and_wait()

        # ///////////////////////////////////////////////////////////////////////////////
        #  TOPK METADATA PREFETCH
        # ///////////////////////////////////////////////////////////////////////////////
        if cutlass.const_expr(self.paged_kv):
            # Paged decode builds its block IDs and step-zero mask in the load
            # warp (load_loop); the page warp has no work.
            pass
        elif cta_has_work and warp_idx == self.page_warp_id:
            global_q = global_q_for_cta
            head_kv_coord = Int32(0)
            split_idx = split_for_cta
            tidx, _, _ = cute.arch.thread_idx()
            lane_idx = tidx % Int32(self.threads_per_warp)
            # The static-capacity TopK row address depends only on the query
            # coordinate, so the whole row read is issued before the
            # topk_length/cu_seqlens round-trips instead of serializing one
            # dependent global latency behind another. Every value is consumed
            # only through the unchanged length/step validity guards below.
            rRawTopk = cute.make_rmem_tensor(
                (self.raw_topk_entries_per_lane,), Int32
            )
            mTopkRow = mTopkIndices[head_kv_coord, global_q, None]
            mTopkRowVec = cute.tiled_divide(
                mTopkRow, (self.raw_topk_entries_per_lane,)
            )
            cute.autovec_copy(mTopkRowVec[None, lane_idx], rRawTopk)
            topk_source = rRawTopk
            topk_len = self._get_topk_len(mTopkLength, head_kv_coord, global_q)
            _, k_start, local_valid = self._locate_query(
                mCuSeqlensQ, mCuSeqlensK, global_q, Int32(mTopkLength.shape[1])
            )
            topk_handle = topk_prefetch_producer.acquire_and_advance()
            # The page warp builds reordered block IDs and the step-zero
            # score mask before the load warp consumes them.
            n_block_steps = self._get_n_block_steps(topk_len)
            sKvMetaStage = sSparseKvMeta[topk_handle.index, None]
            sSparseMaskMetaWork = sSparseMaskMeta[Int32(0), None]
            self._build_kv16_step_order_and_meta_single_pass(
                sKvMetaStage,
                sSparseMaskMetaWork,
                topk_source,
                local_valid,
                topk_len,
                n_block_steps,
                split_idx,
                mPageTable,
            )
            if lane_idx == Int32(0):
                sTopkPrefetchMeta[topk_handle.index, Int32(0)] = topk_len
                if cutlass.const_expr(not self.paged_kv):
                    sTopkPrefetchMeta[topk_handle.index, Int32(1)] = k_start
            cute.arch.fence_view_async_shared()
            topk_handle.commit()
            topk_prefetch_producer.tail()

        # ///////////////////////////////////////////////////////////////////////////////
        #  LOAD
        # ///////////////////////////////////////////////////////////////////////////////
        paged_meta_args = None
        if cutlass.const_expr(self.paged_kv):
            paged_meta_args = (
                rTopkRow,
                topk_len_for_cta,
                local_valid_for_cta,
                request_for_cta,
                mPageTable,
                sPageTable,
                page_table_in_smem,
                sSparseMaskMeta,
                rKvBlockEarly,
                rPagePre if cutlass.const_expr(self.early_page_loads) else None,
            )
        multi_row_args = None
        if cutlass.const_expr(self.multi_row):
            multi_row_args = (
                mr_n_rows,
                mr_sched,
                mTopkIndices,
                sK_storage,
                sQ_layout,
            )
        if cutlass.const_expr(self.early_kv_issue):
            # The load role ran before the cluster rendezvous.
            pass
        elif cta_has_work and warp_idx == self.load_warp_id:
            self.load_loop(
                global_q_for_cta,
                split_for_cta,
                thr_mma_qk,
                tma_atom_Q,
                tma_atom_K_sparse,
                mQ_qdl,
                mKSparse_kdl,
                sQ,
                sK_sparse_load,
                sSparseKvMeta,
                sNBlockSteps,
                sTopkPrefetchMeta,
                topk_prefetch_consumer,
                load_q_producer,
                load_k_pipeline,
                block_in_cluster_coord_vmnk,
                cluster_layout_vmnk,
                paged_meta_args,
                multi_row_args,
                kv_half_mbar_ptr,
            )

        # ///////////////////////////////////////////////////////////////////////////////
        #  MMA
        # ///////////////////////////////////////////////////////////////////////////////
        if cutlass.const_expr(self.multi_row):
            if cta_has_work and warp_idx == self.mma_warp_id:
                # Multi-row MMA warp: one TS-QK / PV train per row of the
                # CTA's schedule. The two S-stage handles and the KV ring
                # consumer states carry over from row to row; PV0 of a row
                # overwrites O only after the correction released the
                # previous row's drained O (mma_corr acquire).
                tmem_ptr = cute.make_ptr(
                    self.qk_acc_dtype,
                    0,
                    mem_space=cute.AddressSpace.tmem,
                    assumed_align=16,
                )
                load_k_releaser = load_k_consumer.clone()
                qk_s0_handle = mma_s0_producer.acquire_and_advance()
                qk_s1_handle = mma_s1_producer.acquire_and_advance()
                load_q_releaser = load_q_consumer.clone()
                thr_mma_qk_ts = tiled_mma_qk_ts.get_slice(mma_tile_coord_v)
                q_tmem_lo = tStS.iterator + self.tmem_q_offset + issue_lane_off
                q_tmem_hi = q_tmem_lo + self.tile_p_like_fp32
                tOrQ_lo = thr_mma_qk_ts.make_fragment_A(
                    cute.make_tensor(q_tmem_lo, tP_layout_issue.outer)
                )
                tOrQ_lo_slice = cute.make_tensor(
                    cute.recast_ptr(q_tmem_lo, dtype=self.q_dtype),
                    tOrQ_lo.layout,
                )
                tOrQ_hi = thr_mma_qk_ts.make_fragment_A(
                    cute.make_tensor(q_tmem_hi, tP_layout_issue.outer)
                )
                tOrQ_hi_slice = cute.make_tensor(
                    cute.recast_ptr(q_tmem_hi, dtype=self.q_dtype),
                    tOrQ_hi.layout,
                )
                q_tmem_phase = Int32(0)
                mr_ring_base = Int32(sK_storage.toint())
                # Row prestart: once a row of an even step count has issued
                # PV of its next-to-last step, the MMA warp holds S stage 0
                # again, so the next row (any step count) gets its Q copy
                # and QK0 issued before the row's last PV. The tensor pipe
                # then runs that QK0 while the last step's softmax still
                # computes (instead of idling until its P lands), and the next
                # row's step-zero softmax finds S0 ready right after the
                # row-end rendezvous. Ring order holds: the KV consumer still
                # waits Q then KV0 after the row's last stage, and the Q stage
                # is released after that last stage.
                mr_prestarted = Int32(0)
                for row_k in cutlass.range(0, mr_n_rows, 1, unroll=1):
                    _, topk_len = self._mr_row(row_k, mr_sched)
                    n_block_steps = self._get_n_block_steps(topk_len)
                    if mr_prestarted == Int32(0):
                        q_smem_addr = Int32(sQO_storage.toint())
                        if row_k == Int32(0):
                            # Row zero's Q was issued right after the PDL wait.
                            load_q_consumer.wait_and_advance()
                        else:
                            # Later rows' Q occupies the next KV ring stage.
                            q_ring_handle = load_k_consumer.wait_and_advance()
                            q_smem_addr = mr_ring_base + q_ring_handle.index * Int32(
                                self.kv_stage_bytes
                            )
                            # tcgen05.mma -> tcgen05.cp is not an implicit
                            # pipeline: the previous row's QK trains read TMEM
                            # Q, so they complete before the copy overwrites
                            # it. The previous row committed them right after
                            # its last QK train, so this wait leaves out its PV
                            # trains (which read P and V, never the Q columns).
                            cute.arch.mbarrier_wait(q_tmem_mbar_ptr, q_tmem_phase)
                            q_tmem_phase = q_tmem_phase ^ Int32(1)
                            _tcgen05_fence_after_thread_sync()
                        for q_flat_phase in cutlass.range_constexpr(
                            self.iterations_qk * (self.k_tile // 32)
                        ):
                            phase_byte_offset: cutlass.Constexpr[int] = (
                                q_flat_phase // 4
                            ) * self.qhead_per_kvhead * 128 + (q_flat_phase % 4) * 32
                            q_desc_lo = (
                                ((q_smem_addr + Int32(phase_byte_offset)) >> Int32(4))
                                & Int32(0x3FFF)
                            ) | Int32(1 << 16)
                            with cute.arch.elect_one():
                                _tcgen05_cp_128x256b(
                                    Int32(self.tmem_q_offset + 8 * q_flat_phase),
                                    q_desc_lo,
                                    Int32(0x40004040),
                                )
                        if row_k == Int32(0):
                            with cute.arch.elect_one():
                                tcgen05.commit(q_tmem_mbar_ptr)
                            cute.arch.mbarrier_wait(q_tmem_mbar_ptr, q_tmem_phase)
                            q_tmem_phase = q_tmem_phase ^ Int32(1)
                            _tcgen05_fence_after_thread_sync()
                        # A later row's QK0 needs no copy wait: tcgen05.cp ->
                        # tcgen05.mma is a tcgen05 pipeline (they execute in
                        # issue order). The shared-memory Q image is dead once
                        # copied; both stage releases below are tcgen05.commit
                        # arrivals, which track the copy's completion.
                        if row_k == Int32(0):
                            for _iter in cutlass.range(self.q_stage, unroll=1):
                                load_q_releaser.release()
                                load_q_releaser.advance()
                        else:
                            q_ring_release = load_k_releaser.current_handle()
                            q_ring_release.release()
                            load_k_releaser.advance()
                        # QK0 into stage 0.
                        tStS_slice0 = tStS[None, None, None, 0]
                        tiled_mma_qk_ts.set(tcgen05.Field.ACCUMULATE, False)
                        full_kv_handle0 = load_k_consumer.wait_and_advance()
                        tSrK_trans_slice0 = tSrK[
                            None, None, None, full_kv_handle0.index
                        ]
                        tS_issue0 = cute.make_tensor(
                            tStS_slice0.iterator + issue_lane_off, tS_issue_layout
                        )
                        for q_flat_phase in cutlass.range_constexpr(
                            self.iterations_qk * (self.k_tile // 32)
                        ):
                            if cutlass.const_expr(q_flat_phase < 4):
                                qk_q_tmem_operand0 = tOrQ_lo_slice[
                                    None, None, q_flat_phase
                                ]
                            else:
                                qk_q_tmem_operand0 = tOrQ_hi_slice[
                                    None, None, q_flat_phase - 4
                                ]
                            cute.gemm(
                                tiled_mma_qk_ts,
                                tS_issue0,
                                qk_q_tmem_operand0,
                                tSrK_trans_slice0[None, None, q_flat_phase],
                                tS_issue0,
                            )
                            tiled_mma_qk_ts.set(tcgen05.Field.ACCUMULATE, True)
                        tiled_mma_qk_ts = tiled_mma_qk_ts
                        qk_s0_handle.commit()
                        if n_block_steps == Int32(1):
                            if row_k + Int32(1) < mr_n_rows:
                                # QK0 was the row's last QK train: commit the
                                # TMEM Q readers for the next row's Q copy.
                                with cute.arch.elect_one():
                                    tcgen05.commit(q_tmem_mbar_ptr)
                    else:
                        # The previous row prestarted this row's Q copy and
                        # QK0; release the Q ring stage now, in ring order
                        # after that row's last KV stage (a tcgen05.commit
                        # arrival, so it also tracks the copy).
                        q_ring_release_p = load_k_releaser.current_handle()
                        q_ring_release_p.release()
                        load_k_releaser.advance()
                    mr_prestarted = Int32(0)
                    # PV0 overwrites O.
                    tiled_mma_pv_issue.set(tcgen05.Field.ACCUMULATE, False)
                    for _step in cutlass.range(1, n_block_steps, 1, unroll=1):
                        stage_par = _step % 2
                        tStS_slice = tStS[None, None, None, stage_par]
                        tiled_mma_qk_ts.set(tcgen05.Field.ACCUMULATE, False)
                        full_kv_handle = load_k_consumer.wait_and_advance()
                        tSrK_trans_slice = tSrK[None, None, None, full_kv_handle.index]
                        tS_issue = cute.make_tensor(
                            tStS_slice.iterator + issue_lane_off, tS_issue_layout
                        )
                        for q_flat_phase in cutlass.range_constexpr(
                            self.iterations_qk * (self.k_tile // 32)
                        ):
                            if cutlass.const_expr(q_flat_phase < 4):
                                qk_q_tmem_operand = tOrQ_lo_slice[
                                    None, None, q_flat_phase
                                ]
                            else:
                                qk_q_tmem_operand = tOrQ_hi_slice[
                                    None, None, q_flat_phase - 4
                                ]
                            cute.gemm(
                                tiled_mma_qk_ts,
                                tS_issue,
                                qk_q_tmem_operand,
                                tSrK_trans_slice[None, None, q_flat_phase],
                                tS_issue,
                            )
                            tiled_mma_qk_ts.set(tcgen05.Field.ACCUMULATE, True)
                        if stage_par == 0:
                            qk_s0_handle.commit()
                        else:
                            qk_s1_handle.commit()
                        if _step == n_block_steps - Int32(1):
                            if row_k + Int32(1) < mr_n_rows:
                                # The row's last QK train (see QK0 above).
                                with cute.arch.elect_one():
                                    tcgen05.commit(q_tmem_mbar_ptr)
                        # PV(i-1): the owning group's P-ready event.
                        p_stage = (_step - 1) % 2
                        if p_stage == 0:
                            p_ready0_consumer.wait_and_advance()
                        else:
                            p_ready1_consumer.wait_and_advance()
                        pv_whether_acc = tiled_mma_pv_issue.get(tcgen05.Field.ACCUMULATE)
                        tStS_slice = tStS[None, None, None, p_stage]
                        p_iterator = tStS_slice.iterator + self.tile_p_like_fp32
                        p_iterator = p_iterator + issue_lane_off
                        tP = cute.make_tensor(p_iterator, tP_layout_issue.outer)
                        tOrP = thr_mma_pv_issue.make_fragment_A(tP)
                        tOrP_slice = cute.make_tensor(
                            cute.recast_ptr(p_iterator, dtype=self.q_dtype),
                            tOrP.layout,
                        )
                        o_handle = mma_corr_producer.acquire_and_advance()
                        for iter_pv in cutlass.range(self.iterations_pv, unroll=1):
                            v_handle = load_k_releaser.current_handle()
                            tiled_mma_pv_issue.set(
                                tcgen05.Field.ACCUMULATE, pv_whether_acc
                            )
                            tOtO_slice = tOtO_issue_staged[None, None, None, iter_pv]
                            tOrV_slice = tOrV_issue[None, None, None, v_handle.index]
                            num_kphases = cute.size(tOrV_slice, mode=[2])
                            split_kphases = self.pv_stream_split_k // 32
                            for kphase_idx in cutlass.range(
                                split_kphases, unroll_full=True
                            ):
                                kphase_coord = (None, None, kphase_idx)
                                cute.gemm(
                                    tiled_mma_pv_issue,
                                    tOtO_slice,
                                    tOrP_slice[kphase_coord],
                                    tOrV_slice[kphase_coord],
                                    tOtO_slice,
                                )
                                tiled_mma_pv_issue.set(tcgen05.Field.ACCUMULATE, True)
                            stream_tail_kphase = split_kphases
                            if p_stage == 0:
                                qk_s0_handle = mma_s0_producer.acquire_and_advance()
                            else:
                                qk_s1_handle = mma_s1_producer.acquire_and_advance()
                            for kphase_idx in cutlass.range(
                                stream_tail_kphase,
                                num_kphases,
                                1,
                                unroll_full=True,
                            ):
                                kphase_coord = (None, None, kphase_idx)
                                cute.gemm(
                                    tiled_mma_pv_issue,
                                    tOtO_slice,
                                    tOrP_slice[kphase_coord],
                                    tOrV_slice[kphase_coord],
                                    tOtO_slice,
                                )
                                tiled_mma_pv_issue.set(tcgen05.Field.ACCUMULATE, True)
                            v_handle.release()
                            load_k_releaser.advance()
                        o_handle.commit()
                    if row_k + Int32(1) < mr_n_rows:
                        _, next_topk_len = self._mr_row(row_k + Int32(1), mr_sched)
                        next_n_block_steps = self._get_n_block_steps(next_topk_len)
                        prestart_ok = Int32(0)
                        if n_block_steps % Int32(2) == Int32(0):
                            # Any next row's step zero runs in S stage 0,
                            # whatever its own step count. The next row's Q
                            # and KV0 ring stages (the consumer's next two)
                            # are polled until they land, until P of this
                            # row's last step (S stage 1) is ready, or until
                            # the poll window ends, whichever comes first:
                            # waiting for the loads alone would hold this
                            # row's last PV (and its epilogue) behind the
                            # next row's loads. The KV0 test suspends the
                            # thread between polls, so the poll takes no
                            # issue slots from the softmax warps.
                            ring_state = load_k_consumer._PipelineConsumer__state
                            q_idx = ring_state.index
                            q_ph = ring_state.phase
                            kv_idx = q_idx + Int32(1)
                            kv_ph = q_ph
                            if kv_idx == Int32(self.kv_stage):
                                kv_idx = Int32(0)
                                kv_ph = q_ph ^ Int32(1)
                            q_bar = Int32(
                                load_k_pipeline.sync_object_full.get_barrier(
                                    q_idx
                                ).toint()
                            )
                            kv_bar = Int32(
                                load_k_pipeline.sync_object_full.get_barrier(
                                    kv_idx
                                ).toint()
                            )
                            p_state = p_ready1_consumer._PipelineConsumer__state
                            p_bar = Int32(
                                p_ready1_pipeline.sync_object_full.get_barrier(
                                    p_state.index
                                ).toint()
                            )
                            p_ph = p_state.phase
                            poll_start = _clock_lo()
                            poll = Int32(1)
                            while poll != Int32(0):
                                kv_ok = _mbarrier_try_wait_parity_hint(
                                    kv_bar, kv_ph, self.prestart_poll_ns
                                )
                                q_ok = _mbarrier_test_wait_parity(q_bar, q_ph)
                                p_ok = _mbarrier_test_wait_parity(p_bar, p_ph)
                                expired = Int32(0)
                                if _clock_lo() - poll_start >= Int32(
                                    self.prestart_poll_cycles
                                ):
                                    expired = Int32(1)
                                # Lane 0 decides for the whole warp, so the
                                # warp leaves the poll (and runs the prestart
                                # below) converged. A ready P wins: then this
                                # row's last PV goes first.
                                landed = cute.arch.shuffle_sync(q_ok & kv_ok, offset=0)
                                p_ok = cute.arch.shuffle_sync(p_ok, offset=0)
                                expired = cute.arch.shuffle_sync(expired, offset=0)
                                prestart_ok = landed & (Int32(1) - p_ok)
                                poll = (
                                    (Int32(1) - landed)
                                    & (Int32(1) - p_ok)
                                    & (Int32(1) - expired)
                                )
                        if prestart_ok != Int32(0):
                            # Prestart (see above) after a row of an even
                            # step count: PV of step n - 2 acquired S stage 0
                            # for the next QK train into it.
                            q_ring_handle_p = load_k_consumer.wait_and_advance()
                            q_smem_addr_p = mr_ring_base + q_ring_handle_p.index * Int32(
                                self.kv_stage_bytes
                            )
                            # This row committed its TMEM Q readers right after
                            # its last QK train (issued before this PV).
                            cute.arch.mbarrier_wait(q_tmem_mbar_ptr, q_tmem_phase)
                            q_tmem_phase = q_tmem_phase ^ Int32(1)
                            _tcgen05_fence_after_thread_sync()
                            for q_flat_phase in cutlass.range_constexpr(
                                self.iterations_qk * (self.k_tile // 32)
                            ):
                                phase_byte_offset_p: cutlass.Constexpr[int] = (
                                    q_flat_phase // 4
                                ) * self.qhead_per_kvhead * 128 + (q_flat_phase % 4) * 32
                                q_desc_lo_p = (
                                    (
                                        (q_smem_addr_p + Int32(phase_byte_offset_p))
                                        >> Int32(4)
                                    )
                                    & Int32(0x3FFF)
                                ) | Int32(1 << 16)
                                with cute.arch.elect_one():
                                    _tcgen05_cp_128x256b(
                                        Int32(self.tmem_q_offset + 8 * q_flat_phase),
                                        q_desc_lo_p,
                                        Int32(0x40004040),
                                    )
                            # Next row's QK0 into stage 0 (tcgen05.cp ->
                            # tcgen05.mma execute in issue order).
                            tStS_slice_p = tStS[None, None, None, 0]
                            tiled_mma_qk_ts.set(tcgen05.Field.ACCUMULATE, False)
                            full_kv_handle_p = load_k_consumer.wait_and_advance()
                            tSrK_trans_slice_p = tSrK[
                                None, None, None, full_kv_handle_p.index
                            ]
                            tS_issue_p = cute.make_tensor(
                                tStS_slice_p.iterator + issue_lane_off, tS_issue_layout
                            )
                            for q_flat_phase in cutlass.range_constexpr(
                                self.iterations_qk * (self.k_tile // 32)
                            ):
                                if cutlass.const_expr(q_flat_phase < 4):
                                    qk_q_tmem_operand_p = tOrQ_lo_slice[
                                        None, None, q_flat_phase
                                    ]
                                else:
                                    qk_q_tmem_operand_p = tOrQ_hi_slice[
                                        None, None, q_flat_phase - 4
                                    ]
                                cute.gemm(
                                    tiled_mma_qk_ts,
                                    tS_issue_p,
                                    qk_q_tmem_operand_p,
                                    tSrK_trans_slice_p[None, None, q_flat_phase],
                                    tS_issue_p,
                                )
                                tiled_mma_qk_ts.set(tcgen05.Field.ACCUMULATE, True)
                            tiled_mma_qk_ts = tiled_mma_qk_ts
                            qk_s0_handle.commit()
                            if next_n_block_steps == Int32(1):
                                if row_k + Int32(2) < mr_n_rows:
                                    # The next row's QK0 is its last QK train
                                    # (see QK0 above).
                                    with cute.arch.elect_one():
                                        tcgen05.commit(q_tmem_mbar_ptr)
                            mr_prestarted = Int32(1)
                    # PVend of the row.
                    p_stage = (n_block_steps - Int32(1)) % 2
                    if p_stage == 0:
                        p_ready0_consumer.wait_and_advance()
                    else:
                        p_ready1_consumer.wait_and_advance()
                    pv_whether_acc = tiled_mma_pv_issue.get(tcgen05.Field.ACCUMULATE)
                    tStS_slice = tStS[None, None, None, p_stage]
                    p_iterator = tStS_slice.iterator + self.tile_p_like_fp32
                    p_iterator = p_iterator + issue_lane_off
                    tP = cute.make_tensor(p_iterator, tP_layout_issue.outer)
                    tOrP = thr_mma_pv_issue.make_fragment_A(tP)
                    tOrP_slice = cute.make_tensor(
                        cute.recast_ptr(p_iterator, dtype=self.q_dtype),
                        tOrP.layout,
                    )
                    o_handle = mma_corr_producer.acquire_and_advance()
                    for iter_pv in cutlass.range(self.iterations_pv, unroll=1):
                        v_handle = load_k_releaser.current_handle()
                        tiled_mma_pv_issue.set(tcgen05.Field.ACCUMULATE, pv_whether_acc)
                        tOtO_slice = tOtO_issue_staged[None, None, None, iter_pv]
                        tOrV_slice = tOrV_issue[None, None, None, v_handle.index]
                        num_kphases = cute.size(tOrV_slice, mode=[2])
                        split_kphases = self.pv_stream_split_k // 32
                        for kphase_idx in cutlass.range(split_kphases, unroll_full=True):
                            kphase_coord = (None, None, kphase_idx)
                            cute.gemm(
                                tiled_mma_pv_issue,
                                tOtO_slice,
                                tOrP_slice[kphase_coord],
                                tOrV_slice[kphase_coord],
                                tOtO_slice,
                            )
                            tiled_mma_pv_issue.set(tcgen05.Field.ACCUMULATE, True)
                        stream_tail_kphase = split_kphases
                        if p_stage == 0:
                            qk_s0_handle = mma_s0_producer.acquire_and_advance()
                        else:
                            qk_s1_handle = mma_s1_producer.acquire_and_advance()
                        for kphase_idx in cutlass.range(
                            stream_tail_kphase,
                            num_kphases,
                            1,
                            unroll_full=True,
                        ):
                            kphase_coord = (None, None, kphase_idx)
                            cute.gemm(
                                tiled_mma_pv_issue,
                                tOtO_slice,
                                tOrP_slice[kphase_coord],
                                tOrV_slice[kphase_coord],
                                tOtO_slice,
                            )
                            tiled_mma_pv_issue.set(tcgen05.Field.ACCUMULATE, True)
                        v_handle.release()
                        load_k_releaser.advance()
                    o_handle.commit()
                # Publish the two held stages so each softmax group drains one
                # trailing wait; every TMEM reader's terminal release precedes
                # the dealloc.
                qk_s0_handle.commit()
                qk_s1_handle.commit()
                mma_s0_producer.acquire()
                mma_s1_producer.acquire()
                mma_corr_producer.acquire()
                tmem.relinquish_alloc_permit()
                cute.arch.dealloc_tmem(tmem_ptr, self.tmem_alloc_cols, is_two_cta=False)
        if cutlass.const_expr(not self.multi_row):
            if cta_has_work and warp_idx == self.mma_warp_id:
                # Pipeline publication orders every reader behind this allocator
                # warp, so no CTA-wide pointer-retrieval rendezvous is needed.
                tmem_ptr = cute.make_ptr(
                    self.qk_acc_dtype,
                    0,
                    mem_space=cute.AddressSpace.tmem,
                    assumed_align=16,
                )

                load_k_releaser = load_k_consumer.clone()
                # Hold one acquired handle per stage-ownership pipe for the CTA's
                # work tile (virgin credits consumed here). An
                # acquire on pipe s is also the readiness signal for the P tile
                # in stage s (the owning group releases after its P store).
                qk_s0_handle = mma_s0_producer.acquire_and_advance()
                qk_s1_handle = mma_s1_producer.acquire_and_advance()

                global_q = global_q_for_cta
                head_kv_coord = Int32(0)
                split_idx = split_for_cta
                topk_len = self._get_topk_len(mTopkLength, head_kv_coord, global_q)
                _, n_block_steps, _ = self._get_step_partition(
                    topk_len,
                    split_idx,
                    self.max_splits,
                )

                load_q_releaser = load_q_consumer.clone()
                tiled_mma_pv_issue.set(tcgen05.Field.ACCUMULATE, False)
                # QK0 into stage 0 (held h0 proves the stage is free
                # and group 0's previous P was consumed in order).
                tStS_slice = tStS[None, None, None, 0]
                if cutlass.const_expr(self.qk_a_tmem):
                    # Q's two K128 halves live in TMEM columns 448-479 / 480-511
                    # with P's K-major A-operand image (one 32-column tile each).
                    # The same thread copies them (tcgen05.cp) and issues the QK
                    # trains, so the copies are ordered before every QK read.
                    thr_mma_qk_ts = tiled_mma_qk_ts.get_slice(mma_tile_coord_v)
                    q_tmem_lo = tStS.iterator + self.tmem_q_offset + issue_lane_off
                    q_tmem_hi = q_tmem_lo + self.tile_p_like_fp32
                    tOrQ_lo = thr_mma_qk_ts.make_fragment_A(
                        cute.make_tensor(q_tmem_lo, tP_layout_issue.outer)
                    )
                    tOrQ_lo_slice = cute.make_tensor(
                        cute.recast_ptr(q_tmem_lo, dtype=self.q_dtype),
                        tOrQ_lo.layout,
                    )
                    tOrQ_hi = thr_mma_qk_ts.make_fragment_A(
                        cute.make_tensor(q_tmem_hi, tP_layout_issue.outer)
                    )
                    tOrQ_hi_slice = cute.make_tensor(
                        cute.recast_ptr(q_tmem_hi, dtype=self.q_dtype),
                        tOrQ_hi.layout,
                    )
                    tiled_mma_qk_ts.set(tcgen05.Field.ACCUMULATE, False)
                    # Q lands before the first KV block (its TMA is issued right
                    # after the PDL wait), so the copy overlaps the KV gather.
                    if cutlass.const_expr(self.q_in_ring):
                        load_k_consumer.wait_and_advance()
                    else:
                        load_q_consumer.wait_and_advance()
                    # One tcgen05.cp.128x256b per K32 phase: the source is the
                    # same canonical K-major SW128 matrix the SS QK read (UMMA
                    # descriptor: LBO 1, SBO 1024 B, version 1, SWIZZLE_128B);
                    # 128-row atoms stack along M, so K half h starts 16 KiB in.
                    q_smem_addr = Int32(sQO_storage.toint())
                    for q_flat_phase in cutlass.range_constexpr(
                        self.iterations_qk * (self.k_tile // 32)
                    ):
                        phase_byte_offset: cutlass.Constexpr[int] = (
                            q_flat_phase // 4
                        ) * self.qhead_per_kvhead * 128 + (q_flat_phase % 4) * 32
                        # SBO 1024 B (bits 32-45 of the descriptor).
                        q_desc_hi: cutlass.Constexpr[int] = 0x40004040
                        if cutlass.const_expr(self.q_owned_rows):
                            # Owned-row staging: K half h of an 8-row atom at
                            # +1 KiB, atoms 2 KiB apart (SBO 2048 B).
                            phase_byte_offset = (q_flat_phase // 4) * 1024 + (
                                q_flat_phase % 4
                            ) * 32
                            q_desc_hi = 0x40004080
                        q_desc_lo = (
                            ((q_smem_addr + Int32(phase_byte_offset)) >> Int32(4))
                            & Int32(0x3FFF)
                        ) | Int32(1 << 16)
                        with cute.arch.elect_one():
                            _tcgen05_cp_128x256b(
                                Int32(self.tmem_q_offset + 8 * q_flat_phase),
                                q_desc_lo,
                                Int32(q_desc_hi),
                            )
                    # The copying thread commits its copies to a dedicated
                    # barrier; every QK is issued only after they completed, so
                    # the TS reads never depend on which lane issues the MMA.
                    with cute.arch.elect_one():
                        tcgen05.commit(q_tmem_mbar_ptr)
                    cute.arch.mbarrier_wait(q_tmem_mbar_ptr, Int32(0))
                    _tcgen05_fence_after_thread_sync()
                    if cutlass.const_expr(self.q_in_ring):
                        # Q is in TMEM: ring stage 0 returns to the gathers
                        # (a tcgen05.commit arrival behind the copies).
                        q_ring_release = load_k_releaser.current_handle()
                        q_ring_release.release()
                        load_k_releaser.advance()
                    if cutlass.const_expr(self.qk_split_n):
                        # Split-N QK views: the Q TMEM operand of the N=64
                        # atom, the two 64-token halves of every KV stage
                        # (tokens 0-63 / 64-127: the stage's first / second
                        # 16 KiB), and the two 64-column halves of S.
                        thr_mma_qk_half = tiled_mma_qk_half.get_slice(
                            mma_tile_coord_v
                        )
                        tOrQh_lo = thr_mma_qk_half.make_fragment_A(
                            cute.make_tensor(q_tmem_lo, tP_layout_issue.outer)
                        )
                        tOrQh_lo_slice = cute.make_tensor(
                            cute.recast_ptr(q_tmem_lo, dtype=self.q_dtype),
                            tOrQh_lo.layout,
                        )
                        tOrQh_hi = thr_mma_qk_half.make_fragment_A(
                            cute.make_tensor(q_tmem_hi, tP_layout_issue.outer)
                        )
                        tOrQh_hi_slice = cute.make_tensor(
                            cute.recast_ptr(q_tmem_hi, dtype=self.q_dtype),
                            tOrQh_hi.layout,
                        )
                        sK_half_outer = cute.make_layout(
                            (
                                (
                                    (
                                        self.half_block_tokens,
                                        self.qk_split_tokens // self.half_block_tokens,
                                    ),
                                    32,
                                ),
                                1,
                                (self.k_tile // 32, self.kv_chunks_per_stage),
                                self.kv_stage,
                            ),
                            stride=(
                                (
                                    (self.k_tile, self.half_block_tokens * self.head_dim),
                                    1,
                                ),
                                0,
                                (32, self.half_block_tokens * self.k_tile),
                                self.n_block_size * self.head_dim,
                            ),
                        )
                        qk_half_bytes: cutlass.Constexpr[int] = (
                            self.qk_split_tokens * self.head_dim
                        )
                        tSrKh0 = thr_mma_qk_half.make_fragment_B(
                            cute.make_tensor(
                                cute.recast_ptr(
                                    sK_storage, sK_layout.inner, dtype=self.k_dtype
                                ),
                                sK_half_outer,
                            )
                        )
                        tSrKh1 = thr_mma_qk_half.make_fragment_B(
                            cute.make_tensor(
                                cute.recast_ptr(
                                    sK_storage + qk_half_bytes,
                                    sK_layout.inner,
                                    dtype=self.k_dtype,
                                ),
                                sK_half_outer,
                            )
                        )
                        tSh_layout = thr_mma_qk_half.make_fragment_C(
                            thr_mma_qk_half.partition_shape_C(
                                (self.mma_issue_m, self.qk_split_tokens)
                            )
                        ).layout
                        # Step zero holds ring stage 0 in its first use.
                        cute.arch.mbarrier_wait(kv_half_mbar_ptr, Int32(0))
                        tS_h0 = cute.make_tensor(
                            tStS_slice.iterator + issue_lane_off, tSh_layout
                        )
                        tSrKh0_slice = tSrKh0[None, None, None, Int32(0)]
                        tiled_mma_qk_half.set(tcgen05.Field.ACCUMULATE, False)
                        for q_flat_phase in cutlass.range_constexpr(
                            self.iterations_qk * (self.k_tile // 32)
                        ):
                            if cutlass.const_expr(q_flat_phase < 4):
                                qkh_q_operand = tOrQh_lo_slice[None, None, q_flat_phase]
                            else:
                                qkh_q_operand = tOrQh_hi_slice[
                                    None, None, q_flat_phase - 4
                                ]
                            cute.gemm(
                                tiled_mma_qk_half,
                                tS_h0,
                                qkh_q_operand,
                                tSrKh0_slice[None, None, q_flat_phase],
                                tS_h0,
                            )
                            tiled_mma_qk_half.set(tcgen05.Field.ACCUMULATE, True)
                        full_kv_handle = load_k_consumer.wait_and_advance()
                        tS_h1 = cute.make_tensor(
                            tStS_slice.iterator
                            + issue_lane_off
                            + self.qk_split_tokens,
                            tSh_layout,
                        )
                        tSrKh1_slice = tSrKh1[None, None, None, full_kv_handle.index]
                        tiled_mma_qk_half.set(tcgen05.Field.ACCUMULATE, False)
                        for q_flat_phase in cutlass.range_constexpr(
                            self.iterations_qk * (self.k_tile // 32)
                        ):
                            if cutlass.const_expr(q_flat_phase < 4):
                                qkh_q_operand = tOrQh_lo_slice[None, None, q_flat_phase]
                            else:
                                qkh_q_operand = tOrQh_hi_slice[
                                    None, None, q_flat_phase - 4
                                ]
                            cute.gemm(
                                tiled_mma_qk_half,
                                tS_h1,
                                qkh_q_operand,
                                tSrKh1_slice[None, None, q_flat_phase],
                                tS_h1,
                            )
                            tiled_mma_qk_half.set(tcgen05.Field.ACCUMULATE, True)
                    else:
                        full_kv_handle = load_k_consumer.wait_and_advance()
                        tSrK_trans_slice = tSrK[None, None, None, full_kv_handle.index]
                        tS_issue = cute.make_tensor(
                            tStS_slice.iterator + issue_lane_off, tS_issue_layout
                        )
                        for q_flat_phase in cutlass.range_constexpr(
                            self.iterations_qk * (self.k_tile // 32)
                        ):
                            if cutlass.const_expr(q_flat_phase < 4):
                                qk_q_tmem_operand = tOrQ_lo_slice[None, None, q_flat_phase]
                            else:
                                qk_q_tmem_operand = tOrQ_hi_slice[
                                    None, None, q_flat_phase - 4
                                ]
                            cute.gemm(
                                tiled_mma_qk_ts,
                                tS_issue,
                                qk_q_tmem_operand,
                                tSrK_trans_slice[None, None, q_flat_phase],
                                tS_issue,
                            )
                            tiled_mma_qk_ts.set(tcgen05.Field.ACCUMULATE, True)
                else:
                    tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, False)
                    full_kv_handle = load_k_consumer.wait_and_advance()
                    # One full-K256 readiness credit unlocks all four K64 QK
                    # trains; keeping pipeline state out of a runtime branch is
                    # required for reliable CuTe 4.5.2 phase lowering.
                    tSrK_trans_slice = tSrK[None, None, None, full_kv_handle.index]
                    for q_data_stage in cutlass.range(self.q_data_stages, unroll=1):
                        load_q_consumer.wait_and_advance()
                        for q_chunk in cutlass.range_constexpr(self.iterations_qk):
                            iter_qk = Int32(q_chunk)
                            num_kphases = self.k_tile // 32
                            for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                                q_flat_phase = Int32(q_chunk) * Int32(2) + kphase_idx
                                qk_q_operand = tSrQ[
                                    None,
                                    None,
                                    q_flat_phase,
                                    q_data_stage,
                                ]
                                cute.gemm(
                                    tiled_mma_qk,
                                    tStS_slice,
                                    qk_q_operand,
                                    tSrK_trans_slice[None, None, q_flat_phase],
                                    tStS_slice,
                                )
                                tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, True)
                qk_s0_handle.commit()

                for _step in cutlass.range(1, n_block_steps, 1, unroll=1):
                    # QK(i) into stage (i & 1) via that pipe's held
                    # handle (acquired at step i-1, or pre-loop).
                    stage_par = _step % 2
                    tStS_slice = tStS[None, None, None, stage_par]
                    tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, False)
                    if cutlass.const_expr(self.qk_a_tmem):
                        tiled_mma_qk_ts.set(tcgen05.Field.ACCUMULATE, False)
                    if cutlass.const_expr(self.qk_split_n):
                        # Ring stage of step i: i % kv_stage, in its
                        # (i / kv_stage)-th use (one-row CTAs fill the ring
                        # in step order).
                        half_stage = _step % Int32(self.kv_stage)
                        half_phase = (_step // Int32(self.kv_stage)) & Int32(1)
                        cute.arch.mbarrier_wait(
                            kv_half_mbar_ptr + half_stage, half_phase
                        )
                        tS_h0 = cute.make_tensor(
                            tStS_slice.iterator + issue_lane_off, tSh_layout
                        )
                        tSrKh0_slice = tSrKh0[None, None, None, half_stage]
                        tiled_mma_qk_half.set(tcgen05.Field.ACCUMULATE, False)
                        for q_flat_phase in cutlass.range_constexpr(
                            self.iterations_qk * (self.k_tile // 32)
                        ):
                            if cutlass.const_expr(q_flat_phase < 4):
                                qkh_q_operand = tOrQh_lo_slice[None, None, q_flat_phase]
                            else:
                                qkh_q_operand = tOrQh_hi_slice[
                                    None, None, q_flat_phase - 4
                                ]
                            cute.gemm(
                                tiled_mma_qk_half,
                                tS_h0,
                                qkh_q_operand,
                                tSrKh0_slice[None, None, q_flat_phase],
                                tS_h0,
                            )
                            tiled_mma_qk_half.set(tcgen05.Field.ACCUMULATE, True)
                    full_kv_handle = load_k_consumer.wait_and_advance()
                    if cutlass.const_expr(self.qk_split_n):
                        tS_h1 = cute.make_tensor(
                            tStS_slice.iterator
                            + issue_lane_off
                            + self.qk_split_tokens,
                            tSh_layout,
                        )
                        tSrKh1_slice = tSrKh1[None, None, None, full_kv_handle.index]
                        tiled_mma_qk_half.set(tcgen05.Field.ACCUMULATE, False)
                        for q_flat_phase in cutlass.range_constexpr(
                            self.iterations_qk * (self.k_tile // 32)
                        ):
                            if cutlass.const_expr(q_flat_phase < 4):
                                qkh_q_operand = tOrQh_lo_slice[None, None, q_flat_phase]
                            else:
                                qkh_q_operand = tOrQh_hi_slice[
                                    None, None, q_flat_phase - 4
                                ]
                            cute.gemm(
                                tiled_mma_qk_half,
                                tS_h1,
                                qkh_q_operand,
                                tSrKh1_slice[None, None, q_flat_phase],
                                tS_h1,
                            )
                            tiled_mma_qk_half.set(tcgen05.Field.ACCUMULATE, True)
                    elif cutlass.const_expr(self.qk_a_tmem):
                        tSrK_trans_slice = tSrK[None, None, None, full_kv_handle.index]
                        tS_issue = cute.make_tensor(
                            tStS_slice.iterator + issue_lane_off, tS_issue_layout
                        )
                        for q_flat_phase in cutlass.range_constexpr(
                            self.iterations_qk * (self.k_tile // 32)
                        ):
                            if cutlass.const_expr(q_flat_phase < 4):
                                qk_q_tmem_operand = tOrQ_lo_slice[None, None, q_flat_phase]
                            else:
                                qk_q_tmem_operand = tOrQ_hi_slice[
                                    None, None, q_flat_phase - 4
                                ]
                            cute.gemm(
                                tiled_mma_qk_ts,
                                tS_issue,
                                qk_q_tmem_operand,
                                tSrK_trans_slice[None, None, q_flat_phase],
                                tS_issue,
                            )
                            tiled_mma_qk_ts.set(tcgen05.Field.ACCUMULATE, True)
                    else:
                        tSrK_trans_slice = tSrK[None, None, None, full_kv_handle.index]
                        for iter_qk in cutlass.range(self.iterations_qk, unroll=1):
                            num_kphases = self.k_tile // 32
                            for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                                q_data_stage = Int32(0)
                                q_flat_phase = iter_qk * Int32(2) + kphase_idx
                                qk_q_operand = tSrQ[
                                    None,
                                    None,
                                    q_flat_phase,
                                    q_data_stage,
                                ]
                                cute.gemm(
                                    tiled_mma_qk,
                                    tStS_slice,
                                    qk_q_operand,
                                    tSrK_trans_slice[None, None, q_flat_phase],
                                    tStS_slice,
                                )
                                tiled_mma_qk.set(tcgen05.Field.ACCUMULATE, True)
                    if stage_par == 0:
                        qk_s0_handle.commit()
                    else:
                        qk_s1_handle.commit()

                    # Q is dead immediately after the final QK train.
                    # PipelineTmaUmma release is transaction-linked to that
                    # tcgen05 train, so its producer credits can be returned
                    # while the two trailing PV trains drain safely.
                    if _step + Int32(1) == n_block_steps:
                        if cutlass.const_expr(not self.q_in_ring):
                            for _iter in cutlass.range(self.q_stage, unroll=1):
                                load_q_releaser.release()
                                load_q_releaser.advance()

                    # PV(i-1): re-acquire stage (i-1 & 1)'s pipe — the
                    # owning group's release doubles as "P written".
                    p_stage = (_step - 1) % 2
                    if p_stage == 0:
                        p_ready0_consumer.wait_and_advance()
                    else:
                        p_ready1_consumer.wait_and_advance()
                    pv_whether_acc = tiled_mma_pv_issue.get(tcgen05.Field.ACCUMULATE)
                    tStS_slice = tStS[None, None, None, p_stage]
                    p_iterator = tStS_slice.iterator + self.tile_p_like_fp32
                    p_iterator = p_iterator + issue_lane_off
                    tP = cute.make_tensor(p_iterator, tP_layout_issue.outer)
                    tOrP = thr_mma_pv_issue.make_fragment_A(tP)
                    tOrP_slice = cute.make_tensor(
                        cute.recast_ptr(p_iterator, dtype=self.q_dtype),
                        tOrP.layout,
                    )
                    o_handle = mma_corr_producer.acquire_and_advance()
                    for iter_pv in cutlass.range(self.iterations_pv, unroll=1):
                        v_handle = load_k_releaser.current_handle()
                        tiled_mma_pv_issue.set(tcgen05.Field.ACCUMULATE, pv_whether_acc)
                        tOtO_slice = tOtO_issue_staged[None, None, None, iter_pv]
                        tOrV_slice = tOrV_issue[None, None, None, v_handle.index]
                        num_kphases = cute.size(tOrV_slice, mode=[2])
                        # Keep the configured boundary structural. A
                        # cutlass.range induction variable is a
                        # dynamic DSL value even when the loop is
                        # fully unrolled, so it cannot guard a
                        # const_expr barrier transition.
                        split_kphases = self.pv_stream_split_k // 32
                        for kphase_idx in cutlass.range(split_kphases, unroll_full=True):
                            kphase_coord = (None, None, kphase_idx)
                            cute.gemm(
                                tiled_mma_pv_issue,
                                tOtO_slice,
                                tOrP_slice[kphase_coord],
                                tOrV_slice[kphase_coord],
                                tOtO_slice,
                            )
                            tiled_mma_pv_issue.set(tcgen05.Field.ACCUMULATE, True)
                        stream_tail_kphase = split_kphases
                        if p_stage == 0:
                            qk_s0_handle = mma_s0_producer.acquire_and_advance()
                        else:
                            qk_s1_handle = mma_s1_producer.acquire_and_advance()
                        for kphase_idx in cutlass.range(
                            stream_tail_kphase,
                            num_kphases,
                            1,
                            unroll_full=True,
                        ):
                            kphase_coord = (None, None, kphase_idx)
                            cute.gemm(
                                tiled_mma_pv_issue,
                                tOtO_slice,
                                tOrP_slice[kphase_coord],
                                tOrV_slice[kphase_coord],
                                tOtO_slice,
                            )
                            tiled_mma_pv_issue.set(tcgen05.Field.ACCUMULATE, True)
                        v_handle.release()
                        load_k_releaser.advance()
                    # Besides publishing O to correction, this tail
                    # tcgen05.commit orders every PV read of in-place
                    # P before the next same-thread QK reuses S/P.
                    o_handle.commit()

                # The dynamic steady loop is empty for a one-step
                # tile, so release its Q stages here instead.
                if n_block_steps == Int32(1):
                    if cutlass.const_expr(not self.q_in_ring):
                        for _iter in cutlass.range(self.q_stage, unroll=1):
                            load_q_releaser.release()
                            load_q_releaser.advance()

                # PVend: consume the last step's stage; the re-acquired QK handles
                # below restore both held stage handles before pipeline tail.
                p_stage = (n_block_steps - Int32(1)) % 2
                if p_stage == 0:
                    p_ready0_consumer.wait_and_advance()
                else:
                    p_ready1_consumer.wait_and_advance()
                pv_whether_acc = tiled_mma_pv_issue.get(tcgen05.Field.ACCUMULATE)
                tStS_slice = tStS[None, None, None, p_stage]
                p_iterator = tStS_slice.iterator + self.tile_p_like_fp32
                p_iterator = p_iterator + issue_lane_off
                tP = cute.make_tensor(p_iterator, tP_layout_issue.outer)
                tOrP = thr_mma_pv_issue.make_fragment_A(tP)
                tOrP_slice = cute.make_tensor(
                    cute.recast_ptr(p_iterator, dtype=self.q_dtype),
                    tOrP.layout,
                )
                o_handle = mma_corr_producer.acquire_and_advance()
                for iter_pv in cutlass.range(self.iterations_pv, unroll=1):
                    v_handle = load_k_releaser.current_handle()
                    tiled_mma_pv_issue.set(tcgen05.Field.ACCUMULATE, pv_whether_acc)
                    tOtO_slice = tOtO_issue_staged[None, None, None, iter_pv]
                    tOrV_slice = tOrV_issue[None, None, None, v_handle.index]
                    num_kphases = cute.size(tOrV_slice, mode=[2])
                    split_kphases = self.pv_stream_split_k // 32
                    for kphase_idx in cutlass.range(split_kphases, unroll_full=True):
                        kphase_coord = (None, None, kphase_idx)
                        cute.gemm(
                            tiled_mma_pv_issue,
                            tOtO_slice,
                            tOrP_slice[kphase_coord],
                            tOrV_slice[kphase_coord],
                            tOtO_slice,
                        )
                        tiled_mma_pv_issue.set(tcgen05.Field.ACCUMULATE, True)
                    stream_tail_kphase = split_kphases
                    if p_stage == 0:
                        qk_s0_handle = mma_s0_producer.acquire_and_advance()
                    else:
                        qk_s1_handle = mma_s1_producer.acquire_and_advance()
                    for kphase_idx in cutlass.range(
                        stream_tail_kphase,
                        num_kphases,
                        1,
                        unroll_full=True,
                    ):
                        kphase_coord = (None, None, kphase_idx)
                        cute.gemm(
                            tiled_mma_pv_issue,
                            tOtO_slice,
                            tOrP_slice[kphase_coord],
                            tOrV_slice[kphase_coord],
                            tOtO_slice,
                        )
                        tiled_mma_pv_issue.set(tcgen05.Field.ACCUMULATE, True)
                    v_handle.release()
                    load_k_releaser.advance()
                # Publish the completed final PV train before pipeline tails.
                o_handle.commit()
                # Publish the two held stages so each softmax group can drain
                # one trailing wait before its pipeline tail.
                qk_s0_handle.commit()
                qk_s1_handle.commit()
                # PipelineUmmaAsync.producer_tail waits only on even cluster ranks
                # (it assumes 2-CTA MMA pairs). Every split rank here runs its own
                # 1-CTA MMA pipeline, so each rank waits on the single stage of
                # every pipe itself: the softmax groups' final S releases and the
                # correction's O release (after its drain) precede the dealloc.
                mma_s0_producer.acquire()
                mma_s1_producer.acquire()
                mma_corr_producer.acquire()
                tmem.relinquish_alloc_permit()
                # The waits above observed the terminal release from every
                # TMEM reader, making a second 13-warp rendezvous redundant.
                cute.arch.dealloc_tmem(
                    tmem_ptr, self.tmem_alloc_cols, is_two_cta=False
                )

        if (
            cta_has_work
            and warp_idx >= self.softmax_warp_ids[0]
            and warp_idx <= self.softmax_warp_ids[-1]
        ):
            # increase register after decreasing
            cute.arch.setmaxregister_increase(self.num_regs_softmax)
            # Paged step zero clears its local block's invisible V rows
            # (_clear_local_block_tail) in the KV allocation, addressed as
            # 16-byte units.
            softmax_local_args = None
            if cutlass.const_expr(self.paged_kv):
                if cutlass.const_expr(not self.multi_row):
                    # One-row softmax warps read the plan-owned local
                    # valid-token count here, after their register increase;
                    # it lands long before their first S stage.
                    local_valid_for_cta = mLocalValidTokens[global_q_for_cta]
                sKVUnits = cute.tiled_divide(
                    cute.make_tensor(
                        cute.recast_ptr(sK_storage, dtype=Int32),
                        cute.make_layout((self.kv_smem_alloc_bytes // 4,)),
                    ),
                    (4,),
                )
                softmax_local_args = (
                    sKVUnits,
                    sK_sparse_load_layout.outer,
                    topk_len_for_cta,
                    local_valid_for_cta,
                )
            softmax_context_args = (
                thr_mma_qk,
                split_for_cta,
                head_group_for_cta,
                softmax_local_args,
            )
            # Two flat ifs (no else) — group wg owns S stage wg. The
            # rebase margin is expressed in raw-score units.
            margin_score = Float32(self.rebase_log2_margin) / scale_softmax_log2
            softmax_value_args = (scale_softmax_log2, margin_score)
            softmax_tensor_args = (
                tStS,
                sSparseMaskMeta,
                sNBlockSteps,
                sMaxRelay,
                sCorrDelta,
                sFinalStats,
            )
            if cutlass.const_expr(self.multi_row):
                mr_softmax_args = (
                    mr_n_rows,
                    mr_sched,
                    mTopkLength,
                    mLocalValidTokens,
                )
                if warp_idx < Int32(self.softmax_warp_ids[self.softmax_stats_warps]):
                    self.softmax_role_multi_row(
                        0,
                        softmax_value_args,
                        softmax_tensor_args,
                        (
                            mma_s0_consumer,
                            s_corr_producer,
                            relay01_producer,
                            relay10_consumer,
                            sum0_producer,
                            p_ready0_producer,
                        ),
                        softmax_context_args,
                        mr_softmax_args,
                    )
                if warp_idx >= Int32(self.softmax_warp_ids[self.softmax_stats_warps]):
                    self.softmax_role_multi_row(
                        1,
                        softmax_value_args,
                        softmax_tensor_args,
                        (
                            mma_s1_consumer,
                            s_corr1_producer,
                            relay10_producer,
                            relay01_consumer,
                            sum1_producer,
                            p_ready1_producer,
                        ),
                        softmax_context_args,
                        mr_softmax_args,
                    )
            if cutlass.const_expr(not self.multi_row):
                if warp_idx < Int32(self.softmax_warp_ids[self.softmax_stats_warps]):
                    self.softmax_role(
                        0,
                        softmax_value_args,
                        softmax_tensor_args,
                        (
                            mma_s0_consumer,
                            s_corr_producer,
                            relay01_producer,
                            relay10_consumer,
                            sum0_producer,
                            p_ready0_producer,
                        ),
                        softmax_context_args,
                    )
                if warp_idx >= Int32(self.softmax_warp_ids[self.softmax_stats_warps]):
                    self.softmax_role(
                        1,
                        softmax_value_args,
                        softmax_tensor_args,
                        (
                            mma_s1_consumer,
                            s_corr1_producer,
                            relay10_producer,
                            relay01_consumer,
                            sum1_producer,
                            p_ready1_producer,
                        ),
                        softmax_context_args,
                    )
        # ///////////////////////////////////////////////////////////////////////////////
        #  Correction
        # ///////////////////////////////////////////////////////////////////////////////
        if cutlass.const_expr(self.multi_row):
            if (
                cta_has_work
                and warp_idx >= self.correction_warp_ids[0]
                and warp_idx <= self.correction_warp_ids[-1]
            ):
                cute.arch.setmaxregister_increase(self.num_regs_correction)
                head_kv_coord = Int32(0)
                cO_qdl = cute.flat_divide(
                    cute.make_identity_tensor(mO_qdl.shape),
                    cute.select(self.block_tiler_pv, mode=[0, 1]),
                )
                for row_k in cutlass.range(0, mr_n_rows, 1, unroll=1):
                    global_q, topk_len = self._mr_row(row_k, mr_sched)
                    n_block_steps = self._get_n_block_steps(topk_len)
                    cO_staged = cO_qdl[
                        None,
                        None,
                        Int32(0),
                        None,
                        ((global_q, head_kv_coord), Int32(0)),
                    ]
                    # Step 0's stats are consumed without a rescale (PV0
                    # overwrites O).
                    first_stats_handle = s_corr_consumer.wait_and_advance()
                    first_stats_handle.release()
                    for step in cutlass.range(1, n_block_steps, 1, unroll=1):
                        stage_par = step % 2
                        if stage_par == 0:
                            mma_corr_consumer, s_corr_consumer = self.correction_step(
                                stage_par,
                                (s_corr_consumer, tStS, None, sCorrDelta),
                                (
                                    mma_corr_consumer,
                                    tOtO_staged,
                                    cO_staged,
                                ),
                                scale_softmax_log2,
                            )
                        else:
                            mma_corr_consumer, s_corr1_consumer = self.correction_step(
                                stage_par,
                                (s_corr1_consumer, tStS, None, sCorrDelta),
                                (
                                    mma_corr_consumer,
                                    tOtO_staged,
                                    cO_staged,
                                ),
                                scale_softmax_log2,
                            )
                    mma_corr_consumer, sum_consumer = self.merge_epilog(
                        scale_softmax_log2,
                        (sum_consumer, sFinalStats),
                        (
                            mma_corr_consumer,
                            sO,
                            tma_atom_O,
                            mO_tma_qdl,
                            tOtO_staged,
                            tiled_mma_pv,
                        ),
                        (
                            global_q,
                            head_kv_coord,
                            warp_idx,
                            Int32(mTopkIndices.shape[1]),
                        ),
                        True,
                        mScale=mScale,
                    )
                tail_stats0 = s_corr_consumer.wait_and_advance()
                tail_stats0.release()
                tail_stats1 = s_corr1_consumer.wait_and_advance()
                tail_stats1.release()
                if warp_idx == Int32(self.correction_warp_ids[0]):
                    # The CTA must not exit while the last bulk stores still
                    # read sO; their global writes complete with the grid.
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
        if cutlass.const_expr(not self.multi_row):
            if (
                cta_has_work
                and warp_idx >= self.correction_warp_ids[0]
                and warp_idx <= self.correction_warp_ids[-1]
            ):
                cute.arch.setmaxregister_increase(self.num_regs_correction)

                global_q = global_q_for_cta
                head_kv_coord = Int32(0)
                split_idx = split_for_cta

                # (bM, bN, loopM, loopN, loopL)
                cO_qdl = cute.flat_divide(
                    cute.make_identity_tensor(mO_qdl.shape),
                    cute.select(self.block_tiler_pv, mode=[0, 1]),
                )

                topk_len = self._get_topk_len(mTopkLength, head_kv_coord, global_q)
                _, n_block_steps, _ = self._get_step_partition(
                    topk_len,
                    split_idx,
                    self.max_splits,
                )
                cO_staged = cO_qdl[
                    None,
                    None,
                    Int32(0),
                    None,
                    ((global_q, head_kv_coord), Int32(0)),
                ]
                tScS = None
                # Step 0's stats are consumed without a rescale
                # (O holds garbage until PV0 overwrites it; the lazy
                # chain's first transition is -inf -> m0).
                first_stats_handle = s_corr_consumer.wait_and_advance()
                first_stats_handle.release()
                for step in cutlass.range(1, n_block_steps, 1, unroll=1):
                    stage_par = step % 2
                    if stage_par == 0:
                        mma_corr_consumer, s_corr_consumer = self.correction_step(
                            stage_par,
                            (s_corr_consumer, tStS, tScS, sCorrDelta),
                            (
                                mma_corr_consumer,
                                tOtO_staged,
                                cO_staged,
                            ),
                            scale_softmax_log2,
                        )
                    else:
                        mma_corr_consumer, s_corr1_consumer = self.correction_step(
                            stage_par,
                            (s_corr1_consumer, tStS, tScS, sCorrDelta),
                            (
                                mma_corr_consumer,
                                tOtO_staged,
                                cO_staged,
                            ),
                            scale_softmax_log2,
                        )
                if cutlass.const_expr(self.split_kv):
                    mma_corr_consumer, sum_consumer = self.partial_epilog(
                        (
                            scale_softmax_log2,
                            sum_consumer,
                            sFinalStats,
                        ),
                        (
                            mma_corr_consumer,
                            tOtO_staged,
                            tiled_mma_pv,
                        ),
                        (
                            sPartialO,
                            sPartialMax,
                            sPartialSum,
                        ),
                        (
                            sRecvF,
                            split_for_cta,
                            head_group_for_cta,
                            merge_recv_mbar_ptr,
                            mO_qdl,
                            global_q_for_cta,
                            active_splits_for_cta,
                        ),
                    )
                else:
                    # Normalize the shared output once after both streams.
                    mma_corr_consumer, sum_consumer = self.merge_epilog(
                        scale_softmax_log2,
                        (sum_consumer, sFinalStats),
                        (
                            mma_corr_consumer,
                            sO,
                            tma_atom_O,
                            mO_tma_qdl,
                            tOtO_staged,
                            tiled_mma_pv,
                        ),
                        (
                            global_q,
                            head_kv_coord,
                            warp_idx,
                            Int32(mTopkIndices.shape[1]),
                        ),
                        mScale=mScale,
                    )
                if cutlass.const_expr(self.flush_terminal_stats):
                    # Paged decode and the flat unsplit path retain the terminal
                    # stats flush; flat split variants leave their pre-acquired
                    # slots uncommitted.
                    tail_stats0 = s_corr_consumer.wait_and_advance()
                    tail_stats0.release()
                    tail_stats1 = s_corr1_consumer.wait_and_advance()
                    tail_stats1.release()
                # Drain the tile's deferred TMA O store: the CTA must
                # not exit while the bulk store still reads sO.
                if cutlass.const_expr(not self.split_kv) and warp_idx == Int32(
                    self.correction_warp_ids[0]
                ):
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
        if cutlass.const_expr(self.async_push_merge):
            # Every correction thread (of a CTA with or without split work)
            # releases its CTA-local staging and own-slice stores on the
            # receive gate; peers' pushes complete their bytes on it.
            if warp_idx >= Int32(self.correction_warp_ids[0]):
                if warp_idx <= Int32(self.correction_warp_ids[-1]):
                    if cutlass.const_expr(self.progressive_merge):
                        # Ranks with split work arrived on both round gates
                        # inside partial_epilog.
                        if not cta_has_work:
                            cute.arch.mbarrier_arrive(merge_recv_mbar_ptr)
                            cute.arch.mbarrier_arrive(merge_recv_mbar_ptr + 1)
                            cute.arch.mbarrier_arrive(merge_recv_mbar_ptr + 2)
                    else:
                        cute.arch.mbarrier_arrive(merge_recv_mbar_ptr)
            # Every launched rank owns a fixed head slice of the group,
            # including a rank without split work.
            if cutlass.const_expr(self.progressive_merge):
                # A single active split stored its rows from the O drain.
                if active_splits_for_cta > Int32(1):
                    self._group_push_reduce_progressive(
                        sRecvF,
                        sPartialO.iterator,
                        mO_qdl,
                        global_q_for_cta,
                        split_for_cta,
                        active_splits_for_cta,
                        scale_softmax_log2,
                        head_group_for_cta,
                        merge_recv_mbar_ptr,
                    )
            elif cutlass.const_expr(self.direct_single_split):
                # A single active split stored its rows from the O drain.
                if active_splits_for_cta > Int32(1):
                    self._group_push_reduce(
                        sRecvF,
                        sPartialO.iterator,
                        mO_qdl,
                        global_q_for_cta,
                        split_for_cta,
                        active_splits_for_cta,
                        scale_softmax_log2,
                        head_group_for_cta,
                        merge_recv_mbar_ptr,
                    )
            else:
                self._group_push_reduce(
                    sRecvF,
                    sPartialO.iterator,
                    mO_qdl,
                    global_q_for_cta,
                    split_for_cta,
                    active_splits_for_cta,
                    scale_softmax_log2,
                    head_group_for_cta,
                    merge_recv_mbar_ptr,
                )
        elif cutlass.const_expr(self.split_kv):
            # Flat split variants: every launched rank, including inactive
            # splits, must enter the cluster before the first peer access.
            # This rendezvous also publishes all correction warps' partial
            # outputs and statistics (paged split variants push-merge above).
            if cutlass.const_expr(not self.paged_kv):
                cute.arch.sync_threads()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if cta_has_work:
                if active_splits_for_cta == Int32(4):
                    self.cooperative_split4_reduce_full4(
                        sPartialO,
                        sPartialMax,
                        mO_qdl,
                        global_q_for_cta,
                        split_for_cta,
                        scale_softmax_log2,
                    )
                else:
                    self.cooperative_split4_reduce(
                        sPartialO,
                        sPartialMax,
                        sPartialSum,
                        mO_qdl,
                        global_q_for_cta,
                        split_for_cta,
                        active_splits_for_cta,
                        scale_softmax_log2,
                    )
            # No source CTA may retire its shared memory until every peer
            # reader has finished, even when that source has no output work.
            cute.arch.sync_threads()
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

        return

    @cute.jit
    def _acquire_kv_issue_stage(
        self,
        load_k_pipeline,
        load_k_producer_state,
    ):
        load_k_pipeline.sync_object_empty.wait(
            load_k_producer_state.index,
            load_k_producer_state.phase,
        )
        load_k_pipeline.sync_object_full.arrive(
            load_k_producer_state.index,
            load_k_pipeline.producer_mask,
        )
        stage_index = load_k_producer_state.index
        tma_bar_ptr = load_k_pipeline.sync_object_full.get_barrier(stage_index)
        load_k_producer_state.advance()
        return stage_index, tma_bar_ptr, load_k_producer_state

    @cute.jit
    def _issue_q_owned_load(
        self,
        global_q: Int32,
        head_group: Int32,
        tma_atom_Q,
        mQ_owned,
        sQO_storage,
        q_swizzle,
        load_q_pipeline,
        q_rows: Int32,
    ):
        """The q_owned_rows Q load: quadrant q's 8 group rows (both K
        halves) land in 8-row atom 4 q + head_group of the Q staging (atoms
        2 KiB apart, K half at +1 KiB), all on the one fresh Q barrier."""
        sQ_owned = cute.make_tensor(
            cute.recast_ptr(sQO_storage, q_swizzle, dtype=self.q_dtype),
            cute.make_layout(((128, 8, 2), 16), stride=((1, 128, 1024), 2048)),
        )
        gQ_owned = cute.zipped_divide(mQ_owned, (128, 8, 2))
        tQsQ, tQgQ = cute.nvgpu.cpasync.tma_partition(
            tma_atom_Q,
            0,
            cute.make_layout(1),
            sQ_owned,
            gQ_owned,
        )
        load_q_pipeline.sync_object_full.arrive(
            Int32(0), load_q_pipeline.producer_mask
        )
        q_bar = load_q_pipeline.sync_object_full.get_barrier(Int32(0))
        for quad in cutlass.range_constexpr(4):
            if cutlass.const_expr(self.kv_l2_evict_first):
                if q_rows >= Int32(self.stream_q_o_min_rows):
                    cute.copy(
                        tma_atom_Q,
                        tQgQ[None, (0, 0, 0, quad, head_group, global_q)],
                        tQsQ[None, Int32(4 * quad) + head_group],
                        tma_bar_ptr=q_bar,
                        cache_policy=Int64(self.kv_l2_cache_policy),
                    )
                else:
                    cute.copy(
                        tma_atom_Q,
                        tQgQ[None, (0, 0, 0, quad, head_group, global_q)],
                        tQsQ[None, Int32(4 * quad) + head_group],
                        tma_bar_ptr=q_bar,
                    )
            else:
                cute.copy(
                    tma_atom_Q,
                    tQgQ[None, (0, 0, 0, quad, head_group, global_q)],
                    tQsQ[None, Int32(4 * quad) + head_group],
                    tma_bar_ptr=q_bar,
                )

    @cute.jit
    def issue_q_load(
        self,
        global_q: Int32,
        thr_mma_qk,
        tma_atom_Q,
        mQ_qdl,
        sQ,
        load_q_pipeline,
        block_in_cluster_coord_vmnk,
        cluster_layout_vmnk,
        split_idx=None,
        q_rows=None,
    ):
        # Paged decode issues both K128 Q stages right after the PDL wait.
        # Their barriers are fresh, so no empty-slot acquire precedes them.
        head_kv_coord = Int32(0)
        q_cta_coord_n = block_in_cluster_coord_vmnk[2]
        q_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
        )
        gQ_qdl = cute.flat_divide(mQ_qdl, cute.select(self.q_load_tiler, mode=[0, 2]))
        tSgQ_qdl = thr_mma_qk.partition_A(gQ_qdl)
        tQsQ, tQgQ_qdl = cute.nvgpu.cpasync.tma_partition(
            tma_atom_Q,
            q_cta_coord_n,
            q_cta_layout,
            cute.group_modes(sQ, 0, 3),
            cute.group_modes(tSgQ_qdl, 0, 3),
        )
        tQgQ = tQgQ_qdl[
            None,
            Int32(0),
            None,
            ((global_q, head_kv_coord), Int32(0)),
        ]
        for q_subtile in cutlass.range_constexpr(self.q_data_stages):
            load_q_pipeline.sync_object_full.arrive(
                Int32(q_subtile), load_q_pipeline.producer_mask
            )
            if cutlass.const_expr(self.kv_l2_evict_first and q_rows is not None):
                if q_rows >= Int32(self.stream_q_o_min_rows):
                    cute.copy(
                        tma_atom_Q,
                        tQgQ[None, q_subtile],
                        tQsQ[None, q_subtile],
                        tma_bar_ptr=load_q_pipeline.sync_object_full.get_barrier(
                            Int32(q_subtile)
                        ),
                        cache_policy=Int64(self.kv_l2_cache_policy),
                    )
                else:
                    cute.copy(
                        tma_atom_Q,
                        tQgQ[None, q_subtile],
                        tQsQ[None, q_subtile],
                        tma_bar_ptr=load_q_pipeline.sync_object_full.get_barrier(
                            Int32(q_subtile)
                        ),
                    )
            else:
                cute.copy(
                    tma_atom_Q,
                    tQgQ[None, q_subtile],
                    tQsQ[None, q_subtile],
                    tma_bar_ptr=load_q_pipeline.sync_object_full.get_barrier(
                        Int32(q_subtile)
                    ),
                )

    @cute.jit
    def _mr_slot(self, row_k: Int32, mr_sched: Tuple) -> Int32:
        """Virtual slot (position in the plan's row order) of row row_k of a
        multi-row CTA.

        The last (possibly partial) wave's slots go to CTAs 0, 1, ... (the
        low CTA indices launch first when an upstream kernel still holds some
        SMs), in reverse slot order. Earlier waves rotate the CTA index by
        the last-wave count and alternate direction (a snake), so the CTAs
        serving a last-wave slot hold the final slots of the previous wave,
        mirrored: CTA j pairs slot (L - 1 - j) with slot (L + j) around the
        wave boundary L. In the longest-first row order every CTA thus pairs
        its longer rows with shorter ones.
        """
        block_x = mr_sched[0]
        mr_grid = mr_sched[1]
        mr_waves = mr_sched[2]
        mr_last_count = mr_sched[3]
        rotated = (
            block_x - mr_last_count
            if block_x >= mr_last_count
            else block_x + mr_grid - mr_last_count
        )
        # The snake is anchored at the second-to-last wave, which always
        # runs in rotated order (CTA j < last-wave count holds its slot
        # L - last_count + j, L = that wave's end).
        offset = (
            rotated
            if (mr_waves - Int32(2) - row_k) % Int32(2) == Int32(0)
            else mr_grid - Int32(1) - rotated
        )
        if row_k == mr_waves - Int32(1):
            offset = mr_last_count - Int32(1) - block_x
        return row_k * mr_grid + offset

    @cute.jit
    def _mr_load_schedule_keys(
        self,
        mTopkLength: cute.Tensor,
        mRowRequest: cute.Tensor,
        rLen: cute.Tensor,
        rReq: cute.Tensor,
    ):
        """The global reads of _mr_build_schedule: this thread's rows' TopK
        lengths and (plan-owned) requests, every chunk's loads issued before
        any is consumed. The caller has passed its PDL wait; it issues them
        before the entry rendezvous, so their round trip overlaps it."""
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // Int32(self.threads_per_warp)
        lane = cute.arch.lane_idx()
        n_warps: cutlass.Constexpr[int] = self.threads_per_cta // self.threads_per_warp
        chunks_per_warp: cutlass.Constexpr[int] = self.mr_sort_chunks // n_warps
        rows_per_warp: cutlass.Constexpr[int] = chunks_per_warp * 32
        n_rows = Int32(mTopkLength.shape[1])
        one_chunk = n_rows <= Int32(32 * n_warps)
        live_chunks = Int32(1) if one_chunk else Int32(chunks_per_warp)
        warp_first_row = warp * (Int32(32) if one_chunk else Int32(rows_per_warp))
        for i in cutlass.range_constexpr(chunks_per_warp):
            rLen[i] = Int32(0)
            rReq[i] = Int32(0)
        if warp_first_row < n_rows:
            for i in cutlass.range_constexpr(chunks_per_warp):
                row = warp_first_row + Int32(i * 32) + lane
                if Int32(i) < live_chunks:
                    clamped_row = cutlass.min(row, n_rows - Int32(1))
                    rLen[i] = mTopkLength[Int32(0), clamped_row]
                    rReq[i] = mRowRequest[clamped_row]

    @cute.jit
    def _mr_build_schedule(
        self,
        mTopkLength: cute.Tensor,
        mRowRequest: cute.Tensor,
        mr_sched: Tuple,
        mr_n_rows: Int32,
        sScratch: cute.Tensor,
        rLen: cute.Tensor,
        rReq: cute.Tensor,
    ):
        """Order the plan's rows longest first and publish this CTA's rows.

        Every thread of the CTA calls it right after the PDL wait. The order
        is a stable counting sort of all rows by TopK step count, decreasing
        (ties by row index): every CTA derives the same order from the same
        lengths, and slot v of the order belongs to the CTA whose snake
        (_mr_slot) holds v, so the CTAs' total steps balance over the whole
        plan. Warp w ranks its rows in 32-row chunks (warps past the plan
        skip the ranking): the order's chunks per warp, or a single chunk
        for a plan that fits in one chunk per warp, which spreads its rows
        over every warp and shortens each ranking warp's serial ballot chain
        to one chunk. Five bit-plane ballots of the 5-bit key give every row
        its rank among equal keys of its chunk and lane k the chunk's count
        of key k. Lane k publishes the warp's key-k count in
        sScratch (a KV ring stage that no TMA writes before this returns);
        after one CTA barrier every ranking warp sums the counts of all warps
        itself (no serial prefix pass), so each row's position follows with a
        key-prefix shuffle. This CTA's rows, their TopK lengths and their
        (plan-owned) requests, loaded beside the lengths, land in the schedule
        table (mr_sched[4]). The closing async-proxy fence and CTA
        barrier publish the table to every role and order the scratch
        accesses before any later TMA into the ring.
        """
        sMrSched = mr_sched[4]
        mr_grid = mr_sched[1]
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // Int32(self.threads_per_warp)
        lane = cute.arch.lane_idx()
        keys: cutlass.Constexpr[int] = self.mr_sort_keys
        n_warps: cutlass.Constexpr[int] = self.threads_per_cta // self.threads_per_warp
        assert self.mr_sort_chunks % n_warps == 0, (
            "every warp must own the same number of 32-row chunks"
        )
        chunks_per_warp: cutlass.Constexpr[int] = self.mr_sort_chunks // n_warps
        rows_per_warp: cutlass.Constexpr[int] = chunks_per_warp * 32
        # Keys 0..keys - 1 (16 - step count) plus the out-of-plan key `keys`.
        key_bits: cutlass.Constexpr[int] = keys.bit_length()
        n_rows = Int32(mTopkLength.shape[1])
        lane_u = Uint32(lane)
        lane_below = (Uint32(1) << lane_u) - Uint32(1)
        # A plan of at most one chunk per warp ranks one chunk in each warp
        # (warp w: rows 32 w .. 32 w + 31); larger plans rank the order's
        # chunks per warp. CTA-uniform; the warps still cover the rows in
        # index order, so ties keep their row order.
        one_chunk = n_rows <= Int32(32 * n_warps)
        live_chunks = Int32(1) if one_chunk else Int32(chunks_per_warp)
        warp_first_row = warp * (Int32(32) if one_chunk else Int32(rows_per_warp))
        rKey = cute.make_rmem_tensor((chunks_per_warp,), Int32)
        rRank = cute.make_rmem_tensor((chunks_per_warp,), Int32)
        rCnt = cute.make_rmem_tensor((chunks_per_warp,), Int32)
        for i in cutlass.range_constexpr(chunks_per_warp):
            rKey[i] = Int32(keys)
            rRank[i] = Int32(0)
            rCnt[i] = Int32(0)
        warp_ranks = warp_first_row < n_rows
        if warp_ranks:
            # Chunk i of warp w holds rows warp_first_row + 32 i .. + 31 (one
            # per lane); key = 16 - step count (1..16 steps), so smaller keys
            # run longer. The lengths and requests (rLen / rReq) were loaded
            # by _mr_load_schedule_keys (a lane past the plan read the last
            # row and keeps the out-of-plan key).
            for i in cutlass.range_constexpr(chunks_per_warp):
                row = warp_first_row + Int32(i * 32) + lane
                if Int32(i) < live_chunks and row < n_rows:
                    rKey[i] = Int32(keys) - self._get_n_block_steps(
                        cutlass.min(
                            cutlass.max(rLen[i], Int32(0)), Int32(self.topk_capacity)
                        )
                    )
            for i in cutlass.range_constexpr(chunks_per_warp):
                if Int32(i) < live_chunks:
                    key_u = Uint32(rKey[i])
                    same = Uint32(0xFFFFFFFF)
                    mine = Uint32(0xFFFFFFFF)
                    for b in cutlass.range_constexpr(key_bits):
                        key_bit = (key_u >> Uint32(b)) & Uint32(1)
                        plane = Uint32(cute.arch.vote_ballot_sync(key_bit != Uint32(0)))
                        # A cleared bit selects the complement of the plane.
                        same = same & (plane ^ (key_bit - Uint32(1)))
                        lane_bit = (lane_u >> Uint32(b)) & Uint32(1)
                        mine = mine & (plane ^ (lane_bit - Uint32(1)))
                    rRank[i] = Int32(cute.arch.popc(same & lane_below))
                    # Lane k (< keys): rows of key k in this chunk.
                    rCnt[i] = Int32(cute.arch.popc(mine))
        if lane < Int32(keys):
            warp_count = rCnt[0]
            for i in cutlass.range_constexpr(1, chunks_per_warp):
                warp_count = warp_count + rCnt[i]
            sScratch[warp * Int32(keys) + lane] = warp_count
        cute.arch.barrier()
        if warp_ranks:
            # Lane k: rows of key k in the whole plan and in earlier warps.
            key_total = Int32(0)
            key_before = Int32(0)
            if lane < Int32(keys):
                for w in cutlass.range_constexpr(n_warps):
                    count = sScratch[Int32(w * keys) + lane]
                    key_total = key_total + count
                    if Int32(w) < warp:
                        key_before = key_before + count
            # Exclusive prefix of the key totals over lanes 0..keys - 1
            # (lanes >= keys hold zero totals).
            inclusive = key_total
            for sh in cutlass.range_constexpr((keys - 1).bit_length()):
                up = cute.arch.shuffle_sync(
                    inclusive, cutlass.max(lane - Int32(1 << sh), Int32(0))
                )
                if lane >= Int32(1 << sh):
                    inclusive = inclusive + up
            # Lane k: position of this chunk's first key-k row.
            chunk_base = inclusive - key_total + key_before
            for i in cutlass.range_constexpr(chunks_per_warp):
                key = rKey[i]
                key_base = cute.arch.shuffle_sync(
                    chunk_base, cutlass.min(key, Int32(keys - 1))
                )
                if key < Int32(keys):
                    pos = key_base + rRank[i]
                    # The grid holds min(rows, multi_row_sms) CTAs (a
                    # constant divisor) or the equal-waves grid of a two- or
                    # four-wave plan (slot pos lies in wave pos / grid).
                    row_k = Int32(0)
                    if mr_grid == Int32(self.multi_row_sms):
                        row_k = pos // Int32(self.multi_row_sms)
                    else:
                        row_k = pos // mr_grid
                    if row_k < mr_n_rows:
                        if self._mr_slot(row_k, mr_sched) == pos:
                            sMrSched[row_k] = warp_first_row + Int32(i * 32) + lane
                            sMrSched[Int32(self.mr_max_rows_per_cta) + row_k] = rLen[i]
                            sMrSched[Int32(2 * self.mr_max_rows_per_cta) + row_k] = (
                                rReq[i]
                            )
                chunk_base = chunk_base + rCnt[i]
        cute.arch.fence_view_async_shared()
        cute.arch.barrier()

    @cute.jit
    def _mr_row(
        self,
        row_k: Int32,
        mr_sched: Tuple,
    ) -> Tuple[Int32, Int32]:
        """(query row, TopK length) of a multi-row CTA's row row_k.

        Read from the schedule table that _mr_build_schedule published
        before any role started.
        """
        sMrSched = mr_sched[4]
        return (
            sMrSched[row_k],
            sMrSched[Int32(self.mr_max_rows_per_cta) + row_k],
        )

    @cute.jit
    def _mr_row_request(self, row_k: Int32, mr_sched: Tuple) -> Int32:
        """Request (page-table row) of a multi-row CTA's row row_k, from the
        schedule table."""
        sMrSched = mr_sched[4]
        return sMrSched[Int32(2 * self.mr_max_rows_per_cta) + row_k]

    @cute.jit
    def _issue_q_ring_load(
        self,
        global_q: Int32,
        thr_mma_qk,
        tma_atom_Q,
        mQ_qdl,
        sRingStorage,
        sQ_layout,
        stage_index: Int32,
        tma_bar_ptr,
        q_rows: Int32,
    ):
        # A later row's 32-KiB Q tile lands in KV ring stage stage_index with
        # the Q tile's own swizzled layout; the stage's full barrier (armed by
        # the ring acquire with the same byte count) tracks it.
        sQ_ring = cute.make_tensor(
            cute.recast_ptr(
                sRingStorage + stage_index * Int32(self.kv_stage_bytes),
                sQ_layout.inner,
                dtype=self.q_dtype,
            ),
            sQ_layout.outer,
        )
        gQ_qdl = cute.flat_divide(mQ_qdl, cute.select(self.q_load_tiler, mode=[0, 2]))
        tSgQ_qdl = thr_mma_qk.partition_A(gQ_qdl)
        tQsQ, tQgQ_qdl = cute.nvgpu.cpasync.tma_partition(
            tma_atom_Q,
            Int32(0),
            cute.make_layout(1),
            cute.group_modes(sQ_ring, 0, 3),
            cute.group_modes(tSgQ_qdl, 0, 3),
        )
        tQgQ = tQgQ_qdl[
            None,
            Int32(0),
            None,
            ((global_q, Int32(0)), Int32(0)),
        ]
        if q_rows >= Int32(self.stream_q_o_min_rows):
            cute.copy(
                tma_atom_Q,
                tQgQ[None, 0],
                tQsQ[None, 0],
                tma_bar_ptr=tma_bar_ptr,
                cache_policy=Int64(self.kv_l2_cache_policy),
            )
        else:
            cute.copy(
                tma_atom_Q,
                tQgQ[None, 0],
                tQsQ[None, 0],
                tma_bar_ptr=tma_bar_ptr,
            )

    @cute.jit
    def load_loop(
        self,
        global_q: Int32,
        split_idx: Int32,
        thr_mma_qk,
        tma_atom_Q,
        tma_atom_K_sparse,
        mQ_qdl,
        mKSparse_kdl,
        sQ,
        sK_sparse_load,
        sSparseKvMeta,
        sNBlockSteps,
        sTopkPrefetchMeta,
        topk_prefetch_consumer,
        load_q_producer,
        load_k_pipeline,
        block_in_cluster_coord_vmnk,
        cluster_layout_vmnk,
        paged_meta_args=None,
        multi_row_args=None,
        kv_half_mbar_ptr=None,
    ):
        load_k_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer,
            self.kv_stage,
        )
        head_kv_coord = Int32(0)
        if cutlass.const_expr(not self.paged_kv):
            # Q first: the Q TMA depends only on the tile
            # coords, so issue it before the topk read and the meta build
            # instead of serializing behind them. (Paged decode issued it
            # right after its PDL wait.)
            q_cta_layout = cute.make_layout(
                cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
            )
            # (bM, bK, loopM, loopK, loopL)
            gQ_qdl = cute.flat_divide(
                mQ_qdl, cute.select(self.q_load_tiler, mode=[0, 2])
            )
            tSgQ_qdl = thr_mma_qk.partition_A(gQ_qdl)
            tQsQ, tQgQ_qdl = cute.nvgpu.cpasync.tma_partition(
                tma_atom_Q,
                block_in_cluster_coord_vmnk[2],
                q_cta_layout,
                cute.group_modes(sQ, 0, 3),
                cute.group_modes(tSgQ_qdl, 0, 3),
            )
            # ((atom_v, rest_v), RestK)
            tQgQ = tQgQ_qdl[
                None,
                Int32(0),
                None,
                ((global_q, head_kv_coord), Int32(0)),
            ]
            for q_subtile in cutlass.range(self.q_data_stages, unroll=1):
                k128_q_handle = load_q_producer.acquire_and_advance()
                cute.copy(
                    tma_atom_Q,
                    tQgQ[None, q_subtile],
                    tQsQ[None, k128_q_handle.index],
                    tma_bar_ptr=k128_q_handle.barrier,
                )
        lane_idx = cute.arch.lane_idx()
        kv_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
        )

        if cutlass.const_expr(self.paged_kv):
            # Translate the TopK row (loaded by this warp right after the PDL
            # wait) into physical block IDs held in registers (lane l: entries
            # 4l..4l+3) and build the step-zero mask. Each stage's eight block
            # IDs are gathered with warp shuffles, so the first KV TMA does not
            # wait on a shared-memory metadata round trip. The page-table row
            # staged in the KV allocation is read only here, strictly before
            # this warp's first KV TMA overwrites it.
            (
                rTopkRow,
                topk_len,
                local_valid,
                request,
                mPageTable,
                sPageTable,
                page_table_in_smem,
                sSparseMaskMeta,
                rKvBlockEarly,
                rPagePre,
            ) = paged_meta_args
            n_total_steps = self._get_n_block_steps(topk_len)
            kv_evict_first_rt = None
            if cutlass.const_expr(self.kv_l2_policy_per_row):
                kv_evict_first_rt = topk_len >= Int32(self.topk_capacity)
            # The first block past the pool (its tokens are mode 1 of the
            # gather tensor): the zero-filled gather of dead TopK entries.
            dead_block = self._dead_kv_block(mKSparse_kdl)
            if cutlass.const_expr(rKvBlockEarly is None):
                rKvBlock = self._translate_paged_kv16_lane(
                    rTopkRow,
                    topk_len,
                    request,
                    mPageTable,
                    sPageTable,
                    page_table_in_smem,
                    dead_block,
                    rPagePre,
                )
            else:
                # A row wider than the staging threshold was translated
                # through global memory before the cluster wait.
                rKvBlock = rKvBlockEarly
                if page_table_in_smem:
                    rKvBlockStaged = self._translate_paged_kv16_lane(
                        rTopkRow,
                        topk_len,
                        request,
                        mPageTable,
                        sPageTable,
                        True,
                        dead_block,
                    )
                    for e in cutlass.range_constexpr(4):
                        rKvBlock[e] = rKvBlockStaged[e]
        else:
            topk_handle = topk_prefetch_consumer.wait_and_advance()
            cute.arch.fence_view_async_shared()
            sTopkPrefetchStage = sTopkPrefetchMeta[topk_handle.index, None]
            topk_len = sTopkPrefetchStage[Int32(0)]
            k_start = sTopkPrefetchStage[Int32(1)]
            # The page warp publishes reordered block IDs in this ring slot.
            sKvMetaTile = sSparseKvMeta[topk_handle.index, None]

        step_begin, n_block_steps, _ = self._get_step_partition(
            topk_len,
            split_idx,
            self.max_splits,
        )
        if cutlass.const_expr(self.paged_kv):
            rStepBlocks = cute.make_rmem_tensor((self.tma_blocks_per_tile,), Int32)
            if cutlass.const_expr(self.rank_translate):
                self._gather_rank_step_blocks(rKvBlock, Int32(0), rStepBlocks)
            else:
                self._gather_paged_step_blocks(
                    rKvBlock, step_begin, n_total_steps, rStepBlocks
                )
            # The staged page-table reads (which the first KV TMA overwrites)
            # are ordered before the async proxy. The step-zero mask and the
            # step count are published after the first stage is issued, behind
            # the role-warp barrier below. A one-row CTA stages no page-table
            # row (page_table_in_smem is a trace-time False there), so it has
            # no such reads to order.
            if cutlass.const_expr(
                not self.single_query or self.multi_row or page_table_in_smem is not False
            ):
                cute.arch.fence_view_async_shared()
        else:
            if lane_idx == Int32(0):
                sNBlockSteps[Int32(0)] = n_block_steps
            # Generic shared-memory accesses are ordered before the async proxy.
            cute.arch.fence_view_async_shared()

        # Logical TopK block zero begins at this request's potentially
        # unaligned flat-token offset.  Rebasing before tiling preserves the
        # 16-token logical block coordinate without repacking KV.
        gather_block_token_tile = cute.make_layout(
            (
                self.half_block_tokens,
                self.sparse_block_size // self.half_block_tokens,
            ),
            stride=(1, self.half_block_tokens),
        )
        if cutlass.const_expr(self.paged_kv):
            # Physical block IDs address the flattened page pool directly.
            mK_cur = mKSparse_kdl
        else:
            mK_cur = cute.domain_offset(
                (Int32(0), k_start, Int32(0)), mKSparse_kdl
            )
        if cutlass.const_expr(self.kv_block_tma_4d):
            gK = cute.flat_divide(
                mK_cur,
                (
                    self.k_tile,
                    self.half_block_tokens,
                    self.kv_chunks_per_stage,
                    self.sparse_block_size // self.half_block_tokens,
                ),
            )
            kv_tma_modes = 4
        else:
            gK = cute.flat_divide(
                mK_cur,
                (
                    self.k_tile,
                    gather_block_token_tile,
                    self.kv_chunks_per_stage,
                ),
            )
            kv_tma_modes = 3
        tKsK, tKgK = cute.nvgpu.cpasync.tma_partition(
            tma_atom_K_sparse,
            block_in_cluster_coord_vmnk[1],
            kv_cta_layout,
            cute.group_modes(sK_sparse_load, 0, kv_tma_modes),
            cute.group_modes(gK, 0, kv_tma_modes),
        )
        if cutlass.const_expr(self.q_in_ring):
            # Ring stage 0 holds Q (armed and issued by warp 0).
            load_k_producer_state.advance()
        if cutlass.const_expr(self.paged_kv):
            # The first KV stage of this CTA's fresh ring is free by
            # construction: skip its empty-slot wait and only arm the stage.
            full_kv_stage = load_k_producer_state.index
            load_k_pipeline.sync_object_full.arrive(
                full_kv_stage, load_k_pipeline.producer_mask
            )
            full_kv_barrier = load_k_pipeline.sync_object_full.get_barrier(
                full_kv_stage
            )
            load_k_producer_state.advance()
        else:
            full_kv_stage, full_kv_barrier, load_k_producer_state = (
                self._acquire_kv_issue_stage(
                    load_k_pipeline,
                    load_k_producer_state,
                )
            )
        # Paged block IDs are register-resident per absolute plan step; flat
        # meta rows are split-local.
        if cutlass.const_expr(self.paged_kv):
            self._issue_paged_kv_stage(
                tma_atom_K_sparse,
                tKgK,
                tKsK,
                rStepBlocks,
                full_kv_stage,
                full_kv_barrier,
                kv_evict_first_rt,
                kv_half_mbar_ptr,
            )
            # Step-zero mask and step count for the softmax groups: off the
            # TopK -> first-TMA chain, published by the barrier arrive below
            # (every role warp reads them only after that barrier).
            self._build_paged_step0_mask(
                sSparseMaskMeta[Int32(0), None],
                local_valid,
                topk_len,
                n_total_steps,
                split_idx,
            )
            if lane_idx == Int32(0):
                sNBlockSteps[Int32(0)] = n_block_steps
            # Release the role warps held after the PDL wait.
            self.kv_issue_barrier.arrive()
        else:
            self._load_sparse_k_stage(
                tma_atom_K_sparse,
                tKgK,
                tKsK,
                sKvMetaTile,
                Int32(0),
                full_kv_stage,
                full_kv_barrier,
            )
        if cutlass.const_expr(self.multi_row):
            # Row one's TopK row is read while row zero's stages issue.
            rTopkRowAhead = cute.make_rmem_tensor((4,), Int32)
            (
                mr_n_rows_a,
                mr_sched_a,
                mTopkIndicesAhead,
                _,
                _,
            ) = multi_row_args
            mr_row_one, _ = self._mr_row(
                cutlass.max(cutlass.min(Int32(1), mr_n_rows_a - Int32(1)), Int32(0)),
                mr_sched_a,
            )
            cute.autovec_copy(
                cute.tiled_divide(
                    mTopkIndicesAhead[Int32(0), mr_row_one, None], (4,)
                )[None, lane_idx],
                rTopkRowAhead,
            )
        for step in cutlass.range(1, n_block_steps, 1, unroll=1):
            if cutlass.const_expr(self.paged_kv):
                if cutlass.const_expr(
                    (not self.split_kv and not self.multi_row)
                    or self.mr_sort_first_row
                ):
                    if step == Int32(2):
                        # Plan steps zero and one are in flight; order the
                        # remaining steps while they land.
                        self._sort_paged_history_blocks(rKvBlock, n_total_steps)
                if cutlass.const_expr(self.split2_sort_history):
                    if step == Int32(2):
                        # This rank's first two plan steps are in flight;
                        # order its remaining source steps step_begin + 1 ..
                        # step_begin + n_block_steps - 2.
                        self._sort_paged_history_blocks(
                            rKvBlock,
                            n_total_steps,
                            (step_begin + Int32(1))
                            * Int32(self.gather_blocks_per_tile),
                            (step_begin + n_block_steps - Int32(1))
                            * Int32(self.gather_blocks_per_tile),
                        )
                # Fresh ring stages issue back to back on every variant: the
                # gathers land in issue order, so holding the deeper stages
                # until the first one lands would only idle the gather.
                if cutlass.const_expr(self.rank_translate):
                    self._gather_rank_step_blocks(rKvBlock, step, rStepBlocks)
                else:
                    self._gather_paged_step_blocks(
                        rKvBlock, step_begin + step, n_total_steps, rStepBlocks
                    )
            if cutlass.const_expr(self.kv_burst_pace_cycles > 0):
                if step < Int32(self.kv_stage):
                    # Fresh-ring burst of the first row: stagger the deeper
                    # stages (see kv_burst_pace_cycles).
                    pace_t0 = _clock_lo()
                    while _clock_lo() - pace_t0 < Int32(self.kv_burst_pace_cycles):
                        pass
            full_kv_stage, full_kv_barrier, load_k_producer_state = (
                self._acquire_kv_issue_stage(
                    load_k_pipeline,
                    load_k_producer_state,
                )
            )
            if cutlass.const_expr(self.paged_kv):
                self._issue_paged_kv_stage(
                    tma_atom_K_sparse,
                    tKgK,
                    tKsK,
                    rStepBlocks,
                    full_kv_stage,
                    full_kv_barrier,
                    kv_evict_first_rt,
                    kv_half_mbar_ptr,
                )
            else:
                self._load_sparse_k_stage(
                    tma_atom_K_sparse,
                    tKgK,
                    tKsK,
                    sKvMetaTile,
                    step,
                    full_kv_stage,
                    full_kv_barrier,
                )
        if cutlass.const_expr(not self.paged_kv):
            topk_handle.release()
        if cutlass.const_expr(self.multi_row):
            # Later rows of this CTA: the TopK row and its page translation
            # (through global memory; the staged page-table row is dead) are
            # read while the ring still holds the previous row's stages, then
            # the row's Q and KV stages continue the same ring in order.
            (
                mr_n_rows,
                mr_sched,
                mTopkIndicesMr,
                sRingStorage,
                sQ_layout_mr,
            ) = multi_row_args
            mr_q_rows = Int32(mTopkIndicesMr.shape[1])
            for row_k in cutlass.range(1, mr_n_rows, 1, unroll=1):
                mr_row, topk_len_k = self._mr_row(row_k, mr_sched)
                rTopkRowK = cute.make_rmem_tensor((4,), Int32)
                for e in cutlass.range_constexpr(4):
                    rTopkRowK[e] = rTopkRowAhead[e]
                # The next row's TopK row is read one row ahead (the last
                # row re-reads its own), so the per-row chain keeps only the
                # dependent page-table round trip.
                mr_row_ahead, _ = self._mr_row(
                    cutlass.min(row_k + Int32(1), mr_n_rows - Int32(1)), mr_sched
                )
                cute.autovec_copy(
                    cute.tiled_divide(
                        mTopkIndicesMr[Int32(0), mr_row_ahead, None], (4,)
                    )[None, lane_idx],
                    rTopkRowAhead,
                )
                n_steps_k = self._get_n_block_steps(topk_len_k)
                rKvBlockK = self._translate_paged_kv16_lane(
                    rTopkRowK,
                    topk_len_k,
                    self._mr_row_request(row_k, mr_sched),
                    mPageTable,
                    sPageTable,
                    False,
                    dead_block,
                )
                q_stage, q_bar, load_k_producer_state = self._acquire_kv_issue_stage(
                    load_k_pipeline,
                    load_k_producer_state,
                )
                self._issue_q_ring_load(
                    mr_row,
                    thr_mma_qk,
                    tma_atom_Q,
                    mQ_qdl,
                    sRingStorage,
                    sQ_layout_mr,
                    q_stage,
                    q_bar,
                    mr_q_rows,
                )
                for step in cutlass.range(0, n_steps_k, 1, unroll=1):
                    self._gather_paged_step_blocks(
                        rKvBlockK, step, n_steps_k, rStepBlocks
                    )
                    full_kv_stage, full_kv_barrier, load_k_producer_state = (
                        self._acquire_kv_issue_stage(
                            load_k_pipeline,
                            load_k_producer_state,
                        )
                    )
                    self._issue_paged_kv_stage(
                        tma_atom_K_sparse,
                        tKgK,
                        tKsK,
                        rStepBlocks,
                        full_kv_stage,
                        full_kv_barrier,
                    )
        for _ in cutlass.range_constexpr(self.kv_stage):
            load_k_pipeline.sync_object_empty.wait(
                load_k_producer_state.index,
                load_k_producer_state.phase,
            )
            load_k_producer_state.advance()
        if cutlass.const_expr(not self.paged_kv):
            load_q_producer.tail()

    @cute.jit
    def correction_step(
        self,
        stage_par: Int32,
        stats_args: Tuple,
        o_args: Tuple,
        scale_softmax_log2: Float32,
    ) -> Tuple[pipeline.PipelineConsumer, pipeline.PipelineConsumer]:
        # Per-step correction: read this step's chain-max delta and rescale
        # the shared O only when the lazy chain actually moved (vote-guarded
        # — a no-op almost every step by construction).
        s_corr_consumer_s, tStS, tScS, sCorrDelta = stats_args
        mma_o_consumer, tOtO_staged, cO_staged = o_args
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * len(self.correction_warp_ids))

        stats_handle = s_corr_consumer_s.wait_and_advance()
        # The flat SMEM delta ring replaces the TMEM delta load and its
        # blocking wait with one shared read. The ring is generic-proxy
        # only: every producer thread's arrive (release) and this wait
        # (acquire) order the delta stores, so no proxy fence is needed.
        stat_delta = sCorrDelta[stage_par, stats_handle.index, thread_idx]
        stats_equal = stat_delta == Float32(0.0)
        # Lazy rebase makes delta == 0 the common case. Decide that
        # before issuing EX2; only a warp containing a real excursion
        # computes per-row scales.  Mixed warps still compute scale=1
        # for identity rows, leaving those rows unchanged.
        warp_all_equal = cute.arch.vote_ballot_sync(stats_equal) == Uint32(0xFFFFFFFF)
        scale = Float32(1.0)
        if not warp_all_equal:
            scale = cute.math.exp2(
                scale_softmax_log2 * stat_delta,
                fastmath=True,
            )
        stats_handle.release()
        # A single mma_corr stage enforces PV(i)-vs-rescale(i) ordering, which
        # keeps the online numerator update bit-exact.
        o_handle = mma_o_consumer.wait_and_advance()
        # Lazy rebase commonly leaves the maximum unchanged; exp2(0) == 1.0
        # exactly, and skipping the identity RMW is bit-exact.
        if not warp_all_equal:
            self.rescale_o_rmw(scale, thread_idx, tOtO_staged, cO_staged, self.epi_tile)
        o_handle.release()
        return mma_o_consumer, s_corr_consumer_s

    @cute.jit
    def cooperative_split4_reduce_full4(
        self,
        sPartialO: cute.Tensor,
        sPartialMax: cute.Tensor,
        mO: cute.Tensor,
        token_idx: Int32,
        split_idx: Int32,
        softmax_scale_log2: Float32,
    ) -> None:
        """Predicate-free preload/fold for the common four-live-split case."""
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = cute.arch.lane_idx()
        dsmem_stats_ld64 = cute.make_copy_atom(
            cute.nvgpu.CopyS2ROp(),
            Float32,
            num_bits_per_copy=64,
            shared_space=cute.nvgpu.SharedSpace.CLUSTER,
        )
        dsmem_o_ld64 = cute.make_copy_atom(
            cute.nvgpu.CopyS2ROp(),
            Float32,
            num_bits_per_copy=64,
            shared_space=cute.nvgpu.SharedSpace.CLUSTER,
        )
        dsmem_o_ld128 = cute.make_copy_atom(
            cute.nvgpu.CopyS2ROp(),
            Float32,
            num_bits_per_copy=128,
            shared_space=cute.nvgpu.SharedSpace.CLUSTER,
        )
        softmax_workers: cutlass.Constexpr[int] = len(self.softmax_warp_ids)
        if warp_idx < Int32(softmax_workers):
            cute.arch.setmaxregister_increase(self.num_regs_softmax)
            worker = split_idx * Int32(softmax_workers) + warp_idx
            for head_iter in cutlass.range_constexpr(4):
                head = worker + Int32(head_iter * 32)
                item_max = -Float32.inf
                item_sum = Float32(0.0)
                if lane_idx < Int32(4):
                    peer_stats = map_cluster_smem_ptr(sPartialMax.iterator, lane_idx)
                    gPeerStats = cute.make_tensor(
                        (peer_stats + head * Int32(2)).align(8),
                        cute.make_layout((2,)),
                    )
                    rPeerStats = cute.make_rmem_tensor((2,), Float32)
                    cute.copy(dsmem_stats_ld64, gPeerStats, rPeerStats)
                    item_max = rPeerStats[0]
                    item_sum = rPeerStats[1]

                col4 = lane_idx * Int32(4)
                col2 = Int32(128) + lane_idx * Int32(2)
                row_base = head * Int32(self.partial_o_pitch)
                rP4 = [cute.make_rmem_tensor((4,), Float32) for _ in range(4)]
                rP2 = [cute.make_rmem_tensor((2,), Float32) for _ in range(4)]
                for peer in cutlass.range_constexpr(4):
                    peer_o = map_cluster_smem_ptr(sPartialO.iterator, Int32(peer))
                    g4 = cute.make_tensor(
                        (peer_o + row_base + col4).align(16),
                        cute.make_layout((4,)),
                    )
                    g2 = cute.make_tensor(
                        (peer_o + row_base + col2).align(8),
                        cute.make_layout((2,)),
                    )
                    cute.copy(dsmem_o_ld128, g4, rP4[peer])
                    cute.copy(dsmem_o_ld64, g2, rP2[peer])

                final_max = cute.arch.warp_redux_sync(item_max, "fmax")
                item_scale = Float32(0.0)
                if item_sum > Float32(0.0):
                    item_scale = cute.math.exp2(
                        (item_max - final_max) * softmax_scale_log2,
                        fastmath=True,
                    )
                final_sum = cute.arch.warp_reduction_sum(
                    item_sum * item_scale,
                    threads_in_group=4,
                )
                final_sum = cute.arch.shuffle_sync(final_sum, offset=0)

                rAcc4 = cute.make_rmem_tensor((4,), Float32)
                rAcc2 = cute.make_rmem_tensor((2,), Float32)
                scale0 = cute.arch.shuffle_sync(item_scale, offset=0)
                rAcc4[0], rAcc4[1] = cute.arch.mul_packed_f32x2(
                    (rP4[0][0], rP4[0][1]), (scale0, scale0)
                )
                rAcc4[2], rAcc4[3] = cute.arch.mul_packed_f32x2(
                    (rP4[0][2], rP4[0][3]), (scale0, scale0)
                )
                rAcc2[0], rAcc2[1] = cute.arch.mul_packed_f32x2(
                    (rP2[0][0], rP2[0][1]), (scale0, scale0)
                )
                for peer in cutlass.range_constexpr(1, 4):
                    merge_scale = cute.arch.shuffle_sync(item_scale, offset=peer)
                    rAcc4[0], rAcc4[1] = cute.arch.fma_packed_f32x2(
                        (rP4[peer][0], rP4[peer][1]),
                        (merge_scale, merge_scale),
                        (rAcc4[0], rAcc4[1]),
                    )
                    rAcc4[2], rAcc4[3] = cute.arch.fma_packed_f32x2(
                        (rP4[peer][2], rP4[peer][3]),
                        (merge_scale, merge_scale),
                        (rAcc4[2], rAcc4[3]),
                    )
                    rAcc2[0], rAcc2[1] = cute.arch.fma_packed_f32x2(
                        (rP2[peer][0], rP2[peer][1]),
                        (merge_scale, merge_scale),
                        (rAcc2[0], rAcc2[1]),
                    )

                inv_sum = (
                    cute.arch.rcp_approx(final_sum)
                    if final_sum > Float32(0.0)
                    else Float32(0.0)
                )
                rOutF4 = cute.make_rmem_tensor((4,), Float32)
                rOutF2 = cute.make_rmem_tensor((2,), Float32)
                rOutF4[0], rOutF4[1] = cute.arch.mul_packed_f32x2(
                    (rAcc4[0], rAcc4[1]), (inv_sum, inv_sum)
                )
                rOutF4[2], rOutF4[3] = cute.arch.mul_packed_f32x2(
                    (rAcc4[2], rAcc4[3]), (inv_sum, inv_sum)
                )
                rOutF2[0], rOutF2[1] = cute.arch.mul_packed_f32x2(
                    (rAcc2[0], rAcc2[1]), (inv_sum, inv_sum)
                )
                rOutB4 = cute.make_rmem_tensor((4,), cutlass.BFloat16)
                rOutB2 = cute.make_rmem_tensor((2,), cutlass.BFloat16)
                rOutB4.store(rOutF4.load().to(cutlass.BFloat16))
                rOutB2.store(rOutF2.load().to(cutlass.BFloat16))
                o_base = (token_idx * Int32(self.qhead_per_kvhead) + head) * Int32(
                    self.head_dim_v
                )
                gO4 = cute.make_tensor(
                    (mO.iterator + o_base + col4).align(8),
                    cute.make_layout((4,)),
                )
                gO2 = cute.make_tensor(
                    (mO.iterator + o_base + col2).align(4),
                    cute.make_layout((2,)),
                )
                cute.autovec_copy(rOutB4, gO4)
                cute.autovec_copy(rOutB2, gO2)

    @cute.jit
    def cooperative_split4_reduce(
        self,
        sPartialO: cute.Tensor,
        sPartialMax: cute.Tensor,
        sPartialSum: cute.Tensor,
        mO: cute.Tensor,
        token_idx: Int32,
        split_idx: Int32,
        active_splits: Int32,
        softmax_scale_log2: Float32,
    ) -> None:
        """Preload and merge split-4 peer rows on the softmax warpgroups."""
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = cute.arch.lane_idx()
        dsmem_stats_ld64 = cute.make_copy_atom(
            cute.nvgpu.CopyS2ROp(),
            Float32,
            num_bits_per_copy=64,
            shared_space=cute.nvgpu.SharedSpace.CLUSTER,
        )
        dsmem_o_ld64 = cute.make_copy_atom(
            cute.nvgpu.CopyS2ROp(),
            Float32,
            num_bits_per_copy=64,
            shared_space=cute.nvgpu.SharedSpace.CLUSTER,
        )
        dsmem_o_ld128 = cute.make_copy_atom(
            cute.nvgpu.CopyS2ROp(),
            Float32,
            num_bits_per_copy=128,
            shared_space=cute.nvgpu.SharedSpace.CLUSTER,
        )
        softmax_workers: cutlass.Constexpr[int] = len(self.softmax_warp_ids)
        if warp_idx < Int32(softmax_workers):
            cute.arch.setmaxregister_increase(self.num_regs_softmax)
            worker = split_idx * Int32(softmax_workers) + warp_idx
            worker_count = active_splits * Int32(softmax_workers)
            head = worker
            while head < Int32(self.qhead_per_kvhead):
                item_max = -Float32.inf
                item_sum = Float32(0.0)
                if lane_idx < active_splits:
                    peer_stats = map_cluster_smem_ptr(sPartialMax.iterator, lane_idx)
                    gPeerStats = cute.make_tensor(
                        (peer_stats + head * Int32(2)).align(8),
                        cute.make_layout((2,)),
                    )
                    rPeerStats = cute.make_rmem_tensor((2,), Float32)
                    cute.copy(dsmem_stats_ld64, gPeerStats, rPeerStats)
                    item_max = rPeerStats[0]
                    item_sum = rPeerStats[1]

                col4 = lane_idx * Int32(4)
                col2 = Int32(128) + lane_idx * Int32(2)
                row_base = head * Int32(self.partial_o_pitch)
                rP4 = [
                    cute.make_rmem_tensor((4,), Float32) for _ in range(self.max_splits)
                ]
                rP2 = [
                    cute.make_rmem_tensor((2,), Float32) for _ in range(self.max_splits)
                ]
                for peer in cutlass.range_constexpr(self.max_splits):
                    if Int32(peer) < active_splits:
                        peer_o = map_cluster_smem_ptr(
                            sPartialO.iterator, Int32(peer)
                        )
                        g4 = cute.make_tensor(
                            (peer_o + row_base + col4).align(16),
                            cute.make_layout((4,)),
                        )
                        g2 = cute.make_tensor(
                            (peer_o + row_base + col2).align(8),
                            cute.make_layout((2,)),
                        )
                        cute.copy(dsmem_o_ld128, g4, rP4[peer])
                        cute.copy(dsmem_o_ld64, g2, rP2[peer])

                final_max = cute.arch.warp_redux_sync(item_max, "fmax")
                item_scale = Float32(0.0)
                if item_sum > Float32(0.0):
                    item_scale = cute.math.exp2(
                        (item_max - final_max) * softmax_scale_log2,
                        fastmath=True,
                    )
                final_sum = cute.arch.warp_reduction_sum(
                    item_sum * item_scale,
                    threads_in_group=self.max_splits,
                )
                final_sum = cute.arch.shuffle_sync(final_sum, offset=0)

                rAcc4 = cute.make_rmem_tensor((4,), Float32)
                rAcc2 = cute.make_rmem_tensor((2,), Float32)
                scale0 = cute.arch.shuffle_sync(item_scale, offset=0)
                rAcc4[0], rAcc4[1] = cute.arch.mul_packed_f32x2(
                    (rP4[0][0], rP4[0][1]), (scale0, scale0)
                )
                rAcc4[2], rAcc4[3] = cute.arch.mul_packed_f32x2(
                    (rP4[0][2], rP4[0][3]), (scale0, scale0)
                )
                rAcc2[0], rAcc2[1] = cute.arch.mul_packed_f32x2(
                    (rP2[0][0], rP2[0][1]), (scale0, scale0)
                )
                for peer in cutlass.range_constexpr(1, self.max_splits):
                    if Int32(peer) < active_splits:
                        merge_scale = cute.arch.shuffle_sync(item_scale, offset=peer)
                        rAcc4[0], rAcc4[1] = cute.arch.fma_packed_f32x2(
                            (rP4[peer][0], rP4[peer][1]),
                            (merge_scale, merge_scale),
                            (rAcc4[0], rAcc4[1]),
                        )
                        rAcc4[2], rAcc4[3] = cute.arch.fma_packed_f32x2(
                            (rP4[peer][2], rP4[peer][3]),
                            (merge_scale, merge_scale),
                            (rAcc4[2], rAcc4[3]),
                        )
                        rAcc2[0], rAcc2[1] = cute.arch.fma_packed_f32x2(
                            (rP2[peer][0], rP2[peer][1]),
                            (merge_scale, merge_scale),
                            (rAcc2[0], rAcc2[1]),
                        )

                inv_sum = (
                    cute.arch.rcp_approx(final_sum)
                    if final_sum > Float32(0.0)
                    else Float32(0.0)
                )
                rOutF4 = cute.make_rmem_tensor((4,), Float32)
                rOutF2 = cute.make_rmem_tensor((2,), Float32)
                rOutF4[0], rOutF4[1] = cute.arch.mul_packed_f32x2(
                    (rAcc4[0], rAcc4[1]), (inv_sum, inv_sum)
                )
                rOutF4[2], rOutF4[3] = cute.arch.mul_packed_f32x2(
                    (rAcc4[2], rAcc4[3]), (inv_sum, inv_sum)
                )
                rOutF2[0], rOutF2[1] = cute.arch.mul_packed_f32x2(
                    (rAcc2[0], rAcc2[1]), (inv_sum, inv_sum)
                )
                rOutB4 = cute.make_rmem_tensor((4,), cutlass.BFloat16)
                rOutB2 = cute.make_rmem_tensor((2,), cutlass.BFloat16)
                rOutB4.store(rOutF4.load().to(cutlass.BFloat16))
                rOutB2.store(rOutF2.load().to(cutlass.BFloat16))
                o_base = (token_idx * Int32(self.qhead_per_kvhead) + head) * Int32(
                    self.head_dim_v
                )
                gO4 = cute.make_tensor(
                    (mO.iterator + o_base + col4).align(8),
                    cute.make_layout((4,)),
                )
                gO2 = cute.make_tensor(
                    (mO.iterator + o_base + col2).align(4),
                    cute.make_layout((2,)),
                )
                cute.autovec_copy(rOutB4, gO4)
                cute.autovec_copy(rOutB2, gO2)
                head += worker_count

    @cute.jit
    def _strided_owned_head(
        self, owner: Int32, head_group: Int32, owned: Int32
    ) -> Int32:
        """Head (TMEM row) of owner rank ``owner``'s owned index under strided groups."""
        quadrant = owner
        lane = owned
        if cutlass.const_expr(self.owners_per_quadrant > 1):
            quadrant = owner % Int32(4)
            lane = (owner // Int32(4)) * Int32(self.push_owner_heads) + owned
        if cutlass.const_expr(self.quadrants_per_owner > 1):
            quadrant = owner * Int32(self.quadrants_per_owner) + owned // Int32(
                self.group_lanes
            )
            lane = owned % Int32(self.group_lanes)
        return quadrant * Int32(32) + head_group * Int32(self.group_lanes) + lane

    @cute.jit
    def _group_push_reduce(
        self,
        sRecvF,
        sPartialF,
        mO: cute.Tensor,
        token_idx: Int32,
        split_idx: Int32,
        active_splits: Int32,
        softmax_scale_log2: Float32,
        head_group: Int32,
        merge_recv_mbar_ptr=None,
    ) -> None:
        """Merge this rank's owned head slice from its local receive buffer.

        Source s < active_splits pushed its rows to slot [s][head]. The fold is
        the pull merge's: lane s holds source s's (max, sum), the FP32 numerators
        are accumulated in fixed source order 0..active_splits-1, and the sum is
        normalized once before the single BF16 rounding.
        """
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = cute.arch.lane_idx()
        max_peers: cutlass.Constexpr[int] = self.max_splits
        softmax_workers: cutlass.Constexpr[int] = self.push_merge_warps
        owner_heads: cutlass.Constexpr[int] = self.push_owner_heads
        heads_per_warp: cutlass.Constexpr[int] = owner_heads // softmax_workers
        group_heads: cutlass.Constexpr[int] = self.qhead_per_kvhead // self.head_groups
        pitch: cutlass.Constexpr[int] = self.partial_o_pitch
        if warp_idx < Int32(softmax_workers):
            cute.arch.setmaxregister_increase(self.num_regs_softmax)
            if cutlass.const_expr(self.async_push_merge):
                # Every active source other than this rank pushes owner_heads
                # (numerator row, statistics pair) items to this owner.
                remote_sources = active_splits
                if split_idx < active_splits:
                    remote_sources = active_splits - Int32(1)
                if warp_idx == Int32(0):
                    if lane_idx == Int32(0):
                        _mbarrier_arrive_expect_tx_local(
                            Int32(merge_recv_mbar_ptr.toint()),
                            remote_sources
                            * Int32(
                                owner_heads
                                * (
                                    (self.head_dim_v + 2)
                                    if self.push_rounds
                                    else (self.partial_o_pitch + 2)
                                )
                                * (Float32.width // 8)
                            ),
                        )
                _mbarrier_wait_acquire_cluster(
                    Int32(merge_recv_mbar_ptr.toint()), Int32(0)
                )
            last_peer = active_splits - Int32(1)
            stats_peer = cutlass.min(lane_idx, last_peer)
            sRecvStats = sRecvF + Int32(self.push_recv_o_floats)
            col4 = lane_idx * Int32(4)
            col2 = Int32(128) + lane_idx * Int32(2)
            rStats = cute.make_rmem_tensor((2, heads_per_warp), Float32)
            rLd4 = cute.make_rmem_tensor((4, max_peers, heads_per_warp), Float32)
            rLd2 = cute.make_rmem_tensor((2, max_peers, heads_per_warp), Float32)
            for hw in cutlass.range_constexpr(heads_per_warp):
                owned = warp_idx + Int32(hw * softmax_workers)
                cute.autovec_copy(
                    cute.make_tensor(
                        (
                            sRecvStats
                            + (stats_peer * Int32(owner_heads) + owned) * Int32(2)
                        ).align(8),
                        cute.make_layout((2,)),
                    ),
                    rStats[None, hw],
                )
                # This rank's own rows were never pushed: they stay at their
                # head row of the staging allocation (same pitch).
                own_head_row = (
                    head_group * Int32(group_heads)
                    + split_idx * Int32(owner_heads)
                    + owned
                )
                if cutlass.const_expr(self.strided_groups):
                    own_head_row = self._strided_owned_head(split_idx, head_group, owned)
                own_row_addr = sPartialF.toint() + Int64(
                    own_head_row * Int32(pitch)
                ) * Int64(Float32.width // 8)
                for merge_item in cutlass.range_constexpr(max_peers):
                    load_peer = cutlass.min(Int32(merge_item), last_peer)
                    if cutlass.const_expr(self.push_skip_self):
                        recv_row_addr = sRecvF.toint() + Int64(
                            owned * Int32(pitch)
                        ) * Int64(Float32.width // 8)
                        row_addr = (
                            own_row_addr if load_peer == split_idx else recv_row_addr
                        )
                        row_ptr = cute.make_ptr(
                            Float32,
                            row_addr,
                            mem_space=sRecvF.memspace,
                            assumed_align=16,
                        )
                    elif cutlass.const_expr(self.merge_own_in_place):
                        recv_row_addr = sRecvF.toint() + Int64(
                            (load_peer * Int32(owner_heads) + owned) * Int32(pitch)
                        ) * Int64(Float32.width // 8)
                        row_addr = (
                            own_row_addr if load_peer == split_idx else recv_row_addr
                        )
                        row_ptr = cute.make_ptr(
                            Float32,
                            row_addr,
                            mem_space=sRecvF.memspace,
                            assumed_align=16,
                        )
                    else:
                        row_ptr = sRecvF + (
                            load_peer * Int32(owner_heads) + owned
                        ) * Int32(pitch)
                    cute.autovec_copy(
                        cute.make_tensor(
                            (row_ptr + col4).align(16), cute.make_layout((4,))
                        ),
                        rLd4[None, merge_item, hw],
                    )
                    cute.autovec_copy(
                        cute.make_tensor(
                            (row_ptr + col2).align(8), cute.make_layout((2,))
                        ),
                        rLd2[None, merge_item, hw],
                    )
            for hw in cutlass.range_constexpr(heads_per_warp):
                head = (
                    head_group * Int32(group_heads)
                    + split_idx * Int32(owner_heads)
                    + warp_idx
                    + Int32(hw * softmax_workers)
                )
                if cutlass.const_expr(self.strided_groups):
                    head = self._strided_owned_head(
                        split_idx, head_group, warp_idx + Int32(hw * softmax_workers)
                    )
                item_max = -Float32.inf
                item_sum = Float32(0.0)
                if lane_idx < active_splits:
                    item_max = rStats[0, hw]
                    item_sum = rStats[1, hw]
                final_max = cute.arch.warp_redux_sync(item_max, "fmax")
                item_scale = Float32(0.0)
                if item_sum > Float32(0.0):
                    item_scale = cute.math.exp2(
                        (item_max - final_max) * softmax_scale_log2,
                        fastmath=True,
                    )
                # Only lanes [0, splits) carry sources; the narrow
                # butterfly plus lane-0 broadcast adds them in the same
                # order as the full-warp one (other lanes add exact zeros).
                final_sum = cute.arch.warp_reduction_sum(
                    item_sum * item_scale,
                    threads_in_group=self.max_splits,
                )
                final_sum = cute.arch.shuffle_sync(final_sum, offset=0)
                rAcc4 = cute.make_rmem_tensor((4,), Float32)
                rAcc2 = cute.make_rmem_tensor((2,), Float32)
                rAcc4.fill(Float32(0.0))
                rAcc2.fill(Float32(0.0))
                for merge_item in cutlass.range_constexpr(max_peers):
                    merge_scale = cute.arch.shuffle_sync(item_scale, offset=merge_item)
                    if Int32(merge_item) < active_splits:
                        rAcc4[0], rAcc4[1] = cute.arch.fma_packed_f32x2(
                            (rLd4[0, merge_item, hw], rLd4[1, merge_item, hw]),
                            (merge_scale, merge_scale),
                            (rAcc4[0], rAcc4[1]),
                        )
                        rAcc4[2], rAcc4[3] = cute.arch.fma_packed_f32x2(
                            (rLd4[2, merge_item, hw], rLd4[3, merge_item, hw]),
                            (merge_scale, merge_scale),
                            (rAcc4[2], rAcc4[3]),
                        )
                        rAcc2[0], rAcc2[1] = cute.arch.fma_packed_f32x2(
                            (rLd2[0, merge_item, hw], rLd2[1, merge_item, hw]),
                            (merge_scale, merge_scale),
                            (rAcc2[0], rAcc2[1]),
                        )
                inv_sum = (
                    cute.arch.rcp_approx(final_sum)
                    if final_sum > Float32(0.0)
                    else Float32(0.0)
                )
                rOutF4 = cute.make_rmem_tensor((4,), Float32)
                rOutF2 = cute.make_rmem_tensor((2,), Float32)
                rOutF4[0], rOutF4[1] = cute.arch.mul_packed_f32x2(
                    (rAcc4[0], rAcc4[1]), (inv_sum, inv_sum)
                )
                rOutF4[2], rOutF4[3] = cute.arch.mul_packed_f32x2(
                    (rAcc4[2], rAcc4[3]), (inv_sum, inv_sum)
                )
                rOutF2[0], rOutF2[1] = cute.arch.mul_packed_f32x2(
                    (rAcc2[0], rAcc2[1]), (inv_sum, inv_sum)
                )
                rOutB4 = cute.make_rmem_tensor((4,), cutlass.BFloat16)
                rOutB2 = cute.make_rmem_tensor((2,), cutlass.BFloat16)
                rOutB4.store(rOutF4.load().to(cutlass.BFloat16))
                rOutB2.store(rOutF2.load().to(cutlass.BFloat16))
                o_base = (token_idx * Int32(self.qhead_per_kvhead) + head) * Int32(
                    self.head_dim_v
                )
                gO4 = cute.make_tensor(
                    (mO.iterator + o_base + col4).align(8),
                    cute.make_layout((4,)),
                )
                gO2 = cute.make_tensor(
                    (mO.iterator + o_base + col2).align(4),
                    cute.make_layout((2,)),
                )
                cute.autovec_copy(rOutB4, gO4)
                cute.autovec_copy(rOutB2, gO2)

    @cute.jit
    def _group_push_reduce_progressive(
        self,
        sRecvF,
        sPartialF,
        mO: cute.Tensor,
        token_idx: Int32,
        split_idx: Int32,
        active_splits: Int32,
        softmax_scale_log2: Float32,
        head_group: Int32,
        merge_recv_mbar_ptr,
    ) -> None:
        """_group_push_reduce in two gate rounds: gate A carries every
        source's (max, sum) pair and columns 0-127 of its rows, gate B columns
        128-191. Columns 0-127 are normalized and stored once gate A
        completed; columns 128-191 follow gate B. The statistics fold, the
        fixed source order 0..active_splits-1 of every column's FP32 FMAs, the
        single normalization and the BF16 rounding are _group_push_reduce's."""
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = cute.arch.lane_idx()
        max_peers: cutlass.Constexpr[int] = self.max_splits
        owner_heads: cutlass.Constexpr[int] = self.push_owner_heads
        pitch: cutlass.Constexpr[int] = self.partial_o_pitch
        cols_a: cutlass.Constexpr[int] = 128
        cols_b: cutlass.Constexpr[int] = self.head_dim_v - cols_a
        if warp_idx < Int32(self.push_merge_warps):
            cute.arch.setmaxregister_increase(self.num_regs_softmax)
            remote_sources = active_splits
            if split_idx < active_splits:
                remote_sources = active_splits - Int32(1)
            gate_a = Int32(merge_recv_mbar_ptr.toint())
            gate_b = Int32((merge_recv_mbar_ptr + 1).toint())
            gate_s = Int32((merge_recv_mbar_ptr + 2).toint())
            if warp_idx == Int32(0):
                if lane_idx == Int32(0):
                    _mbarrier_arrive_expect_tx_local(
                        gate_s,
                        remote_sources
                        * Int32(owner_heads * 2 * (Float32.width // 8)),
                    )
                    _mbarrier_arrive_expect_tx_local(
                        gate_a,
                        remote_sources
                        * Int32(owner_heads * cols_a * (Float32.width // 8)),
                    )
                    _mbarrier_arrive_expect_tx_local(
                        gate_b,
                        remote_sources
                        * Int32(owner_heads * cols_b * (Float32.width // 8)),
                    )
            owned = warp_idx
            last_peer = active_splits - Int32(1)
            stats_peer = cutlass.min(lane_idx, last_peer)
            sRecvStats = sRecvF + Int32(self.push_recv_o_floats)
            col4 = lane_idx * Int32(4)
            col2 = Int32(cols_a) + lane_idx * Int32(2)
            _mbarrier_wait_acquire_cluster(gate_s, Int32(0))
            rStats = cute.make_rmem_tensor((2,), Float32)
            cute.autovec_copy(
                cute.make_tensor(
                    (
                        sRecvStats
                        + (stats_peer * Int32(owner_heads) + owned) * Int32(2)
                    ).align(8),
                    cute.make_layout((2,)),
                ),
                rStats,
            )
            head = self._strided_owned_head(split_idx, head_group, owned)
            item_max = -Float32.inf
            item_sum = Float32(0.0)
            if lane_idx < active_splits:
                item_max = rStats[0]
                item_sum = rStats[1]
            final_max = cute.arch.warp_redux_sync(item_max, "fmax")
            item_scale = Float32(0.0)
            if item_sum > Float32(0.0):
                item_scale = cute.math.exp2(
                    (item_max - final_max) * softmax_scale_log2,
                    fastmath=True,
                )
            # Only lanes [0, splits) carry sources; the narrow butterfly plus
            # the broadcast from the first thread adds them in the same order
            # as the full-warp one (other threads add exact zeros).
            final_sum = cute.arch.warp_reduction_sum(
                item_sum * item_scale,
                threads_in_group=self.max_splits,
            )
            final_sum = cute.arch.shuffle_sync(final_sum, offset=0)
            rScale = cute.make_rmem_tensor((max_peers,), Float32)
            for merge_item in cutlass.range_constexpr(max_peers):
                rScale[merge_item] = cute.arch.shuffle_sync(
                    item_scale, offset=merge_item
                )
            inv_sum = (
                cute.arch.rcp_approx(final_sum)
                if final_sum > Float32(0.0)
                else Float32(0.0)
            )
            _mbarrier_wait_acquire_cluster(gate_a, Int32(0))
            rLd4 = cute.make_rmem_tensor((4, max_peers), Float32)
            for merge_item in cutlass.range_constexpr(max_peers):
                load_peer = cutlass.min(Int32(merge_item), last_peer)
                row_ptr = sRecvF + (load_peer * Int32(owner_heads) + owned) * Int32(
                    pitch
                )
                cute.autovec_copy(
                    cute.make_tensor((row_ptr + col4).align(16), cute.make_layout((4,))),
                    rLd4[None, merge_item],
                )
            rAcc4 = cute.make_rmem_tensor((4,), Float32)
            rAcc4.fill(Float32(0.0))
            for merge_item in cutlass.range_constexpr(max_peers):
                merge_scale = rScale[merge_item]
                if Int32(merge_item) < active_splits:
                    rAcc4[0], rAcc4[1] = cute.arch.fma_packed_f32x2(
                        (rLd4[0, merge_item], rLd4[1, merge_item]),
                        (merge_scale, merge_scale),
                        (rAcc4[0], rAcc4[1]),
                    )
                    rAcc4[2], rAcc4[3] = cute.arch.fma_packed_f32x2(
                        (rLd4[2, merge_item], rLd4[3, merge_item]),
                        (merge_scale, merge_scale),
                        (rAcc4[2], rAcc4[3]),
                    )
            rOutF4 = cute.make_rmem_tensor((4,), Float32)
            rOutF4[0], rOutF4[1] = cute.arch.mul_packed_f32x2(
                (rAcc4[0], rAcc4[1]), (inv_sum, inv_sum)
            )
            rOutF4[2], rOutF4[3] = cute.arch.mul_packed_f32x2(
                (rAcc4[2], rAcc4[3]), (inv_sum, inv_sum)
            )
            rOutB4 = cute.make_rmem_tensor((4,), cutlass.BFloat16)
            rOutB4.store(rOutF4.load().to(cutlass.BFloat16))
            o_base = (token_idx * Int32(self.qhead_per_kvhead) + head) * Int32(
                self.head_dim_v
            )
            gO4 = cute.make_tensor(
                (mO.iterator + o_base + col4).align(8),
                cute.make_layout((4,)),
            )
            cute.autovec_copy(rOutB4, gO4)
            _mbarrier_wait_acquire_cluster(gate_b, Int32(0))
            rLd2 = cute.make_rmem_tensor((2, max_peers), Float32)
            for merge_item in cutlass.range_constexpr(max_peers):
                load_peer = cutlass.min(Int32(merge_item), last_peer)
                row_ptr = sRecvF + (load_peer * Int32(owner_heads) + owned) * Int32(
                    pitch
                )
                cute.autovec_copy(
                    cute.make_tensor((row_ptr + col2).align(8), cute.make_layout((2,))),
                    rLd2[None, merge_item],
                )
            rAcc2 = cute.make_rmem_tensor((2,), Float32)
            rAcc2.fill(Float32(0.0))
            for merge_item in cutlass.range_constexpr(max_peers):
                if Int32(merge_item) < active_splits:
                    rAcc2[0], rAcc2[1] = cute.arch.fma_packed_f32x2(
                        (rLd2[0, merge_item], rLd2[1, merge_item]),
                        (rScale[merge_item], rScale[merge_item]),
                        (rAcc2[0], rAcc2[1]),
                    )
            rOutF2 = cute.make_rmem_tensor((2,), Float32)
            rOutF2[0], rOutF2[1] = cute.arch.mul_packed_f32x2(
                (rAcc2[0], rAcc2[1]), (inv_sum, inv_sum)
            )
            rOutB2 = cute.make_rmem_tensor((2,), cutlass.BFloat16)
            rOutB2.store(rOutF2.load().to(cutlass.BFloat16))
            gO2 = cute.make_tensor(
                (mO.iterator + o_base + col2).align(4),
                cute.make_layout((2,)),
            )
            cute.autovec_copy(rOutB2, gO2)

    @cute.jit
    def _push_rows_round(
        self,
        sPartialO,
        sRecvF,
        merge_recv_mbar_ptr,
        warp_q: Int32,
        push_split: Int32,
        push_group: Int32,
        col0: cutlass.Constexpr[int],
        ncols: cutlass.Constexpr[int],
    ) -> None:
        """Push columns [col0, col0 + ncols) of this correction warp's staged
        group rows (quadrant warp_q) into their owners' receive rows: row r
        of the warp's group lanes goes to owner warp_q + 4 (r / owner_heads),
        slot row r % owner_heads of this source. Each iteration covers whole
        rows (one owner per iteration); its staged loads issue back to back
        before the pushes."""
        lane = cute.arch.lane_idx()
        pitch: cutlass.Constexpr[int] = self.partial_o_pitch
        owner_heads: cutlass.Constexpr[int] = self.push_owner_heads
        rows: cutlass.Constexpr[int] = self.group_lanes
        vecs_per_row: cutlass.Constexpr[int] = ncols // 4
        lanes_per_row_log2: cutlass.Constexpr[int] = vecs_per_row.bit_length() - 1
        iters: cutlass.Constexpr[int] = rows * vecs_per_row // self.threads_per_warp
        row_base = warp_q * Int32(32) + push_group * Int32(self.group_lanes)
        batch: cutlass.Constexpr[int] = 8
        for b0 in cutlass.range_constexpr(0, iters, batch):
            bn: cutlass.Constexpr[int] = min(batch, iters - b0)
            rVecs = []
            for bi in cutlass.range_constexpr(bn):
                v = Int32((b0 + bi) * self.threads_per_warp) + lane
                r = v >> Int32(lanes_per_row_log2)
                cv = v & Int32(vecs_per_row - 1)
                rVec = cute.make_rmem_tensor((4,), Float32)
                cute.autovec_copy(
                    cute.make_tensor(
                        (
                            sPartialO.iterator
                            + (row_base + r) * Int32(pitch)
                            + Int32(col0)
                            + cv * Int32(4)
                        ).align(16),
                        cute.make_layout((4,)),
                    ),
                    rVec,
                )
                rVecs.append(rVec)
            for bi in cutlass.range_constexpr(bn):
                self._push_row_vec(
                    sRecvF,
                    merge_recv_mbar_ptr,
                    warp_q,
                    push_split,
                    Int32((b0 + bi) * self.threads_per_warp) + lane,
                    lanes_per_row_log2,
                    vecs_per_row,
                    col0,
                    rVecs[bi],
                )

    @cute.jit
    def _push_row_vec(
        self,
        sRecvF,
        merge_recv_mbar_ptr,
        warp_q: Int32,
        push_split: Int32,
        v: Int32,
        lanes_per_row_log2: cutlass.Constexpr[int],
        vecs_per_row: cutlass.Constexpr[int],
        col0: cutlass.Constexpr[int],
        rVec,
    ) -> None:
        """Push staged vector v (row v / vecs_per_row, column vector
        v % vecs_per_row of the round) of _push_rows_round to its owner."""
        pitch: cutlass.Constexpr[int] = self.partial_o_pitch
        owner_heads: cutlass.Constexpr[int] = self.push_owner_heads
        r = v >> Int32(lanes_per_row_log2)
        cv = v & Int32(vecs_per_row - 1)
        owner = warp_q + Int32(4) * (r // Int32(owner_heads))
        slot_row = push_split * Int32(owner_heads) + r % Int32(owner_heads)
        dst_off = slot_row * Int32(pitch) + Int32(col0) + cv * Int32(4)
        if owner != push_split:
            _st_async_f32(
                Int32((map_cluster_smem_ptr(sRecvF, owner) + dst_off).toint()),
                Int32(map_cluster_smem_ptr(merge_recv_mbar_ptr, owner).toint()),
                [rVec[0], rVec[1], rVec[2], rVec[3]],
            )
        else:
            if cutlass.const_expr(not self.merge_own_in_place):
                # Own rows: CTA-local, published by this thread's
                # receive-gate arrive.
                cute.autovec_copy(
                    rVec,
                    cute.make_tensor(
                        (sRecvF + dst_off).align(16), cute.make_layout((4,))
                    ),
                )

    @cute.jit
    def partial_epilog(
        self,
        sum_args: Tuple,
        o_args: Tuple,
        partial_args: Tuple,
        push_args: Optional[Tuple] = None,
    ) -> Tuple[pipeline.PipelineConsumer, pipeline.PipelineConsumer]:
        scale_softmax_log2, sum_consumer, sFinalStats = sum_args
        mma_o_consumer, tOtO_staged, tiled_mma_pv = o_args
        (
            sPartialO,
            sPartialMax,
            sPartialSum,
        ) = partial_args
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * len(self.correction_warp_ids))
        sum_handle = sum_consumer.wait_and_advance()
        cute.arch.fence_view_async_shared()
        m0 = sFinalStats[0, thread_idx, 0]
        s0 = sFinalStats[0, thread_idx, 1]
        m1 = sFinalStats[1, thread_idx, 0]
        s1 = sFinalStats[1, thread_idx, 1]
        sum_handle.release()
        row_max = cute.arch.fmax(m0, m1)
        w0 = cute.math.exp2(scale_softmax_log2 * (m0 - row_max), fastmath=True)
        w1 = cute.math.exp2(scale_softmax_log2 * (m1 - row_max), fastmath=True)
        total = w0 * s0 + w1 * s1
        total = total if total == total else Float32(0.0)

        if cutlass.const_expr(not self.progressive_merge):
            o_handle = mma_o_consumer.wait_and_advance()
        corr_tile_size: cutlass.Constexpr[int] = self.partial_epilog_tmem_cols
        half_corr_tiles: cutlass.Constexpr[int] = self.mma_tiler_pv[1] // corr_tile_size
        epi_subtile = (self.o_tma_tile[0], corr_tile_size)
        thr_mma_pv = tiled_mma_pv.get_slice(0)
        cO_full = cute.make_identity_tensor(self.o_full_tile)
        tOcO_full = thr_mma_pv.partition_C(cO_full)
        tOcO_epi = cute.logical_divide(tOcO_full, cute.make_layout(epi_subtile))
        tmem_copy_atom = sm100_utils.get_tmem_load_op(
            self.mma_tiler_pv,
            self.o_layout,
            self.o_dtype,
            self.pv_acc_dtype,
            epi_subtile,
            use_2cta_instrs=False,
        )
        tOtO_first = tOtO_staged[(None, None), 0, 0, 0]
        tOtO_first_epi = cute.logical_divide(tOtO_first, cute.make_layout(epi_subtile))
        tiled_tmem_load = tcgen05.make_tmem_copy(
            tmem_copy_atom, tOtO_first_epi[(None, None), 0]
        )
        thr_tmem_load = tiled_tmem_load.get_slice(thread_idx)
        tOcO = thr_tmem_load.partition_D(tOcO_epi[(None, None), None])
        row_idx = tOcO[None, 0, 0, 0][0][0]
        sPartialRow = sPartialO[row_idx, None]
        sPartialRowVec = cute.tiled_divide(sPartialRow, (corr_tile_size,))
        chunks_per_panel: cutlass.Constexpr[int] = self.o_tma_tile[1] // corr_tile_size
        panel_count: cutlass.Constexpr[int] = self.head_dim_v // self.o_tma_tile[1]
        if cutlass.const_expr(self.progressive_merge):
            # The (max, sum) pairs depend only on the final softmax
            # statistics, so they travel on gate A before this thread waits
            # for the last PV train: each owned row's thread pushes its pair
            # to the row's owner slot (own slot: a CTA-local store, published
            # by this thread's gate-A arrive after the round-A staging). The
            # values, slots and gate accounting are unchanged.
            (
                sRecvF_pre,
                push_split_pre,
                push_group_pre,
                merge_recv_mbar_pre,
                _,
                _,
                direct_active_pre,
            ) = push_args
            do_push_pre = Int32(1) if direct_active_pre > Int32(1) else Int32(0)
            warp_q_pre = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % Int32(4)
            row_owned_pre = (Int32(row_idx) % Int32(32)) // Int32(
                self.group_lanes
            ) == push_group_pre
            if row_owned_pre and do_push_pre != Int32(0):
                pre_owner = warp_q_pre + Int32(4) * (
                    (Int32(row_idx) % Int32(self.group_lanes))
                    // Int32(self.push_owner_heads)
                )
                pre_slot = push_split_pre * Int32(self.push_owner_heads) + (
                    Int32(row_idx) % Int32(self.push_owner_heads)
                )
                rStatsPre = cute.make_rmem_tensor((2,), Float32)
                rStatsPre[0] = row_max
                rStatsPre[1] = total
                gStatsPre = cute.make_tensor(
                    (
                        map_cluster_smem_ptr(sRecvF_pre, pre_owner)
                        + Int32(self.push_recv_o_floats)
                        + pre_slot * Int32(2)
                    ).align(8),
                    cute.make_layout((2,)),
                )
                if pre_owner != push_split_pre:
                    _st_async_f32(
                        Int32(gStatsPre.iterator.toint()),
                        Int32(
                            map_cluster_smem_ptr(
                                merge_recv_mbar_pre + 2, pre_owner
                            ).toint()
                        ),
                        [rStatsPre[0], rStatsPre[1]],
                    )
                else:
                    cute.copy(
                        cute.make_copy_atom(
                            cute.nvgpu.CopyR2SOp(),
                            Float32,
                            num_bits_per_copy=64,
                            shared_space=cute.nvgpu.SharedSpace.CLUSTER,
                        ),
                        rStatsPre,
                        gStatsPre,
                    )
            # Gate S: this thread's own-slot statistics store (if any) is
            # published by its arrival; peers' pairs complete their bytes.
            cute.arch.mbarrier_arrive(merge_recv_mbar_pre + 2)
            o_handle = mma_o_consumer.wait_and_advance()
        if cutlass.const_expr(self.group_push_merge):
            # Only the warps whose 32 TMEM lanes hold this cluster's head group
            # drain O, staging their rows in the dead KV allocation and pushing
            # their (max, sum) pairs. Strided split-4/8 push the rows inside the
            # drain in two column rounds; split 2 pushes after staging, each
            # row to its owner's receive slot [this rank][owned head].
            (
                sRecvF,
                push_split,
                push_group,
                merge_recv_mbar_ptr,
                mO_direct,
                direct_q,
                direct_active,
            ) = push_args
            # 1 unless this rank is the only active split of a direct variant.
            do_push = Int32(1)
            if cutlass.const_expr(self.direct_single_split):
                do_push = Int32(1) if direct_active > Int32(1) else Int32(0)
            group_heads: cutlass.Constexpr[int] = (
                self.qhead_per_kvhead // self.head_groups
            )
            owner_heads: cutlass.Constexpr[int] = self.push_owner_heads
            pitch: cutlass.Constexpr[int] = self.partial_o_pitch
            warp_q = cute.arch.make_warp_uniform(cute.arch.warp_idx()) % Int32(4)
            warp_first_row = warp_q * Int32(self.threads_per_warp)
            group_first_row = push_group * Int32(group_heads)
            dsmem_st64 = cute.make_copy_atom(
                cute.nvgpu.CopyR2SOp(),
                Float32,
                num_bits_per_copy=64,
                shared_space=cute.nvgpu.SharedSpace.CLUSTER,
            )
            drain_lo = group_first_row
            drain_hi = group_first_row + Int32(group_heads)
            row_owned = warp_first_row >= Int32(0)
            if cutlass.const_expr(self.strided_groups):
                # Every quadrant holds group_lanes owned rows; only those
                # lanes stage and push.
                drain_lo = Int32(0)
                drain_hi = Int32(self.qhead_per_kvhead)
                row_owned = (Int32(row_idx) % Int32(32)) // Int32(
                    self.group_lanes
                ) == push_group
            if warp_first_row >= drain_lo and warp_first_row < drain_hi:
                total_chunks: cutlass.Constexpr[int] = panel_count * chunks_per_panel
                if cutlass.const_expr(self.strided_groups):
                    # Strided groups own only group_lanes rows of this warp's
                    # quadrant, all inside one 16-lane half. Drain just that
                    # half with .16x256b loads (thread 4 l + k holds lanes
                    # l and l + 8 of the half, columns 8 c + 2 k + {0, 1}):
                    # half the TMEM bytes of a 32-lane drain in two load
                    # round trips, and every lane stages its owned pairs.
                    lane_s = cute.arch.lane_idx()
                    l_s = lane_s // Int32(4)
                    k_s = lane_s % Int32(4)
                    half_s = push_group
                    gsub_s = Int32(0)
                    if cutlass.const_expr(self.head_groups == 4):
                        half_s = push_group // Int32(2)
                        gsub_s = push_group % Int32(2)
                    lane_base = warp_first_row + half_s * Int32(16)
                    taddr_o = (lane_base << Int32(16)) + Int32(self.tmem_o_offset)
                    stage_base = (
                        sPartialO.iterator
                        + (lane_base + l_s) * Int32(pitch)
                        + k_s * Int32(2)
                    )
                    reps_total: cutlass.Constexpr[int] = self.head_dim_v // 8
                    for rnd in cutlass.range_constexpr(2):
                        rep0: cutlass.Constexpr[int] = 0 if rnd == 0 else 16
                        n_rep: cutlass.Constexpr[int] = (
                            16 if rnd == 0 else reps_total - 16
                        )
                        if cutlass.const_expr(rnd == 0):
                            raw = _tmem_ld_pair_f32(
                                taddr_o, taddr_o + Int32(64), "16x256b", 8, 32
                            )
                        else:
                            raw = _tmem_ld_f32(
                                taddr_o + Int32(128), "16x256b", n_rep, 4 * n_rep
                            )
                        round_gate = merge_recv_mbar_ptr
                        if cutlass.const_expr(rnd == 1):
                            round_gate = merge_recv_mbar_ptr + 1
                        if cutlass.const_expr(self.direct_single_split):
                            if do_push != Int32(0):
                                sub_chunks: cutlass.Constexpr[int] = (
                                    self.push_sub_chunks
                                    if self.progressive_merge
                                    else n_rep
                                )
                                for sb in cutlass.range_constexpr(n_rep // sub_chunks):
                                    for cc in cutlass.range_constexpr(
                                        sb * sub_chunks, (sb + 1) * sub_chunks
                                    ):
                                        col: cutlass.Constexpr[int] = 8 * (rep0 + cc)
                                        rPairO = cute.make_rmem_tensor((2,), Float32)
                                        rPairO[0] = (
                                            raw[4 * cc + 2]
                                            if gsub_s != Int32(0)
                                            else raw[4 * cc]
                                        )
                                        rPairO[1] = (
                                            raw[4 * cc + 3]
                                            if gsub_s != Int32(0)
                                            else raw[4 * cc + 1]
                                        )
                                        cute.autovec_copy(
                                            rPairO,
                                            cute.make_tensor(
                                                (
                                                    stage_base
                                                    + gsub_s * Int32(8 * pitch)
                                                    + Int32(col)
                                                ).align(8),
                                                cute.make_layout((2,)),
                                            ),
                                        )
                                    if cutlass.const_expr(self.progressive_merge):
                                        # This sub-block's staged columns go
                                        # out on the round's gate right away.
                                        cute.arch.sync_warp()
                                        self._push_rows_round(
                                            sPartialO,
                                            sRecvF,
                                            round_gate,
                                            warp_q,
                                            push_split,
                                            push_group,
                                            8 * (rep0 + sb * sub_chunks),
                                            8 * sub_chunks,
                                        )
                            else:
                                # Single active split: normalize this thread's
                                # owned row (its sum is held by the thread of
                                # that TMEM row; a zero sum gives zero output,
                                # as in the merge) and store it as BF16.
                                own_inv = (
                                    cute.arch.rcp_approx(total)
                                    if total > Float32(0.0)
                                    else Float32(0.0)
                                )
                                direct_row_lane = (
                                    half_s * Int32(16) + gsub_s * Int32(8) + l_s
                                )
                                direct_inv = cute.arch.shuffle_sync(
                                    own_inv, offset=direct_row_lane
                                )
                                # The four threads k = 0..3 of a row hold the
                                # BF16 pairs (columns 8 c + 2 k, + 1) of every
                                # 8-column chunk c. A two-level butterfly over
                                # each run of four chunks gives thread k all
                                # eight columns of chunk 4 m + k, so the row is
                                # written with 16-byte stores (64 contiguous
                                # bytes per row and warp instruction) instead
                                # of 4-byte stores. Values and rounding are
                                # unchanged.
                                direct_row_addr = Int64(
                                    mO_direct.iterator.toint()
                                ) + Int64(
                                    (
                                        direct_q * Int32(self.qhead_per_kvhead)
                                        + warp_first_row
                                        + direct_row_lane
                                    )
                                    * Int32(self.head_dim_v * 2)
                                )
                                k_hi2 = (k_s & Int32(2)) != Int32(0)
                                k_hi1 = (k_s & Int32(1)) != Int32(0)
                                for run in cutlass.range_constexpr(n_rep // 4):
                                    rWords = []
                                    for j in cutlass.range_constexpr(4):
                                        cc: cutlass.Constexpr[int] = 4 * run + j
                                        dir0 = (
                                            raw[4 * cc + 2]
                                            if gsub_s != Int32(0)
                                            else raw[4 * cc]
                                        )
                                        dir1 = (
                                            raw[4 * cc + 3]
                                            if gsub_s != Int32(0)
                                            else raw[4 * cc + 1]
                                        )
                                        dir0, dir1 = cute.arch.mul_packed_f32x2(
                                            (dir0, dir1),
                                            (direct_inv, direct_inv),
                                        )
                                        rWords.append(_cvt_bf16x2_f32(dir0, dir1))
                                    # Level 1 (lanes k, k ^ 2): swap the
                                    # off-diagonal word pairs.
                                    snd0 = rWords[0] if k_hi2 else rWords[2]
                                    snd1 = rWords[1] if k_hi2 else rWords[3]
                                    rcv0 = cute.arch.shuffle_sync_bfly(snd0, offset=2)
                                    rcv1 = cute.arch.shuffle_sync_bfly(snd1, offset=2)
                                    tw0 = rcv0 if k_hi2 else rWords[0]
                                    tw1 = rcv1 if k_hi2 else rWords[1]
                                    tw2 = rWords[2] if k_hi2 else rcv0
                                    tw3 = rWords[3] if k_hi2 else rcv1
                                    # Level 2 (lanes k, k ^ 1).
                                    snd0 = tw0 if k_hi1 else tw1
                                    snd1 = tw2 if k_hi1 else tw3
                                    rcv0 = cute.arch.shuffle_sync_bfly(snd0, offset=1)
                                    rcv1 = cute.arch.shuffle_sync_bfly(snd1, offset=1)
                                    out0 = rcv0 if k_hi1 else tw0
                                    out1 = tw1 if k_hi1 else rcv0
                                    out2 = rcv1 if k_hi1 else tw2
                                    out3 = tw3 if k_hi1 else rcv1
                                    _st_global_v4_b32(
                                        direct_row_addr
                                        + Int64(
                                            (Int32(rep0 + 4 * run) + k_s)
                                            * Int32(16)
                                        ),
                                        out0,
                                        out1,
                                        out2,
                                        out3,
                                    )
                        else:
                            for cc in cutlass.range_constexpr(n_rep):
                                col: cutlass.Constexpr[int] = 8 * (rep0 + cc)
                                if cutlass.const_expr(self.head_groups == 2):
                                    for sel in cutlass.range_constexpr(2):
                                        rPairO = cute.make_rmem_tensor((2,), Float32)
                                        rPairO[0] = raw[4 * cc + 2 * sel]
                                        rPairO[1] = raw[4 * cc + 2 * sel + 1]
                                        cute.autovec_copy(
                                            rPairO,
                                            cute.make_tensor(
                                                (
                                                    stage_base
                                                    + Int32(sel * 8 * pitch + col)
                                                ).align(8),
                                                cute.make_layout((2,)),
                                            ),
                                        )
                                else:
                                    rPairO = cute.make_rmem_tensor((2,), Float32)
                                    lo0 = raw[4 * cc]
                                    lo1 = raw[4 * cc + 1]
                                    hi0 = raw[4 * cc + 2]
                                    hi1 = raw[4 * cc + 3]
                                    rPairO[0] = hi0 if gsub_s != Int32(0) else lo0
                                    rPairO[1] = hi1 if gsub_s != Int32(0) else lo1
                                    cute.autovec_copy(
                                        rPairO,
                                        cute.make_tensor(
                                            (
                                                stage_base
                                                + gsub_s * Int32(8 * pitch)
                                                + Int32(col)
                                            ).align(8),
                                            cute.make_layout((2,)),
                                        ),
                                    )
                        if cutlass.const_expr(self.progressive_merge):
                            # This round's staged columns went out on the
                            # round's gate (sub-block pushes above); every
                            # correction thread's arrival on that gate then
                            # publishes its own-slot stores (and, with round
                            # A, its statistics store).
                            cute.arch.mbarrier_arrive(round_gate)
                        elif cutlass.const_expr(self.push_rounds):
                            # This round's staged columns of the warp's group
                            # rows (written by its own lanes) go out now.
                            if do_push != Int32(0):
                                cute.arch.sync_warp()
                                self._push_rows_round(
                                    sPartialO,
                                    sRecvF,
                                    merge_recv_mbar_ptr,
                                    warp_q,
                                    push_split,
                                    push_group,
                                    8 * rep0,
                                    8 * n_rep,
                                )
                else:
                    for pair_base in cutlass.range_constexpr(0, total_chunks, 2):
                        tOrO_pair = []
                        for lane_off in cutlass.range_constexpr(2):
                            source_i: cutlass.Constexpr[int] = pair_base + lane_off
                            iter_pv: cutlass.Constexpr[int] = (
                                source_i // half_corr_tiles
                            )
                            inner_i: cutlass.Constexpr[int] = (
                                source_i - iter_pv * half_corr_tiles
                            )
                            tOtO_iter = tOtO_staged[(None, None), 0, 0, iter_pv]
                            tOtO_iter_epi = cute.logical_divide(
                                tOtO_iter, cute.make_layout(epi_subtile)
                            )
                            tOtO_t2r = thr_tmem_load.partition_S(
                                tOtO_iter_epi[(None, None), None]
                            )
                            tOrO_frg = cute.make_rmem_tensor(
                                tOcO[None, 0, 0, source_i].shape,
                                self.pv_acc_dtype,
                            )
                            cute.copy(
                                tiled_tmem_load,
                                tOtO_t2r[None, 0, 0, inner_i],
                                tOrO_frg,
                            )
                            tOrO_pair.append(tOrO_frg)
                        for lane_off in cutlass.range_constexpr(2):
                            source_i: cutlass.Constexpr[int] = pair_base + lane_off
                            if row_owned:
                                cute.autovec_copy(
                                    tOrO_pair[lane_off],
                                    sPartialRowVec[None, source_i],
                                )
                row_in_group = Int32(row_idx) - group_first_row
                owner = row_in_group // Int32(owner_heads)
                slot = push_split * Int32(owner_heads) + (
                    row_in_group - owner * Int32(owner_heads)
                )
                if cutlass.const_expr(self.strided_groups):
                    owner = warp_q
                    slot = push_split * Int32(owner_heads) + (
                        Int32(row_idx) % Int32(self.group_lanes)
                    )
                    if cutlass.const_expr(self.owners_per_quadrant > 1):
                        owner = warp_q + Int32(4) * (
                            (Int32(row_idx) % Int32(self.group_lanes))
                            // Int32(owner_heads)
                        )
                        slot = push_split * Int32(owner_heads) + (
                            Int32(row_idx) % Int32(owner_heads)
                        )
                    if cutlass.const_expr(self.quadrants_per_owner > 1):
                        owner = warp_q // Int32(self.quadrants_per_owner)
                        slot = push_split * Int32(owner_heads) + (
                            (warp_q % Int32(self.quadrants_per_owner))
                            * Int32(self.group_lanes)
                            + Int32(row_idx) % Int32(self.group_lanes)
                        )
                if cutlass.const_expr(self.progressive_merge):
                    pass
                elif row_owned and do_push != Int32(0):
                    rStatsPush = cute.make_rmem_tensor((2,), Float32)
                    rStatsPush[0] = row_max
                    rStatsPush[1] = total
                    gStatsDst = cute.make_tensor(
                        (
                            map_cluster_smem_ptr(sRecvF, owner)
                            + Int32(self.push_recv_o_floats)
                            + slot * Int32(2)
                        ).align(8),
                        cute.make_layout((2,)),
                    )
                    if owner != push_split:
                        _st_async_f32(
                            Int32(gStatsDst.iterator.toint()),
                            Int32(
                                map_cluster_smem_ptr(
                                    merge_recv_mbar_ptr, owner
                                ).toint()
                            ),
                            [rStatsPush[0], rStatsPush[1]],
                        )
                    else:
                        # Own slice: a CTA-local store, published by this
                        # thread's arrive on the receive gate.
                        cute.copy(dsmem_st64, rStatsPush, gStatsDst)
            if cutlass.const_expr(self.strided_groups):
                # Strided groups: correction warp q staged exactly quadrant
                # q's group rows and pushes them itself, so only its own lanes'
                # stores must be visible.
                cute.arch.sync_warp()
            else:
                # The staged group rows are visible to all four correction warps.
                self.epilog_barrier.arrive_and_wait()
            if cutlass.const_expr(self.strided_groups and self.quadrants_per_owner > 1):
                # Strided split-2: correction warp q staged exactly quadrant
                # q's group rows, the (q % 2)-th half of owner q / 2's slot.
                # Rows of this rank's own quadrants stay in place (the merge
                # reads them from staging); the other quadrants' warps push
                # their span into the single remote source slot. (Names are
                # branch-unique so the dynamic-if regions of the other push
                # paths keep their own locals.)
                q2_lane = cute.arch.lane_idx()
                q2_vec_elems: cutlass.Constexpr[int] = 4
                q2_span_vecs: cutlass.Constexpr[int] = (
                    self.group_lanes * pitch // q2_vec_elems
                )
                q2_span_iters: cutlass.Constexpr[int] = (
                    q2_span_vecs + self.threads_per_warp - 1
                ) // self.threads_per_warp
                q2_owner = warp_q // Int32(self.quadrants_per_owner)
                q2_src = sPartialO.iterator + (
                    warp_q * Int32(32) + push_group * Int32(self.group_lanes)
                ) * Int32(pitch)
                q2_dst = map_cluster_smem_ptr(sRecvF, q2_owner) + (
                    warp_q % Int32(self.quadrants_per_owner)
                ) * Int32(self.group_lanes * pitch)
                if q2_owner != push_split:
                    # A st.async push is side-effecting asm, so no shared load
                    # after it is hoisted above it: each batch issues its
                    # staging loads back to back and then its pushes, instead
                    # of exposing one shared-load latency per vector. Only the
                    # final (partial) iteration predicates lanes past the span.
                    q2_mbar = Int32(
                        map_cluster_smem_ptr(merge_recv_mbar_ptr, q2_owner).toint()
                    )
                    q2_batch: cutlass.Constexpr[int] = self.push_load_batch
                    for q2_b0 in cutlass.range_constexpr(0, q2_span_iters, q2_batch):
                        q2_bn: cutlass.Constexpr[int] = min(
                            q2_batch, q2_span_iters - q2_b0
                        )
                        q2_rvecs = []
                        for q2_bi in cutlass.range_constexpr(q2_bn):
                            q2_it: cutlass.Constexpr[int] = q2_b0 + q2_bi
                            q2_vec = Int32(q2_it * self.threads_per_warp) + q2_lane
                            q2_rvec = cute.make_rmem_tensor((q2_vec_elems,), Float32)
                            q2_ld = cute.make_tensor(
                                (q2_src + q2_vec * Int32(q2_vec_elems)).align(16),
                                cute.make_layout((q2_vec_elems,)),
                            )
                            if cutlass.const_expr(
                                (q2_it + 1) * self.threads_per_warp <= q2_span_vecs
                            ):
                                cute.autovec_copy(q2_ld, q2_rvec)
                            else:
                                if q2_vec < Int32(q2_span_vecs):
                                    cute.autovec_copy(q2_ld, q2_rvec)
                            q2_rvecs.append(q2_rvec)
                        for q2_bi in cutlass.range_constexpr(q2_bn):
                            q2_it: cutlass.Constexpr[int] = q2_b0 + q2_bi
                            q2_vec = Int32(q2_it * self.threads_per_warp) + q2_lane
                            q2_rvec = q2_rvecs[q2_bi]
                            q2_st = Int32(
                                (q2_dst + q2_vec * Int32(q2_vec_elems)).toint()
                            )
                            if cutlass.const_expr(
                                (q2_it + 1) * self.threads_per_warp <= q2_span_vecs
                            ):
                                _st_async_f32(
                                    q2_st,
                                    q2_mbar,
                                    [q2_rvec[0], q2_rvec[1], q2_rvec[2], q2_rvec[3]],
                                )
                            else:
                                if q2_vec < Int32(q2_span_vecs):
                                    _st_async_f32(
                                        q2_st,
                                        q2_mbar,
                                        [
                                            q2_rvec[0],
                                            q2_rvec[1],
                                            q2_rvec[2],
                                            q2_rvec[3],
                                        ],
                                    )
            elif cutlass.const_expr(self.push_skip_self):
                # The remote owners' contiguous row spans form one flat vector
                # range spread over all 128 correction threads (coalesced 512-B
                # warp stores). This rank's own span stays in place: its merge
                # reads those rows straight from the staging allocation.
                vec_elems: cutlass.Constexpr[int] = 4
                span_vecs: cutlass.Constexpr[int] = owner_heads * pitch // vec_elems
                push_threads: cutlass.Constexpr[int] = self.threads_per_warp * len(
                    self.correction_warp_ids
                )
                remote_vecs: cutlass.Constexpr[int] = (self.max_splits - 1) * span_vecs
                push_iters: cutlass.Constexpr[int] = (
                    remote_vecs + push_threads - 1
                ) // push_threads
                # Split-2: the one remote source lands in receive slot 0.
                slot_base = Int32(0)
                for it in cutlass.range_constexpr(push_iters):
                    flat = Int32(it * push_threads) + thread_idx
                    if flat < Int32(remote_vecs):
                        remote_k = flat // Int32(span_vecs)
                        vec = flat - remote_k * Int32(span_vecs)
                        span_owner = (
                            remote_k + Int32(1) if remote_k >= push_split else remote_k
                        )
                        span_src = sPartialO.iterator + (
                            group_first_row + span_owner * Int32(owner_heads)
                        ) * Int32(pitch)
                        span_dst = map_cluster_smem_ptr(sRecvF, span_owner) + slot_base
                        rVec = cute.make_rmem_tensor((vec_elems,), Float32)
                        cute.autovec_copy(
                            cute.make_tensor(
                                (span_src + vec * Int32(vec_elems)).align(16),
                                cute.make_layout((vec_elems,)),
                            ),
                            rVec,
                        )
                        _st_async_f32(
                            Int32((span_dst + vec * Int32(vec_elems)).toint()),
                            Int32(
                                map_cluster_smem_ptr(
                                    merge_recv_mbar_ptr, span_owner
                                ).toint()
                            ),
                            [rVec[0], rVec[1], rVec[2], rVec[3]],
                        )
        else:
            # Issue the TMEM chunk loads in pairs before their stores: tcgen05.ld
            # results are register-scoreboarded, and per-warp in-order issue means
            # a store waiting on chunk i otherwise blocks the issue of chunk
            # i+1's load. Pairing keeps two loads in flight and halves the
            # exposed TMEM latency of this drain. Bytes, order of columns, and
            # FP32 values are unchanged.
            total_chunks: cutlass.Constexpr[int] = panel_count * chunks_per_panel
            for pair_base in cutlass.range_constexpr(0, total_chunks, 2):
                tOrO_pair = []
                for lane_off in cutlass.range_constexpr(2):
                    source_i: cutlass.Constexpr[int] = pair_base + lane_off
                    iter_pv: cutlass.Constexpr[int] = source_i // half_corr_tiles
                    inner_i: cutlass.Constexpr[int] = (
                        source_i - iter_pv * half_corr_tiles
                    )
                    tOtO_iter = tOtO_staged[(None, None), 0, 0, iter_pv]
                    tOtO_iter_epi = cute.logical_divide(
                        tOtO_iter, cute.make_layout(epi_subtile)
                    )
                    tOtO_t2r = thr_tmem_load.partition_S(
                        tOtO_iter_epi[(None, None), None]
                    )
                    tOrO_frg = cute.make_rmem_tensor(
                        tOcO[None, 0, 0, source_i].shape,
                        self.pv_acc_dtype,
                    )
                    cute.copy(
                        tiled_tmem_load,
                        tOtO_t2r[None, 0, 0, inner_i],
                        tOrO_frg,
                    )
                    tOrO_pair.append(tOrO_frg)
                for lane_off in cutlass.range_constexpr(2):
                    source_i: cutlass.Constexpr[int] = pair_base + lane_off
                    cute.autovec_copy(
                        tOrO_pair[lane_off],
                        sPartialRowVec[None, source_i],
                    )
        cute.arch.fence_view_async_tmem_load()
        if cutlass.const_expr(self.group_push_merge):
            # The pushed rows already carry their statistics.
            pass
        elif cutlass.const_expr(self.paired_split_stats):
            rStatsPair = cute.make_rmem_tensor((2,), Float32)
            rStatsPair[0] = row_max
            rStatsPair[1] = total
            sStatsPair = cute.make_tensor(
                (sPartialMax.iterator + row_idx * Int32(2)).align(8),
                cute.make_layout((2,)),
            )
            cute.autovec_copy(rStatsPair, sStatsPair)
        o_handle.release()
        return (mma_o_consumer, sum_consumer)

    @cute.jit
    def merge_epilog(
        self,
        scale_softmax_log2: Float32,
        sum_args: Tuple,
        o_args: Tuple,
        coord_args: Tuple,
        drain_previous_store: cutlass.Constexpr[bool] = False,
        mScale: Optional[cute.Tensor] = None,
    ) -> Tuple[pipeline.PipelineConsumer, pipeline.PipelineConsumer]:
        # Unit-end epilog: merge the two groups' final (m_g, sum_g),
        # normalize the shared O once, cast to the output dtype, and store it.
        # The chain is monotone, so O's final reference equals
        # max(m0, m1); total = sum0*exp2(scale*(m0-m)) + sum1*exp2(scale*(m1-m)).
        # The empty unit degenerates to total == 0 and an exact zero output.
        sum_consumer, sFinalStats = sum_args
        (
            mma_o_consumer,
            sO,
            tma_atom_O,
            mO_tma_qdl,
            tOtO_staged,
            tiled_mma_pv,
        ) = o_args
        global_q, head_kv_coord, warp_idx, q_rows = coord_args
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * len(self.correction_warp_ids))
        if cutlass.const_expr(drain_previous_store):
            # Multi-row CTAs reuse the sO slabs: the previous row's bulk
            # stores (issued by this same warp) finish reading them first.
            if warp_idx == Int32(self.correction_warp_ids[0]):
                cute.arch.cp_async_bulk_wait_group(0, read=True)
            self.epilog_barrier.arrive_and_wait()
        sum_handle = sum_consumer.wait_and_advance()
        cute.arch.fence_view_async_shared()
        m0 = sFinalStats[0, thread_idx, 0]
        s0 = sFinalStats[0, thread_idx, 1]
        m1 = sFinalStats[1, thread_idx, 0]
        s1 = sFinalStats[1, thread_idx, 1]
        sum_handle.release()
        row_max = cute.arch.fmax(m0, m1)
        w0 = cute.math.exp2(scale_softmax_log2 * (m0 - row_max), fastmath=True)
        w1 = cute.math.exp2(scale_softmax_log2 * (m1 - row_max), fastmath=True)
        total = w0 * s0 + w1 * s1
        total_zero_or_nan = total == 0.0 or total != total
        scale = 1.0 / total if not total_zero_or_nan else 0.0
        o_handle = mma_o_consumer.wait_and_advance()
        corr_tile_size: cutlass.Constexpr[int] = self.epilog_tmem_load_repetition
        half_corr_tiles: cutlass.Constexpr[int] = self.mma_tiler_pv[1] // corr_tile_size
        epi_subtile = (self.o_tma_tile[0], corr_tile_size)
        thr_mma_pv = tiled_mma_pv.get_slice(0)
        cO_full = cute.make_identity_tensor(self.o_full_tile)
        tOcO_full = thr_mma_pv.partition_C(cO_full)
        tOcO_epi = cute.logical_divide(tOcO_full, cute.make_layout(epi_subtile))
        tmem_copy_atom = sm100_utils.get_tmem_load_op(
            self.mma_tiler_pv,
            self.o_layout,
            cutlass.BFloat16,
            self.pv_acc_dtype,
            epi_subtile,
            use_2cta_instrs=False,
        )
        tOtO_first = tOtO_staged[(None, None), 0, 0, 0]
        tOtO_first_epi = cute.logical_divide(tOtO_first, cute.make_layout(epi_subtile))
        tiled_tmem_load = tcgen05.make_tmem_copy(
            tmem_copy_atom, tOtO_first_epi[(None, None), 0]
        )
        thr_tmem_load = tiled_tmem_load.get_slice(thread_idx)
        tOcO = thr_tmem_load.partition_D(tOcO_epi[(None, None), None])
        row_idx = tOcO[None, 0, 0, 0][0][0]
        elems_16b: cutlass.Constexpr[int] = 128 // self.o_dtype.width
        groups_per_tile: cutlass.Constexpr[int] = corr_tile_size // elems_16b
        panel_count: cutlass.Constexpr[int] = self.head_dim_v // self.o_tma_tile[1]
        chunks_per_panel: cutlass.Constexpr[int] = self.o_tma_tile[1] // corr_tile_size
        gO_tiles = cute.local_tile(
            mO_tma_qdl[None, None, ((global_q, head_kv_coord), Int32(0))],
            self.o_tma_tile,
            (0, None),
        )
        store_o, _, _ = tma_get_copy_fn(
            tma_atom_O,
            0,
            cute.make_layout(1),
            sO,
            gO_tiles,
        )
        # The panels run as a runtime loop over one compact body: the
        # epilogue executes once per row, so a fully unrolled body is
        # instruction-cache cold for its whole length, while a looped body
        # stays resident after the first panel. Every chunk is in the single
        # PV iteration (iterations_pv == 1), so a panel's chunks index the
        # TMEM accumulator directly.
        assert panel_count * chunks_per_panel <= half_corr_tiles, (
            "the looped epilogue reads every chunk from the first PV iteration"
        )
        tOtO_iter = tOtO_staged[(None, None), 0, 0, 0]
        tOtO_iter_epi = cute.logical_divide(tOtO_iter, cute.make_layout(epi_subtile))
        tOtO_t2r = thr_tmem_load.partition_S(tOtO_iter_epi[(None, None), None])
        frg_shape = tOcO[None, 0, 0, 0].shape
        for panel in cutlass.range(panel_count, unroll=1):
            buffer = panel % Int32(self.o_tma_stages)
            sO_mn = sO[None, None, buffer]
            sO_row = sO_mn[row_idx, None]
            sO_row_vec = cute.tiled_divide(sO_row, (elems_16b,))
            # Pair the TMEM chunk loads ahead of their scale/convert/store
            # phase: per-warp in-order issue otherwise blocks chunk i+1's
            # tcgen05.ld behind the first register use of chunk i, exposing
            # the full TMEM load latency once per chunk. Values, order, and
            # FP32 scaling are unchanged.
            for pair_base in cutlass.range_constexpr(0, chunks_per_panel, 2):
                pair_frgs = []
                for lane_off in cutlass.range_constexpr(2):
                    panel_i: cutlass.Constexpr[int] = pair_base + lane_off
                    source_i = panel * Int32(chunks_per_panel) + Int32(panel_i)
                    tOrO_frg = cute.make_rmem_tensor(frg_shape, self.pv_acc_dtype)
                    cute.copy(
                        tiled_tmem_load,
                        tOtO_t2r[None, 0, 0, source_i],
                        tOrO_frg,
                    )
                    pair_frgs.append(tOrO_frg)
                if cutlass.const_expr(pair_base + 2 >= chunks_per_panel):
                    if panel == Int32(panel_count - 1):
                        # Every TMEM read of O has landed in registers:
                        # release O so the next row's PV0 overlaps the last
                        # pair's slab wait, conversion, staging and bulk
                        # store.
                        cute.arch.fence_view_async_tmem_load()
                        o_handle.release()
                if cutlass.const_expr(pair_base == 0):
                    if panel >= Int32(self.o_tma_stages):
                        # This panel reuses the slab of panel - stages: that
                        # panel's bulk store finishes reading it while the
                        # first chunk pair's TMEM loads are in flight.
                        if warp_idx == Int32(self.correction_warp_ids[0]):
                            cute.arch.cp_async_bulk_wait_group(
                                self.o_tma_stages - 1, read=True
                            )
                        self.epilog_barrier.arrive_and_wait()
                for lane_off in cutlass.range_constexpr(2):
                    tOrO_frg = pair_frgs[lane_off]
                    for j in cutlass.range(
                        0, cute.size(tOrO_frg), 2, unroll_full=True
                    ):
                        tOrO_frg[j], tOrO_frg[j + 1] = cute.arch.mul_packed_f32x2(
                            (tOrO_frg[j], tOrO_frg[j + 1]),
                            (scale, scale),
                        )
                if cutlass.const_expr(not self.emit_mxfp8):
                    for lane_off in cutlass.range_constexpr(2):
                        panel_i: cutlass.Constexpr[int] = pair_base + lane_off
                        tOrO_frg = pair_frgs[lane_off]
                        tOrO = cute.make_rmem_tensor(tOrO_frg.layout, self.o_dtype)
                        tOrO.store(tOrO_frg.load().to(self.o_dtype))
                        tOrO_flat = cute.make_tensor(
                            tOrO.iterator, cute.make_layout((corr_tile_size,))
                        )
                        tOrO_vec = cute.tiled_divide(tOrO_flat, (elems_16b,))
                        for g in cutlass.range_constexpr(groups_per_tile):
                            cute.autovec_copy(
                                tOrO_vec[None, g],
                                sO_row_vec[
                                    None,
                                    Int32(panel_i * groups_per_tile + g),
                                ],
                            )
                else:
                    scale_base_m = Int64(mScale.iterator.toint())
                    aligned_mn_m = Int64(mScale.shape[1])
                    if cutlass.const_expr(corr_tile_size == 16):
                        amax_m = Float32(0.0)
                        for lane_off in cutlass.range_constexpr(2):
                            tOrO_frg = pair_frgs[lane_off]
                            for j in cutlass.range_constexpr(0, 16, 2):
                                tOrO_frg[j], tOrO_frg[j + 1] = _round_bf16_f32x2(
                                    tOrO_frg[j], tOrO_frg[j + 1]
                                )
                                amax_m = cute.arch.fmax(
                                    amax_m,
                                    cute.arch.fmax(
                                        _fabs_f32(tOrO_frg[j]),
                                        _fabs_f32(tOrO_frg[j + 1]),
                                    ),
                                )
                        exp_m, inv_s_m = _ue8m0_exp_and_inv(amax_m)
                        g_m = (
                            Int64(row_idx) * Int64(6)
                            + Int64(panel) * Int64(2)
                            + Int64(pair_base // 2)
                        )
                        s_off_m = _mxfp8_scale_offset(
                            g_m,
                            Int64(global_q),
                            aligned_mn_m,
                            self.mxfp8_scale_layout == "swizzled_128x4",
                        )
                        _st_global_u8(scale_base_m + s_off_m, exp_m)
                        for lane_off in cutlass.range_constexpr(2):
                            panel_i: cutlass.Constexpr[int] = pair_base + lane_off
                            tOrO_frg = pair_frgs[lane_off]
                            tOrQ4 = cute.make_rmem_tensor((4,), Int32)
                            for q4 in cutlass.range_constexpr(4):
                                base4: cutlass.Constexpr[int] = q4 * 4
                                v0, v1 = cute.arch.mul_packed_f32x2(
                                    (tOrO_frg[base4], tOrO_frg[base4 + 1]),
                                    (inv_s_m, inv_s_m),
                                )
                                v2, v3 = cute.arch.mul_packed_f32x2(
                                    (tOrO_frg[base4 + 2], tOrO_frg[base4 + 3]),
                                    (inv_s_m, inv_s_m),
                                )
                                tOrQ4[q4] = cvt_fp8x4_e4m3_f32(v0, v1, v2, v3)
                            tOrO_flat = cute.make_tensor(
                                cute.recast_ptr(tOrQ4.iterator, dtype=self.o_dtype),
                                cute.make_layout((16,)),
                            )
                            cute.autovec_copy(
                                tOrO_flat,
                                sO_row_vec[None, Int32(panel_i)],
                            )
                    else:
                        assert corr_tile_size == 32
                        for lane_off in cutlass.range_constexpr(2):
                            panel_i: cutlass.Constexpr[int] = pair_base + lane_off
                            tOrO_frg = pair_frgs[lane_off]
                            amax_m = Float32(0.0)
                            for j in cutlass.range_constexpr(0, 32, 2):
                                tOrO_frg[j], tOrO_frg[j + 1] = _round_bf16_f32x2(
                                    tOrO_frg[j], tOrO_frg[j + 1]
                                )
                                amax_m = cute.arch.fmax(
                                    amax_m,
                                    cute.arch.fmax(
                                        _fabs_f32(tOrO_frg[j]),
                                        _fabs_f32(tOrO_frg[j + 1]),
                                    ),
                                )
                            exp_m, inv_s_m = _ue8m0_exp_and_inv(amax_m)
                            g_m = (
                                Int64(row_idx) * Int64(6)
                                + Int64(panel) * Int64(2)
                                + Int64(lane_off)
                            )
                            s_off_m = _mxfp8_scale_offset(
                                g_m,
                                Int64(global_q),
                                aligned_mn_m,
                                self.mxfp8_scale_layout == "swizzled_128x4",
                            )
                            _st_global_u8(scale_base_m + s_off_m, exp_m)
                            tOrQ8 = cute.make_rmem_tensor((8,), Int32)
                            for q4 in cutlass.range_constexpr(8):
                                base4: cutlass.Constexpr[int] = q4 * 4
                                v0, v1 = cute.arch.mul_packed_f32x2(
                                    (tOrO_frg[base4], tOrO_frg[base4 + 1]),
                                    (inv_s_m, inv_s_m),
                                )
                                v2, v3 = cute.arch.mul_packed_f32x2(
                                    (tOrO_frg[base4 + 2], tOrO_frg[base4 + 3]),
                                    (inv_s_m, inv_s_m),
                                )
                                tOrQ8[q4] = cvt_fp8x4_e4m3_f32(v0, v1, v2, v3)
                            tOrO_flat = cute.make_tensor(
                                cute.recast_ptr(tOrQ8.iterator, dtype=self.o_dtype),
                                cute.make_layout((32,)),
                            )
                            tOrO_vec = cute.tiled_divide(tOrO_flat, (elems_16b,))
                            for g in cutlass.range_constexpr(groups_per_tile):
                                cute.autovec_copy(
                                    tOrO_vec[None, g],
                                    sO_row_vec[
                                        None,
                                        Int32(panel_i * groups_per_tile + g),
                                    ],
                                )
            cute.arch.fence_view_async_shared()
            self.epilog_barrier.arrive_and_wait()
            if warp_idx == Int32(self.correction_warp_ids[0]):
                if cutlass.const_expr(self.kv_l2_evict_first):
                    if q_rows >= Int32(self.stream_q_o_min_rows):
                        store_o(
                            src_idx=buffer,
                            dst_idx=panel,
                            cache_policy=Int64(self.kv_l2_cache_policy),
                        )
                    else:
                        store_o(src_idx=buffer, dst_idx=panel)
                else:
                    store_o(src_idx=buffer, dst_idx=panel)
                cute.arch.cp_async_bulk_commit_group()
        return (mma_o_consumer, sum_consumer)

    @cute.jit
    def _consume_relay(
        self,
        relay_in_consumer: pipeline.PipelineConsumer,
        sMaxRelay: cute.Tensor,
        other_wg: cutlass.Constexpr[int],
        row_args=None,
    ) -> Tuple[Float32, pipeline.PipelineConsumer]:
        # Consume the other group's latest published running max.
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * self.softmax_stats_warps)
        # Generic-proxy hand-off: the producers' per-thread arrives (release)
        # and this wait (acquire) order the sMaxRelay stores.
        relay_in_consumer.wait_and_advance()
        if cutlass.const_expr(row_args is not None):
            relayed = sMaxRelay[other_wg, row_args[0]]
        else:
            relayed = sMaxRelay[other_wg, thread_idx]
        return relayed, relay_in_consumer

    @cute.jit
    def softmax_role(
        self,
        wg: cutlass.Constexpr[int],
        value_args: Tuple,
        tensor_args: Tuple,
        pipeline_args: Tuple,
        context_args: Tuple,
    ) -> None:
        # Softmax group body: group wg owns S stage wg and the steps with
        # (step & 1) == wg. The global max chain is coupled through the relay
        # channels with exact chain adjacency: group 1 reads group 0's
        # same-trip publish, group 0 reads group 1's previous-trip publish,
        # so every step's stats carry (new(i-1), new(i)). Requires the kv16
        # bitmask path.
        (
            scale_softmax_log2,
            margin_score,
        ) = value_args
        (
            tStS,
            sSparseMaskMeta,
            sNBlockSteps,
            sMaxRelay,
            sCorrDelta,
            sFinalStats,
        ) = tensor_args
        (
            mma_s_consumer,
            s_corr_producer,
            relay_out_producer,
            relay_in_consumer,
            sum_producer,
            p_ready_producer,
        ) = pipeline_args
        thr_mma_qk, split_idx, head_group, local_args = context_args
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * self.softmax_stats_warps)
        row_args = None
        stats_row = thread_idx
        if cutlass.const_expr(self.strided_groups):
            row_args = self._strided_row_args(thread_idx, head_group)
            stats_row = row_args[0]
        # The stats-ring acquire never sits on the critical chain — one
        # slot is always pre-acquired; each step commits the held slot at its
        # stats point and re-acquires AFTER the exp train.
        stats_handle = s_corr_producer.acquire_and_advance()
        # This CTA publishes one final-stat item. Pre-acquire its sole slot so
        # the immutable handle dominates the dynamic trip loop below; commit
        # remains after the final-stat stores and relay rendezvous.
        sum_handle = sum_producer.acquire_and_advance()

        sSparseMaskMetaWork = sSparseMaskMeta[Int32(0), None]

        running = Float32(-3.4028234663852886e38)
        row_sum = Float32(0.0)
        # Real-typed priors for names the trip loop carries: under
        # one wg instantiation these are otherwise assigned only in
        # the OTHER wg's const-dead arm, whose leaked names would
        # make them None-typed loop yield args (DSL 4.5.2).
        relayed = Float32(-3.4028234663852886e38)
        g_base = Float32(-3.4028234663852886e38)

        # The load role publishes the split-local step count. It becomes
        # visible through QK0->S0 for WG0 and WG0's first relay for WG1.
        n_block_steps = Int32(1)
        trips = Int32(1)
        cS = cute.make_identity_tensor((self.mma_tiler_qk[0], self.mma_tiler_qk[1]))
        tScS = thr_mma_qk.partition_C(cS)

        if cutlass.const_expr(wg == 0):
            if cutlass.const_expr(self.paged_kv):
                # Reordered step zero owns the final live local block only on
                # split rank zero; other split ranks receive an all-ones mask.
                # Every rank's first tile takes the plain TMEM load and the
                # register max (lower latency than the fused load-reduce on
                # this exposed step).
                apply_rank0_mask = True
                if apply_rank0_mask:
                    # A one-row CTA's step zero is the first stage of its
                    # fresh KV ring; only split rank zero's holds the local
                    # block.
                    topk_len = local_args[2]
                    local_tail = self._step0_local_tail(
                        local_args,
                        Int32(1 if self.q_in_ring else 0),
                        (topk_len - Int32(1)) & Int32(self.gather_blocks_per_tile - 1)
                        if topk_len > Int32(0) and split_idx == Int32(0)
                        else Int32(-1),
                        local_args[3],
                    )
                    (
                        running,
                        row_sum,
                        mma_s_consumer,
                        relay_out_producer,
                        p_ready_producer,
                    ) = self.softmax_step(
                        0,
                        (
                            running,
                            running,
                            row_sum,
                            scale_softmax_log2,
                            margin_score,
                            Int32(1),
                        ),
                        (tStS, tScS, sSparseMaskMetaWork, sMaxRelay, sCorrDelta),
                        (
                            mma_s_consumer,
                            stats_handle,
                            relay_out_producer,
                            p_ready_producer,
                        ),
                        True,
                        True,
                        row_args=row_args,
                        local_tail=local_tail,
                    )
                else:
                    (
                        running,
                        row_sum,
                        mma_s_consumer,
                        relay_out_producer,
                        p_ready_producer,
                    ) = self.softmax_step(
                        0,
                        (
                            running,
                            running,
                            row_sum,
                            scale_softmax_log2,
                            margin_score,
                            Int32(1),
                        ),
                        (tStS, tScS, sSparseMaskMetaWork, sMaxRelay, sCorrDelta),
                        (
                            mma_s_consumer,
                            stats_handle,
                            relay_out_producer,
                            p_ready_producer,
                        ),
                        False,
                        True,
                        row_args=row_args,
                    )
            else:
                # Step zero masks the local block on rank zero. Other split
                # ranks receive an all-ones mask for their nonlocal blocks.
                (
                    running,
                    row_sum,
                    mma_s_consumer,
                    relay_out_producer,
                    p_ready_producer,
                ) = self.softmax_step(
                    0,
                    (
                        running,
                        running,
                        row_sum,
                        scale_softmax_log2,
                        margin_score,
                        Int32(1),
                    ),
                    (tStS, tScS, sSparseMaskMetaWork, sMaxRelay, sCorrDelta),
                    (
                        mma_s_consumer,
                        stats_handle,
                        relay_out_producer,
                        p_ready_producer,
                    ),
                    True,
                    True,
                    row_args=row_args,
                )
            stats_handle = s_corr_producer.acquire_and_advance()
            cute.arch.fence_view_async_shared()
            n_block_steps = sNBlockSteps[Int32(0)]
            trips = (n_block_steps + Int32(1)) // Int32(2)
        elif cutlass.const_expr(self.defer_wg1_relay):
            # The load warp published the step count before the role-warp
            # barrier every softmax warp passed; group 0's step-zero relay is
            # consumed inside step 1 after its tile maximum (or below, when
            # this rank has no step 1).
            n_block_steps = sNBlockSteps[Int32(0)]
            trips = (n_block_steps + Int32(1)) // Int32(2)
        else:
            # Chain prev for step 1 = group 0's step-0 publish. The
            # relay's release-acquire also makes the load warp's step-count
            # write visible here through group 0's S(0) wait.
            relayed, relay_in_consumer = self._consume_relay(
                relay_in_consumer, sMaxRelay, 0,
                row_args=row_args,
            )
            cute.arch.fence_view_async_shared()
            n_block_steps = sNBlockSteps[Int32(0)]
            trips = (n_block_steps + Int32(1)) // Int32(2)

        # Group 1's step 1 is its loop body at t = 0 (its relay was consumed
        # above, with the step count), so the role keeps one inlined copy of
        # its softmax step: a smaller instruction footprint.
        for t in cutlass.range(1 - wg, trips, 1, unroll=1):
            step = 2 * t + wg
            if cutlass.const_expr(wg == 0):
                relayed, relay_in_consumer = self._consume_relay(
                    relay_in_consumer, sMaxRelay, 1 - wg,
                    row_args=row_args,
                )
            else:
                if t > Int32(0):
                    relayed, relay_in_consumer = self._consume_relay(
                        relay_in_consumer, sMaxRelay, 1 - wg,
                        row_args=row_args,
                    )
            g_base = cute.arch.fmax(running, relayed)
            if cutlass.const_expr(wg == 0):
                (
                    running,
                    row_sum,
                    mma_s_consumer,
                    relay_out_producer,
                    p_ready_producer,
                ) = self.softmax_step(
                    0,
                    (
                        g_base,
                        running,
                        row_sum,
                        scale_softmax_log2,
                        margin_score,
                        Int32(1),
                    ),
                    (tStS, tScS, sSparseMaskMetaWork, sMaxRelay, sCorrDelta),
                    (
                        mma_s_consumer,
                        stats_handle,
                        relay_out_producer,
                        p_ready_producer,
                    ),
                    False,
                    False,
                    row_args=row_args,
                )
                stats_handle = s_corr_producer.acquire_and_advance()
            elif cutlass.const_expr(self.defer_wg1_relay):
                # At most one trip (t == 0, step 1): its relay is the
                # step-zero publish of group 0, consumed inside the step.
                if step < n_block_steps:
                    do_pub = Int32(1) if t + Int32(1) < trips else Int32(0)
                    (
                        running,
                        row_sum,
                        mma_s_consumer,
                        relay_out_producer,
                        p_ready_producer,
                        relay_in_consumer,
                    ) = self.softmax_step(
                        1,
                        (
                            g_base,
                            running,
                            row_sum,
                            scale_softmax_log2,
                            margin_score,
                            do_pub,
                        ),
                        (tStS, tScS, sSparseMaskMetaWork, sMaxRelay, sCorrDelta),
                        (
                            mma_s_consumer,
                            stats_handle,
                            relay_out_producer,
                            p_ready_producer,
                        ),
                        False,
                        False,
                        row_args=row_args,
                        deferred_relay=relay_in_consumer,
                    )
                    stats_handle = s_corr_producer.acquire_and_advance()
                else:
                    relayed, relay_in_consumer = self._consume_relay(
                        relay_in_consumer, sMaxRelay, 0,
                        row_args=row_args,
                    )
            else:
                if step < n_block_steps:
                    do_pub = Int32(1) if t + Int32(1) < trips else Int32(0)
                    (
                        running,
                        row_sum,
                        mma_s_consumer,
                        relay_out_producer,
                        p_ready_producer,
                    ) = self.softmax_step(
                        1,
                        (
                            g_base,
                            running,
                            row_sum,
                            scale_softmax_log2,
                            margin_score,
                            do_pub,
                        ),
                        (tStS, tScS, sSparseMaskMetaWork, sMaxRelay, sCorrDelta),
                        (
                            mma_s_consumer,
                            stats_handle,
                            relay_out_producer,
                            p_ready_producer,
                        ),
                        False,
                        False,
                        row_args=row_args,
                    )
                    stats_handle = s_corr_producer.acquire_and_advance()

        # Tile end: publish this group's final (m_g, sum_g).
        # Both groups must finish their last QK before final stats can
        # safely overwrite the dead tail of the aliased Q allocation.
        # This rendezvous also completes the final relay exchange.
        self.relay_tile_barrier.arrive_and_wait()
        if cutlass.const_expr(self.strided_groups):
            # Each thread holds a partial sum over its columns of the row.
            if cutlass.const_expr(self.head_groups == 2):
                row_sum = row_sum + cute.arch.shuffle_sync_bfly(row_sum, offset=2)
            else:
                row_sum = row_sum + cute.arch.shuffle_sync_bfly(row_sum, offset=1)
                row_sum = row_sum + cute.arch.shuffle_sync_bfly(row_sum, offset=2)
            if row_args[2]:
                sFinalStats[wg, stats_row, 0] = running
                sFinalStats[wg, stats_row, 1] = row_sum
        else:
            sFinalStats[wg, thread_idx, 0] = running
            sFinalStats[wg, thread_idx, 1] = row_sum
        cute.arch.fence_view_async_shared()
        sum_handle.commit()
        if cutlass.const_expr(self.flush_terminal_stats):
            # Restore the terminal stats event consumed by the correction
            # role before its deferred TMA-store drain.
            stats_handle.commit()
        # End-of-schedule: retain the extra S-stage ownership drain. Split
        # variants leave the pre-acquired stats slot unused; unsplit flushes it.
        tail_s_handle = mma_s_consumer.wait_and_advance()
        tail_s_handle.release()
        if cutlass.const_expr(self.flush_terminal_stats):
            if cutlass.const_expr(self.progressive_merge and wg == 0):
                # The first warpgroup merges next: it does not wait for the
                # correction role's terminal stats releases (CTA-local
                # barriers of a CTA that outlives them).
                pass
            else:
                s_corr_producer.tail()

    @cute.jit
    def _step0_local_tail(
        self,
        local_args: Tuple,
        stage_index: Int32,
        local_entry: Int32,
        local_valid: Int32,
    ) -> Tuple:
        """Locate step zero's local block for _clear_local_block_tail.

        Reordered step zero (KV ring stage stage_index) holds the final source
        step, whose final live entry local_entry ((topk_len - 1) % 8, or -1
        without live entries) is the row's local block with local_valid
        visible tokens. The segment is -1 when nothing needs clearing.
        """
        segment = Int32(-1)
        if local_valid < Int32(self.sparse_block_size):
            segment = local_entry
        return (local_args[0], local_args[1], stage_index, segment, local_valid)

    @cute.jit
    def _clear_local_block_tail(self, local_tail: Tuple, thread_idx: Int32) -> None:
        """Zero the V bytes of the local block's tokens past the visible ones.

        Tokens after a row's position may lie past its request's KV length on
        the request's last page, whose cache bytes are stale (possibly NaN).
        Their scores are masked to zero probability, but 0 x NaN is NaN in the
        PV product, so step zero's softmax group clears their V rows in the KV
        stage after its S wait (QK0 has consumed the stage) and fences the
        stores to the async proxy before its first P-ready commit, which
        orders them before PV0. Thread i clears 16-byte units of token
        i / 8's V rows; the rows are whole 64-byte K/V chunks, which the SW64
        stage swizzle permutes only within themselves, so the unswizzled row
        offset addresses every unit of the row.
        """
        sKVUnits, kv_layout, stage_index, segment, local_valid = local_tail
        unit_bytes: cutlass.Constexpr[int] = 16
        units_per_row: cutlass.Constexpr[int] = (
            self.k_tile * (self.k_dtype.width // 8) // unit_bytes
        )
        v_first_row: cutlass.Constexpr[int] = (
            self.head_dim - self.head_dim_v
        ) // self.k_tile
        v_units: cutlass.Constexpr[int] = (
            self.head_dim_v // self.k_tile
        ) * units_per_row
        threads_per_token: cutlass.Constexpr[int] = (
            self.threads_per_warp * self.softmax_stats_warps // self.sparse_block_size
        )
        token = thread_idx // Int32(threads_per_token)
        part = thread_idx % Int32(threads_per_token)
        if segment >= Int32(0) and token >= local_valid:
            rZero = cute.make_rmem_tensor((unit_bytes // 4,), Int32)
            for w in cutlass.range_constexpr(unit_bytes // 4):
                rZero[w] = Int32(0)
            zero_atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(),
                Int32,
                num_bits_per_copy=unit_bytes * 8,
            )
            for i in cutlass.range_constexpr(
                (v_units + threads_per_token - 1) // threads_per_token
            ):
                unit = part + Int32(i * threads_per_token)
                if unit < Int32(v_units):
                    offset = self._kv_stage_offset(
                        kv_layout,
                        (unit % Int32(units_per_row)) * Int32(unit_bytes),
                        token,
                        Int32(v_first_row) + unit // Int32(units_per_row),
                        stage_index,
                        segment,
                    )
                    cute.copy(
                        zero_atom, rZero, sKVUnits[None, offset // Int32(unit_bytes)]
                    )

    @cute.jit
    def _kv_stage_offset(
        self,
        kv_layout,
        col: Int32,
        token: Int32,
        chunk: Int32,
        stage_index: Int32,
        segment: Int32,
    ) -> Int32:
        """Element offset of (feature col, token, K64 chunk) of block segment
        ``segment`` in KV ring stage ``stage_index`` under the gather layout
        (the 4-D block layout splits the token into its half explicitly)."""
        half_tok = token % Int32(self.half_block_tokens)
        half = token // Int32(self.half_block_tokens)
        if cutlass.const_expr(self.kv_block_tma_4d):
            return cute.crd2idx(
                (col, half_tok, chunk, half, (stage_index, segment)), kv_layout
            )
        return cute.crd2idx(
            (col, (half_tok, half), chunk, (stage_index, segment)), kv_layout
        )

    @cute.jit
    def _local_tail_zero_units(self, local_tail: Tuple, thread_idx: Int32) -> Tuple:
        """(shared address, enable) of the two 16-byte V units that
        _clear_local_block_tail zeroes for thread_idx, for the strided
        softmax's fused TMEM load (_tmem_ld_pair_f32_zero_tail). Depends only
        on launch-step metadata, so it is computed before the S wait."""
        sKVUnits, kv_layout, stage_index, segment, local_valid = local_tail
        unit_bytes: cutlass.Constexpr[int] = 16
        units_per_row: cutlass.Constexpr[int] = (
            self.k_tile * (self.k_dtype.width // 8) // unit_bytes
        )
        v_first_row: cutlass.Constexpr[int] = (
            self.head_dim - self.head_dim_v
        ) // self.k_tile
        v_units: cutlass.Constexpr[int] = (
            self.head_dim_v // self.k_tile
        ) * units_per_row
        threads_per_token: cutlass.Constexpr[int] = (
            self.threads_per_warp * self.softmax_stats_warps // self.sparse_block_size
        )
        assert (v_units + threads_per_token - 1) // threads_per_token == 2, (
            "the fused tail clear covers two units per thread"
        )
        token = thread_idx // Int32(threads_per_token)
        part = thread_idx % Int32(threads_per_token)
        in_tail = Int32(1) if segment >= Int32(0) else Int32(0)
        in_tail = in_tail if token >= local_valid else Int32(0)
        base = Int32(sKVUnits.iterator.toint())
        rAddr = cute.make_rmem_tensor((2,), Int32)
        rOn = cute.make_rmem_tensor((2,), Int32)
        for i in cutlass.range_constexpr(2):
            unit = part + Int32(i * threads_per_token)
            rOn[i] = in_tail if unit < Int32(v_units) else Int32(0)
            offset = self._kv_stage_offset(
                kv_layout,
                (unit % Int32(units_per_row)) * Int32(unit_bytes),
                token,
                Int32(v_first_row) + unit // Int32(units_per_row),
                stage_index,
                segment,
            )
            rAddr[i] = base + (offset // Int32(unit_bytes)) * Int32(unit_bytes)
        return rAddr[0], rOn[0], rAddr[1], rOn[1]

    @cute.jit
    def _step0_mask_words(
        self,
        local_valid: Int32,
        topk_len: Int32,
        n_block_steps: Int32,
    ):
        # The unsplit step-zero masks of _build_paged_step0_mask, one 32-bit
        # word per 32-column chunk: reordered step zero holds source step
        # n - 1, whose entries before the final live one are full, the final
        # live one keeps local_valid tokens, and padding is cleared.
        source_base = (n_block_steps - Int32(1)) * Int32(self.gather_blocks_per_tile)
        last_live = topk_len - Int32(1)
        words = []
        for chunk in cutlass.range_constexpr(self.sparse_mask_chunks):
            entry0 = source_base + Int32(chunk * 2)
            entry1 = entry0 + Int32(1)
            valid0 = (
                Int32(self.sparse_block_size)
                if entry0 < last_live
                else (local_valid if entry0 == last_live else Int32(0))
            )
            valid1 = (
                Int32(self.sparse_block_size)
                if entry1 < last_live
                else (local_valid if entry1 == last_live else Int32(0))
            )
            mask0 = (Uint32(1) << Uint32(valid0)) - Uint32(1)
            mask1 = (Uint32(1) << Uint32(valid1)) - Uint32(1)
            words.append(mask0 | (mask1 << Uint32(self.sparse_block_size)))
        return words

    @cute.jit
    def softmax_role_multi_row(
        self,
        wg: cutlass.Constexpr[int],
        value_args: Tuple,
        tensor_args: Tuple,
        pipeline_args: Tuple,
        context_args: Tuple,
        mr_args: Tuple,
    ) -> None:
        # softmax_role over every row of a multi-row CTA. Each row restarts
        # the online softmax (running max, row sum, relay chain) at its own
        # step zero; the S, stats, relay, P-ready and final-stat pipelines
        # continue across rows. The tile rendezvous at each row end also
        # completes that row's relay exchange before the next row publishes.
        (
            scale_softmax_log2,
            margin_score,
        ) = value_args
        (
            tStS,
            sSparseMaskMeta,
            sNBlockSteps,
            sMaxRelay,
            sCorrDelta,
            sFinalStats,
        ) = tensor_args
        (
            mma_s_consumer,
            s_corr_producer,
            relay_out_producer,
            relay_in_consumer,
            sum_producer,
            p_ready_producer,
        ) = pipeline_args
        thr_mma_qk, split_idx, head_group, local_args = context_args
        mr_n_rows, mr_sched, mTopkLength, mLocalValidTokens = mr_args
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * self.softmax_stats_warps)
        stats_handle = s_corr_producer.acquire_and_advance()
        sSparseMaskMetaWork = sSparseMaskMeta[Int32(0), None]
        cS = cute.make_identity_tensor((self.mma_tiler_qk[0], self.mma_tiler_qk[1]))
        tScS = thr_mma_qk.partition_C(cS)
        running = Float32(-3.4028234663852886e38)
        row_sum = Float32(0.0)
        relayed = Float32(-3.4028234663852886e38)
        g_base = Float32(-3.4028234663852886e38)
        # Group 0 loads each row's plan-owned local-valid count one row ahead,
        # so the step-zero mask of a row never waits on a global round trip.
        local_valid_next = Int32(0)
        # Ring position of the row's step zero: rows follow each other in the
        # KV ring, every row after the first preceded by its Q stage.
        ring_step0 = Int32(0)
        if cutlass.const_expr(wg == 0):
            if mr_n_rows > Int32(0):
                first_row, _ = self._mr_row(Int32(0), mr_sched)
                local_valid_next = mLocalValidTokens[first_row]
        for row_k in cutlass.range(0, mr_n_rows, 1, unroll=1):
            mr_row, topk_len = self._mr_row(row_k, mr_sched)
            n_block_steps = self._get_n_block_steps(topk_len)
            trips = (n_block_steps + Int32(1)) // Int32(2)
            running = Float32(-3.4028234663852886e38)
            row_sum = Float32(0.0)
            if cutlass.const_expr(wg == 0):
                local_valid = local_valid_next
                if row_k + Int32(1) < mr_n_rows:
                    next_row, _ = self._mr_row(row_k + Int32(1), mr_sched)
                    local_valid_next = mLocalValidTokens[next_row]
                mask_words = self._step0_mask_words(local_valid, topk_len, n_block_steps)
                local_tail = self._step0_local_tail(
                    local_args,
                    ring_step0 % Int32(self.kv_stage),
                    (topk_len - Int32(1)) & Int32(self.gather_blocks_per_tile - 1)
                    if topk_len > Int32(0)
                    else Int32(-1),
                    local_valid,
                )
                ring_step0 = ring_step0 + n_block_steps + Int32(1)
                (
                    running,
                    row_sum,
                    mma_s_consumer,
                    relay_out_producer,
                    p_ready_producer,
                ) = self.softmax_step(
                    0,
                    (
                        running,
                        running,
                        row_sum,
                        scale_softmax_log2,
                        margin_score,
                        Int32(1),
                    ),
                    (tStS, tScS, sSparseMaskMetaWork, sMaxRelay, sCorrDelta),
                    (
                        mma_s_consumer,
                        stats_handle,
                        relay_out_producer,
                        p_ready_producer,
                    ),
                    True,
                    True,
                    mask_words=mask_words,
                    local_tail=local_tail,
                )
                stats_handle = s_corr_producer.acquire_and_advance()
            # Group 1's step 1 is its loop body at t = 0 (same relay source,
            # predicate and publish flag), so the role keeps one inlined copy
            # of its softmax step: a smaller per-row instruction footprint.
            for t in cutlass.range(1 - wg, trips, 1, unroll=1):
                step = 2 * t + wg
                relayed, relay_in_consumer = self._consume_relay(
                    relay_in_consumer, sMaxRelay, 1 - wg
                )
                if cutlass.const_expr(wg == 1 and self.mr_relay_early):
                    if t + Int32(1) == trips:
                        # Group 1 has read the row's last group-0 relay: group
                        # 0 may publish the next row's step-zero max (the row
                        # end rendezvous below waits for this arrive only).
                        self.relay_tile_barrier.arrive()
                g_base = cute.arch.fmax(running, relayed)
                if cutlass.const_expr(wg == 0):
                    (
                        running,
                        row_sum,
                        mma_s_consumer,
                        relay_out_producer,
                        p_ready_producer,
                    ) = self.softmax_step(
                        0,
                        (
                            g_base,
                            running,
                            row_sum,
                            scale_softmax_log2,
                            margin_score,
                            Int32(1),
                        ),
                        (tStS, tScS, sSparseMaskMetaWork, sMaxRelay, sCorrDelta),
                        (
                            mma_s_consumer,
                            stats_handle,
                            relay_out_producer,
                            p_ready_producer,
                        ),
                        False,
                        False,
                    )
                    stats_handle = s_corr_producer.acquire_and_advance()
                else:
                    if step < n_block_steps:
                        do_pub = Int32(1) if t + Int32(1) < trips else Int32(0)
                        (
                            running,
                            row_sum,
                            mma_s_consumer,
                            relay_out_producer,
                            p_ready_producer,
                        ) = self.softmax_step(
                            1,
                            (
                                g_base,
                                running,
                                row_sum,
                                scale_softmax_log2,
                                margin_score,
                                do_pub,
                            ),
                            (tStS, tScS, sSparseMaskMetaWork, sMaxRelay, sCorrDelta),
                            (
                                mma_s_consumer,
                                stats_handle,
                                relay_out_producer,
                                p_ready_producer,
                            ),
                            False,
                            False,
                        )
                        stats_handle = s_corr_producer.acquire_and_advance()
            # Row end: group 0 publishes the next row's relay only after group
            # 1 consumed this row's last one (group 1 arrived right after that
            # read, ahead of its last step), so group 0 starts the next row's
            # step zero without waiting for group 1's last softmax step. Group
            # 1 needs no rendezvous: its next relay read waits for group 0's
            # next publication, which follows group 0's own last relay read.
            if cutlass.const_expr(wg == 0 or not self.mr_relay_early):
                self.relay_tile_barrier.arrive_and_wait()
            sum_handle = sum_producer.acquire_and_advance()
            sFinalStats[wg, thread_idx, 0] = running
            sFinalStats[wg, thread_idx, 1] = row_sum
            cute.arch.fence_view_async_shared()
            sum_handle.commit()
        # Restore the terminal stats event consumed by the correction role
        # before its deferred TMA-store drain, then drain the extra S stage.
        stats_handle.commit()
        tail_s_handle = mma_s_consumer.wait_and_advance()
        tail_s_handle.release()
        s_corr_producer.tail()

    @cute.jit
    def store_p_range(
        self,
        thread_idx: Int32,
        tStS_slice: cute.Tensor,
        tScS_slice: cute.Tensor,
        p_iterator,
        p_rmem_word_iterator,
        start_col: cutlass.Constexpr[int],
        num_cols: cutlass.Constexpr[int],
    ) -> None:
        # Store a contiguous packed-E4M3 P range in TMEM-column units.
        p_range_layout = cute.composition(
            tStS_slice.layout,
            cute.make_layout((tStS_slice.shape[0], num_cols)),
        )
        tP_range = cute.make_tensor(
            p_iterator + start_col,
            p_range_layout,
        )
        c_range_layout = cute.composition(
            tScS_slice.layout,
            cute.make_layout((tScS_slice.shape[0], num_cols)),
        )
        cP_range = cute.make_tensor(tScS_slice.iterator, c_range_layout)
        # Repetition is restricted to powers of two.  Split variants keep
        # Rep8 for their asymmetric per-CTA ranges (8+24 / 16+16 / 24+8).
        # The unsplit variant always publishes two aligned 16-column halves,
        # so Rep16 halves its TMEM-store issue count without moving either
        # midpoint/full ownership fence.
        store_rep = self.p_store_repetition
        store_atom = cute.make_copy_atom(
            tcgen05.St32x32bOp(tcgen05.Repetition(store_rep)),
            self.qk_acc_dtype,
        )
        tiled_store = tcgen05.make_tmem_copy(store_atom, tP_range)
        thr_store = tiled_store.get_slice(thread_idx)
        tP_dst = thr_store.partition_D(tP_range)
        cP_src = thr_store.partition_S(cP_range)
        rP_src = cute.make_tensor(
            p_rmem_word_iterator + start_col,
            cP_src.shape,
        )
        cute.copy(tiled_store, rP_src, tP_dst)

    def softmax_step(
        self,
        wg,
        value_args,
        tensor_args,
        pipeline_args,
        apply_score_mask,
        first_step,
        row_args=None,
        mask_words=None,
        local_tail=None,
        deferred_relay=None,
    ):
        # Trace-time dispatch: strided head groups exponentiate owned rows only.
        if self.strided_groups:
            return self._softmax_step_strided(
                wg,
                value_args,
                tensor_args,
                pipeline_args,
                row_args,
                apply_score_mask,
                first_step,
                local_tail,
                deferred_relay,
            )
        assert deferred_relay is None
        return self._softmax_step_dense(
            wg,
            value_args,
            tensor_args,
            pipeline_args,
            apply_score_mask,
            first_step,
            mask_words,
            local_tail,
        )

    @cute.jit
    def _softmax_step_dense(
        self,
        wg: cutlass.Constexpr[int],
        value_args: Tuple,
        tensor_args: Tuple,
        pipeline_args: Tuple,
        apply_score_mask: cutlass.Constexpr[bool],
        first_step: cutlass.Constexpr[bool],
        mask_words=None,
        local_tail=None,
    ) -> Tuple[
        Float32,
        Float32,
        pipeline.PipelineConsumer,
        pipeline.PipelineProducer,
        pipeline.PipelineProducer,
    ]:
        # One owned step of a softmax group (stage = wg). Lazy-rebase online
        # softmax over the coupled global max chain: g_base is the previous
        # step's published max (own running or the other group's relay, maxed
        # in the role); the max only moves when this tile exceeds g_base by
        # the rebase margin, so the correction group's O rescale is a no-op
        # almost every step. P is quantized with the shrunk e4m3 bias
        # (log2(448) - margin) so a stale max never overflows. The
        # correction delta crosses through the SMEM ring. The group's own
        # row_sum is rescaled from its own previous reference. S is released
        # after the P store (implicit P-ready).
        (
            g_base,
            own_running,
            row_sum,
            scale_softmax_log2,
            margin_score,
            do_publish,
        ) = value_args
        (
            tStS,
            tScS,
            sSparseMaskMeta,
            sMaxRelay,
            sCorrDelta,
        ) = tensor_args
        (
            mma_s_consumer,
            stats_handle,
            relay_out_producer,
            p_ready_producer,
        ) = pipeline_args
        tidx, _, _ = cute.arch.thread_idx()
        thread_idx = tidx % (self.threads_per_warp * self.softmax_stats_warps)
        s_handle = mma_s_consumer.wait_and_advance()
        if cutlass.const_expr(local_tail is not None):
            self._clear_local_block_tail(local_tail, thread_idx)
        tStS_slice = tStS[(None, None), 0, 0, wg]
        tScS_slice = tScS[(None, None), 0, 0]
        if cutlass.const_expr(self.use_tmem_load_reduce and not apply_score_mask):
            # Full score tiles need both the 128 values and their row max.
            # LdRed returns one maximum per 32-column chunk alongside the
            # ordinary TMEM load, deleting the four serial max scans below.
            tmem_load_reduce_atom = cute.make_copy_atom(
                tcgen05.LdRed32x32bOp(
                    tcgen05.Repetition(self.tmem_load_reduce_repetition)
                ),
                self.qk_acc_dtype,
            )
            tmem_tiled_load = tcgen05.make_tmem_copy(tmem_load_reduce_atom, tStS_slice)
            thr_load = tmem_tiled_load.get_slice(thread_idx)
            tTMEM_LOADtS = thr_load.partition_S(tStS_slice)
            tTMEM_LOADcS = thr_load.partition_D(tScS_slice)
            tTMEM_LOADrS = cute.make_rmem_tensor(tTMEM_LOADcS.shape, self.qk_acc_dtype)
            # Derive the reduction-result layout from the tiled copy;
            # this uses the SM100-family Rep64 reduction layout.
            tTMEM_LOADrMax = cute.make_rmem_tensor(
                cute.make_layout(
                    (
                        1,
                        tTMEM_LOADcS.shape[1],
                        tTMEM_LOADcS.shape[2],
                    )
                ),
                self.qk_acc_dtype,
            )
            cute.copy(
                tmem_tiled_load,
                tTMEM_LOADtS,
                (tTMEM_LOADrS, tTMEM_LOADrMax),
            )
        else:
            tmem_load_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(
                    tcgen05.Repetition(self.softmax_tmem_load_repetition)
                ),
                self.qk_acc_dtype,
            )
            tmem_tiled_load = tcgen05.make_tmem_copy(tmem_load_atom, tStS_slice)
            thr_load = tmem_tiled_load.get_slice(thread_idx)
            tTMEM_LOADtS = thr_load.partition_S(tStS_slice)
            tTMEM_LOADcS = thr_load.partition_D(tScS_slice)
            tTMEM_LOADrS = cute.make_rmem_tensor(tTMEM_LOADcS.shape, self.qk_acc_dtype)
            cute.copy(tmem_tiled_load, tTMEM_LOADtS, tTMEM_LOADrS)
        cute.arch.fence_view_async_tmem_load()
        if cutlass.const_expr(apply_score_mask):
            if cutlass.const_expr(mask_words is not None):
                # Multi-row CTAs compute the step-zero mask in registers.
                mask_r2p_lambda(
                    tTMEM_LOADrS,
                    lambda s: mask_words[s],
                    rank1=True,
                )
            else:
                mask_r2p_lambda(
                    tTMEM_LOADrS,
                    lambda s: self._sparse_score_bitmask(sSparseMaskMeta, s),
                    rank1=True,
                )
        if cutlass.const_expr(self.use_tmem_load_reduce and not apply_score_mask):
            tile_max = cute.arch.fmax(tTMEM_LOADrMax[0, 0, 0], tTMEM_LOADrMax[0, 0, 1])
        else:
            max_frg_tile = cute.size(tTMEM_LOADrS) // 4
            tTMEM_LOADrS_max = cute.logical_divide(
                tTMEM_LOADrS,
                cute.make_layout(max_frg_tile),
            )
            # The masked-row reduction uses Blackwell's three-source
            # max to halve the serial comparison train.  Keep four
            # independent chains so the compiler can issue them in
            # parallel, then merge with one binary and one ternary max.
            tile_max_0 = fmax(tTMEM_LOADrS_max[0, 0], tTMEM_LOADrS_max[1, 0])
            tile_max_1 = fmax(tTMEM_LOADrS_max[0, 1], tTMEM_LOADrS_max[1, 1])
            tile_max_2 = fmax(tTMEM_LOADrS_max[0, 2], tTMEM_LOADrS_max[1, 2])
            tile_max_3 = fmax(tTMEM_LOADrS_max[0, 3], tTMEM_LOADrS_max[1, 3])
            for j in cutlass.range_constexpr(
                2, cute.size(tTMEM_LOADrS_max, mode=[0]), 2
            ):
                tile_max_0 = fmax(
                    tile_max_0,
                    tTMEM_LOADrS_max[j, 0],
                    tTMEM_LOADrS_max[j + 1, 0],
                )
                tile_max_1 = fmax(
                    tile_max_1,
                    tTMEM_LOADrS_max[j, 1],
                    tTMEM_LOADrS_max[j + 1, 1],
                )
                tile_max_2 = fmax(
                    tile_max_2,
                    tTMEM_LOADrS_max[j, 2],
                    tTMEM_LOADrS_max[j + 1, 2],
                )
                tile_max_3 = fmax(
                    tile_max_3,
                    tTMEM_LOADrS_max[j, 3],
                    tTMEM_LOADrS_max[j + 1, 3],
                )
            tile_max_0 = fmax(tile_max_0, tile_max_1)
            tile_max = fmax(tile_max_0, tile_max_2, tile_max_3)
        # Lazy rebase: the chain only moves on a real excursion.
        new_max = tile_max if tile_max > g_base + margin_score else g_base

        # Correction discards step zero's stats token because PV0 overwrites
        # the uninitialized O accumulator. Preserve the ring event while
        # omitting that step's otherwise-unused delta write. The FP32 SMEM
        # slot carries the single-rounded subtraction g_base - new_max.
        if cutlass.const_expr(not first_step):
            sCorrDelta[wg, stats_handle.index, thread_idx] = g_base - new_max
        # Publish the running max for the other group now (pre-exp): the
        # reader's wait is then covered by the natural QK stage offset. A
        # post-step publish serializes the two groups on each other's full
        # step body. Both publications are generic-proxy shared stores read
        # by generic loads; each thread's barrier arrive (release) orders
        # them, so no async-proxy fence precedes the commits.
        if do_publish != 0:
            sMaxRelay[wg, thread_idx] = new_max
        stats_handle.commit()
        if do_publish != 0:
            relay_out_producer.commit()
            relay_out_producer.advance()

        scale = scale_softmax_log2
        max_offset = Float32(self.p_log2_bias)
        minus_row_max_scale = (0.0 - new_max) * scale + max_offset
        ex2_frg_tile = 32
        ex2_frg_cnt = cute.size(tTMEM_LOADrS) // ex2_frg_tile
        tTMEM_LOADrS_ex2 = cute.logical_divide(
            tTMEM_LOADrS, cute.make_layout(ex2_frg_tile)
        )
        tTMEM_STORErP = cute.make_rmem_tensor(tTMEM_LOADrS.shape, self.q_dtype)
        tTMEM_STORErP_ex2 = cute.logical_divide(
            tTMEM_STORErP, cute.make_layout(ex2_frg_tile)
        )
        # The reference protocol acquires a full+empty slot. The one-way
        # protocol only publishes full events, so it has no producer-side
        # acquire and removes the midpoint tcgen05.commit entirely.
        stream_p_iterator = tStS_slice.iterator + self.tile_p_like_fp32
        stream_rmem_word_iterator = cute.recast_ptr(
            tTMEM_STORErP.iterator,
            dtype=self.qk_acc_dtype,
        )
        stream_first_cols = self.pv_stream_split_k // 4
        stream_tail_cols = stream_first_cols
        if cutlass.const_expr(True):
            # Fold the FP32 row sum into the exp2/E4M3 stream with four
            # independent accumulation chains, interleaved inside every
            # fragment (pair k of a fragment feeds chain (k / 2) % 4), so a
            # fragment's adds form four short dependency chains instead of
            # one serial chain; the deferred_sum_fragments add after the P
            # stores. The chain order is fixed (FP32 throughout).
            # The first-step prior is exactly zero, so its underflowed
            # correction multiply is an identity on that zero state.
            if cutlass.const_expr(not first_step):
                own_corr = cute.math.exp2(
                    scale_softmax_log2 * (own_running - new_max), fastmath=True
                )
                row_sum *= own_corr
            local_row_sum_0 = (row_sum, 0.0)
            local_row_sum_1 = (0.0, 0.0)
            local_row_sum_2 = (0.0, 0.0)
            local_row_sum_3 = (0.0, 0.0)
        for j in cutlass.range_constexpr(ex2_frg_cnt):
            for k in cutlass.range_constexpr(0, ex2_frg_tile, 2):
                (
                    tTMEM_LOADrS_ex2[k, j],
                    tTMEM_LOADrS_ex2[k + 1, j],
                ) = cute.arch.fma_packed_f32x2(
                    (
                        tTMEM_LOADrS_ex2[k, j],
                        tTMEM_LOADrS_ex2[k + 1, j],
                    ),
                    (scale, scale),
                    (minus_row_max_scale, minus_row_max_scale),
                )
                tTMEM_LOADrS_ex2[k, j] = cute.math.exp2(
                    tTMEM_LOADrS_ex2[k, j], fastmath=True
                )
                tTMEM_LOADrS_ex2[k + 1, j] = cute.math.exp2(
                    tTMEM_LOADrS_ex2[k + 1, j], fastmath=True
                )
                if cutlass.const_expr(j not in self.deferred_sum_fragments):
                    exp_pair = (
                        tTMEM_LOADrS_ex2[k, j],
                        tTMEM_LOADrS_ex2[k + 1, j],
                    )
                    sum_chain: cutlass.Constexpr[int] = (k // 2) % 4
                    if cutlass.const_expr(sum_chain == 0):
                        local_row_sum_0 = cute.arch.add_packed_f32x2(
                            local_row_sum_0, exp_pair
                        )
                    elif cutlass.const_expr(sum_chain == 1):
                        local_row_sum_1 = cute.arch.add_packed_f32x2(
                            local_row_sum_1, exp_pair
                        )
                    elif cutlass.const_expr(sum_chain == 2):
                        local_row_sum_2 = cute.arch.add_packed_f32x2(
                            local_row_sum_2, exp_pair
                        )
                    else:
                        local_row_sum_3 = cute.arch.add_packed_f32x2(
                            local_row_sum_3, exp_pair
                        )
            # Let the second packed-fp8 conversion merge into the
            # first pair's destination word.  Materialize the same four-value
            # unit directly: two exact RN/satfinite e4m3x2 conversions and one
            # 32-bit result, instead of pair conversion followed by PRMT.
            p_word = cute.recast_tensor(tTMEM_STORErP_ex2[None, j], Int32)
            for word in cutlass.range_constexpr(ex2_frg_tile // 4):
                base = word * 4
                p_word[word] = cvt_fp8x4_e4m3_f32(
                    tTMEM_LOADrS_ex2[base + 0, j],
                    tTMEM_LOADrS_ex2[base + 1, j],
                    tTMEM_LOADrS_ex2[base + 2, j],
                    tTMEM_LOADrS_ex2[base + 3, j],
                )
            if cutlass.const_expr(j + 1 == self.pv_stream_split_k // 32):
                self.store_p_range(
                    thread_idx,
                    tStS_slice,
                    tScS_slice,
                    stream_p_iterator,
                    stream_rmem_word_iterator,
                    0,
                    stream_first_cols,
                )
                cute.arch.fence_view_async_tmem_store()
                if cutlass.const_expr(local_tail is not None):
                    # The cleared V rows reach PV0 (async proxy) behind this commit.
                    cute.arch.fence_view_async_shared()
                p_ready_producer.commit()
                p_ready_producer.advance()
        self.store_p_range(
            thread_idx,
            tStS_slice,
            tScS_slice,
            stream_p_iterator,
            stream_rmem_word_iterator,
            stream_tail_cols,
            self.tile_p_like_fp32 - stream_tail_cols,
        )
        cute.arch.fence_view_async_tmem_store()
        # Full S ownership remains protected until the second half lands.
        s_handle.release()
        # Deferred row-sum adds: the same chain of every pair and, per chain,
        # the same fragment order as the in-stream adds above.
        for j in cutlass.range_constexpr(ex2_frg_cnt):
            if cutlass.const_expr(j in self.deferred_sum_fragments):
                for k in cutlass.range_constexpr(0, ex2_frg_tile, 2):
                    exp_pair = (
                        tTMEM_LOADrS_ex2[k, j],
                        tTMEM_LOADrS_ex2[k + 1, j],
                    )
                    sum_chain: cutlass.Constexpr[int] = (k // 2) % 4
                    if cutlass.const_expr(sum_chain == 0):
                        local_row_sum_0 = cute.arch.add_packed_f32x2(
                            local_row_sum_0, exp_pair
                        )
                    elif cutlass.const_expr(sum_chain == 1):
                        local_row_sum_1 = cute.arch.add_packed_f32x2(
                            local_row_sum_1, exp_pair
                        )
                    elif cutlass.const_expr(sum_chain == 2):
                        local_row_sum_2 = cute.arch.add_packed_f32x2(
                            local_row_sum_2, exp_pair
                        )
                    else:
                        local_row_sum_3 = cute.arch.add_packed_f32x2(
                            local_row_sum_3, exp_pair
                        )
        if cutlass.const_expr(True):
            local_row_sum_0 = cute.arch.add_packed_f32x2(
                local_row_sum_0, local_row_sum_1
            )
            local_row_sum_2 = cute.arch.add_packed_f32x2(
                local_row_sum_2, local_row_sum_3
            )
            local_row_sum_0 = cute.arch.add_packed_f32x2(
                local_row_sum_0, local_row_sum_2
            )
            row_sum = local_row_sum_0[0] + local_row_sum_0[1]
        return (
            new_max,
            row_sum,
            mma_s_consumer,
            relay_out_producer,
            p_ready_producer,
        )

    @cute.jit
    def _strided_row_args(self, thread_idx: Int32, head_group: Int32) -> Tuple:
        """Owned-row geometry of one softmax thread under strided head groups.

        Returns (row, delta_row, primary, gsub, lane_bit, mask_shift, taddr):
        row is the owned TMEM row this thread computes, delta_row the row whose
        correction delta it publishes (its own row for the primary thread of
        the row, otherwise a row outside the group, published as zero),
        taddr the TMEM lane base of the 16-lane half holding the owned rows.
        """
        lane = thread_idx % Int32(32)
        quad_row = (thread_idx // Int32(32)) * Int32(32)
        row = Int32(0)
        delta_row = Int32(0)
        primary = lane == Int32(0)
        gsub = Int32(0)
        lane_bit = Int32(0)
        mask_shift = Int32(0)
        half = Int32(0)
        if cutlass.const_expr(self.head_groups == 2):
            # .16x64b: lane L of the half -> threads 4 (L % 8) + (L / 8)
            # (+2), columns 2 c + ((lane / 2) & 1).
            half = head_group
            lrow = lane // Int32(4) + (lane % Int32(2)) * Int32(8)
            parity = (lane // Int32(2)) % Int32(2)
            row = quad_row + half * Int32(16) + lrow
            primary = parity == Int32(0)
            other_row = quad_row + (Int32(1) - half) * Int32(16) + lrow
            delta_row = row if primary else other_row
            lane_bit = parity
            mask_shift = parity
        else:
            # .16x256b: lanes l and l + 8 of the half -> threads 4 l + k,
            # columns 8 c + 2 k + {0, 1}; the group's row is l + 8 gsub.
            half = head_group // Int32(2)
            gsub = head_group % Int32(2)
            l = lane // Int32(4)
            k = lane % Int32(4)
            row = quad_row + half * Int32(16) + gsub * Int32(8) + l
            primary = k == Int32(0)
            delta_row = row
            if k == Int32(1):
                delta_row = quad_row + half * Int32(16) + (Int32(1) - gsub) * Int32(8) + l
            if k == Int32(2):
                delta_row = quad_row + (Int32(1) - half) * Int32(16) + l
            if k == Int32(3):
                delta_row = quad_row + (Int32(1) - half) * Int32(16) + Int32(8) + l
            lane_bit = k % Int32(2)
            mask_shift = k * Int32(2)
        taddr = (quad_row + half * Int32(16)) << Int32(16)
        return (row, delta_row, primary, gsub, lane_bit, mask_shift, taddr)

    @cute.jit
    def _softmax_step_strided(
        self,
        wg: cutlass.Constexpr[int],
        value_args: Tuple,
        tensor_args: Tuple,
        pipeline_args: Tuple,
        row_args: Tuple,
        apply_score_mask: cutlass.Constexpr[bool],
        first_step: cutlass.Constexpr[bool],
        local_tail=None,
        deferred_relay=None,
    ) -> Tuple:
        # The dense step's lazy-rebase protocol on the owned rows only. Each
        # owned row is split over two (.16x64b) or four (.16x256b) threads;
        # their tile maxima meet through butterfly shuffles, each keeps a
        # partial row sum (summed once at tile end), and partner threads trade
        # packed E4M3 halves so every P word is stored whole with .16x64b.
        (
            g_base,
            own_running,
            row_sum,
            scale_softmax_log2,
            margin_score,
            do_publish,
        ) = value_args
        (
            tStS,
            tScS,
            sSparseMaskMeta,
            sMaxRelay,
            sCorrDelta,
        ) = tensor_args
        (
            mma_s_consumer,
            stats_handle,
            relay_out_producer,
            p_ready_producer,
        ) = pipeline_args
        row, delta_row, primary, gsub, lane_bit, mask_shift, taddr_rows = row_args
        two_groups: cutlass.Constexpr[bool] = self.head_groups == 2
        n_vals: cutlass.Constexpr[int] = 64 if self.head_groups == 2 else 32
        if cutlass.const_expr(local_tail is not None):
            # Step zero clears its local block's invisible V rows
            # (_clear_local_block_tail's units) inside the S TMEM load below,
            # after the S wait (QK0 has consumed the stage): the zero stores
            # overlap the load latency instead of preceding it. The fence
            # before the first P-ready commit still orders them before PV0.
            tidx, _, _ = cute.arch.thread_idx()
            tail_addr0, tail_on0, tail_addr1, tail_on1 = self._local_tail_zero_units(
                local_tail, tidx % (self.threads_per_warp * self.softmax_stats_warps)
            )
        s_handle = mma_s_consumer.wait_and_advance()
        taddr_s = taddr_rows + Int32(
            self.tmem_s_offset + wg * self.mma_tiler_qk[1]
        )
        taddr_p = taddr_s + Int32(self.tile_p_like_fp32)
        vals = []
        if cutlass.const_expr(two_groups):
            # vals[c] = S[row, 2 c + lane_bit]
            if cutlass.const_expr(local_tail is not None):
                vals = _tmem_ld_pair_f32_zero_tail(
                    taddr_s,
                    taddr_s + Int32(64),
                    "16x64b",
                    32,
                    32,
                    tail_addr0,
                    tail_on0,
                    tail_addr1,
                    tail_on1,
                )
            else:
                vals = _tmem_ld_pair_f32(
                    taddr_s, taddr_s + Int32(64), "16x64b", 32, 32
                )
        else:
            # vals[2 c + j] = S[row, 8 c + 2 k + j]
            if cutlass.const_expr(local_tail is not None):
                raw = _tmem_ld_pair_f32_zero_tail(
                    taddr_s,
                    taddr_s + Int32(64),
                    "16x256b",
                    8,
                    32,
                    tail_addr0,
                    tail_on0,
                    tail_addr1,
                    tail_on1,
                )
            else:
                raw = _tmem_ld_pair_f32(
                    taddr_s, taddr_s + Int32(64), "16x256b", 8, 32
                )
            for c in cutlass.range_constexpr(16):
                for j in cutlass.range_constexpr(2):
                    lo_v = raw[4 * c + j]
                    hi_v = raw[4 * c + 2 + j]
                    sel_v = hi_v if gsub != Int32(0) else lo_v
                    vals.append(sel_v)
        if cutlass.const_expr(apply_score_mask):
            neg_inf = -Float32.inf
            shift_u = Uint32(mask_shift)
            for chunk in cutlass.range_constexpr(4):
                mword = self._sparse_score_bitmask(sSparseMaskMeta, chunk) >> shift_u
                if cutlass.const_expr(two_groups):
                    for e in cutlass.range_constexpr(16):
                        idx: cutlass.Constexpr[int] = chunk * 16 + e
                        keep = ((mword >> Uint32(2 * e)) & Uint32(1)) != Uint32(0)
                        masked_v = vals[idx] if keep else neg_inf
                        vals[idx] = masked_v
                else:
                    for cc in cutlass.range_constexpr(4):
                        for j in cutlass.range_constexpr(2):
                            idx: cutlass.Constexpr[int] = 2 * (chunk * 4 + cc) + j
                            keep = (
                                (mword >> Uint32(8 * cc + j)) & Uint32(1)
                            ) != Uint32(0)
                            masked_v = vals[idx] if keep else neg_inf
                            vals[idx] = masked_v
        mx = [vals[0], vals[1], vals[2], vals[3]]
        for i in cutlass.range_constexpr(4, n_vals - 4, 8):
            for q in cutlass.range_constexpr(4):
                mx[q] = fmax(mx[q], vals[i + q], vals[i + 4 + q])
        for q in cutlass.range_constexpr(4):
            mx[q] = fmax(mx[q], vals[n_vals - 4 + q])
        tile_max = fmax(fmax(mx[0], mx[1]), mx[2], mx[3])
        if cutlass.const_expr(two_groups):
            tile_max = fmax(tile_max, cute.arch.shuffle_sync_bfly(tile_max, offset=2))
        else:
            tile_max = fmax(tile_max, cute.arch.shuffle_sync_bfly(tile_max, offset=1))
            tile_max = fmax(tile_max, cute.arch.shuffle_sync_bfly(tile_max, offset=2))
        relay_in_consumer = deferred_relay
        if cutlass.const_expr(deferred_relay is not None):
            # The other group's published running max enters only here.
            relayed_in, relay_in_consumer = self._consume_relay(
                relay_in_consumer, sMaxRelay, 1 - wg, row_args=row_args
            )
            g_base = cute.arch.fmax(own_running, relayed_in)
        # Lazy rebase: the chain only moves on a real excursion.
        new_max = tile_max if tile_max > g_base + margin_score else g_base
        if cutlass.const_expr(not first_step):
            delta = g_base - new_max
            delta_pub = delta if primary else Float32(0.0)
            sCorrDelta[wg, stats_handle.index, delta_row] = delta_pub
        if do_publish != 0:
            if primary:
                sMaxRelay[wg, row] = new_max
        # Generic-proxy publications; the per-thread arrives below release them.
        stats_handle.commit()
        if do_publish != 0:
            relay_out_producer.commit()
            relay_out_producer.advance()

        scale = scale_softmax_log2
        max_offset = Float32(self.p_log2_bias)
        minus_row_max_scale = (0.0 - new_max) * scale + max_offset
        if cutlass.const_expr(not first_step):
            own_corr = cute.math.exp2(
                scale_softmax_log2 * (own_running - new_max), fastmath=True
            )
            row_sum *= own_corr
        acc = [(row_sum, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)]
        # The partner-word order is folded into lane-dependent byte-permute
        # selectors over the fixed (own, peer) operand pair: the words are
        # byte-identical to ordering the pair by lane_bit first, without two
        # selects per word on the softmax critical path.
        prmt_sel = Int32(0x3726) if lane_bit != Int32(0) else Int32(0x5140)
        prmt_sel_lo = Int32(0x1054) if lane_bit != Int32(0) else Int32(0x5410)
        prmt_sel_hi = Int32(0x3276) if lane_bit != Int32(0) else Int32(0x7632)
        half_vals: cutlass.Constexpr[int] = n_vals // 2
        for part in cutlass.range_constexpr(2):
            for i in cutlass.range_constexpr(part * half_vals, (part + 1) * half_vals, 2):
                (vals[i], vals[i + 1]) = cute.arch.fma_packed_f32x2(
                    (vals[i], vals[i + 1]),
                    (scale, scale),
                    (minus_row_max_scale, minus_row_max_scale),
                )
                vals[i] = cute.math.exp2(vals[i], fastmath=True)
                vals[i + 1] = cute.math.exp2(vals[i + 1], fastmath=True)
                chain: cutlass.Constexpr[int] = (i // 2) % 4
                acc[chain] = cute.arch.add_packed_f32x2(
                    acc[chain], (vals[i], vals[i + 1])
                )
            words = []
            if cutlass.const_expr(two_groups):
                # Own word: tokens 8 i + lane_bit + {0, 2, 4, 6}. Word 2 i
                # interleaves the even halves, word 2 i + 1 the odd halves.
                for ii in cutlass.range_constexpr(8 * part, 8 * part + 8):
                    w_own = Int32(
                        cvt_fp8x4_e4m3_f32(
                            vals[4 * ii],
                            vals[4 * ii + 1],
                            vals[4 * ii + 2],
                            vals[4 * ii + 3],
                        )
                    )
                    w_peer = cute.arch.shuffle_sync_bfly(w_own, offset=2)
                    words.append(_prmt_b32(w_own, w_peer, prmt_sel))
            else:
                # Own word: tokens 16 m + 2 k + {0, 1, 8, 9}; the even-k
                # thread of each pair supplies the lower token pair.
                for m in cutlass.range_constexpr(4 * part, 4 * part + 4):
                    x_own = Int32(
                        cvt_fp8x4_e4m3_f32(
                            vals[4 * m],
                            vals[4 * m + 1],
                            vals[4 * m + 2],
                            vals[4 * m + 3],
                        )
                    )
                    x_peer = cute.arch.shuffle_sync_bfly(x_own, offset=1)
                    words.append(_prmt_b32(x_own, x_peer, prmt_sel_lo))
                    words.append(_prmt_b32(x_own, x_peer, prmt_sel_hi))
            _tmem_st_16x64b_x8(taddr_p + Int32(16 * part), words)
            if cutlass.const_expr(part == 0):
                if cutlass.const_expr(local_tail is not None):
                    # The cleared V rows reach PV0 (async proxy) behind this commit.
                    cute.arch.fence_view_async_shared()
                p_ready_producer.commit()
                p_ready_producer.advance()
        # Full S ownership remains protected until the second half lands.
        s_handle.release()
        acc01 = cute.arch.add_packed_f32x2(acc[0], acc[1])
        acc23 = cute.arch.add_packed_f32x2(acc[2], acc[3])
        acc01 = cute.arch.add_packed_f32x2(acc01, acc23)
        row_sum = acc01[0] + acc01[1]
        if cutlass.const_expr(deferred_relay is not None):
            return (
                new_max,
                row_sum,
                mma_s_consumer,
                relay_out_producer,
                p_ready_producer,
                relay_in_consumer,
            )
        return (
            new_max,
            row_sum,
            mma_s_consumer,
            relay_out_producer,
            p_ready_producer,
        )

    @cute.jit
    def rescale_o_rmw(
        self,
        scale: Float32,
        thread_idx,
        tOtO_staged: cute.Tensor,
        cO_staged: cute.Tensor,
        epi_tile: cute.Tile,
    ) -> None:
        for iter in cutlass.range(self.iterations_pv, unroll_full=True):
            tOtO = tOtO_staged[(None, None), 0, 0, iter]
            cO = cO_staged[None, None, iter]
            tOtO_epi = cute.zipped_divide(tOtO, epi_tile)
            cO_epi = cute.zipped_divide(cO, epi_tile)
            tmem_load_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition(16)),
                self.pv_acc_dtype,
            )
            tmem_tiled_load = tcgen05.make_tmem_copy(tmem_load_atom, tOtO_epi)
            thr_load = tmem_tiled_load.get_slice(thread_idx)
            tmem_store_atom = cute.make_copy_atom(
                tcgen05.St32x32bOp(tcgen05.Repetition(16)),
                self.pv_acc_dtype,
            )
            tmem_store_atom = tcgen05.make_tmem_copy(tmem_store_atom, tOtO_epi)
            thr_store = tmem_store_atom.get_slice(thread_idx)
            tTMEM_LOADtO = thr_load.partition_S(tOtO_epi)
            tTMEM_LOADcO = thr_load.partition_D(cO_epi)
            tTMEM_STOREtO = thr_store.partition_D(tOtO_epi)
            iter_num = cute.size(tTMEM_LOADtO, mode=[1])
            tTMrO = cute.make_rmem_tensor(
                tTMEM_LOADcO[None, 0, 0].shape,
                self.pv_acc_dtype,
            )
            # A runtime chunk loop: the rescale runs only when the lazy max
            # moves, so its body stays compact in the correction role's
            # instruction stream (two inlined copies, one per S stage).
            for i in cutlass.range(0, iter_num, 1, unroll=1):
                cute.copy(
                    tmem_tiled_load,
                    tTMEM_LOADtO[None, i, 0],
                    tTMrO,
                )
                for j in cutlass.range(
                    0, cute.size(tTMrO, mode=[0]), 2, unroll_full=True
                ):
                    tTMrO[j], tTMrO[j + 1] = cute.arch.mul_packed_f32x2(
                        (tTMrO[j], tTMrO[j + 1]),
                        (scale, scale),
                    )
                cute.copy(
                    tmem_store_atom,
                    tTMrO,
                    tTMEM_STOREtO[None, i, 0],
                )
        cute.arch.fence_view_async_tmem_store()


class SmallQPrefillTp1Q8Kv8Entry:
    """Flat small-Q prefill launch ABI over a ``paged_kv=False`` kernel.

    The call takes ``(q, kv, topk_indices, topk_length, cu_seqlens_q,
    cu_seqlens_k, out, softmax_scale)`` and launches the shared TP1 kernel.
    """

    def __init__(self, attention: SparseAttentionDecodeTp1Q8Kv8Sm100):
        assert not attention.paged_kv, "the small-Q entry requires flat KV"
        self.attention = attention

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mKV: cute.Tensor,
        mLogicalTopkIndices: cute.Tensor,
        mTopkLength: cute.Tensor,
        mCuSeqlensQ: cute.Tensor,
        mCuSeqlensK: cute.Tensor,
        mO: cute.Tensor,
        softmax_scale: Float32,
        stream: cuda.CUstream = None,
    ):
        self.attention._launch(
            mQ,
            mKV,
            mLogicalTopkIndices,
            mTopkLength,
            mCuSeqlensQ,
            mCuSeqlensK,
            None,
            mO,
            softmax_scale,
            stream,
        )


class Mxfp8DecodeTp1Q8Kv8Entry:
    """Unsplit paged decode launch ABI over an ``emit_mxfp8=True`` kernel."""

    def __init__(self, attention: SparseAttentionDecodeTp1Q8Kv8Sm100):
        assert attention.paged_kv and attention.emit_mxfp8, (
            "the MXFP8 decode entry requires emit_mxfp8 paged decode"
        )
        self.attention = attention

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mKV: cute.Tensor,
        mLogicalTopkIndices: cute.Tensor,
        mTopkLength: cute.Tensor,
        mLocalValidTokens: cute.Tensor,
        mRowRequest: cute.Tensor,
        mPageTable: cute.Tensor,
        mO: cute.Tensor,
        softmax_scale: Float32,
        mScale: cute.Tensor,
        stream: cuda.CUstream = None,
    ):
        self.attention._launch(
            mQ,
            mKV,
            mLogicalTopkIndices,
            mTopkLength,
            None,
            None,
            mLocalValidTokens,
            mO,
            softmax_scale,
            stream,
            mPageTable,
            mRowRequest,
            mScale,
        )


__all__ = ["SparseAttentionDecodeTp1Q8Kv8Sm100"]
