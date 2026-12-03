"""SM100/SM103 compact-K indexer scores with Zero LSE.

The MMA operand contains four quantized centers per original 16-token block.
Tiled schedules emit 32 logical block scores per transposed 128-center tile
for eight to fifty-six queries, selected by a whole-wave cost model. On SM103,
large problems use persistent schedules instead: 64-query tasks over
256-center tiles on CTA pairs, or 16-query tasks on one CTA per SM.
SM103 takes the exact sixteen-head maximum with the TMEM load-reduce, SM100
in registers. RN multiplication by the positive scale is monotone, so scaling
before or after the maxima yields the same score.
Reductions and accumulators remain FP32, scores retain the positive log2(e)
factor, and causal metadata uses original tokens. Scores are stored as FP32,
or rounded once to FP16 at the final store.
"""

import enum
import math

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
import cuda.bindings.driver as cuda

from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from inference.msa_v2.common.nvfp4_e4m3_ptx import (
    group16_to_e4m3_ptx,
    replicated_scale_ptx,
)
from inference.msa_v2.indexer.common.score_occupancy import device_capacity
from inference.msa_v2.indexer.common.topk import (
    FEW_ROW_BINS,
    FEW_ROW_COUNT_EMIT_KEYS,
    FEW_ROW_LEVELS,
    FEW_ROW_RANK_CAPACITY,
    _bulk_load_row,
    _find_nth_set_bit,
    _shfl_bfly_u32,
    _store_global_b32,
    _warp_scan_inclusive,
    _warp_sum_s32,
)
from inference.msa_v2.indexer.common.schedule import (
    CENTERS_PER_PAGE,
    PAGE_SIZE,
    ScheduleMode,
    PERSIST_FIRST_TASK,
    PERSIST_W_BEGIN,
    PERSIST_W_END,
    PERSIST_WORDS,
    SEGMENT_MAX_ENTRIES,
    TASK_K_BASE,
    TASK_Q_BEGIN,
    TASK_Q_END,
    TASK_Q_START,
    TASK_ROW_END,
    TASK_SCORE_START,
    TASK_SEQ_K,
    TASK_SEQ_Q,
    TASK_TILE_PREFIX,
    TASK_TILES,
    TASK_WORDS,
    WORK_COMPUTE_TILES,
    WORK_GROUP,
    WORK_K_BASE,
    WORK_PAD_END,
    WORK_PAGE_ROW,
    WORK_PAGES,
    WORK_Q_BEGIN,
    WORK_Q_END,
    WORK_Q_START,
    WORK_SCORE_START,
    WORK_SEQ_K,
    WORK_SEGMENTS,
    WORK_SEQ_Q,
    WORK_TASK_TILES,
    WORK_TILE_BEGIN,
    WORK_VALID,
    WORK_WORDS,
)
from inference.msa_v2.indexer._runtime import (
    TOPK_BITMAP_TIERS,
    _CLUSTER_VARIANTS,
    ScoreLaunch,
    ScoreVariant,
)


def _toolchain_has_qmul4() -> bool:
    version = getattr(cutlass, "CUDA_VERSION", None)
    try:
        return (int(version.major), int(version.minor)) >= (13, 4)
    except (AttributeError, TypeError, ValueError):
        return False


# ``mul.e4m3x4.e2m1x4.e4m3x4.satfinite`` (SASS QMUL4) needs a PTX 9.4 assembler
# (CUDA 13.4). It multiplies four E2M1 values by four E4M3 scales and rounds
# once to E4M3, bitwise identical to the f16 cvt / mul / cvt sequence of
# ``_dequant_group16_to_smem``.
_QMUL4 = _toolchain_has_qmul4()
# Fused-dequant K tiles a CTA may own: every tile keeps its own K stage, and
# the producers issue all of their packed loads before the first conversion.
FUSED_DEQUANT_MAX_TILES = 4
# Cluster-select decode launches: one cluster of CLUSTER_SELECT_CTAS CTAs
# scores every K tile and then selects one query row per CTA, so no separate
# TopK kernel is launched. A CTA owns at most CLUSTER_SELECT_MAX_TILES K
# tiles: deeper partitions serialize more dequant and epilogue work per CTA
# than the saved kernel boundary.
CLUSTER_SELECT_CTAS = 16
CLUSTER_SELECT_MAX_TILES = 2
CLUSTER_SELECT_KEYS = 4
# Largest score-row stride (blocks) of the 4096-block TopK tier. One-panel
# one-CTA-per-SM decode grids followed by a larger-tier few-row selector leave
# each selector row an SM; the 4096-tier selector keeps the full grid.
SELECTOR_ROOM_MIN_STRIDE = 4096
# One-panel streaming decode launches register-pipeline their tile groups
# only when no request holds more queries than this; wider panels drain every
# query of every tile, and the sequential group order is faster for them.
PIPELINE_MAX_QUERIES = 4
# Ring-staged streaming decode: the K load warp bulk-copies whole packed
# pages (2048 bytes of E2M1 rows plus their 256 scale bytes) of the CTA's
# next K tiles into a shared-memory ring of this many one-tile slots (three
# for the four-query panel with three CTAs per SM); the math threads convert
# each tile from its slot.
RING_SLOTS = 4
# Two-CTA one-panel CTAs of the 4096-block tier (``ring_choice``) stage
# through the ring when their work entry holds at least this many K tiles
# (two tile groups); shorter CTAs keep the register staging.
RING_MIN_CTA_TILES = 8


@dsl_user_op
def _load_packed_quarter(
    packed_addr: cutlass.Int64,
    scale_addr: cutlass.Int64,
    valid: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Load one 16-byte quarter of a center's packed row (two NVFP4 scale
    groups) and the scale word holding their E4M3 scales; an invalid center
    reads as zeros, the TMA OOB fill."""

    word_type = cutlass.Uint32.mlir_type
    result = llvm.inline_asm(
        llvm.StructType.get_literal([word_type] * 5),
        [
            cutlass.Int64(packed_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int64(scale_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(valid).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, $7, 0;\n\t"
        "mov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\tmov.b32 $2, 0;\n\t"
        "mov.b32 $3, 0;\n\tmov.b32 $4, 0;\n\t"
        "@p ld.global.v4.u32 {$0, $1, $2, $3}, [$5];\n\t"
        "@p ld.global.u32 $4, [$6];\n\t}",
        "=r,=r,=r,=r,=r,l,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [
        cutlass.Uint32(llvm.extractvalue(word_type, result, [i], loc=loc, ip=ip))
        for i in range(5)
    ]


@dsl_user_op
def _load_packed_half(
    packed_addr: cutlass.Int64,
    scale_addr: cutlass.Int64,
    valid: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Load quarters q and q + 2 of a center's packed row (the 16 bytes at
    ``packed_addr`` and 32 bytes further) and its whole 8-byte scale row; an
    invalid center reads as zeros, the TMA OOB fill."""

    word_type = cutlass.Uint32.mlir_type
    result = llvm.inline_asm(
        llvm.StructType.get_literal([word_type] * 10),
        [
            cutlass.Int64(packed_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int64(scale_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(valid).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, $12, 0;\n\t"
        "mov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\tmov.b32 $2, 0;\n\t"
        "mov.b32 $3, 0;\n\tmov.b32 $4, 0;\n\tmov.b32 $5, 0;\n\t"
        "mov.b32 $6, 0;\n\tmov.b32 $7, 0;\n\tmov.b32 $8, 0;\n\t"
        "mov.b32 $9, 0;\n\t"
        "@p ld.global.v4.u32 {$0, $1, $2, $3}, [$10];\n\t"
        "@p ld.global.v4.u32 {$4, $5, $6, $7}, [$10+32];\n\t"
        "@p ld.global.v2.u32 {$8, $9}, [$11];\n\t}",
        "=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,l,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [
        cutlass.Uint32(llvm.extractvalue(word_type, result, [i], loc=loc, ip=ip))
        for i in range(10)
    ]


@dsl_user_op
def _load_packed_half_split_scale(
    packed_addr: cutlass.Int64,
    scale_addr: cutlass.Int64,
    valid: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """``_load_packed_half`` for the split scale order: the two scale words of
    a center (groups 0-3 and 4-7) lie 128 bytes apart."""

    word_type = cutlass.Uint32.mlir_type
    result = llvm.inline_asm(
        llvm.StructType.get_literal([word_type] * 10),
        [
            cutlass.Int64(packed_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int64(scale_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(valid).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, $12, 0;\n\t"
        "mov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\tmov.b32 $2, 0;\n\t"
        "mov.b32 $3, 0;\n\tmov.b32 $4, 0;\n\tmov.b32 $5, 0;\n\t"
        "mov.b32 $6, 0;\n\tmov.b32 $7, 0;\n\tmov.b32 $8, 0;\n\t"
        "mov.b32 $9, 0;\n\t"
        "@p ld.global.v4.u32 {$0, $1, $2, $3}, [$10];\n\t"
        "@p ld.global.v4.u32 {$4, $5, $6, $7}, [$10+32];\n\t"
        "@p ld.global.u32 $8, [$11];\n\t"
        "@p ld.global.u32 $9, [$11+128];\n\t}",
        "=r,=r,=r,=r,=r,=r,=r,=r,=r,=r,l,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [
        cutlass.Uint32(llvm.extractvalue(word_type, result, [i], loc=loc, ip=ip))
        for i in range(10)
    ]


@dsl_user_op
def _dequant_group16_to_smem(
    w0: cutlass.Uint32,
    w1: cutlass.Uint32,
    scale_word: cutlass.Uint32,
    scale_byte: cutlass.Constexpr[int],
    smem_addr: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """NVFP4 group -> sixteen E4M3 bytes in shared memory.

    The conversion is the group sequence of
    ``inference.msa_v2.common.nvfp4_e4m3_ptx``, which the K dequant kernel
    also runs: E2M1 pairs to f16x2, RN multiply by the replicated E4M3 group
    scale in f16x2, RN satfinite re-round to E4M3, so the staged operand is
    bitwise identical to the K dequant output. With a CUDA 13.4 assembler one
    QMUL4 does the same for four values.
    """

    if _QMUL4:
        selector = scale_byte * 0x1111
        body = (
            "{\n\t"
            ".reg .b16 q0, q1, q2, q3;\n\t"
            ".reg .b32 sf_bytes, p0, p1, p2, p3;\n\t"
            f"prmt.b32 sf_bytes, $2, 0, {selector};\n\t"
            "mov.b32 {q0, q1}, $0;\n\t"
            "mov.b32 {q2, q3}, $1;\n\t"
            "mul.e4m3x4.e2m1x4.e4m3x4.satfinite p0, q0, sf_bytes;\n\t"
            "mul.e4m3x4.e2m1x4.e4m3x4.satfinite p1, q1, sf_bytes;\n\t"
            "mul.e4m3x4.e2m1x4.e4m3x4.satfinite p2, q2, sf_bytes;\n\t"
            "mul.e4m3x4.e2m1x4.e4m3x4.satfinite p3, q3, sf_bytes;\n\t"
        )
    else:
        body = (
            "{\n\t"
            ".reg .b8 b0, b1, b2, b3, b4, b5, b6, b7;\n\t"
            ".reg .b16 sf_pair, e0, e1, e2, e3, e4, e5, e6, e7;\n\t"
            ".reg .b32 sf_bytes, sf_f16x2;\n\t"
            ".reg .b32 h0, h1, h2, h3, h4, h5, h6, h7;\n\t"
            ".reg .b32 p0, p1, p2, p3;\n\t"
            + replicated_scale_ptx("$2", scale_byte)
            + group16_to_e4m3_ptx("$0", "$1")
        )
    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(scale_word).ir_value(loc=loc, ip=ip),
            cutlass.Int32(smem_addr).ir_value(loc=loc, ip=ip),
        ],
        body
        + "st.shared.v4.b32 [$3], {p0, p1, p2, p3};\n\t"
        "}\n",
        "r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bulk_copy_g2s(
    dst: cutlass.Int32,
    src: cutlass.Int64,
    size: cutlass.Int32,
    mbar: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Bulk-copy ``size`` bytes (16-byte multiple) from global ``src`` into
    this CTA's shared memory at ``dst``; the copy completes its bytes on the
    mbarrier at shared address ``mbar`` (async proxy)."""

    llvm.inline_asm(
        None,
        [
            cutlass.Int32(dst).ir_value(loc=loc, ip=ip),
            cutlass.Int64(src).ir_value(loc=loc, ip=ip),
            cutlass.Int32(size).ir_value(loc=loc, ip=ip),
            cutlass.Int32(mbar).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [$0], [$1], $2, [$3];",
        "r,l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_ring_quarter(
    packed_addr: cutlass.Int32,
    scale_addr: cutlass.Int32,
    valid: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Load one 16-byte packed quarter row and its scale word from the
    shared-memory ring; an invalid center reads as zeros, the TMA OOB fill."""

    word_type = cutlass.Uint32.mlir_type
    result = llvm.inline_asm(
        llvm.StructType.get_literal([word_type] * 5),
        [
            cutlass.Int32(packed_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(scale_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(valid).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, $7, 0;\n\t"
        "mov.b32 $0, 0;\n\tmov.b32 $1, 0;\n\tmov.b32 $2, 0;\n\t"
        "mov.b32 $3, 0;\n\tmov.b32 $4, 0;\n\t"
        "@p ld.shared.v4.u32 {$0, $1, $2, $3}, [$5];\n\t"
        "@p ld.shared.u32 $4, [$6];\n\t}",
        "=r,=r,=r,=r,=r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [
        cutlass.Uint32(llvm.extractvalue(word_type, result, [i], loc=loc, ip=ip))
        for i in range(5)
    ]


def _quarter_group_ptx(wa: str, wb: str, sf: str, addr: str) -> str:
    """``_dequant_group16_to_smem``'s conversion and store for one group of a
    quarter, given its packed words, replicated f16x2 scale and address
    (with QMUL4: the scale replicated as four E4M3 bytes)."""
    if _QMUL4:
        return (
            f"mov.b32 {{q0, q1}}, {wa};\n\t"
            f"mov.b32 {{q2, q3}}, {wb};\n\t"
            + "".join(f"mul.e4m3x4.e2m1x4.e4m3x4.satfinite p{i}, q{i}, {sf};\n\t" for i in range(4))
            + f"st.shared.v4.b32 [{addr}], {{p0, p1, p2, p3}};\n\t"
        )
    return group16_to_e4m3_ptx(wa, wb, scale=sf) + (
        f"st.shared.v4.b32 [{addr}], {{p0, p1, p2, p3}};\n\t"
    )


@dsl_user_op
def _dequant_quarter_to_smem(
    w0: cutlass.Uint32,
    w1: cutlass.Uint32,
    w2: cutlass.Uint32,
    w3: cutlass.Uint32,
    scale_word: cutlass.Uint32,
    smem_addr0: cutlass.Int32,
    smem_addr1: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Two NVFP4 groups (E4M3 scales in bytes 0 and 1) -> 2 x 16 E4M3 bytes.

    ``_dequant_group16_to_smem`` for both groups of a quarter row, with one
    E4M3x2 cvt converting the two scales instead of one cvt per group; each
    group multiplies by its scale replicated from one half (the same f16
    value), so the staged bytes are bitwise identical to
    ``_dequant_group16_to_smem``'s.
    """

    llvm.inline_asm(
        None,
        [
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w3).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(scale_word).ir_value(loc=loc, ip=ip),
            cutlass.Int32(smem_addr0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(smem_addr1).ir_value(loc=loc, ip=ip),
        ],
        (
            "{\n\t"
            ".reg .b16 q0, q1, q2, q3;\n\t"
            ".reg .b32 sf_lo, sf_hi, p0, p1, p2, p3;\n\t"
            "prmt.b32 sf_lo, $4, 0, 0;\n\t"
            "prmt.b32 sf_hi, $4, 0, 4369;\n\t"
            if _QMUL4
            else "{\n\t"
            ".reg .b8 b0, b1, b2, b3, b4, b5, b6, b7;\n\t"
            ".reg .b16 sf_pair, s0, s1, e0, e1, e2, e3, e4, e5, e6, e7;\n\t"
            ".reg .b32 sf_f16x2, sf_lo, sf_hi;\n\t"
            ".reg .b32 h0, h1, h2, h3, h4, h5, h6, h7;\n\t"
            ".reg .b32 p0, p1, p2, p3;\n\t"
            "mov.b32 {sf_pair, _}, $4;\n\t"
            "cvt.rn.f16x2.e4m3x2 sf_f16x2, sf_pair;\n\t"
            "mov.b32 {s0, s1}, sf_f16x2;\n\t"
            "mov.b32 sf_lo, {s0, s0};\n\t"
            "mov.b32 sf_hi, {s1, s1};\n\t"
        )
        + _quarter_group_ptx("$0", "$1", "sf_lo", "$5")
        + _quarter_group_ptx("$2", "$3", "sf_hi", "$6")
        + "}\n",
        "r,r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _prefetch_l2_bulk(
    address: cutlass.Int64,
    size: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Hint an asynchronous L2 prefetch of ``size`` bytes (16-byte multiple)."""

    llvm.inline_asm(
        None,
        [
            cutlass.Int64(address).ir_value(loc=loc, ip=ip),
            cutlass.Int32(size).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _float_bits(value: cutlass.Float32) -> cutlass.Uint32:
    """Return the IEEE-754 bits of an FP32 register."""

    return cutlass.Uint32(llvm.bitcast(cutlass.Uint32.mlir_type, value.ir_value()))


def _shared_address(pointer, *, loc=None, ip=None) -> cutlass.Int32:
    """Return the 32-bit shared-window address of a shared-memory pointer."""

    return cutlass.Int32(
        llvm.ptrtoint(cutlass.Int32.mlir_type, pointer.llvm_ptr, loc=loc, ip=ip)
    )


@dsl_user_op
def _row_mbar_init(
    mbar_address: cutlass.Int32,
    expected_bytes: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Initialize the row mailbox mbarrier (one arrival) and arm it.

    The single arrival is this thread's; the phase completes once the peers'
    ``st.async`` stores have delivered ``expected_bytes``. The init is
    released to the cluster so that peers may target it after a cluster sync.
    """

    llvm.inline_asm(
        None,
        [
            cutlass.Int32(mbar_address).ir_value(loc=loc, ip=ip),
            cutlass.Int32(expected_bytes).ir_value(loc=loc, ip=ip),
        ],
        "mbarrier.init.shared::cta.b64 [$0], 1;\n\t"
        "fence.mbarrier_init.release.cluster;\n\t"
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _row_mbar_wait(
    mbar_address: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Wait for phase 0 of the row mailbox with cluster-scope acquire."""

    llvm.inline_asm(
        None,
        [cutlass.Int32(mbar_address).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .pred row_ready;\n\t"
        "ROW_MBAR_WAIT:\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 row_ready, [$0], 0;\n\t"
        "@!row_ready bra ROW_MBAR_WAIT;\n\t}",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_async_peer_b32(
    local_address: cutlass.Int32,
    value: cutlass.Uint32,
    local_mbar_address: cutlass.Int32,
    peer_rank: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Store one word at the same shared offset of a peer CTA of the cluster.

    The ``st.async`` completes four transaction bytes on the peer's mbarrier at
    the same offset as ``local_mbar_address`` (release at cluster scope).
    """

    llvm.inline_asm(
        None,
        [
            cutlass.Int32(local_address).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(value).ir_value(loc=loc, ip=ip),
            cutlass.Int32(local_mbar_address).ir_value(loc=loc, ip=ip),
            cutlass.Int32(peer_rank).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t.reg .b32 peer_addr, peer_mbar;\n\t"
        "mapa.shared::cluster.u32 peer_addr, $0, $3;\n\t"
        "mapa.shared::cluster.u32 peer_mbar, $2, $3;\n\t"
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32"
        " [peer_addr], $1, [peer_mbar];\n\t}",
        "r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_shared_b32(
    address: cutlass.Int32,
    value: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    """Store one word at a shared address of this CTA."""

    llvm.inline_asm(
        None,
        [
            cutlass.Int32(address).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.b32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_shared_volatile_b32(
    address: cutlass.Int32,
    *,
    loc=None,
    ip=None,
) -> cutlass.Int32:
    """Load one word of this CTA's shared memory another warp updates."""

    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [cutlass.Int32(address).ir_value(loc=loc, ip=ip)],
            "ld.volatile.shared.b32 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _nanosleep(nanoseconds: int, *, loc=None, ip=None) -> None:
    """Suspend the warp for about ``nanoseconds``."""

    llvm.inline_asm(
        None,
        [],
        f"nanosleep.u32 {int(nanoseconds)};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_shared_v4_b32(
    address: cutlass.Int32,
    *,
    loc=None,
    ip=None,
):
    """Load four words from one 16-byte-aligned shared address."""

    word_type = cutlass.Uint32.mlir_type
    result = llvm.inline_asm(
        llvm.StructType.get_literal([word_type, word_type, word_type, word_type]),
        [cutlass.Int32(address).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Uint32(llvm.extractvalue(word_type, result, [0], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(word_type, result, [1], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(word_type, result, [2], loc=loc, ip=ip)),
        cutlass.Uint32(llvm.extractvalue(word_type, result, [3], loc=loc, ip=ip)),
    )


@cute.jit
def _finite_fp16(score: cutlass.Float32) -> cutlass.Float32:
    """``score`` clamped to the finite FP16 range (its FP16 store saturates instead of overflowing)."""

    return cute.arch.fmin(cute.arch.fmax(score, cutlass.Float32(-65504.0)), cutlass.Float32(65504.0))


@cute.jit
def visible_centers(
    seq_q: cutlass.Int32,
    seq_k: cutlass.Int32,
    q_local: cutlass.Int32,
    logical_block_size: cutlass.Constexpr[int],
    centers_per_block: cutlass.Constexpr[int],
) -> cutlass.Int32:
    # Compact centers of the whole logical blocks that query q_local sees
    # under the bottom-right causal mask.
    visible = seq_k - seq_q + q_local + cutlass.Int32(1)
    if visible < cutlass.Int32(0):
        visible = cutlass.Int32(0)
    if visible > seq_k:
        visible = seq_k
    return cute.ceil_div(visible, logical_block_size) * centers_per_block


@dsl_user_op
def _store_global_v4_b32(
    address: cutlass.Int64,
    w0: cutlass.Uint32,
    w1: cutlass.Uint32,
    w2: cutlass.Uint32,
    w3: cutlass.Uint32,
    *,
    loc=None,
    ip=None,
):
    """Store four words at one 16-byte-aligned global address."""

    llvm.inline_asm(
        None,
        [
            cutlass.Int64(address).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w0).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w1).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w2).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(w3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class NamedBarrierIndexerSm100(enum.IntEnum):
    TmemPtr = enum.auto()
    Final = enum.auto()
    Select = enum.auto()


class _InferenceIndexerGemmSm100Impl:
    """Tiled dense block-score kernel of the inference indexer.

    Every CTA reads its work entry (``schedule``): one query task of
    ``q_stages`` B panels of one request and a contiguous range of
    128-center K tiles of that request, plus the sentinel tail it writes.
    Panels hold eight queries; on SM103, ``packed_q_reuse`` packs the 56-query
    task into four fourteen-query panels, ``q12_panel`` uses twelve-query
    panels and ``full_q_reuse`` four sixteen-query panels (the persistent
    schedules). ``low_latency`` loads all Q panels behind one barrier and, on
    SM103, keeps two math groups in one CTA instead of two co-resident CTAs.

    ``use_pdl`` makes the TMEM allocator warp signal
    ``griddepcontrol.launch_dependents`` right after its tcgen05.alloc, so the
    dependent kernel overlaps the rest of this kernel without ever competing
    for TMEM this CTA has not yet allocated.
    """

    def __init__(
        self,
        *,
        q_stages: int,
        packed_q_reuse: bool = False,
        low_latency: bool = False,
        q12_panel: bool = False,
        full_q_reuse: bool = False,
        causal: bool = True,
        use_pdl: bool = False,
        score_dtype: type[cutlass.Numeric] = cutlass.Float32,
        fused_dequant: bool = False,
        cluster_select: bool = False,
        cluster_select_keys: int = CLUSTER_SELECT_KEYS,
        cluster_select_ctas: int = CLUSTER_SELECT_CTAS,
        split_drain: bool = False,
        early_tmem_release: bool = False,
        kblock_split: bool = False,
        paged: bool = False,
        scale_split: bool = False,
        pipelined: bool = True,
        page_lookahead: bool = True,
        quad_panel: bool = False,
        single_panel: bool = False,
        ring_staging: bool = False,
        three_per_sm: bool = False,
        thread_staging: bool = False,
        segmented: bool = False,
        ring_choice: bool = False,
        init_blocks: int = 0,
        local_blocks: int = 1,
    ):
        if not causal:
            raise NotImplementedError("Compact-K indexer requires causal=True")
        if not (0 <= init_blocks and 1 <= local_blocks and init_blocks + local_blocks <= 128):
            raise ValueError("forced blocks need init_blocks >= 0, local_blocks >= 1 and at most 128 in all")
        self.low_latency = low_latency
        # ``pipelined``: one-panel streaming CTAs may register-pipeline their
        # tile groups (``_pipelined_groups``); False keeps the sequential
        # load -> stage -> drain order of the other decode schedules.
        self.pipelined = pipelined
        # ``page_lookahead``: register-pipelined CTAs look a group's pages up
        # one group ahead of its packed loads (``_lookahead_pages``). Off,
        # each group's loads look their pages up inline, the shorter loop
        # body for CTAs that own a single group.
        self.page_lookahead = page_lookahead
        # ``paged``: request centers live in 128-token pages of a shared pool
        # (``page_table`` row per request, any page stride); fused-dequant
        # CTAs look up the physical page of every center, and TMA tiles read
        # the request's slot of the paged K dequant workspace. Contiguous plans
        # hold one request whose centers start at row 0 of the packed view.
        # ``scale_split``: the sglang scale order, where the four scales of
        # K step s of page row r sit at byte s * 128 + r * 4 of the page.
        if scale_split and not paged:
            raise ValueError("the split scale order needs paged operands")
        self.paged = paged
        self.scale_split = scale_split
        # ``early_tmem_release``: the tiled kernel's allocator warp claims the
        # CTA's TMEM columns at kernel entry and releases the PDL dependents
        # right after (otherwise both follow the prologue). Only for forwards
        # whose tiled score launch is always followed by a TopK kernel, which
        # allocates no TMEM; the cluster score+select kernel never takes it.
        self.early_tmem_release = early_tmem_release and not cluster_select
        # ``cluster_select`` launches the fused-dequant low-latency schedule as
        # one cluster of CLUSTER_SELECT_CTAS K splits; after a cluster barrier
        # (release/acquire, which orders every score store) each CTA's math
        # threads select the exact top-128 of one query row, replacing the TopK kernel.
        self.cluster_select = cluster_select
        if cluster_select and not (fused_dequant and low_latency):
            raise ValueError("cluster select needs the fused low-latency schedule")
        # ``fused_dequant`` stages each K tile from the packed NVFP4 operand:
        # the math warps convert it straight into the swizzled K stage (same
        # PTX as the K dequant kernel) instead of a TMA load of its E4M3 copy.
        self.fused_dequant = fused_dequant
        if score_dtype not in (cutlass.Float32, cutlass.Float16):
            raise ValueError("score_dtype must be Float32 or Float16")
        self.score_dtype = score_dtype

        self.q_heads = 16
        self.head_dim = 128
        self.logical_block_size = 16
        self.block_size = 4
        # Forced blocks: a row with V visible blocks stores the sentinel for
        # blocks [0, init_blocks) and [V - local_blocks, V), so ranking never
        # picks one and the selector emits them itself (TopK - init_blocks -
        # local_blocks ranked slots). Full tiles end before the local window
        # of their first query, whose window starts no later than any later
        # query's; boundary tiles resolve the window per row.
        self.init_blocks = init_blocks
        self.local_blocks = local_blocks
        self.local_window_centers = (
            local_blocks * self.block_size if local_blocks > 1 else 0
        )
        # FP16 surfaces with forced blocks saturate the stored scores to the
        # finite FP16 range, so only the sentinel (-inf) ranks with them.
        self.finite_fp16_scores = score_dtype == cutlass.Float16 and (
            init_blocks > 0 or local_blocks > 1
        )
        self.q_stages = q_stages
        self.separate_q_barriers = (
            not low_latency and self.q_stages not in (1, 3)
        )
        self.q_barrier_stages = self.q_stages if self.separate_q_barriers else 1
        # Eight-query Q stages and K stages occupy 16 KiB each, wider Q panels
        # 24-32 KiB. Tiled operand storage is 112-160 KiB per CTA.
        self.k_stages = 3 if self.q_stages == 7 else 7 - self.q_stages
        self.acc_stages = 4
        self.use_pdl = use_pdl

        # SM103 adds an exact FP32 max across the columns of a TMEM load.
        # SM100 loads the raw accumulators and reduces them in registers.
        status, device = cuda.cuCtxGetDevice()
        if status != cuda.CUresult.CUDA_SUCCESS:
            raise RuntimeError("the Q8KV4 indexer GEMM requires a current CUDA context")
        _, cc_major = cuda.cuDeviceGetAttribute(
            cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
            device,
        )
        _, cc_minor = cuda.cuDeviceGetAttribute(
            cuda.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
            device,
        )
        self.compute_capability = (cc_major, cc_minor)
        self.tmem_headmax = cc_major == 10 and cc_minor >= 3

        # Model whole waves using public tile counts and device capacity.
        # Express the common startup estimate in accumulator tiles so all
        # task widths use the same cost units.
        self.resident_ctas = 1
        self.split_startup_tiles = 12
        self.split_startup_acc_tiles = 2 * self.split_startup_tiles
        self.max_wave_splits = 8

        self.io_dtype = cutlass.Float8E4M3FN
        self.acc_dtype = cutlass.Float32
        self.cta_group_size = 1
        # A task is q_stages B panels of q_per_drain queries. Panels wider than
        # eight queries rely on the SM103 load-reduce, which keeps one head
        # maximum per query in registers instead of sixteen accumulators.
        self.q_per_drain = 8
        if full_q_reuse and self.tmem_headmax:
            # Four full-width N=256 panels cover 64 queries; the two FP32
            # accumulator stages occupy all 512 TMEM columns.
            self.q_per_drain = 16
            self.q_stages = 4
            self.separate_q_barriers = True
            self.q_barrier_stages = 4
        elif q12_panel and self.tmem_headmax:
            self.q_per_drain = 12
        elif packed_q_reuse and self.tmem_headmax:
            # Four fourteen-query panels retain the 56-query task while
            # reducing MMA/completion groups to four with two TMEM buffers.
            self.q_per_drain = 14
            self.q_stages = 4
            self.separate_q_barriers = True
            self.q_barrier_stages = 4
        elif quad_panel and self.tmem_headmax and q_stages == 1:
            # One four-query panel (N=64): decode tasks of at most four
            # queries issue half the MMA work of the eight-query panel, and
            # the two-CTA-per-SM TMEM half holds four accumulator stages.
            self.q_per_drain = 4
        elif single_panel and self.tmem_headmax and q_stages == 1:
            # One one-query panel (N=16): single-query decode tasks read a
            # quarter of the four-query panel's Q operand from shared memory
            # per MMA (the K operand, staged by the math threads, is the same).
            self.q_per_drain = 1
        self.q_per_cluster = self.q_stages * self.q_per_drain
        self.acc_work_per_k_tile = max(self.q_per_cluster // 8, 1)
        self.q_per_cta = self.q_per_cluster // self.cta_group_size
        self.n_block_size = 128
        # Centers (TMEM lanes) per CTA in one K tile; the CTA pair keeps it.
        self.cta_tile_centers = self.n_block_size // self.cta_group_size
        self.blocks_per_n = self.n_block_size // self.block_size
        self.cluster_shape_mnk = (self.cta_group_size, 1, 1)
        self.mma_tiler_mnk = (
            self.n_block_size,
            self.q_per_drain * self.q_heads,
            self.head_dim,
        )
        self.mma_inst_shape_mnk = (
            self.mma_tiler_mnk[0],
            self.mma_tiler_mnk[1],
            32,
        )

        # Three active math groups consume the four-stage accumulator ring.
        self.num_math_wgs = 3
        self.math_wg0_warp_ids = (0, 1, 2, 3)
        self.math_wg1_warp_ids = (4, 5, 6, 7)
        self.math_wg2_warp_ids = (8, 9, 10, 11)
        self.q_load_warp_id = 12
        self.k_load_warp_id = 13
        self.mma_warp_id = 14
        self.empty_warp_ids = (15,)
        self.math_threads = cute.arch.WARP_SIZE * len(self.math_wg0_warp_ids)
        self.threads_per_cta = cute.arch.WARP_SIZE * len(
            (
                *self.math_wg0_warp_ids,
                *self.math_wg1_warp_ids,
                *self.math_wg2_warp_ids,
                self.q_load_warp_id,
                self.k_load_warp_id,
                self.mma_warp_id,
                *self.empty_warp_ids,
            )
        )
        self.num_regs_math = 160
        self.num_regs_other = 32
        max_tmem_cols = cute.arch.get_max_tmem_alloc_cols("sm_100")
        self.tmem_alloc_cols = max_tmem_cols
        if self.tmem_headmax:
            self.math_wg2_warp_ids = (-1,)
            if low_latency or self.q_per_drain in (12, 14, 16):
                # Retain the aggregate math/TMEM capacity of two smaller
                # CTAs while sharing their control and allocation work.
                self.num_math_wgs = 2
                self.acc_stages = 2 if self.q_per_drain in (12, 14, 16) else 4
                self.tmem_alloc_cols = 512
                self.q_load_warp_id = 8
                self.k_load_warp_id = 9
                self.mma_warp_id = 10
                self.empty_warp_ids = (11,)
                self.threads_per_cta = 384
                if self.q_per_drain in (12, 14, 16):
                    # Wide panels keep one FP32 head maximum per query plus a
                    # streamed load fragment. Two 232-register math groups
                    # and the 32-register donor warps fit the 64K-register SM.
                    self.num_regs_math = 232
            else:
                self.num_math_wgs = 1
                # Eight-query panels keep two 128-column accumulator stages
                # in the CTA's 256 TMEM columns; four-query panels four
                # 64-column stages, so a group's third and fourth MMAs issue
                # while it still stages instead of behind its first drains.
                self.acc_stages = 4 if self.q_per_drain in (1, 4) else 2
                self.tmem_alloc_cols = 256
                # Half the TMEM and 112 KiB of operand SMEM let two CTAs
                # share every SM.
                self.resident_ctas = max_tmem_cols // self.tmem_alloc_cols
                self.math_wg1_warp_ids = (-1,)
                self.q_load_warp_id = 4
                self.k_load_warp_id = 5
                self.mma_warp_id = 6
                self.empty_warp_ids = (7,)
                self.threads_per_cta = 256
        self.tmem_user_threads = (
            self.num_math_wgs * self.math_threads + cute.arch.WARP_SIZE
        )
        # The math threads select the row, ``cluster_select_keys`` key slots
        # each: the variant covers score-row strides up to
        # ``select_max_blocks`` (at most ``cluster_select_ctas`` x
        # CLUSTER_SELECT_MAX_TILES x 32).
        self.select_threads = self.num_math_wgs * self.math_threads
        self.select_keys = cluster_select_keys
        # One cluster of ``cluster_select_ctas`` K splits per query task: the
        # CTA of cluster rank r selects the task's query r, so a task holds
        # at most one query per CTA (ranks at or above the query count of a
        # one-panel task only score).
        self.cluster_select_ctas = cluster_select_ctas
        self.select_max_blocks = min(
            self.select_threads * self.select_keys,
            cluster_select_ctas * CLUSTER_SELECT_MAX_TILES * 32,
        )
        if cluster_select and (
            self.num_math_wgs != 2
            or FEW_ROW_BINS % self.select_threads != 0
            or not 1 <= self.select_keys <= 32
            or self.q_per_cluster > cluster_select_ctas
        ):
            raise ValueError("cluster select needs two math groups")
        # ``split_drain``: one-panel two-group CTAs drain every accumulator
        # stage with both math groups, four queries each, instead of
        # alternate stages with all eight, so a CTA owning one K tile does
        # not idle a math group through its only epilogue. Every stage then
        # has eight consumer warps.
        self.split_drain_queries = (
            split_drain
            and self.tmem_headmax
            and low_latency
            and self.q_stages == 1
            and self.q_per_drain == 8
            and self.num_math_wgs == 2
        )
        # ``kblock_split``: one-panel fused-dequant CTAs publish every K tile
        # in two halves along K (MMA k-blocks 0-1, then 2-3), each on its own
        # mbarrier, so the MMA warp issues a tile's first k-blocks while the
        # math threads still convert its second half.
        self.kblock_split = kblock_split and fused_dequant and self.q_stages == 1
        self.khalf_barriers = FUSED_DEQUANT_MAX_TILES * 2 if self.kblock_split else 1
        if (
            paged
            and fused_dequant
            and self.num_regs_math == 160
            and self.threads_per_cta in (256, 384)
        ):
            # Paged fused-dequant groups also hold their page lookups and
            # per-group bounds: give the math groups the registers the
            # 32-register donor warps free (4 donor warps per 4 or 8 math
            # warps, within the 64K-register SM).
            self.num_regs_math = 224
        if cluster_select and self.select_max_blocks > 4 * self.select_threads:
            # Each select thread writes one four-block slice of the row.
            raise ValueError("cluster select rows must fit four blocks per thread")
        # ``ring_staging``: register-pipelined one-panel streaming CTAs
        # (``_pipelined_groups``) take their packed tiles from a shared-memory
        # ring instead of per-thread global loads. The K load warp bulk-copies
        # every page of the CTA's tiles, RING_SLOTS tiles ahead of the math
        # threads, so the math threads hold no global loads in flight across
        # the proxy fences of their staging, and HBM keeps streaming through
        # every conversion and drain. Each group's K stages are free once the
        # group before it drained, so the CTA keeps one group's K stages and
        # the ring uses the shared memory the other stages would take.
        self.ring_staging = ring_staging and self._pipelined_groups()
        self.ring_slots = RING_SLOTS if self.ring_staging else 0
        self.ring_page_bytes = CENTERS_PER_PAGE * (self.head_dim // 2 + self.head_dim // 16)
        self.ring_slot_bytes = (self.n_block_size // CENTERS_PER_PAGE) * self.ring_page_bytes
        # ``ring_choice``: the two-CTA one-panel panels of the 4096-block tier
        # choose per CTA (``_register_chosen``): a CTA whose work entry holds at
        # least RING_MIN_CTA_TILES K tiles stages through the ring (lagged
        # drains), a shorter one through its registers as without the ring,
        # so short steps keep the register-staged CTAs.
        self.ring_choice = ring_choice and self.ring_staging
        if self.ring_staging:
            if (
                self.num_math_wgs * self.math_threads // 32
                != self.n_block_size // CENTERS_PER_PAGE
            ):
                raise ValueError("ring staging needs one math warp per page of a tile")
            self.k_stages = FUSED_DEQUANT_MAX_TILES
            if self.q_per_drain == 8:
                # The eight-query ring panel (two CTAs per SM): its lagged
                # drains (stage tile t, then drain tile t - 1) find tile t's
                # K stage released with two stages, and two stages beside the
                # 16 KiB Q stage and the ring fit half the SM's shared memory
                # (four would not).
                self.k_stages = 2
        # ``thread_staging``: the eight-query single-request decode variants
        # stage per thread (per-thread arrivals, two scale cvts per quarter,
        # lane rows (lane % 32) // 2 and the matching shared-memory layout),
        # as does every SM100 schedule. Every other SM103 schedule stages
        # with conflict-free K-half lane rows, one scale cvt per quarter and
        # one elected arrival per math warp (``warp_staging``).
        self.warp_staging = self.tmem_headmax and not (
            thread_staging and not self.ring_staging
        )
        self.staging_arrivals = self.num_math_wgs * self.math_threads
        if self.warp_staging:
            self.staging_arrivals //= 32
        # Registers per thread the launch bounds leave each CTA (resident CTAs
        # per SM unless a narrower register budget is set below).
        self.launch_min_blocks = self.resident_ctas
        # SM103-only option: on SM100 it degrades to the schedule as built
        # (the dispatcher constructs no three-CTA schedule there).
        if three_per_sm and self.tmem_headmax:
            # Ring-staged one-query streaming with three CTAs per SM: twelve
            # math warps per SM instead of eight hide the conversion and ring
            # latencies of each other. Two K stages (the ring keeps a whole
            # group of packed pages in flight) fit three CTAs' shared memory,
            # 128 TMEM columns hold the four 16-column accumulator stages, and
            # a 64-register launch budget (96 per math thread) leaves room
            # for a 512-thread selector CTA beside two of these CTAs.
            if not (
                self.ring_staging
                and self.tmem_headmax
                and self.num_math_wgs == 1
                and self.q_per_drain in (1, 4)
            ):
                raise ValueError("three CTAs per SM need one-panel ring staging")
            self.k_stages = 2
            self.tmem_alloc_cols = 128
            self.resident_ctas = 3
            self.launch_min_blocks = 4
            self.num_regs_math = 96
            self.num_regs_other = 32
            if self.q_per_drain == 4:
                # The four-query panel: two 64-column accumulator stages fill
                # the 128 columns, and its 8 KiB Q stage leaves room for three
                # ring slots per CTA.
                self.acc_stages = 2
                self.ring_slots = 3
        # ``segmented``: one-query streaming CTAs (SM103 paged decode) compute
        # an even share of the plan's concatenated (task, K tile) sequence,
        # crossing task boundaries (``ScheduleMode.SEGMENTED``): up to
        # SEGMENT_MAX_ENTRIES task segments one after the other, every role
        # walking the CTA's staged entries with its pipeline states carried
        # over (CTA-wide tile counts), and the Q panel of each segment in one
        # of two alternating Q stages.
        self.segmented = (
            segmented
            and self._pipelined_groups()
            and self.q_stages == 1
            and self.q_per_drain == 1
        )
        if segmented and not self.segmented:
            raise ValueError("segmented CTAs need the one-query streaming schedules")
        self.work_entries = SEGMENT_MAX_ENTRIES if self.segmented else 1
        if self.segmented:
            self.q_barrier_stages = 2
        sm_count, self.max_cta_pairs = device_capacity()
        self.target_clusters = sm_count * self.resident_ctas
        self.neg_inf = -1.0e30
        # Queries per aligned group whose completeness decides whether the
        # neutral -1e30 max operand is applied.
        self.clamp_group_queries = 16
        self.log2_e = math.log2(math.e)

    def host_schedule(
        self, num_task_slots: int, kv_block_stride: int
    ) -> tuple[int, int, int]:
        """Return ``(task slots, K splits, modeled cost)`` for this variant.

        Host form of the whole-wave cost model: ``num_task_slots`` query tasks
        over the ``kv_block_stride`` score blocks of the longest row.
        """
        num_score_tiles = -(-kv_block_stride // self.blocks_per_n)
        num_k_splits = self.target_clusters // num_task_slots
        num_k_splits = max(1, min(num_k_splits, num_score_tiles))
        tiles_per_split = -(-num_score_tiles // num_k_splits)
        waves = -(-(num_task_slots * num_k_splits) // self.target_clusters)
        best_cost = waves * (
            self.acc_work_per_k_tile * tiles_per_split + self.split_startup_acc_tiles
        )
        for split in range(2, self.max_wave_splits + 1):
            if num_score_tiles >= split:
                split_tiles = -(-num_score_tiles // split)
                split_waves = -(-(num_task_slots * split) // self.target_clusters)
                cost = split_waves * (
                    self.acc_work_per_k_tile * split_tiles
                    + self.split_startup_acc_tiles
                )
                if cost < best_cost:
                    best_cost = cost
                    num_k_splits = split
        # Keep the deepest partition but use the fewest splits that reach it:
        # the critical path is unchanged and the freed SMs host the dependent
        # selector's CTAs while this grid runs.
        balanced_tiles = -(-num_score_tiles // num_k_splits)
        num_k_splits = -(-num_score_tiles // balanced_tiles)
        # Concurrent CTAs share tensor throughput; normalize before comparing
        # a one-resident-CTA mode with the smaller two-resident-CTA modes.
        return num_task_slots, num_k_splits, best_cost * self.resident_ctas

    @cute.jit
    def _launch(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mTopkScore: cute.Tensor,
        mWork: cute.Tensor,
        sm_scale: cutlass.Float32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        stream: cuda.CUstream = None,
        mKPacked: cute.Tensor = None,
        mKScale: cute.Tensor = None,
        mPageTable: cute.Tensor = None,
        k_page_stride: cutlass.Int32 = None,
        scale_page_stride: cutlass.Int32 = None,
        mTopkIdx: cute.Tensor = None,
        mTopkLength: cute.Tensor = None,
    ):
        """Launch a (grid_x, grid_y) grid; CTA (x, y) runs work entry x * grid_y + y."""
        if cutlass.const_expr(self.fused_dequant):
            if cutlass.const_expr(mKPacked is None or mKScale is None):
                raise ValueError("fused dequant needs the packed K and its scales")
        else:
            mKPacked = mK
            mKScale = mK
        if cutlass.const_expr(self.paged and self.fused_dequant):
            if cutlass.const_expr(mPageTable is None):
                raise ValueError("paged fused dequant needs the page table")
        else:
            mPageTable = mWork
            k_page_stride = cutlass.Int32(0)
            scale_page_stride = cutlass.Int32(0)
        if cutlass.const_expr(self.cluster_select):
            if cutlass.const_expr(mTopkIdx is None or mTopkLength is None):
                raise ValueError("cluster select needs the TopK outputs")
        else:
            mTopkIdx = mWork
            mTopkLength = mWork
        # Rows of the E4M3 K view: the TMA zero-fills K rows at or beyond it.
        k_centers = cutlass.Int32(cute.size(mK, mode=[0]))
        op = tcgen05.MmaF8F6F4Op(
            self.io_dtype,
            self.io_dtype,
            self.acc_dtype,
            self.mma_inst_shape_mnk,
            tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.SMEM,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)

        q_smem_layout = sm100_utils.make_smem_layout_b(
            tiled_mma,
            self.mma_tiler_mnk,
            self.io_dtype,
            # Segmented CTAs alternate two Q stages, one per task segment.
            self.q_barrier_stages if self.segmented else self.q_stages,
        )
        k_smem_layout = sm100_utils.make_smem_layout_a(
            tiled_mma,
            self.mma_tiler_mnk,
            self.io_dtype,
            self.k_stages,
        )

        cta_layout_mnk = cute.make_layout(self.cluster_shape_mnk)
        cta_layout_vmnk = cute.tiled_divide(cta_layout_mnk, (tiled_mma.thr_id,))

        if cutlass.const_expr(self.cluster_select):
            # Every CTA of the select cluster loads its own Q copy.
            tma_load_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE)
        else:
            tma_load_op = cpasync.CopyBulkTensorTileG2SMulticastOp(
                tcgen05.CtaGroup.ONE
            )
        q_tma_atom, q_tma_tensor = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op,
            mQ,
            cute.select(q_smem_layout, mode=[0, 1, 2]),
            self.mma_tiler_mnk,
            tiled_mma,
            cta_layout_vmnk.shape,
        )
        k_tma_atom, k_tma_tensor = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op,
            mK,
            cute.select(k_smem_layout, mode=[0, 1, 2]),
            self.mma_tiler_mnk,
            tiled_mma,
            cta_layout_vmnk.shape,
        )

        @cute.struct
        class SharedStorage:
            q_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.q_barrier_stages * 2
            ]
            k_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.k_stages * 2]
            acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.acc_stages * 2]
            khalf_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.khalf_barriers]
            # Ring slots' full (bulk copies landed) and empty (converted)
            # barriers.
            ring_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, max(2 * self.ring_slots, 1)
            ]
            work_mbar: cutlass.Int64
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buffer: cutlass.Int32

        # The layout (no ring barriers) of the per-thread staging variants.
        @cute.struct
        class ThreadStagedSharedStorage:
            q_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.q_barrier_stages * 2
            ]
            k_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.k_stages * 2]
            acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.acc_stages * 2]
            khalf_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.khalf_barriers]
            work_mbar: cutlass.Int64
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buffer: cutlass.Int32

        self.shared_storage = (
            SharedStorage if self.warp_staging else ThreadStagedSharedStorage
        )
        sm_scale_log2e = sm_scale * cutlass.Float32(self.log2_e)
        kv_block_stride = cutlass.Int32(cute.size(mTopkScore, mode=[1]))
        mTopkScoreFlat = cute.make_tensor(
            mTopkScore.iterator,
            cute.make_layout(cute.size(mTopkScore)),
        )
        launch_cluster = self.cluster_shape_mnk
        if cutlass.const_expr(self.cluster_select):
            launch_cluster = (1, self.cluster_select_ctas, 1)
        self.kernel(
            tiled_mma,
            q_tma_atom,
            q_tma_tensor,
            k_tma_atom,
            k_tma_tensor,
            cta_layout_vmnk,
            q_smem_layout,
            k_smem_layout,
            mTopkScoreFlat,
            mWork,
            sm_scale_log2e,
            kv_block_stride,
            mKPacked,
            mKScale,
            mPageTable,
            k_page_stride,
            scale_page_stride,
            k_centers,
            mTopkIdx,
            mTopkLength,
        ).launch(
            grid=(
                grid_x * self.cta_group_size,
                grid_y,
                1,
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=launch_cluster,
            stream=stream,
            min_blocks_per_mp=self.launch_min_blocks,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _stage_work_entry(
        self,
        mWork: cute.Tensor,
        sWork: cute.Tensor,
        work_mbar,
        warp_idx: cutlass.Int32,
    ) -> None:
        """Copy this CTA's work entry (plan-owned) into shared memory.

        One bulk copy at kernel entry completing on ``work_mbar``; every role
        waits for it right before reading the fields it uses
        (``_work_fields``), so no entry field occupies registers across the
        role split and no CTA barrier waits for the copy. Segmented CTAs copy
        all SEGMENT_MAX_ENTRIES of their entries at once.
        """
        entry_bytes = WORK_WORDS * 4 * self.work_entries
        if warp_idx == cutlass.Int32(0):
            if cute.arch.lane_idx() == cutlass.Int32(0):
                cute.arch.mbarrier_init(work_mbar, 1)
                cute.arch.mbarrier_init_fence()
                cute.arch.mbarrier_arrive_and_expect_tx(work_mbar, entry_bytes)
                _bulk_load_row(
                    _shared_address(sWork.iterator),
                    mWork.iterator.toint()
                    + cutlass.Int64(self._work_entry_index())
                    * cutlass.Int64(entry_bytes),
                    cutlass.Int32(entry_bytes),
                    _shared_address(work_mbar),
                )

    @cute.jit
    def _num_segments(self, sWork: cute.Tensor, work_mbar) -> cutlass.Int32:
        """Task segments of a segmented CTA (waits for the staged entries)."""
        cute.arch.mbarrier_wait(work_mbar, cutlass.Int32(0))
        return cute.arch.make_warp_uniform(sWork[WORK_SEGMENTS])

    @cute.jit
    def _segment_entry(self, sWork: cute.Tensor, segment: cutlass.Int32) -> cute.Tensor:
        """Staged work entry of task segment ``segment`` of a segmented CTA."""
        return cute.make_tensor(
            sWork.iterator + segment * cutlass.Int32(WORK_WORDS),
            cute.make_layout((WORK_WORDS,)),
        )

    @cute.jit
    def _work_fields(
        self,
        sWork: cute.Tensor,
        work_mbar,
        wait: cutlass.Constexpr[bool] = True,
        warp_uniform: cutlass.Constexpr[bool] = True,
    ) -> tuple[
        cutlass.Boolean,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Int32,
    ]:
        """Fields of the staged work entry (written by the plan's schedule kernel).

        Returns ``(task_valid, q_cluster_begin, q_start, score_start, q_end,
        seq_q, seq_k, k_tile_begin, num_split_k_tiles, pad_end, task_tiles,
        k_base, page_row)``. Waits for the staged copy first (``wait``; a
        thread that already waited may skip it); the work mbarrier is
        initialized before the CTA barrier of the pipeline setup (or, for
        thread 0, by this thread). ``warp_uniform`` (whole converged warps
        only) moves the fields into uniform registers.
        """
        if cutlass.const_expr(wait):
            cute.arch.mbarrier_wait(work_mbar, cutlass.Int32(0))
        # Every field is the same for the whole CTA: keep them in uniform
        # registers so that the address and bound arithmetic built on them
        # stays on the uniform datapath.
        fields = [
            cute.arch.make_warp_uniform(sWork[word])
            if cutlass.const_expr(warp_uniform)
            else sWork[word]
            for word in (
                WORK_VALID,
                WORK_Q_BEGIN,
                WORK_Q_START,
                WORK_SCORE_START,
                WORK_Q_END,
                WORK_SEQ_Q,
                WORK_SEQ_K,
                WORK_TILE_BEGIN,
                WORK_COMPUTE_TILES,
                WORK_PAD_END,
                WORK_TASK_TILES,
                WORK_K_BASE,
                WORK_PAGE_ROW,
            )
        ]
        return (fields[0] != cutlass.Int32(0), *fields[1:])

    @cute.jit
    def _init_ring_barriers(self, ring_mbar) -> None:
        """Slot s: full barrier s (the K load warp's expect-tx arrival plus
        the bulk copies' bytes), empty barrier ring_slots + s (one elected
        arrival per math warp once its page is converted). The caller
        (thread 0) fences the inits."""
        for i in cutlass.range_constexpr(self.ring_slots):
            cute.arch.mbarrier_init(ring_mbar + cutlass.Int32(i), 1)
            cute.arch.mbarrier_init(
                ring_mbar + cutlass.Int32(self.ring_slots + i),
                self.num_math_wgs * self.math_threads // 32,
            )

    @cute.jit
    def _register_chosen(
        self,
        sWork: cute.Tensor,
        task_valid: cutlass.Boolean,
        num_split_k_tiles: cutlass.Int32,
        segments: cutlass.Int32 = None,
    ) -> cutlass.Boolean:
        """Whether a ``ring_choice`` CTA keeps the register staging: its
        staged work entry (every task segment of a segmented CTA) holds fewer
        than RING_MIN_CTA_TILES K tiles; longer CTAs stage through the ring.
        Every role reads the same entry, so the K load warp and the math
        group choose alike. The caller passes the (first) entry's valid flag
        and tile count it already read (and a segmented CTA's segment
        count): a one-segment CTA chooses with one compare, and only the
        later segments of a segmented CTA are read here. The register
        staging is the branch taken first (fall-through) at every role's
        choice."""
        tiles = cutlass.Int32(0)
        if task_valid:
            tiles = num_split_k_tiles
        if cutlass.const_expr(self.segmented):
            for segment in cutlass.range(cutlass.Int32(1), segments, unroll=1):
                base = segment * cutlass.Int32(WORK_WORDS)
                if sWork[base + cutlass.Int32(WORK_VALID)] != cutlass.Int32(0):
                    tiles = tiles + sWork[base + cutlass.Int32(WORK_COMPUTE_TILES)]
        return tiles < cutlass.Int32(RING_MIN_CTA_TILES)

    @cute.jit
    def _pdl_wait(
        self, task_valid: cutlass.Boolean, kv_block_stride: cutlass.Int32
    ) -> None:
        """Wait for the stream predecessor before a role's first Q/K read or
        score write.

        A CTA past the dealt ones (invalid work entry) reads nothing but its
        plan-owned work entry and writes no global memory. On the tiled
        schedules over the E4M3 workspace, and on the pipelined one-panel
        streaming schedule when a TopK tier above 4096 blocks follows
        (``kv_block_stride``, the score-row stride of that tier), it skips
        the wait: it frees its SM (and TMEM) right after its prologue for the
        dependent selector's CTAs instead of holding it until the predecessor
        grid completes.
        Work entry 0 always waits, so the grid never completes ahead of its
        predecessor. Every other fused-dequant CTA (latency, two-panel and
        sequential one-panel schedules) and every cluster-select CTA always
        waits.
        """
        if cutlass.const_expr(self.use_pdl):
            if cutlass.const_expr(
                self.cluster_select
                or (self.fused_dequant and not self._pipelined_groups())
            ):
                cute.arch.griddepcontrol_wait()
            elif cutlass.const_expr(self.fused_dequant):
                if (
                    task_valid
                    or self._work_entry_index() == cutlass.Int32(0)
                    or kv_block_stride <= cutlass.Int32(SELECTOR_ROOM_MIN_STRIDE)
                ):
                    cute.arch.griddepcontrol_wait()
            else:
                if task_valid or self._work_entry_index() == cutlass.Int32(0):
                    cute.arch.griddepcontrol_wait()

    @cute.jit
    def _work_entry_index(self) -> cutlass.Int32:
        """Work entry of this CTA: blockIdx.x * gridDim.y + blockIdx.y."""
        bidx, bidy, _ = cute.arch.block_idx()
        _, grid_y, _ = cute.arch.grid_dim()
        return (
            cutlass.Int32(bidx) // cutlass.Int32(self.cta_group_size)
        ) * cutlass.Int32(grid_y) + cutlass.Int32(bidy)

    @cute.jit
    def _inline_page(
        self,
        sWork: cute.Tensor,
        page: cutlass.Int32,
    ) -> cutlass.Int32:
        """Physical page ``page`` (< WORK_INLINE_PAGES) of this CTA's tiles
        (staged work entry; read after ``_work_fields``)."""
        return sWork[cutlass.Int32(WORK_PAGES) + page]

    @cute.jit
    def _prefetch_operands_l2(
        self,
        warp_idx: cutlass.Int32,
        kv_block_stride: cutlass.Int32,
        tiled_mma: cute.TiledMma,
        tma_atom_q: cute.CopyAtom,
        mQ: cute.Tensor,
        sQ: cute.Tensor,
        tma_atom_k: cute.CopyAtom,
        mK: cute.Tensor,
        sK: cute.Tensor,
        cta_layout_vmnk: cute.Layout,
        cta_in_cluster_coord_vmnk: cute.Coord,
        mma_tile_coord_v: cutlass.Int32,
        mKPacked: cute.Tensor,
        mKScale: cute.Tensor,
        k_centers: cutlass.Int32,
    ) -> None:
        # Contiguous plans: the first operand loads otherwise wait for the
        # work entry and then pay a second memory round trip. The Q and K
        # load warps warm L2 with the tiles this CTA reads first, addressed
        # from the grid and launch arguments alone (the single request starts
        # at row zero; tasks launch deepest first and K splits are contiguous
        # stride partitions, as the schedule writes them). This is only a
        # cache hint: the producers' loads use the work entry.
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        if warp_idx == self.q_load_warp_id:
            bidx, _, _ = cute.arch.block_idx()
            num_task_slots, _, _ = cute.arch.grid_dim()
            task_idx = cutlass.Int32(bidx) // cutlass.Int32(self.cta_group_size)
            q_cluster_begin = (
                cutlass.Int32(num_task_slots) // cutlass.Int32(self.cta_group_size)
                - cutlass.Int32(1)
                - task_idx
            ) * cutlass.Int32(self.q_per_cluster)
            mQ_task = cute.domain_offset(
                (q_cluster_begin * cutlass.Int32(self.q_heads), 0), mQ
            )
            gQ = cute.local_tile(
                mQ_task,
                cute.slice_(self.mma_tiler_mnk, (0, None, None)),
                (None, None),
            )
            tCgQ = thr_mma.partition_B(gQ)
            _, tQgQ = cpasync.tma_partition(
                tma_atom_q,
                cta_in_cluster_coord_vmnk[1],
                cute.make_layout(cute.size(cta_layout_vmnk, mode=[1])),
                cute.group_modes(sQ, 0, 3),
                cute.group_modes(tCgQ, 0, 3),
            )
            for q_panel in cutlass.range_constexpr(self.q_stages):
                cute.prefetch(tma_atom_q, tQgQ[(None, q_panel, 0)])
        elif warp_idx == self.k_load_warp_id:
            # Same contiguous split as the schedule, before causal trimming.
            _, k_split_idx, _ = cute.arch.block_idx()
            _, num_k_splits, _ = cute.arch.grid_dim()
            num_score_tiles = cute.ceil_div(kv_block_stride, self.blocks_per_n)
            tiles_per_split = num_score_tiles // cutlass.Int32(num_k_splits)
            extra_tiles = num_score_tiles - tiles_per_split * cutlass.Int32(
                num_k_splits
            )
            split_rank = cutlass.Int32(k_split_idx)
            extra_prefix = split_rank
            if extra_prefix > extra_tiles:
                extra_prefix = extra_tiles
            k_tile_begin = split_rank * tiles_per_split + extra_prefix
            num_tiles = tiles_per_split
            if split_rank < extra_tiles:
                num_tiles += cutlass.Int32(1)
            # Prefetch only the first K ring; the producer issues later tiles
            # a full ring ahead of their MMAs.
            if num_tiles > cutlass.Int32(self.k_stages):
                num_tiles = cutlass.Int32(self.k_stages)
            if cutlass.const_expr(self.fused_dequant):
                # Fused tiles read the packed centers and their scales: one
                # contiguous bulk hint per tile and operand, clamped to K.
                for k_tile_idx in cutlass.range(num_tiles, unroll=1):
                    c_begin = (k_tile_begin + k_tile_idx) * cutlass.Int32(
                        self.n_block_size
                    )
                    c_end = c_begin + cutlass.Int32(self.n_block_size)
                    if c_end > k_centers:
                        c_end = k_centers
                    if c_end > c_begin:
                        _prefetch_l2_bulk(
                            mKPacked.iterator.toint()
                            + cutlass.Int64(c_begin) * cutlass.Int64(self.head_dim // 2),
                            (c_end - c_begin) * cutlass.Int32(self.head_dim // 2),
                        )
                        _prefetch_l2_bulk(
                            mKScale.iterator.toint()
                            + cutlass.Int64(c_begin) * cutlass.Int64(self.head_dim // 16),
                            (c_end - c_begin) * cutlass.Int32(self.head_dim // 16),
                        )
                num_tiles = cutlass.Int32(0)
            gK = cute.local_tile(
                mK,
                cute.slice_(self.mma_tiler_mnk, (None, 0, None)),
                (None, None),
            )
            tCgK = thr_mma.partition_A(gK)
            _, tKgK = cpasync.tma_partition(
                tma_atom_k,
                cta_in_cluster_coord_vmnk[2],
                cute.make_layout(cute.size(cta_layout_vmnk, mode=[2])),
                cute.group_modes(sK, 0, 3),
                cute.group_modes(tCgK, 0, 3),
            )
            for k_tile_idx in cutlass.range(num_tiles, unroll=1):
                cute.prefetch(tma_atom_k, tKgK[(None, k_tile_begin + k_tile_idx, 0)])

    @cute.jit
    def _prefetch_paged_q_l2(
        self,
        task_valid: cutlass.Boolean,
        q_start: cutlass.Int32,
        q_cluster_begin: cutlass.Int32,
        num_split_k_tiles: cutlass.Int32,
        tiled_mma: cute.TiledMma,
        tma_atom_q: cute.CopyAtom,
        mQ: cute.Tensor,
        sQ: cute.Tensor,
        cta_layout_vmnk: cute.Layout,
        cta_in_cluster_coord_vmnk: cute.Coord,
        mma_tile_coord_v: cutlass.Int32,
    ) -> None:
        # Paged plans warm L2 with this CTA's Q panels ahead of the PDL wait.
        if task_valid and num_split_k_tiles > cutlass.Int32(0):
            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
            mQ_task = cute.domain_offset(
                ((q_start + q_cluster_begin) * cutlass.Int32(self.q_heads), 0), mQ
            )
            gQ = cute.local_tile(
                mQ_task,
                cute.slice_(self.mma_tiler_mnk, (0, None, None)),
                (None, None),
            )
            tCgQ = thr_mma.partition_B(gQ)
            _, tQgQ = cpasync.tma_partition(
                tma_atom_q,
                cta_in_cluster_coord_vmnk[1],
                cute.make_layout(cute.size(cta_layout_vmnk, mode=[1])),
                cute.group_modes(sQ, 0, 3),
                cute.group_modes(tCgQ, 0, 3),
            )
            for q_panel in cutlass.range_constexpr(self.q_stages):
                cute.prefetch(tma_atom_q, tQgQ[(None, q_panel, 0)])

    @cute.jit
    def _prefetch_paged_k_l2(
        self,
        task_valid: cutlass.Boolean,
        num_split_k_tiles: cutlass.Int32,
        sWork: cute.Tensor,
        mKPacked: cute.Tensor,
        mKScale: cute.Tensor,
        k_page_stride: cutlass.Int32,
        scale_page_stride: cutlass.Int32,
    ) -> None:
        # Fused-dequant paged plans warm L2 with the packed pages and scales
        # of this CTA's first tiles (inline pages of the work entry), ahead
        # of the PDL wait: one lane per page.
        if task_valid and num_split_k_tiles > cutlass.Int32(0):
            pages_per_tile = self.n_block_size // CENTERS_PER_PAGE
            num_pages = num_split_k_tiles * cutlass.Int32(pages_per_tile)
            if num_pages > cutlass.Int32(FUSED_DEQUANT_MAX_TILES * pages_per_tile):
                num_pages = cutlass.Int32(FUSED_DEQUANT_MAX_TILES * pages_per_tile)
            lane = cute.arch.lane_idx()
            if lane < num_pages:
                page = cutlass.Int64(self._inline_page(sWork, lane))
                _prefetch_l2_bulk(
                    mKPacked.iterator.toint() + page * cutlass.Int64(k_page_stride),
                    cutlass.Int32(CENTERS_PER_PAGE * self.head_dim // 2),
                )
                _prefetch_l2_bulk(
                    mKScale.iterator.toint() + page * cutlass.Int64(scale_page_stride),
                    cutlass.Int32(CENTERS_PER_PAGE * self.head_dim // 16),
                )

    @cute.jit
    def _prefetch_paged_groups(
        self,
        task_valid: cutlass.Boolean,
        k_tile_begin: cutlass.Int32,
        num_split_k_tiles: cutlass.Int32,
        seq_k: cutlass.Int32,
        page_row: cutlass.Int32,
        sWork: cute.Tensor,
        mKPacked: cute.Tensor,
        mKScale: cute.Tensor,
        mPageTable: cute.Tensor,
        k_page_stride: cutlass.Int32,
        scale_page_stride: cutlass.Int32,
    ) -> None:
        """Warm L2 with each fused-dequant group's pages one group ahead.

        Paged CTAs that own several tile groups stage them one after the
        other. Once the math threads start group g (they publish g in the
        work entry's progress word), this otherwise idle warp looks up the
        pages of group g + 1 and issues their bulk L2 prefetches (packed
        rows on lanes 0-15, scales on lanes 16-31), so that group's loads
        hit L2. A pure cache hint: a late or early prefetch never changes
        results, and the warp never waits on a pipeline barrier.
        """
        num_groups = cutlass.Int32(0)
        if task_valid:
            num_groups = (
                num_split_k_tiles + cutlass.Int32(FUSED_DEQUANT_MAX_TILES - 1)
            ) // cutlass.Int32(FUSED_DEQUANT_MAX_TILES)
        pages_per_tile = self.n_block_size // CENTERS_PER_PAGE
        lane = cute.arch.lane_idx()
        pair = lane % cutlass.Int32(FUSED_DEQUANT_MAX_TILES * pages_per_tile)
        tile_in_group = pair // cutlass.Int32(pages_per_tile)
        page_in_tile = pair % cutlass.Int32(pages_per_tile)
        last_page = (
            (seq_k + cutlass.Int32(PAGE_SIZE - 1)) // cutlass.Int32(PAGE_SIZE)
            - cutlass.Int32(1)
        )
        progress = _shared_address(sWork.iterator) + cutlass.Int32(WORK_GROUP * 4)
        for group in cutlass.range(1, num_groups, 1, unroll=1):
            # One-panel streaming CTAs issue group g's loads while they still
            # drain group g - 1: warm L2 two groups ahead of the group they
            # stage (one group ahead on the other schedules, which load each
            # group when they start it).
            while _load_shared_volatile_b32(progress) < group - cutlass.Int32(
                self._prefetch_lookahead_groups()
            ):
                _nanosleep(256)
            tile = group * cutlass.Int32(FUSED_DEQUANT_MAX_TILES) + tile_in_group
            logical = (k_tile_begin + tile) * cutlass.Int32(pages_per_tile) + page_in_tile
            if tile < num_split_k_tiles and logical <= last_page:
                page = cutlass.Int64(mPageTable[page_row + logical])
                if lane < cutlass.Int32(FUSED_DEQUANT_MAX_TILES * pages_per_tile):
                    _prefetch_l2_bulk(
                        mKPacked.iterator.toint() + page * cutlass.Int64(k_page_stride),
                        cutlass.Int32(CENTERS_PER_PAGE * self.head_dim // 2),
                    )
                else:
                    _prefetch_l2_bulk(
                        mKScale.iterator.toint()
                        + page * cutlass.Int64(scale_page_stride),
                        cutlass.Int32(CENTERS_PER_PAGE * self.head_dim // 16),
                    )

    @cute.jit
    def _q_role_segmented(
        self,
        sWork: cute.Tensor,
        work_mbar,
        tiled_mma: cute.TiledMma,
        q_tma_atom: cute.CopyAtom,
        q_tma_tensor: cute.Tensor,
        mQ: cute.Tensor,
        sQ: cute.Tensor,
        cta_layout_vmnk: cute.Layout,
        cta_in_cluster_coord_vmnk: cute.Coord,
        mma_tile_coord_v: cutlass.Int32,
        q_mcast_mask: cutlass.Int16,
        q_pipe,
        mTopkScore: cute.Tensor,
        kv_block_stride: cutlass.Int32,
    ) -> None:
        """Q warp of a segmented CTA: each task segment's panel into Q stage
        ``segment`` % 2 (and its first sentinel rows), then the Q drain.

        Every segmented role reads its first segment's fields before the PDL
        wait, as the one-request schedules do, and runs a lone segment (most
        CTAs) on them with the segment index and tile base folded to 0.
        """
        segments = self._num_segments(sWork, work_mbar)
        first = self._work_fields(sWork, work_mbar, wait=False)
        self._prefetch_paged_q_l2(
            first[0],
            first[2],
            first[1],
            first[8],
            tiled_mma,
            q_tma_atom,
            q_tma_tensor,
            sQ,
            cta_layout_vmnk,
            cta_in_cluster_coord_vmnk,
            mma_tile_coord_v,
        )
        self._pdl_wait(first[0], kv_block_stride)
        args = (
            tiled_mma, q_tma_atom, mQ, sQ, cta_layout_vmnk, cta_in_cluster_coord_vmnk,
            mma_tile_coord_v, q_mcast_mask, q_pipe, mTopkScore, kv_block_stride,
        )
        if segments == cutlass.Int32(1):
            self._q_segment(first, cutlass.Int32(0), *args)
        else:
            for segment in cutlass.range(segments, unroll=1):
                self._q_segment(
                    self._work_fields(self._segment_entry(sWork, segment), work_mbar, wait=False),
                    segment,
                    *args,
                )
        q_pipe.producer_tail(
            pipeline.PipelineState(
                self.q_barrier_stages,
                segments,
                segments % cutlass.Int32(self.q_barrier_stages),
                ((segments // cutlass.Int32(self.q_barrier_stages)) & cutlass.Int32(1))
                ^ cutlass.Int32(1),
            )
        )

    @cute.jit
    def _q_segment(
        self,
        fields,
        segment: cutlass.Int32,
        tiled_mma: cute.TiledMma,
        q_tma_atom: cute.CopyAtom,
        mQ: cute.Tensor,
        sQ: cute.Tensor,
        cta_layout_vmnk: cute.Layout,
        cta_in_cluster_coord_vmnk: cute.Coord,
        mma_tile_coord_v: cutlass.Int32,
        q_mcast_mask: cutlass.Int16,
        q_pipe,
        mTopkScore: cute.Tensor,
        kv_block_stride: cutlass.Int32,
    ) -> None:
        (
            task_valid,
            q_cluster_begin,
            q_start,
            score_start,
            q_end,
            _,
            _,
            k_tile_begin,
            num_split_k_tiles,
            pad_end,
            _,
            _,
            _,
        ) = fields
        self._q_producer_once(
            task_valid,
            q_cluster_begin,
            q_start,
            score_start,
            q_end,
            num_split_k_tiles,
            k_tile_begin,
            pad_end,
            tiled_mma,
            q_tma_atom,
            mQ,
            sQ,
            cta_layout_vmnk,
            cta_in_cluster_coord_vmnk,
            mma_tile_coord_v,
            q_mcast_mask,
            q_pipe,
            mTopkScore,
            kv_block_stride,
            segment,
        )

    @cute.jit
    def _k_role_segmented(
        self,
        sWork: cute.Tensor,
        work_mbar,
        mKPacked: cute.Tensor,
        mKScale: cute.Tensor,
        mPageTable: cute.Tensor,
        k_page_stride: cutlass.Int32,
        scale_page_stride: cutlass.Int32,
        ring_base,
        ring_mbar,
        k_pipe,
        kv_block_stride: cutlass.Int32,
    ) -> None:
        """K warp of a segmented CTA: the ring copies (or the L2 prefetch of
        the register-pipelined schedule) of each task segment in turn, then
        the drain of the K stage releases of all the CTA's tiles."""
        segments = self._num_segments(sWork, work_mbar)
        first = self._work_fields(sWork, work_mbar, wait=False)
        self._prefetch_paged_k_l2(
            first[0],
            first[8],
            sWork,
            mKPacked,
            mKScale,
            k_page_stride,
            scale_page_stride,
        )
        use_register = None
        if cutlass.const_expr(self.ring_choice):
            use_register = self._register_chosen(sWork, first[0], first[8], segments)
        self._pdl_wait(first[0], kv_block_stride)
        args = (
            mKPacked, mKScale, mPageTable, k_page_stride, scale_page_stride, ring_base,
            ring_mbar,
        )
        tile_base = cutlass.Int32(0)
        if segments == cutlass.Int32(1):
            tile_base = self._k_segment(
                first, sWork, cutlass.Int32(0), *args, use_register=use_register
            )
        else:
            for segment in cutlass.range(segments, unroll=1):
                entry = self._segment_entry(sWork, segment)
                tile_base = tile_base + self._k_segment(
                    self._work_fields(entry, work_mbar, wait=False),
                    entry,
                    tile_base,
                    *args,
                    use_register=use_register,
                )
        k_pipe.producer_tail(
            pipeline.PipelineState(
                self.k_stages,
                tile_base,
                tile_base % cutlass.Int32(self.k_stages),
                ((tile_base // cutlass.Int32(self.k_stages)) & cutlass.Int32(1))
                ^ cutlass.Int32(1),
            )
        )

    @cute.jit
    def _k_segment(
        self,
        fields,
        entry: cute.Tensor,
        tile_base: cutlass.Int32,
        mKPacked: cute.Tensor,
        mKScale: cute.Tensor,
        mPageTable: cute.Tensor,
        k_page_stride: cutlass.Int32,
        scale_page_stride: cutlass.Int32,
        ring_base,
        ring_mbar,
        use_register=None,
    ) -> cutlass.Int32:
        """One task segment of the K warp; returns its tile count."""
        (
            task_valid,
            _,
            _,
            _,
            _,
            _,
            seq_k,
            k_tile_begin,
            num_split_k_tiles,
            _,
            _,
            _,
            page_row,
        ) = fields
        ring_args = (
            task_valid, k_tile_begin, num_split_k_tiles, seq_k, page_row, entry, mKPacked,
            mKScale, mPageTable, k_page_stride, scale_page_stride, ring_base, ring_mbar,
            tile_base,
        )
        prefetch_args = (
            task_valid, k_tile_begin, num_split_k_tiles, seq_k, page_row, entry, mKPacked,
            mKScale, mPageTable, k_page_stride, scale_page_stride,
        )
        if cutlass.const_expr(self.ring_choice):
            # The CTA's choice (``_register_chosen``): the L2 prefetch of the
            # register-pipelined staging, or the ring copies.
            if use_register:
                self._prefetch_paged_groups(*prefetch_args)
            else:
                self._ring_produce(*ring_args)
        elif cutlass.const_expr(self.ring_staging):
            self._ring_produce(*ring_args)
        else:
            self._prefetch_paged_groups(*prefetch_args)
        return num_split_k_tiles

    @cute.jit
    def _pad_role_segmented(
        self,
        sWork: cute.Tensor,
        work_mbar,
        cta_rank: cutlass.Int32,
        mTopkScore: cute.Tensor,
        kv_block_stride: cutlass.Int32,
    ) -> None:
        """Pad warp of a segmented CTA: its rows of each segment's sentinel tail."""
        segments = self._num_segments(sWork, work_mbar)
        first = self._work_fields(sWork, work_mbar, wait=False)
        self._pdl_wait(first[0], kv_block_stride)
        if segments == cutlass.Int32(1):
            self._pad_segment(first, cta_rank, mTopkScore, kv_block_stride)
        else:
            for segment in cutlass.range(segments, unroll=1):
                self._pad_segment(
                    self._work_fields(self._segment_entry(sWork, segment), work_mbar, wait=False),
                    cta_rank,
                    mTopkScore,
                    kv_block_stride,
                )

    @cute.jit
    def _pad_segment(
        self,
        fields,
        cta_rank: cutlass.Int32,
        mTopkScore: cute.Tensor,
        kv_block_stride: cutlass.Int32,
    ) -> None:
        (
            task_valid,
            q_cluster_begin,
            _,
            score_start,
            q_end,
            _,
            _,
            k_tile_begin,
            num_split_k_tiles,
            pad_end,
            _,
            _,
            _,
        ) = fields
        self._pad_tail(
            task_valid,
            q_cluster_begin,
            score_start,
            q_end,
            k_tile_begin,
            num_split_k_tiles,
            pad_end,
            cta_rank,
            mTopkScore,
            kv_block_stride,
            (self.q_per_cta + 1) // 2,
            self.q_per_cta,
        )

    @cute.jit
    def _mma_role_segmented(
        self,
        sWork: cute.Tensor,
        work_mbar,
        q_pipe,
        k_pipe,
        acc_pipe,
        tiled_mma: cute.TiledMma,
        tCrQ: cute.Tensor,
        tCrK: cute.Tensor,
        tCtAcc_staged: cute.Tensor,
        is_leader_cta: cutlass.Boolean,
        khalf_mbar,
        kv_block_stride: cutlass.Int32,
    ) -> None:
        """MMA warp of a segmented CTA: each task segment's tiles against its
        Q stage, then the drain of the accumulator stages."""
        segments = self._num_segments(sWork, work_mbar)
        first = self._work_fields(sWork, work_mbar, wait=False)
        self._pdl_wait(first[0], kv_block_stride)
        args = (
            q_pipe, k_pipe, acc_pipe, tiled_mma, tCrQ, tCrK, tCtAcc_staged, is_leader_cta,
            khalf_mbar,
        )
        tile_base = cutlass.Int32(0)
        if segments == cutlass.Int32(1):
            tile_base = self._mma_segment(first, cutlass.Int32(0), cutlass.Int32(0), *args)
        else:
            for segment in cutlass.range(segments, unroll=1):
                tile_base = tile_base + self._mma_segment(
                    self._work_fields(self._segment_entry(sWork, segment), work_mbar, wait=False),
                    segment,
                    tile_base,
                    *args,
                )
        if is_leader_cta:
            acc_pipe.producer_tail(
                pipeline.PipelineState(
                    self.acc_stages,
                    tile_base,
                    tile_base % cutlass.Int32(self.acc_stages),
                    ((tile_base // cutlass.Int32(self.acc_stages)) & cutlass.Int32(1))
                    ^ cutlass.Int32(1),
                )
            )

    @cute.jit
    def _mma_segment(
        self,
        fields,
        segment: cutlass.Int32,
        tile_base: cutlass.Int32,
        q_pipe,
        k_pipe,
        acc_pipe,
        tiled_mma: cute.TiledMma,
        tCrQ: cute.Tensor,
        tCrK: cute.Tensor,
        tCtAcc_staged: cute.Tensor,
        is_leader_cta: cutlass.Boolean,
        khalf_mbar,
    ) -> cutlass.Int32:
        """One task segment of the MMA warp; returns its tile count."""
        (
            task_valid,
            q_cluster_begin,
            _,
            _,
            q_end,
            _,
            _,
            _,
            num_split_k_tiles,
            _,
            _,
            _,
            _,
        ) = fields
        active_panels = cutlass.Int32(0)
        if task_valid:
            active_panels = (
                q_end - q_cluster_begin + cutlass.Int32(self.q_per_drain - 1)
            ) // cutlass.Int32(self.q_per_drain)
        self._mma_producer_once(
            task_valid,
            num_split_k_tiles,
            q_pipe,
            k_pipe,
            acc_pipe,
            tiled_mma,
            tCrQ,
            tCrK,
            tCtAcc_staged,
            is_leader_cta,
            active_panels,
            khalf_mbar,
            tile_base,
            segment,
        )
        return num_split_k_tiles

    @cute.jit
    def _math_segment(
        self,
        math_wg: cutlass.Constexpr[int],
        fields,
        entry: cute.Tensor,
        tile_base: cutlass.Int32,
        sm_scale_log2e: cutlass.Float32,
        acc_pipe,
        tmem_tiled_copy: cute.TiledCopy,
        tTR_tAcc_staged: cute.Tensor,
        tTR_rAcc: cute.Tensor,
        row_m: cutlass.Int32,
        mTopkScore: cute.Tensor,
        kv_block_stride: cutlass.Int32,
        sel_row_addr: cutlass.Int32,
        sel_mbar_addr: cutlass.Int32,
        tidx: cutlass.Int32,
        k_centers: cutlass.Int32,
        mKPacked: cute.Tensor,
        mKScale: cute.Tensor,
        mPageTable: cute.Tensor,
        k_page_stride: cutlass.Int32,
        scale_page_stride: cutlass.Int32,
        sK: cute.Tensor,
        k_pipe,
        khalf_mbar,
        ring_base,
        ring_mbar,
        use_register=None,
    ) -> cutlass.Int32:
        """One task segment of a math group of a segmented CTA; returns its
        tile count."""
        (
            task_valid,
            q_cluster_begin,
            _,
            score_start,
            q_end,
            seq_q,
            seq_k,
            k_tile_begin,
            num_split_k_tiles,
            _,
            _,
            _,
            page_row,
        ) = fields
        self._math_wg_once(
            math_wg,
            task_valid,
            q_cluster_begin,
            score_start,
            q_end,
            seq_q,
            seq_k,
            num_split_k_tiles,
            k_tile_begin,
            sm_scale_log2e,
            acc_pipe,
            tmem_tiled_copy,
            tTR_tAcc_staged,
            tTR_rAcc,
            row_m,
            mTopkScore,
            kv_block_stride,
            sel_row_addr,
            sel_mbar_addr,
            tidx,
            k_centers,
            page_row,
            entry,
            mKPacked,
            mKScale,
            mPageTable,
            k_page_stride,
            scale_page_stride,
            sK,
            k_pipe,
            khalf_mbar,
            ring_base,
            ring_mbar,
            tile_base,
            use_register=use_register,
        )
        return num_split_k_tiles

    @cute.jit
    def _math_role(
        self,
        math_wg: cutlass.Constexpr[int],
        sWork: cute.Tensor,
        work_mbar,
        sm_scale_log2e: cutlass.Float32,
        acc_pipe,
        tmem_tiled_copy: cute.TiledCopy,
        tTR_tAcc_staged: cute.Tensor,
        tTR_rAcc: cute.Tensor,
        row_m: cutlass.Int32,
        mTopkScore: cute.Tensor,
        kv_block_stride: cutlass.Int32,
        sel_row_addr: cutlass.Int32,
        sel_mbar_addr: cutlass.Int32,
        tidx: cutlass.Int32,
        k_centers: cutlass.Int32,
        mKPacked: cute.Tensor,
        mKScale: cute.Tensor,
        mPageTable: cute.Tensor,
        k_page_stride: cutlass.Int32,
        scale_page_stride: cutlass.Int32,
        sK: cute.Tensor,
        k_pipe,
        khalf_mbar,
        ring_base=None,
        ring_mbar=None,
    ) -> None:
        cute.arch.setmaxregister_increase(self.num_regs_math)
        if cutlass.const_expr(self.segmented):
            # One task segment after the other; the staging and drain
            # pipeline states continue over the CTA's tiles.
            segments = self._num_segments(sWork, work_mbar)
            first = self._work_fields(sWork, work_mbar, wait=False)
            use_register = None
            if cutlass.const_expr(self.ring_choice):
                use_register = self._register_chosen(sWork, first[0], first[8], segments)
            self._pdl_wait(first[0], kv_block_stride)
            args = (
                sm_scale_log2e, acc_pipe, tmem_tiled_copy, tTR_tAcc_staged, tTR_rAcc, row_m,
                mTopkScore, kv_block_stride, sel_row_addr, sel_mbar_addr, tidx, k_centers,
                mKPacked, mKScale, mPageTable, k_page_stride, scale_page_stride, sK, k_pipe,
                khalf_mbar, ring_base, ring_mbar,
            )
            tile_base = cutlass.Int32(0)
            if segments == cutlass.Int32(1):
                tile_base = self._math_segment(
                    math_wg, first, sWork, cutlass.Int32(0), *args, use_register=use_register
                )
            else:
                for segment in cutlass.range(segments, unroll=1):
                    entry = self._segment_entry(sWork, segment)
                    tile_base = tile_base + self._math_segment(
                        math_wg,
                        self._work_fields(entry, work_mbar, wait=False),
                        entry,
                        tile_base,
                        *args,
                        use_register=use_register,
                    )
        else:
            (
                task_valid,
                q_cluster_begin,
                _,
                score_start,
                q_end,
                seq_q,
                seq_k,
                k_tile_begin,
                num_split_k_tiles,
                _,
                _,
                _,
                page_row,
            ) = self._work_fields(sWork, work_mbar)
            use_register = None
            if cutlass.const_expr(self.ring_choice):
                use_register = self._register_chosen(sWork, task_valid, num_split_k_tiles)
            self._pdl_wait(task_valid, kv_block_stride)
            self._math_wg_once(
                math_wg,
                task_valid,
                q_cluster_begin,
                score_start,
                q_end,
                seq_q,
                seq_k,
                num_split_k_tiles,
                k_tile_begin,
                sm_scale_log2e,
                acc_pipe,
                tmem_tiled_copy,
                tTR_tAcc_staged,
                tTR_rAcc,
                row_m,
                mTopkScore,
                kv_block_stride,
                sel_row_addr,
                sel_mbar_addr,
                tidx,
                k_centers,
                page_row,
                sWork,
                mKPacked,
                mKScale,
                mPageTable,
                k_page_stride,
                scale_page_stride,
                sK,
                k_pipe,
                khalf_mbar,
                ring_base,
                ring_mbar,
                use_register=use_register,
            )

    @cute.jit
    def _q_producer_once(
        self,
        task_valid: cutlass.Boolean,
        q_cluster_begin: cutlass.Int32,
        q_start: cutlass.Int32,
        score_start: cutlass.Int32,
        q_end: cutlass.Int32,
        num_k_tiles: cutlass.Int32,
        k_tile_begin: cutlass.Int32,
        pad_end: cutlass.Int32,
        tiled_mma: cute.TiledMma,
        tma_atom_q: cute.CopyAtom,
        mQ: cute.Tensor,
        sQ: cute.Tensor,
        cta_layout_vmnk: cute.Layout,
        cta_in_cluster_coord_vmnk: cute.Coord,
        mma_tile_coord_v: cutlass.Int32,
        q_mcast_mask: cutlass.Int16,
        q_pipe,
        mTopkScore: cute.Tensor,
        kv_block_stride: cutlass.Int32,
        segment: cutlass.Int32 = None,
    ) -> None:
        # Segmented CTAs load task segment ``segment``'s panel into Q stage
        # ``segment`` % 2; the caller drains the Q stages after the last one.
        if cutlass.const_expr(self.segmented):
            producer_state = pipeline.PipelineState(
                self.q_barrier_stages,
                segment,
                segment % cutlass.Int32(self.q_barrier_stages),
                ((segment // cutlass.Int32(self.q_barrier_stages)) & cutlass.Int32(1))
                ^ cutlass.Int32(1),
            )
        else:
            producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer,
                self.q_barrier_stages,
            )
        if task_valid and num_k_tiles > cutlass.Int32(0):
            q_row_base = (q_start + q_cluster_begin) * cutlass.Int32(self.q_heads)
            mQ_task = cute.domain_offset((q_row_base, 0), mQ)
            gQ = cute.local_tile(
                mQ_task,
                cute.slice_(self.mma_tiler_mnk, (0, None, None)),
                (None, None),
            )
            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
            tCgQ = thr_mma.partition_B(gQ)
            tQsQ, tQgQ = cpasync.tma_partition(
                tma_atom_q,
                cta_in_cluster_coord_vmnk[1],
                cute.make_layout(cute.size(cta_layout_vmnk, mode=[1])),
                cute.group_modes(sQ, 0, 3),
                cute.group_modes(tCgQ, 0, 3),
            )
            if cutlass.const_expr(not self.separate_q_barriers):
                q_pipe.producer_acquire(producer_state)
            for q_panel in cutlass.range_constexpr(self.q_stages):
                if cutlass.const_expr(self.separate_q_barriers):
                    q_pipe.producer_acquire(producer_state)
                cute.copy(
                    tma_atom_q,
                    tQgQ[(None, q_panel, 0)],
                    tQsQ[(None, producer_state.index)]
                    if cutlass.const_expr(self.separate_q_barriers or self.segmented)
                    else tQsQ[(None, q_panel)],
                    tma_bar_ptr=q_pipe.producer_get_barrier(producer_state),
                    mcast_mask=q_mcast_mask,
                )
                if cutlass.const_expr(self.separate_q_barriers):
                    producer_state.advance()
            if cutlass.const_expr(not self.separate_q_barriers):
                producer_state.advance()
        # With its loads issued, the Q warp writes the sentinel tail of the
        # first half of the rows.
        self._pad_tail(
            task_valid,
            q_cluster_begin,
            score_start,
            q_end,
            k_tile_begin,
            num_k_tiles,
            pad_end,
            cutlass.Int32(0),
            mTopkScore,
            kv_block_stride,
            0,
            (self.q_per_cta + 1) // 2,
        )
        if cutlass.const_expr(not self.segmented):
            q_pipe.producer_tail(producer_state)

    @cute.jit
    def _k_producer_once(
        self,
        task_valid: cutlass.Boolean,
        k_base: cutlass.Int32,
        k_tile_begin: cutlass.Int32,
        num_k_tiles: cutlass.Int32,
        tiled_mma: cute.TiledMma,
        tma_atom_k: cute.CopyAtom,
        mK: cute.Tensor,
        sK: cute.Tensor,
        cta_layout_vmnk: cute.Layout,
        cta_in_cluster_coord_vmnk: cute.Coord,
        mma_tile_coord_v: cutlass.Int32,
        k_mcast_mask: cutlass.Int16,
        k_pipe,
    ) -> None:
        producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer,
            self.k_stages,
        )
        if task_valid and num_k_tiles > cutlass.Int32(0):
            # ``k_base`` is the center row of the request's first center.
            mK_task = cute.domain_offset((k_base, 0), mK)
            gK = cute.local_tile(
                mK_task,
                cute.slice_(self.mma_tiler_mnk, (None, 0, None)),
                (None, None),
            )
            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
            tCgK = thr_mma.partition_A(gK)
            tKsK, tKgK = cpasync.tma_partition(
                tma_atom_k,
                cta_in_cluster_coord_vmnk[2],
                cute.make_layout(cute.size(cta_layout_vmnk, mode=[2])),
                cute.group_modes(sK, 0, 3),
                cute.group_modes(tCgK, 0, 3),
            )
            for k_tile_idx in cutlass.range(num_k_tiles, unroll=1):
                global_k_tile_idx = k_tile_begin + k_tile_idx
                k_pipe.producer_acquire(producer_state)
                cute.copy(
                    tma_atom_k,
                    tKgK[(None, global_k_tile_idx, 0)],
                    tKsK[(None, producer_state.index)],
                    tma_bar_ptr=k_pipe.producer_get_barrier(producer_state),
                    mcast_mask=k_mcast_mask,
                )
                producer_state.advance()
        k_pipe.producer_tail(producer_state)

    @cute.jit
    def _group_pages(
        self,
        group: cutlass.Int32,
        page_in_tile: cutlass.Int32,
        k_tile_begin: cutlass.Int32,
        seq_k: cutlass.Int32,
        page_row: cutlass.Int32,
        sWork: cute.Tensor,
        mPageTable: cute.Tensor,
    ) -> cute.Tensor:
        """Physical page of this thread's centers in each tile of group ``group``.

        Paged staging keeps all of a thread's centers of one tile inside one
        page (``page_in_tile``). The group-0 pages come from the staged work
        entry, later groups' from the request's page table, with the logical
        page clamped to the request's live pages (pages past them are never
        used). One uniform branch per group keeps the lookups out of the
        per-center code.
        """
        pages_per_tile = self.n_block_size // CENTERS_PER_PAGE
        pages = cute.make_rmem_tensor((FUSED_DEQUANT_MAX_TILES,), cutlass.Int32)
        if group == cutlass.Int32(0):
            for t in cutlass.range_constexpr(FUSED_DEQUANT_MAX_TILES):
                pages[t] = self._inline_page(
                    sWork, cutlass.Int32(t * pages_per_tile) + page_in_tile
                )
        else:
            last_page = (
                (seq_k + cutlass.Int32(PAGE_SIZE - 1)) // cutlass.Int32(PAGE_SIZE)
                - cutlass.Int32(1)
            )
            for t in cutlass.range_constexpr(FUSED_DEQUANT_MAX_TILES):
                logical = (
                    k_tile_begin
                    + group * cutlass.Int32(FUSED_DEQUANT_MAX_TILES)
                    + cutlass.Int32(t)
                ) * cutlass.Int32(pages_per_tile) + page_in_tile
                if logical > last_page:
                    logical = last_page
                pages[t] = mPageTable[page_row + logical]
        return pages

    @staticmethod
    def _khalf_lane_row(ptid: cutlass.Int32) -> cutlass.Int32:
        """Center of K-half staging thread ``ptid`` within its warp's sixteen
        consecutive centers: lanes 8p .. 8p + 7 hold centers 8 * (p // 2) ..
        + 7 of K half p % 2, so each quarter-warp phase of the 16-byte
        staging stores writes eight consecutive rows of one K half, eight
        distinct swizzled chunks (no bank conflict)."""
        lane = ptid % cutlass.Int32(32)
        return (lane // cutlass.Int32(16)) * cutlass.Int32(8) + lane % cutlass.Int32(8)

    @cute.jit
    def _lookahead_pages(
        self,
        ptid: cutlass.Int32,
        group: cutlass.Int32,
        k_tile_begin: cutlass.Int32,
        seq_k: cutlass.Int32,
        sWork: cute.Tensor,
        mPageTable: cute.Tensor,
        pages: cute.Tensor,
    ) -> None:
        """Write this K-half staging thread's ``_group_pages`` of ``group``
        into ``pages``.

        The pipelined one-panel loop calls this right after it issues a
        group's packed loads, for the group after it: that group's dependent
        page-table reads are then in flight through the current group's
        drain instead of stalling its own load issue. The page table is
        plan-owned; lookup and clamp are those of the K-half staging.
        """
        threads = self.num_math_wgs * self.math_threads
        items = (self.n_block_size * 2 + threads - 1) // threads
        if cutlass.const_expr(self.warp_staging):
            row0 = (ptid // cutlass.Int32(32)) * cutlass.Int32(
                items * 16
            ) + self._khalf_lane_row(ptid)
        else:
            row0 = (ptid // cutlass.Int32(32)) * cutlass.Int32(items * 16) + (
                ptid % cutlass.Int32(32)
            ) // cutlass.Int32(2)
        page_row = sWork[WORK_PAGE_ROW]
        page_in_tile = row0 // cutlass.Int32(CENTERS_PER_PAGE)
        if cutlass.const_expr((threads // 32) * items * 16 > self.n_block_size):
            # Threads past the tile's rows look up a page they never use.
            if page_in_tile > cutlass.Int32(self.n_block_size // CENTERS_PER_PAGE - 1):
                page_in_tile = cutlass.Int32(self.n_block_size // CENTERS_PER_PAGE - 1)
        looked = self._group_pages(
            group, page_in_tile, k_tile_begin, seq_k, page_row, sWork, mPageTable
        )
        for t in cutlass.range_constexpr(FUSED_DEQUANT_MAX_TILES):
            pages[t] = looked[t]

    @cute.jit
    def _group_center(
        self,
        group: cutlass.Int32,
        tile: cutlass.Constexpr[int],
        row: cutlass.Int32,
        row_in_tile,
        page: cutlass.Int32,
        n_tiles: cutlass.Int32,
        k_tile_begin: cutlass.Int32,
        k_centers: cutlass.Int32,
        seq_k: cutlass.Int32,
        k_page_stride: cutlass.Int32,
        scale_page_stride: cutlass.Int32,
    ) -> tuple[cutlass.Int32, cutlass.Int64, cutlass.Int64]:
        """Locate center ``row`` of tile ``tile`` of fused-dequant group ``group``.

        Returns ``(valid, packed row offset, scale row offset)`` in bytes from
        the packed and scale bases; ``row_in_tile`` is false for the spare
        rows of thread counts that do not divide the tile. Contiguous plans
        address center c of the single request at row c of the packed view;
        paged plans use the center's physical ``page`` (``_group_pages``) and
        the page strides. Centers at or beyond the view (contiguous) or past
        the request's last page (paged) are invalid and staged as zeros, the
        TMA OOB fill.
        """
        group_tile = group * cutlass.Int32(FUSED_DEQUANT_MAX_TILES) + cutlass.Int32(tile)
        center = (k_tile_begin + group_tile) * cutlass.Int32(self.n_block_size) + row
        valid = cutlass.Int32(0)
        if cutlass.const_expr(self.paged):
            live_centers = (
                (seq_k + cutlass.Int32(PAGE_SIZE - 1)) // cutlass.Int32(PAGE_SIZE)
            ) * cutlass.Int32(CENTERS_PER_PAGE)
            if row_in_tile and group_tile < n_tiles and center < live_centers:
                valid = cutlass.Int32(1)
            page_row_center = row % cutlass.Int32(CENTERS_PER_PAGE)
            scale_row_bytes = self.head_dim // 16
            if cutlass.const_expr(self.scale_split):
                scale_row_bytes = 4
            packed_offset = cutlass.Int64(page) * cutlass.Int64(
                k_page_stride
            ) + cutlass.Int64(page_row_center * cutlass.Int32(self.head_dim // 2))
            scale_offset = cutlass.Int64(page) * cutlass.Int64(
                scale_page_stride
            ) + cutlass.Int64(page_row_center * cutlass.Int32(scale_row_bytes))
        else:
            if row_in_tile and group_tile < n_tiles and center < k_centers:
                valid = cutlass.Int32(1)
            packed_offset = cutlass.Int64(center) * cutlass.Int64(self.head_dim // 2)
            scale_offset = cutlass.Int64(center) * cutlass.Int64(self.head_dim // 16)
        return valid, packed_offset, scale_offset

    @cute.jit
    def _produce_dequant_tiles(
        self,
        ptid: cutlass.Int32,
        group: cutlass.Int32,
        k_tile_begin: cutlass.Int32,
        num_k_tiles: cutlass.Int32,
        k_centers: cutlass.Int32,
        seq_k: cutlass.Int32,
        page_row: cutlass.Int32,
        sWork: cute.Tensor,
        mKPacked: cute.Tensor,
        mKScale: cute.Tensor,
        mPageTable: cute.Tensor,
        k_page_stride: cutlass.Int32,
        scale_page_stride: cutlass.Int32,
        sK: cute.Tensor,
        k_pipe,
        khalf_mbar=None,
        buf: cute.Tensor = None,
        phase: cutlass.Constexpr[int] = 0,
        pages_in: cute.Tensor = None,
        tile_base: cutlass.Int32 = None,
    ) -> None:
        """Stage K tile group ``group`` of this CTA from packed NVFP4 (fused K dequant).

        ``phase`` 0 loads and stages the group; 1 only issues its packed
        loads into the register buffer ``buf``; 2 only stages it from ``buf``
        (paged CTAs issue group g + 1's loads before draining group g).

        A group is the next FUSED_DEQUANT_MAX_TILES of the CTA's K tiles.
        The math threads split every 128-center tile into 16-byte quarter
        rows. All packed loads of the group are issued first; each tile is
        then converted into its K stage (stage = tile index mod k_stages)
        with the 128-byte-swizzled K-major layout the TMA would write,
        fenced for the async proxy, and published on the stage's full
        barrier, or with ``kblock_split`` on one barrier per K half. The
        caller drains a group's accumulators before staging the next one, so
        every stage a group reuses is already released.
        """
        if cutlass.const_expr(self.kblock_split and not self.warp_staging):
            self._produce_dequant_tiles_khalf_threads(
                ptid,
                group,
                k_tile_begin,
                num_k_tiles,
                k_centers,
                seq_k,
                page_row,
                sWork,
                mKPacked,
                mKScale,
                mPageTable,
                k_page_stride,
                scale_page_stride,
                sK,
                k_pipe,
                khalf_mbar,
                buf,
                phase,
                pages_in,
            )
        elif cutlass.const_expr(self.kblock_split):
            self._produce_dequant_tiles_khalf(
                ptid,
                group,
                k_tile_begin,
                num_k_tiles,
                k_centers,
                seq_k,
                page_row,
                sWork,
                mKPacked,
                mKScale,
                mPageTable,
                k_page_stride,
                scale_page_stride,
                sK,
                k_pipe,
                khalf_mbar,
                buf,
                phase,
                pages_in,
                tile_base,
            )
        elif cutlass.const_expr(not self.warp_staging):
            self._produce_dequant_tiles_quarter_threads(
                ptid,
                group,
                k_tile_begin,
                num_k_tiles,
                k_centers,
                seq_k,
                page_row,
                sWork,
                mKPacked,
                mKScale,
                mPageTable,
                k_page_stride,
                scale_page_stride,
                sK,
                k_pipe,
            )
        else:
            self._produce_dequant_tiles_quarter(
                ptid,
                group,
                k_tile_begin,
                num_k_tiles,
                k_centers,
                seq_k,
                page_row,
                sWork,
                mKPacked,
                mKScale,
                mPageTable,
                k_page_stride,
                scale_page_stride,
                sK,
                k_pipe,
            )

    def _pipelined_groups(self) -> bool:
        """Paged one-panel streaming CTAs (two or three per SM, any number of groups)
        issue group g + 1's packed loads into registers before draining group
        g and skip the drains of absent queries. The two-panel schedules keep
        the sequential load -> stage -> drain order (their wider drains hold
        twice the head maxima), and so do the one-CTA-per-SM latency and
        cluster schedules, whose CTAs own one or two groups. SM103 only: the
        SM100 fused schedules keep the sequential group order."""
        return (
            self.tmem_headmax
            and self.paged
            and self.fused_dequant
            and self.kblock_split
            and not self.low_latency
            and self.pipelined
        )

    def _prefetch_lookahead_groups(self) -> int:
        return 2 if self._pipelined_groups() else 1

    def _dequant_buf_words(self) -> int:
        """Register words of one group's packed loads per math thread."""
        threads = self.num_math_wgs * self.math_threads
        assert self.kblock_split, "only the K-half producer pipelines its groups"
        items = (self.n_block_size * 2 + threads - 1) // threads
        return FUSED_DEQUANT_MAX_TILES * items * 10

    @cute.jit
    def _produce_dequant_tiles_quarter(
        self,
        ptid: cutlass.Int32,
        group: cutlass.Int32,
        k_tile_begin: cutlass.Int32,
        num_k_tiles: cutlass.Int32,
        k_centers: cutlass.Int32,
        seq_k: cutlass.Int32,
        page_row: cutlass.Int32,
        sWork: cute.Tensor,
        mKPacked: cute.Tensor,
        mKScale: cute.Tensor,
        mPageTable: cute.Tensor,
        k_page_stride: cutlass.Int32,
        scale_page_stride: cutlass.Int32,
        sK: cute.Tensor,
        k_pipe,
    ) -> None:
        """One full barrier per K tile; see ``_produce_dequant_tiles``."""
        # Thread ``ptid`` owns quarter ``q = ptid % 4`` (16 packed bytes,
        # scale groups 2q and 2q + 1) of centers ``ptid // 4 + k * threads / 4``:
        # every warp load covers 512 contiguous bytes of eight centers, so
        # issuing all tiles' loads up front keeps few cache lines in flight.
        # A thread count that does not divide the tile's rows (three math
        # groups) leaves the last item of some threads past the tile's rows.
        threads = self.num_math_wgs * self.math_threads
        items = (self.n_block_size * 4 + threads - 1) // threads
        rows_step = threads // 4
        spare_rows = items * rows_step > self.n_block_size
        stage_bytes = self.n_block_size * self.head_dim
        quarter = ptid % cutlass.Int32(4)
        row0 = ptid // cutlass.Int32(4)
        if cutlass.const_expr(self.paged):
            # Paged staging: a warp owns ``items`` consecutive eight-center
            # rows groups of one page per tile, so each thread looks up one
            # page per tile; loads stay 512 contiguous bytes per warp.
            rows_step = 8
            row0 = (ptid // cutlass.Int32(32)) * cutlass.Int32(items * 8) + (
                ptid % cutlass.Int32(32)
            ) // cutlass.Int32(4)
            spare_rows = (threads // 32) * items * 8 > self.n_block_size
        # The scale word holds groups 4 * (q // 2) .. + 3: shift groups 2q and
        # 2q + 1 into its two low bytes.
        scale_shift = cutlass.Uint32((quarter & cutlass.Int32(1)) * cutlass.Int32(16))
        # Byte of that scale word in a center's scale row.
        scale_word_bytes = 4
        if cutlass.const_expr(self.scale_split):
            scale_word_bytes = CENTERS_PER_PAGE * 4
        packed_base = mKPacked.iterator.toint()
        scale_base = mKScale.iterator.toint()
        sk_base = sK.iterator.toint()
        # K stages are whole 1024-byte SW128 atoms and this thread's rows lie
        # a multiple of eight rows apart, so all of them share one 16-byte
        # chunk permutation: the two chunk offsets of quarter q are thread
        # constants (see the K-half staging).
        if cutlass.const_expr(stage_bytes % 1024 != 0 or rows_step % 8 != 0):
            raise ValueError("quarter staging rows must share one SW128 chunk permutation")
        thread_row_addr = sk_base + row0 * cutlass.Int32(self.head_dim)
        row_swizzle = (thread_row_addr >> cutlass.Int32(7)) & cutlass.Int32(7)
        chunk_bytes = [
            ((quarter * cutlass.Int32(2) + cutlass.Int32(j)) ^ row_swizzle)
            * cutlass.Int32(16)
            for j in range(2)
        ]
        pages = None
        if cutlass.const_expr(self.paged):
            # Re-read the request's page-table row from the staged entry for
            # every group instead of holding it across the drains.
            page_row = sWork[WORK_PAGE_ROW]
            page_in_tile = row0 // cutlass.Int32(CENTERS_PER_PAGE)
            if cutlass.const_expr(spare_rows):
                # Threads past the tile's rows look up a page they never use.
                if page_in_tile > cutlass.Int32(self.n_block_size // CENTERS_PER_PAGE - 1):
                    page_in_tile = cutlass.Int32(self.n_block_size // CENTERS_PER_PAGE - 1)
            pages = self._group_pages(
                group, page_in_tile, k_tile_begin, seq_k, page_row, sWork, mPageTable
            )
        tile_words = []
        for t in cutlass.range_constexpr(FUSED_DEQUANT_MAX_TILES):
            item_words = []
            for k in cutlass.range_constexpr(items):
                row = row0 + cutlass.Int32(k * rows_step)
                row_in_tile = cutlass.Boolean(True)
                if cutlass.const_expr(
                    spare_rows and (self.paged or k == items - 1)
                ):
                    row_in_tile = row < cutlass.Int32(self.n_block_size)
                page = cutlass.Int32(0)
                if cutlass.const_expr(self.paged):
                    page = pages[t]
                valid, packed_offset, scale_offset = self._group_center(
                    group,
                    t,
                    row,
                    row_in_tile,
                    page,
                    num_k_tiles,
                    k_tile_begin,
                    k_centers,
                    seq_k,
                    k_page_stride,
                    scale_page_stride,
                )
                item_words.append(
                    _load_packed_quarter(
                        packed_base
                        + packed_offset
                        + cutlass.Int64(quarter * cutlass.Int32(16)),
                        scale_base
                        + scale_offset
                        + cutlass.Int64(
                            (quarter // cutlass.Int32(2))
                            * cutlass.Int32(scale_word_bytes)
                        ),
                        valid,
                    )
                )
            tile_words.append(item_words)
        # ``row`` is typed before the dynamic tile branches below.
        row = row0
        for t in cutlass.range_constexpr(FUSED_DEQUANT_MAX_TILES):
            group_tile = group * cutlass.Int32(FUSED_DEQUANT_MAX_TILES) + cutlass.Int32(t)
            if group_tile < num_k_tiles:
                stage = group_tile % cutlass.Int32(self.k_stages)
                stage_state = pipeline.PipelineState(
                    self.k_stages,
                    group_tile,
                    stage,
                    ((group_tile // cutlass.Int32(self.k_stages)) & cutlass.Int32(1))
                    ^ cutlass.Int32(1),
                )
                k_pipe.producer_acquire(stage_state)
                tile_row_addr = thread_row_addr + stage * cutlass.Int32(stage_bytes)
                for item in cutlass.range_constexpr(items):
                    words = tile_words[t][item]
                    row = row0 + cutlass.Int32(item * rows_step)
                    row_addr = tile_row_addr + cutlass.Int32(
                        item * rows_step * self.head_dim
                    )
                    scale_word = words[4] >> scale_shift
                    if cutlass.const_expr(
                        spare_rows and (self.paged or item == items - 1)
                    ):
                        if row < cutlass.Int32(self.n_block_size):
                            self._stage_quarter_chunks(
                                words, scale_word, row_addr, chunk_bytes
                            )
                    else:
                        self._stage_quarter_chunks(
                            words, scale_word, row_addr, chunk_bytes
                        )
                # Every lane fenced its own staged bytes; after the warp
                # barrier one elected lane commits the warp's share.
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    k_pipe.producer_commit(stage_state)

    @cute.jit
    def _stage_quarter_chunks(
        self,
        words,
        scale_word: cutlass.Uint32,
        row_addr: cutlass.Int32,
        chunk_bytes,
    ) -> None:
        """Convert one quarter row (two scale groups) into its swizzled
        chunks, at the row's two precomputed chunk offsets (bytes)."""
        _dequant_quarter_to_smem(
            words[0],
            words[1],
            words[2],
            words[3],
            scale_word,
            row_addr + chunk_bytes[0],
            row_addr + chunk_bytes[1],
        )

    @cute.jit
    def _produce_dequant_tiles_khalf(
        self,
        ptid: cutlass.Int32,
        group: cutlass.Int32,
        k_tile_begin: cutlass.Int32,
        num_k_tiles: cutlass.Int32,
        k_centers: cutlass.Int32,
        seq_k: cutlass.Int32,
        page_row: cutlass.Int32,
        sWork: cute.Tensor,
        mKPacked: cute.Tensor,
        mKScale: cute.Tensor,
        mPageTable: cute.Tensor,
        k_page_stride: cutlass.Int32,
        scale_page_stride: cutlass.Int32,
        sK: cute.Tensor,
        k_pipe,
        khalf_mbar,
        buf: cute.Tensor = None,
        phase: cutlass.Constexpr[int] = 0,
        pages_in: cute.Tensor = None,
        tile_base: cutlass.Int32 = None,
    ) -> None:
        """Stage each K tile in two K halves, each on its own mbarrier.

        Thread ``ptid`` owns quarters ``h`` and ``h + 2`` (``h`` = bit 3 of
        ``ptid``) of one center of its warp's sixteen consecutive centers
        (``_khalf_lane_row``) in each row group: a warp's first load covers
        the first 32 packed bytes of those centers and its second load their
        last 32 bytes, so every load fills whole sectors, and each
        quarter-warp phase of a 16-byte staging store holds eight rows of one
        half, eight distinct swizzled chunks (no bank conflict). Quarter q
        is MMA k-block q, so once every thread has converted its quarter
        ``h`` the tile's k-blocks 0-1 are staged: every lane fences for the
        async proxy, the warp synchronizes and one elected lane per warp
        arrives on the tile's first half barrier; then the warp converts
        quarter ``h + 2`` and arrives on the second the same way. The stage's
        empty barrier and release are those of the full-barrier staging; the
        MMA warp waits on the half barriers instead of the stage's full
        barrier (one barrier pair per tile of a group, one phase per group).
        Same conversion and staged bytes as the quarter-row staging. A
        segmented CTA's task segment starts at CTA tile ``tile_base``: its K
        stages and K-half barriers follow the CTA tile index.
        """
        threads = self.num_math_wgs * self.math_threads
        items = (self.n_block_size * 2 + threads - 1) // threads
        rows_step = threads // 2
        spare_rows = items * rows_step > self.n_block_size
        stage_bytes = self.n_block_size * self.head_dim
        half = (ptid // cutlass.Int32(8)) % cutlass.Int32(2)
        row0 = (ptid // cutlass.Int32(32)) * cutlass.Int32(16) + self._khalf_lane_row(
            ptid
        )
        if cutlass.const_expr(self.paged):
            # Paged staging: a warp owns ``items`` consecutive sixteen-center
            # row groups of one page per tile (see the quarter staging).
            rows_step = 16
            row0 = (ptid // cutlass.Int32(32)) * cutlass.Int32(
                items * 16
            ) + self._khalf_lane_row(ptid)
            spare_rows = (threads // 32) * items * 16 > self.n_block_size
        # Scale word k (groups 4k .. 4k + 3) holds the groups of quarter
        # h + 2k in bytes 2h and 2h + 1: shift them into its two low bytes.
        scale_shift = cutlass.Uint32(half * cutlass.Int32(16))
        packed_base = mKPacked.iterator.toint()
        scale_base = mKScale.iterator.toint()
        sk_base = sK.iterator.toint()
        # K stages are whole 1024-byte SW128 atoms and this thread's rows lie
        # a multiple of eight rows apart, so all of them share one 16-byte
        # chunk permutation (chunk c lands at c ^ address[9:7]): the four
        # chunk offsets of quarters h and h + 2 are thread constants.
        if cutlass.const_expr(stage_bytes % 1024 != 0 or rows_step % 8 != 0):
            raise ValueError("K-half staging rows must share one SW128 chunk permutation")
        thread_row_addr = sk_base + row0 * cutlass.Int32(self.head_dim)
        row_swizzle = (thread_row_addr >> cutlass.Int32(7)) & cutlass.Int32(7)
        chunk_bytes = [
            [
                (
                    (half + cutlass.Int32(2 * k_half)) * cutlass.Int32(2)
                    + cutlass.Int32(j)
                )
                ^ row_swizzle
                for j in range(2)
            ]
            for k_half in range(2)
        ]
        chunk_bytes = [
            [chunk * cutlass.Int32(16) for chunk in chunks] for chunks in chunk_bytes
        ]
        pages = None
        if cutlass.const_expr(self.paged and phase != 2 and pages_in is not None):
            # The caller looked this group's pages up one group ahead
            # (``_lookahead_pages``: the same lookup and clamp).
            pages = pages_in
        elif cutlass.const_expr(self.paged and phase != 2):
            # Re-read the request's page-table row from the staged entry for
            # every group instead of holding it across the drains.
            page_row = sWork[WORK_PAGE_ROW]
            page_in_tile = row0 // cutlass.Int32(CENTERS_PER_PAGE)
            if cutlass.const_expr(spare_rows):
                # Threads past the tile's rows look up a page they never use.
                if page_in_tile > cutlass.Int32(self.n_block_size // CENTERS_PER_PAGE - 1):
                    page_in_tile = cutlass.Int32(self.n_block_size // CENTERS_PER_PAGE - 1)
            pages = self._group_pages(
                group, page_in_tile, k_tile_begin, seq_k, page_row, sWork, mPageTable
            )
        tile_words = []
        for t in cutlass.range_constexpr(FUSED_DEQUANT_MAX_TILES):
            item_words = []
            for k in cutlass.range_constexpr(items):
                if cutlass.const_expr(phase == 2):
                    item_words.append(
                        [buf[(t * items + k) * 10 + i] for i in range(10)]
                    )
                else:
                    row = row0 + cutlass.Int32(k * rows_step)
                    row_in_tile = cutlass.Boolean(True)
                    if cutlass.const_expr(
                        spare_rows and (self.paged or k == items - 1)
                    ):
                        row_in_tile = row < cutlass.Int32(self.n_block_size)
                    page = cutlass.Int32(0)
                    if cutlass.const_expr(self.paged):
                        page = pages[t]
                    valid, packed_offset, scale_offset = self._group_center(
                        group,
                        t,
                        row,
                        row_in_tile,
                        page,
                        num_k_tiles,
                        k_tile_begin,
                        k_centers,
                        seq_k,
                        k_page_stride,
                        scale_page_stride,
                    )
                    packed_addr = (
                        packed_base
                        + packed_offset
                        + cutlass.Int64(half * cutlass.Int32(16))
                    )
                    if cutlass.const_expr(self.scale_split):
                        item_words.append(
                            _load_packed_half_split_scale(
                                packed_addr, scale_base + scale_offset, valid
                            )
                        )
                    else:
                        item_words.append(
                            _load_packed_half(packed_addr, scale_base + scale_offset, valid)
                        )
                    if cutlass.const_expr(phase == 1):
                        for i in cutlass.range_constexpr(10):
                            buf[(t * items + k) * 10 + i] = item_words[k][i]
            tile_words.append(item_words)
        # The load-only phase stages nothing. ``row`` is typed before the
        # dynamic tile branches below (the stage-only phase loads no rows).
        row = row0
        staged_tiles = FUSED_DEQUANT_MAX_TILES
        if cutlass.const_expr(phase == 1):
            staged_tiles = 0
        for t in cutlass.range_constexpr(staged_tiles):
            group_tile = group * cutlass.Int32(FUSED_DEQUANT_MAX_TILES) + cutlass.Int32(t)
            if group_tile < num_k_tiles:
                cta_tile = group_tile
                khalf_slot = None
                if cutlass.const_expr(self.segmented):
                    cta_tile = tile_base + group_tile
                    khalf_slot = cta_tile % cutlass.Int32(FUSED_DEQUANT_MAX_TILES)
                stage = cta_tile % cutlass.Int32(self.k_stages)
                stage_state = pipeline.PipelineState(
                    self.k_stages,
                    cta_tile,
                    stage,
                    ((cta_tile // cutlass.Int32(self.k_stages)) & cutlass.Int32(1))
                    ^ cutlass.Int32(1),
                )
                k_pipe.producer_acquire(stage_state)
                tile_row_addr = thread_row_addr + stage * cutlass.Int32(stage_bytes)
                for k_half in cutlass.range_constexpr(2):
                    for item in cutlass.range_constexpr(items):
                        words = tile_words[t][item]
                        row = row0 + cutlass.Int32(item * rows_step)
                        row_addr = tile_row_addr + cutlass.Int32(
                            item * rows_step * self.head_dim
                        )
                        scale_word = words[8 + k_half] >> scale_shift
                        half_words = words[4 * k_half : 4 * k_half + 4]
                        if cutlass.const_expr(
                            spare_rows and (self.paged or item == items - 1)
                        ):
                            if row < cutlass.Int32(self.n_block_size):
                                self._stage_quarter_chunks(
                                    half_words, scale_word, row_addr, chunk_bytes[k_half]
                                )
                        else:
                            self._stage_quarter_chunks(
                                half_words, scale_word, row_addr, chunk_bytes[k_half]
                            )
                    # Each thread fences its own staged bytes for the async
                    # proxy; the warp barrier orders every lane's stores and
                    # fence before the elected lane's (releasing) arrive, so
                    # one arrival per warp publishes the warp's share.
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_warp()
                    with cute.arch.elect_one():
                        if cutlass.const_expr(self.segmented):
                            cute.arch.mbarrier_arrive(
                                khalf_mbar
                                + khalf_slot * cutlass.Int32(2)
                                + cutlass.Int32(k_half)
                            )
                        else:
                            cute.arch.mbarrier_arrive(
                                khalf_mbar + cutlass.Int32(2 * t + k_half)
                            )

    # Per-thread staging (``warp_staging`` False: the ``thread_staging``
    # variants and SM100): per-thread arrivals and two scale cvts per quarter.
    @cute.jit
    def _produce_dequant_tiles_quarter_threads(
        self,
        ptid: cutlass.Int32,
        group: cutlass.Int32,
        k_tile_begin: cutlass.Int32,
        num_k_tiles: cutlass.Int32,
        k_centers: cutlass.Int32,
        seq_k: cutlass.Int32,
        page_row: cutlass.Int32,
        sWork: cute.Tensor,
        mKPacked: cute.Tensor,
        mKScale: cute.Tensor,
        mPageTable: cute.Tensor,
        k_page_stride: cutlass.Int32,
        scale_page_stride: cutlass.Int32,
        sK: cute.Tensor,
        k_pipe,
    ) -> None:
        """One full barrier per K tile; see ``_produce_dequant_tiles``."""
        # Thread ``ptid`` owns quarter ``q = ptid % 4`` (16 packed bytes,
        # scale groups 2q and 2q + 1) of centers ``ptid // 4 + k * threads / 4``:
        # every warp load covers 512 contiguous bytes of eight centers, so
        # issuing all tiles' loads up front keeps few cache lines in flight.
        # Three math groups (SM100) leave the last item of some threads past
        # the tile's rows.
        threads = self.num_math_wgs * self.math_threads
        items = (self.n_block_size * 4 + threads - 1) // threads
        rows_step = threads // 4
        spare_rows = items * rows_step > self.n_block_size
        stage_bytes = self.n_block_size * self.head_dim
        quarter = ptid % cutlass.Int32(4)
        row0 = ptid // cutlass.Int32(4)
        if cutlass.const_expr(self.paged):
            # Paged staging: a warp owns ``items`` consecutive eight-center
            # rows groups of one page per tile, so each thread looks up one
            # page per tile; loads stay 512 contiguous bytes per warp.
            rows_step = 8
            row0 = (ptid // cutlass.Int32(32)) * cutlass.Int32(items * 8) + (
                ptid % cutlass.Int32(32)
            ) // cutlass.Int32(4)
            spare_rows = (threads // 32) * items * 8 > self.n_block_size
        # The scale word holds groups 4 * (q // 2) .. + 3: shift groups 2q and
        # 2q + 1 into its two low bytes.
        scale_shift = cutlass.Uint32((quarter & cutlass.Int32(1)) * cutlass.Int32(16))
        # Byte of that scale word in a center's scale row.
        scale_word_bytes = 4
        if cutlass.const_expr(self.scale_split):
            scale_word_bytes = CENTERS_PER_PAGE * 4
        packed_base = mKPacked.iterator.toint()
        scale_base = mKScale.iterator.toint()
        sk_base = sK.iterator.toint()
        pages = None
        if cutlass.const_expr(self.paged):
            # Re-read the request's page-table row from the staged entry for
            # every group instead of holding it across the drains.
            page_row = sWork[WORK_PAGE_ROW]
            page_in_tile = row0 // cutlass.Int32(CENTERS_PER_PAGE)
            if cutlass.const_expr(spare_rows):
                # Threads past the tile's rows look up a page they never use.
                if page_in_tile > cutlass.Int32(self.n_block_size // CENTERS_PER_PAGE - 1):
                    page_in_tile = cutlass.Int32(self.n_block_size // CENTERS_PER_PAGE - 1)
            pages = self._group_pages(
                group, page_in_tile, k_tile_begin, seq_k, page_row, sWork, mPageTable
            )
        tile_words = []
        for t in cutlass.range_constexpr(FUSED_DEQUANT_MAX_TILES):
            item_words = []
            for k in cutlass.range_constexpr(items):
                row = row0 + cutlass.Int32(k * rows_step)
                row_in_tile = cutlass.Boolean(True)
                if cutlass.const_expr(
                    spare_rows and (self.paged or k == items - 1)
                ):
                    row_in_tile = row < cutlass.Int32(self.n_block_size)
                page = cutlass.Int32(0)
                if cutlass.const_expr(self.paged):
                    page = pages[t]
                valid, packed_offset, scale_offset = self._group_center(
                    group,
                    t,
                    row,
                    row_in_tile,
                    page,
                    num_k_tiles,
                    k_tile_begin,
                    k_centers,
                    seq_k,
                    k_page_stride,
                    scale_page_stride,
                )
                item_words.append(
                    _load_packed_quarter(
                        packed_base
                        + packed_offset
                        + cutlass.Int64(quarter * cutlass.Int32(16)),
                        scale_base
                        + scale_offset
                        + cutlass.Int64(
                            (quarter // cutlass.Int32(2))
                            * cutlass.Int32(scale_word_bytes)
                        ),
                        valid,
                    )
                )
            tile_words.append(item_words)
        for t in cutlass.range_constexpr(FUSED_DEQUANT_MAX_TILES):
            group_tile = group * cutlass.Int32(FUSED_DEQUANT_MAX_TILES) + cutlass.Int32(t)
            if group_tile < num_k_tiles:
                stage = group_tile % cutlass.Int32(self.k_stages)
                stage_state = pipeline.PipelineState(
                    self.k_stages,
                    group_tile,
                    stage,
                    ((group_tile // cutlass.Int32(self.k_stages)) & cutlass.Int32(1))
                    ^ cutlass.Int32(1),
                )
                k_pipe.producer_acquire(stage_state)
                for item in cutlass.range_constexpr(items):
                    words = tile_words[t][item]
                    row = row0 + cutlass.Int32(item * rows_step)
                    row_addr = (
                        sk_base
                        + stage * cutlass.Int32(stage_bytes)
                        + row * cutlass.Int32(self.head_dim)
                    )
                    # SW128: 16-byte chunk c of a 128-byte row lands at chunk
                    # c ^ address[9:7].
                    row_swizzle = (row_addr >> cutlass.Int32(7)) & cutlass.Int32(7)
                    scale_word = words[4] >> scale_shift
                    if cutlass.const_expr(
                        spare_rows and (self.paged or item == items - 1)
                    ):
                        if row < cutlass.Int32(self.n_block_size):
                            self._stage_quarter(
                                words, scale_word, quarter, row_swizzle, row_addr
                            )
                    else:
                        self._stage_quarter(
                            words, scale_word, quarter, row_swizzle, row_addr
                        )
                cute.arch.fence_proxy("async.shared", space="cta")
                k_pipe.producer_commit(stage_state)

    @cute.jit
    def _stage_quarter(
        self,
        words,
        scale_word: cutlass.Uint32,
        quarter: cutlass.Int32,
        row_swizzle: cutlass.Int32,
        row_addr: cutlass.Int32,
    ) -> None:
        """Convert one quarter row (two scale groups) into its swizzled chunks."""
        for j in cutlass.range_constexpr(2):
            chunk = (quarter * cutlass.Int32(2) + cutlass.Int32(j)) ^ row_swizzle
            _dequant_group16_to_smem(
                words[2 * j],
                words[2 * j + 1],
                scale_word,
                j,
                row_addr + chunk * cutlass.Int32(16),
            )

    @cute.jit
    def _produce_dequant_tiles_khalf_threads(
        self,
        ptid: cutlass.Int32,
        group: cutlass.Int32,
        k_tile_begin: cutlass.Int32,
        num_k_tiles: cutlass.Int32,
        k_centers: cutlass.Int32,
        seq_k: cutlass.Int32,
        page_row: cutlass.Int32,
        sWork: cute.Tensor,
        mKPacked: cute.Tensor,
        mKScale: cute.Tensor,
        mPageTable: cute.Tensor,
        k_page_stride: cutlass.Int32,
        scale_page_stride: cutlass.Int32,
        sK: cute.Tensor,
        k_pipe,
        khalf_mbar,
        buf: cute.Tensor = None,
        phase: cutlass.Constexpr[int] = 0,
        pages_in: cute.Tensor = None,
    ) -> None:
        """Stage each K tile in two K halves, each on its own mbarrier.

        Thread ``ptid`` owns quarters ``h`` and ``h + 2`` (``h = ptid % 2``)
        of centers ``ptid // 2 + k * threads / 2``: a warp's first load
        covers the first 32 packed bytes of sixteen consecutive centers and
        its second load their last 32 bytes, so every load fills whole
        sectors. Quarter q is MMA k-block q, so once every thread has
        converted its quarter ``h`` the tile's k-blocks 0-1 are staged: the
        threads fence for the async proxy and arrive on the tile's first
        half barrier, then convert quarter ``h + 2`` and arrive on the
        second. The stage's empty barrier and release are unchanged; the
        MMA warp waits on the half barriers instead of the stage's full
        barrier (one barrier pair per tile of a group, one phase per group).
        Same conversion and staged bytes as the quarter-row staging.
        """
        threads = self.num_math_wgs * self.math_threads
        items = (self.n_block_size * 2 + threads - 1) // threads
        rows_step = threads // 2
        spare_rows = items * rows_step > self.n_block_size
        stage_bytes = self.n_block_size * self.head_dim
        half = ptid % cutlass.Int32(2)
        row0 = ptid // cutlass.Int32(2)
        if cutlass.const_expr(self.paged):
            # Paged staging: a warp owns ``items`` consecutive sixteen-center
            # row groups of one page per tile (see the quarter staging).
            rows_step = 16
            row0 = (ptid // cutlass.Int32(32)) * cutlass.Int32(items * 16) + (
                ptid % cutlass.Int32(32)
            ) // cutlass.Int32(2)
            spare_rows = (threads // 32) * items * 16 > self.n_block_size
        # Scale word k (groups 4k .. 4k + 3) holds the groups of quarter
        # h + 2k in bytes 2h and 2h + 1: shift them into its two low bytes.
        scale_shift = cutlass.Uint32(half * cutlass.Int32(16))
        packed_base = mKPacked.iterator.toint()
        scale_base = mKScale.iterator.toint()
        sk_base = sK.iterator.toint()
        pages = None
        if cutlass.const_expr(self.paged and phase != 2 and pages_in is not None):
            # The caller looked this group's pages up one group ahead
            # (``_lookahead_pages``: the same lookup and clamp).
            pages = pages_in
        elif cutlass.const_expr(self.paged and phase != 2):
            # Re-read the request's page-table row from the staged entry for
            # every group instead of holding it across the drains.
            page_row = sWork[WORK_PAGE_ROW]
            page_in_tile = row0 // cutlass.Int32(CENTERS_PER_PAGE)
            if cutlass.const_expr(spare_rows):
                # Threads past the tile's rows look up a page they never use.
                if page_in_tile > cutlass.Int32(self.n_block_size // CENTERS_PER_PAGE - 1):
                    page_in_tile = cutlass.Int32(self.n_block_size // CENTERS_PER_PAGE - 1)
            pages = self._group_pages(
                group, page_in_tile, k_tile_begin, seq_k, page_row, sWork, mPageTable
            )
        tile_words = []
        for t in cutlass.range_constexpr(FUSED_DEQUANT_MAX_TILES):
            item_words = []
            for k in cutlass.range_constexpr(items):
                if cutlass.const_expr(phase == 2):
                    item_words.append(
                        [buf[(t * items + k) * 10 + i] for i in range(10)]
                    )
                else:
                    row = row0 + cutlass.Int32(k * rows_step)
                    row_in_tile = cutlass.Boolean(True)
                    if cutlass.const_expr(
                        spare_rows and (self.paged or k == items - 1)
                    ):
                        row_in_tile = row < cutlass.Int32(self.n_block_size)
                    page = cutlass.Int32(0)
                    if cutlass.const_expr(self.paged):
                        page = pages[t]
                    valid, packed_offset, scale_offset = self._group_center(
                        group,
                        t,
                        row,
                        row_in_tile,
                        page,
                        num_k_tiles,
                        k_tile_begin,
                        k_centers,
                        seq_k,
                        k_page_stride,
                        scale_page_stride,
                    )
                    packed_addr = (
                        packed_base
                        + packed_offset
                        + cutlass.Int64(half * cutlass.Int32(16))
                    )
                    if cutlass.const_expr(self.scale_split):
                        item_words.append(
                            _load_packed_half_split_scale(
                                packed_addr, scale_base + scale_offset, valid
                            )
                        )
                    else:
                        item_words.append(
                            _load_packed_half(packed_addr, scale_base + scale_offset, valid)
                        )
                    if cutlass.const_expr(phase == 1):
                        for i in cutlass.range_constexpr(10):
                            buf[(t * items + k) * 10 + i] = item_words[k][i]
            tile_words.append(item_words)
        # The load-only phase stages nothing. ``row`` is typed before the
        # dynamic tile branches below (the stage-only phase loads no rows).
        row = row0
        staged_tiles = FUSED_DEQUANT_MAX_TILES
        if cutlass.const_expr(phase == 1):
            staged_tiles = 0
        for t in cutlass.range_constexpr(staged_tiles):
            group_tile = group * cutlass.Int32(FUSED_DEQUANT_MAX_TILES) + cutlass.Int32(t)
            if group_tile < num_k_tiles:
                stage = group_tile % cutlass.Int32(self.k_stages)
                stage_state = pipeline.PipelineState(
                    self.k_stages,
                    group_tile,
                    stage,
                    ((group_tile // cutlass.Int32(self.k_stages)) & cutlass.Int32(1))
                    ^ cutlass.Int32(1),
                )
                k_pipe.producer_acquire(stage_state)
                for k_half in cutlass.range_constexpr(2):
                    quarter = half + cutlass.Int32(2 * k_half)
                    for item in cutlass.range_constexpr(items):
                        words = tile_words[t][item]
                        row = row0 + cutlass.Int32(item * rows_step)
                        row_addr = (
                            sk_base
                            + stage * cutlass.Int32(stage_bytes)
                            + row * cutlass.Int32(self.head_dim)
                        )
                        # SW128: 16-byte chunk c of a 128-byte row lands at
                        # chunk c ^ address[9:7].
                        row_swizzle = (row_addr >> cutlass.Int32(7)) & cutlass.Int32(7)
                        scale_word = words[8 + k_half] >> scale_shift
                        half_words = words[4 * k_half : 4 * k_half + 4]
                        if cutlass.const_expr(
                            spare_rows and (self.paged or item == items - 1)
                        ):
                            if row < cutlass.Int32(self.n_block_size):
                                self._stage_quarter(
                                    half_words, scale_word, quarter, row_swizzle, row_addr
                                )
                        else:
                            self._stage_quarter(
                                half_words, scale_word, quarter, row_swizzle, row_addr
                            )
                    cute.arch.fence_proxy("async.shared", space="cta")
                    if cutlass.const_expr(
                        self.num_math_wgs > 1
                        and not self.split_drain_queries
                        and not self.tmem_headmax
                    ):
                        # Math groups that drain alternate tiles can start the
                        # next group while another group still stages a later
                        # slot of this one: arrive only once the previous
                        # group's phase of this slot has completed, so the
                        # arrivals of two groups never share one phase.
                        if group > cutlass.Int32(0):
                            cute.arch.mbarrier_wait(
                                khalf_mbar + cutlass.Int32(2 * t + k_half),
                                (group - cutlass.Int32(1)) & cutlass.Int32(1),
                            )
                    cute.arch.mbarrier_arrive(
                        khalf_mbar + cutlass.Int32(2 * t + k_half)
                    )

    @cute.jit
    def _ring_produce(
        self,
        task_valid: cutlass.Boolean,
        k_tile_begin: cutlass.Int32,
        num_split_k_tiles: cutlass.Int32,
        seq_k: cutlass.Int32,
        page_row: cutlass.Int32,
        sWork: cute.Tensor,
        mKPacked: cute.Tensor,
        mKScale: cute.Tensor,
        mPageTable: cute.Tensor,
        k_page_stride: cutlass.Int32,
        scale_page_stride: cutlass.Int32,
        ring_base: cutlass.Int32,
        ring_mbar,
        tile_base: cutlass.Int32 = None,
    ) -> None:
        """K load warp of ring staging: bulk-copy every K tile of this CTA,
        in tile order, into the shared-memory ring (after the PDL wait).
        A segmented CTA's task segment starts at CTA tile ``tile_base`` (its
        slots and phases continue the previous segments').

        Lane l owns page l % 4 of tile (l // 4) % 4 of every group, the
        packed rows (lanes 0-15, 2048 bytes) or the scale bytes (lanes 16-31,
        256 bytes). Tile i takes slot i % RING_SLOTS once the math warps
        released the tile that held it (empty barrier, parity from i); the
        slot's full barrier expects the bytes of the tile's pages up to the
        request's last live page only (the math threads stage later pages as
        zeros and never read them). Each lane looks its page of group g + 1
        up while group g's copies wait for their slots (group 0 from the
        staged work entry), then warms L2 with it, so no copy waits on a
        page-table read.
        """
        num_tiles = cutlass.Int32(0)
        if task_valid:
            num_tiles = num_split_k_tiles
        pages_per_tile = self.n_block_size // CENTERS_PER_PAGE
        group_pages = FUSED_DEQUANT_MAX_TILES * pages_per_tile
        packed_bytes = CENTERS_PER_PAGE * self.head_dim // 2
        scale_bytes = CENTERS_PER_PAGE * self.head_dim // 16
        lane = cute.arch.lane_idx()
        pair = lane % cutlass.Int32(group_pages)
        tile_in_group = pair // cutlass.Int32(pages_per_tile)
        page_in_tile = pair % cutlass.Int32(pages_per_tile)
        last_page = (
            (seq_k + cutlass.Int32(PAGE_SIZE - 1)) // cutlass.Int32(PAGE_SIZE)
            - cutlass.Int32(1)
        )
        dst_offset = page_in_tile * cutlass.Int32(packed_bytes)
        src_base = mKPacked.iterator.toint()
        src_stride = cutlass.Int64(k_page_stride)
        copy_bytes = cutlass.Int32(packed_bytes)
        if lane >= cutlass.Int32(group_pages):
            dst_offset = cutlass.Int32(
                pages_per_tile * packed_bytes
            ) + page_in_tile * cutlass.Int32(scale_bytes)
            src_base = mKScale.iterator.toint()
            src_stride = cutlass.Int64(scale_page_stride)
            copy_bytes = cutlass.Int32(scale_bytes)
        full_addr = _shared_address(ring_mbar)
        num_groups = (
            num_tiles + cutlass.Int32(FUSED_DEQUANT_MAX_TILES - 1)
        ) // cutlass.Int32(FUSED_DEQUANT_MAX_TILES)
        page_cur = cutlass.Int32(0)
        if num_groups > cutlass.Int32(0):
            page_cur = self._inline_page(sWork, pair)
        for group in cutlass.range(num_groups, unroll=1):
            next_tile = (group + cutlass.Int32(1)) * cutlass.Int32(
                FUSED_DEQUANT_MAX_TILES
            ) + tile_in_group
            next_logical = (k_tile_begin + next_tile) * cutlass.Int32(
                pages_per_tile
            ) + page_in_tile
            next_live = cutlass.Int32(0)
            page_next = cutlass.Int32(0)
            if next_tile < num_tiles and next_logical <= last_page:
                next_live = cutlass.Int32(1)
                page_next = mPageTable[page_row + next_logical]
            for t in cutlass.range_constexpr(FUSED_DEQUANT_MAX_TILES):
                tile = group * cutlass.Int32(FUSED_DEQUANT_MAX_TILES) + cutlass.Int32(t)
                if tile < num_tiles:
                    cta_tile = tile
                    if cutlass.const_expr(self.segmented):
                        cta_tile = tile_base + tile
                    slot = cta_tile % cutlass.Int32(self.ring_slots)
                    cute.arch.mbarrier_wait(
                        ring_mbar + cutlass.Int32(self.ring_slots) + slot,
                        ((cta_tile // cutlass.Int32(self.ring_slots)) & cutlass.Int32(1))
                        ^ cutlass.Int32(1),
                    )
                    first_logical = (k_tile_begin + tile) * cutlass.Int32(
                        pages_per_tile
                    )
                    live = last_page - first_logical + cutlass.Int32(1)
                    if live > cutlass.Int32(pages_per_tile):
                        live = cutlass.Int32(pages_per_tile)
                    if live < cutlass.Int32(0):
                        live = cutlass.Int32(0)
                    if lane == cutlass.Int32(0):
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            ring_mbar + slot, live * cutlass.Int32(self.ring_page_bytes)
                        )
                    cute.arch.sync_warp()
                    if (
                        tile_in_group == cutlass.Int32(t)
                        and first_logical + page_in_tile <= last_page
                    ):
                        _bulk_copy_g2s(
                            ring_base
                            + slot * cutlass.Int32(self.ring_slot_bytes)
                            + dst_offset,
                            src_base + cutlass.Int64(page_cur) * src_stride,
                            copy_bytes,
                            full_addr + slot * cutlass.Int32(8),
                        )
            if cutlass.const_expr(
                self.tmem_headmax
                and (
                    self.q_per_drain == 1
                    or (self.q_per_drain == 4 and self.resident_ctas == 3)
                )
            ):
                # One-query SM103 rings, and the three-CTA four-query rings
                # above the 4096-block tier, warm only the first group in L2: later
                # groups stream through the ring's own bulk copies, so their
                # extra L2 requests only compete with the copies in flight.
                if next_live != cutlass.Int32(0) and group == cutlass.Int32(0):
                    _prefetch_l2_bulk(
                        src_base + cutlass.Int64(page_next) * src_stride, copy_bytes
                    )
            else:
                if next_live != cutlass.Int32(0):
                    _prefetch_l2_bulk(
                        src_base + cutlass.Int64(page_next) * src_stride, copy_bytes
                    )
            page_cur = page_next

    @cute.jit
    def _stage_ring_group(
        self,
        ptid: cutlass.Int32,
        group: cutlass.Int32,
        k_tile_begin: cutlass.Int32,
        num_k_tiles: cutlass.Int32,
        seq_k: cutlass.Int32,
        sK: cute.Tensor,
        k_pipe,
        khalf_mbar,
        ring_base: cutlass.Int32,
        ring_mbar,
        tile_base: cutlass.Int32 = None,
    ) -> None:
        """Stage K tile group ``group`` from the ring (``_ring_produce``).

        A segmented CTA's task segment starts at CTA tile ``tile_base``: ring
        slots, K stages and K-half barriers follow the CTA tile index.

        Math warp w converts page w of every tile: lane l holds quarter
        l % 4 of page rows l // 4 + 8 i (i < 4). An eight-lane phase of a
        16-byte ring load then covers two rows times four quarters, eight
        distinct bank groups of the 64-byte packed rows, and a phase of a
        staging store two rows times four chunks whose SW128 positions differ
        in parity between the two rows: no bank conflict either way. Pages
        past the request's last live page were not copied and stage as
        zeros (the TMA OOB fill). After its rows of a tile a warp fences its
        stores for the async proxy, then its elected lane publishes both K
        halves of the tile and releases the slot. Same conversion and staged
        bytes as the register staging.
        """
        pages_per_tile = self.n_block_size // CENTERS_PER_PAGE
        packed_bytes = CENTERS_PER_PAGE * self.head_dim // 2
        packed_row_bytes = self.head_dim // 2
        stage_bytes = self.n_block_size * self.head_dim
        rows_per_item = 8
        items = CENTERS_PER_PAGE // rows_per_item
        if cutlass.const_expr(stage_bytes % 1024 != 0):
            raise ValueError("ring staging needs whole SW128 atoms per K stage")
        warp = ptid // cutlass.Int32(32)
        lane = ptid % cutlass.Int32(32)
        quarter = lane % cutlass.Int32(4)
        row_lo = lane // cutlass.Int32(4)
        sk_base = sK.iterator.toint()
        thread_row_addr = sk_base + (
            warp * cutlass.Int32(CENTERS_PER_PAGE) + row_lo
        ) * cutlass.Int32(self.head_dim)
        # This thread's rows lie a multiple of eight rows apart in 1024-byte
        # stages: one SW128 chunk permutation (chunk c at c ^ address[9:7]).
        row_swizzle = (thread_row_addr >> cutlass.Int32(7)) & cutlass.Int32(7)
        chunk_bytes = [
            ((quarter * cutlass.Int32(2) + cutlass.Int32(j)) ^ row_swizzle)
            * cutlass.Int32(16)
            for j in range(2)
        ]
        # Scale word k (groups 4k .. 4k + 3) holds quarter q's groups in
        # bytes 2 (q % 2) and 2 (q % 2) + 1: shift them into its low bytes.
        scale_shift = cutlass.Uint32((quarter % cutlass.Int32(2)) * cutlass.Int32(16))
        packed_offset = (
            warp * cutlass.Int32(packed_bytes)
            + row_lo * cutlass.Int32(packed_row_bytes)
            + quarter * cutlass.Int32(16)
        )
        scale_page = cutlass.Int32(pages_per_tile * packed_bytes) + warp * cutlass.Int32(
            CENTERS_PER_PAGE * self.head_dim // 16
        )
        if cutlass.const_expr(self.scale_split):
            # Scale word k of page row r at byte k * 128 + r * 4.
            scale_offset = (
                scale_page
                + (quarter // cutlass.Int32(2)) * cutlass.Int32(CENTERS_PER_PAGE * 4)
                + row_lo * cutlass.Int32(4)
            )
            scale_item_bytes = rows_per_item * 4
        else:
            # Natural order: page row r's eight scales at byte r * 8.
            scale_offset = (
                scale_page
                + row_lo * cutlass.Int32(self.head_dim // 16)
                + (quarter // cutlass.Int32(2)) * cutlass.Int32(4)
            )
            scale_item_bytes = rows_per_item * (self.head_dim // 16)
        last_page = (
            (seq_k + cutlass.Int32(PAGE_SIZE - 1)) // cutlass.Int32(PAGE_SIZE)
            - cutlass.Int32(1)
        )
        for t in cutlass.range_constexpr(FUSED_DEQUANT_MAX_TILES):
            group_tile = group * cutlass.Int32(FUSED_DEQUANT_MAX_TILES) + cutlass.Int32(t)
            if group_tile < num_k_tiles:
                cta_tile = group_tile
                khalf_slot = None
                if cutlass.const_expr(self.segmented):
                    cta_tile = tile_base + group_tile
                    khalf_slot = cta_tile % cutlass.Int32(FUSED_DEQUANT_MAX_TILES)
                slot = cta_tile % cutlass.Int32(self.ring_slots)
                cute.arch.mbarrier_wait(
                    ring_mbar + slot,
                    (cta_tile // cutlass.Int32(self.ring_slots)) & cutlass.Int32(1),
                )
                logical = (k_tile_begin + group_tile) * cutlass.Int32(
                    pages_per_tile
                ) + warp
                valid = cutlass.Int32(0)
                if logical <= last_page:
                    valid = cutlass.Int32(1)
                slot_addr = ring_base + slot * cutlass.Int32(self.ring_slot_bytes)
                item_words = [
                    _load_ring_quarter(
                        slot_addr
                        + packed_offset
                        + cutlass.Int32(i * rows_per_item * packed_row_bytes),
                        slot_addr + scale_offset + cutlass.Int32(i * scale_item_bytes),
                        valid,
                    )
                    for i in range(items)
                ]
                stage = cta_tile % cutlass.Int32(self.k_stages)
                stage_state = pipeline.PipelineState(
                    self.k_stages,
                    cta_tile,
                    stage,
                    ((cta_tile // cutlass.Int32(self.k_stages)) & cutlass.Int32(1))
                    ^ cutlass.Int32(1),
                )
                k_pipe.producer_acquire(stage_state)
                tile_row_addr = thread_row_addr + stage * cutlass.Int32(stage_bytes)
                for i in cutlass.range_constexpr(items):
                    words = item_words[i]
                    self._stage_quarter_chunks(
                        words[0:4],
                        words[4] >> scale_shift,
                        tile_row_addr
                        + cutlass.Int32(i * rows_per_item * self.head_dim),
                        chunk_bytes,
                    )
                # Each lane fences its own staged bytes; the warp barrier
                # orders every lane's stores, fence and ring reads before the
                # elected lane's (releasing) arrivals.
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    if cutlass.const_expr(self.segmented):
                        cute.arch.mbarrier_arrive(khalf_mbar + khalf_slot * cutlass.Int32(2))
                        cute.arch.mbarrier_arrive(
                            khalf_mbar + khalf_slot * cutlass.Int32(2) + cutlass.Int32(1)
                        )
                    else:
                        cute.arch.mbarrier_arrive(khalf_mbar + cutlass.Int32(2 * t))
                        cute.arch.mbarrier_arrive(khalf_mbar + cutlass.Int32(2 * t + 1))
                    cute.arch.mbarrier_arrive(
                        ring_mbar + cutlass.Int32(self.ring_slots) + slot
                    )

    @cute.jit
    def _stage_ring_tile(
        self,
        ptid: cutlass.Int32,
        group_tile: cutlass.Int32,
        k_tile_begin: cutlass.Int32,
        seq_k: cutlass.Int32,
        sK: cute.Tensor,
        k_pipe,
        khalf_mbar,
        ring_base: cutlass.Int32,
        ring_mbar,
        tile_base: cutlass.Int32 = None,
    ) -> None:
        """Stage K tile ``group_tile`` of this task segment from the ring.

        The per-tile body of ``_stage_ring_group`` (same lanes, conversion,
        staged bytes, fence and arrivals) for a runtime tile index: the
        K-half barrier pair of a tile is the CTA tile index modulo
        FUSED_DEQUANT_MAX_TILES, which is ``_stage_ring_group``'s ``t`` on
        one-request CTAs (``tile_base`` folded to 0) and its ``khalf_slot``
        on segmented CTAs.
        """
        pages_per_tile = self.n_block_size // CENTERS_PER_PAGE
        packed_bytes = CENTERS_PER_PAGE * self.head_dim // 2
        packed_row_bytes = self.head_dim // 2
        stage_bytes = self.n_block_size * self.head_dim
        rows_per_item = 8
        items = CENTERS_PER_PAGE // rows_per_item
        if cutlass.const_expr(stage_bytes % 1024 != 0):
            raise ValueError("ring staging needs whole SW128 atoms per K stage")
        warp = ptid // cutlass.Int32(32)
        lane = ptid % cutlass.Int32(32)
        quarter = lane % cutlass.Int32(4)
        row_lo = lane // cutlass.Int32(4)
        sk_base = sK.iterator.toint()
        thread_row_addr = sk_base + (
            warp * cutlass.Int32(CENTERS_PER_PAGE) + row_lo
        ) * cutlass.Int32(self.head_dim)
        row_swizzle = (thread_row_addr >> cutlass.Int32(7)) & cutlass.Int32(7)
        chunk_bytes = [
            ((quarter * cutlass.Int32(2) + cutlass.Int32(j)) ^ row_swizzle)
            * cutlass.Int32(16)
            for j in range(2)
        ]
        scale_shift = cutlass.Uint32((quarter % cutlass.Int32(2)) * cutlass.Int32(16))
        packed_offset = (
            warp * cutlass.Int32(packed_bytes)
            + row_lo * cutlass.Int32(packed_row_bytes)
            + quarter * cutlass.Int32(16)
        )
        scale_page = cutlass.Int32(pages_per_tile * packed_bytes) + warp * cutlass.Int32(
            CENTERS_PER_PAGE * self.head_dim // 16
        )
        if cutlass.const_expr(self.scale_split):
            scale_offset = (
                scale_page
                + (quarter // cutlass.Int32(2)) * cutlass.Int32(CENTERS_PER_PAGE * 4)
                + row_lo * cutlass.Int32(4)
            )
            scale_item_bytes = rows_per_item * 4
        else:
            scale_offset = (
                scale_page
                + row_lo * cutlass.Int32(self.head_dim // 16)
                + (quarter // cutlass.Int32(2)) * cutlass.Int32(4)
            )
            scale_item_bytes = rows_per_item * (self.head_dim // 16)
        last_page = (
            (seq_k + cutlass.Int32(PAGE_SIZE - 1)) // cutlass.Int32(PAGE_SIZE)
            - cutlass.Int32(1)
        )
        cta_tile = group_tile
        if cutlass.const_expr(self.segmented):
            cta_tile = tile_base + group_tile
        khalf_slot = cta_tile % cutlass.Int32(FUSED_DEQUANT_MAX_TILES)
        slot = cta_tile % cutlass.Int32(self.ring_slots)
        cute.arch.mbarrier_wait(
            ring_mbar + slot,
            (cta_tile // cutlass.Int32(self.ring_slots)) & cutlass.Int32(1),
        )
        logical = (k_tile_begin + group_tile) * cutlass.Int32(pages_per_tile) + warp
        valid = cutlass.Int32(0)
        if logical <= last_page:
            valid = cutlass.Int32(1)
        slot_addr = ring_base + slot * cutlass.Int32(self.ring_slot_bytes)
        item_words = [
            _load_ring_quarter(
                slot_addr
                + packed_offset
                + cutlass.Int32(i * rows_per_item * packed_row_bytes),
                slot_addr + scale_offset + cutlass.Int32(i * scale_item_bytes),
                valid,
            )
            for i in range(items)
        ]
        stage = cta_tile % cutlass.Int32(self.k_stages)
        stage_state = pipeline.PipelineState(
            self.k_stages,
            cta_tile,
            stage,
            ((cta_tile // cutlass.Int32(self.k_stages)) & cutlass.Int32(1))
            ^ cutlass.Int32(1),
        )
        k_pipe.producer_acquire(stage_state)
        tile_row_addr = thread_row_addr + stage * cutlass.Int32(stage_bytes)
        for i in cutlass.range_constexpr(items):
            words = item_words[i]
            self._stage_quarter_chunks(
                words[0:4],
                words[4] >> scale_shift,
                tile_row_addr + cutlass.Int32(i * rows_per_item * self.head_dim),
                chunk_bytes,
            )
        # Each lane fences its own staged bytes; the warp barrier orders every
        # lane's stores, fence and ring reads before the elected lane's
        # (releasing) arrivals.
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(khalf_mbar + khalf_slot * cutlass.Int32(2))
            cute.arch.mbarrier_arrive(
                khalf_mbar + khalf_slot * cutlass.Int32(2) + cutlass.Int32(1)
            )
            cute.arch.mbarrier_arrive(ring_mbar + cutlass.Int32(self.ring_slots) + slot)

    @cute.jit
    def _drain_bounds(
        self,
        seq_q: cutlass.Int32,
        seq_k: cutlass.Int32,
        q_cluster_begin: cutlass.Int32,
        num_k_tiles: cutlass.Int32,
        k_tile_begin: cutlass.Int32,
    ):
        """``_math_wg``'s per-task drain bounds: (full accumulator tiles,
        seed full K tiles, seed full query cluster)."""
        first_visible_k = visible_centers(
            seq_q, seq_k, q_cluster_begin, self.logical_block_size, self.block_size
        )
        if cutlass.const_expr(self.q_per_cluster % self.clamp_group_queries != 0):
            first_seed_q = (
                q_cluster_begin // cutlass.Int32(self.clamp_group_queries)
            ) * cutlass.Int32(self.clamp_group_queries)
            first_visible_k = visible_centers(
                seq_q, seq_k, first_seed_q, self.logical_block_size, self.block_size
            )
        if cutlass.const_expr(self.local_window_centers > 0):
            first_visible_k = first_visible_k - cutlass.Int32(
                self.local_window_centers
            )
        num_full_k_tiles = (
            first_visible_k // cutlass.Int32(self.n_block_size) - k_tile_begin
        )
        if num_full_k_tiles < cutlass.Int32(0):
            num_full_k_tiles = cutlass.Int32(0)
        if num_full_k_tiles > num_k_tiles:
            num_full_k_tiles = num_k_tiles
        original_q_cluster = (
            q_cluster_begin // cutlass.Int32(self.clamp_group_queries)
        ) * cutlass.Int32(self.clamp_group_queries)
        seed_first_visible = visible_centers(
            seq_q, seq_k, original_q_cluster, self.logical_block_size, self.block_size
        )
        seed_full_k_tiles = seed_first_visible // cutlass.Int32(self.cta_tile_centers)
        seed_full_q_cluster = (
            original_q_cluster + cutlass.Int32(self.clamp_group_queries) <= seq_q
        )
        return (
            num_full_k_tiles * cutlass.Int32(self.q_stages),
            seed_full_k_tiles,
            seed_full_q_cluster,
        )

    @cute.jit
    def _drain_ring_tile(
        self,
        acc_idx: cutlass.Int32,
        num_full_acc_tiles: cutlass.Int32,
        seed_full_k_tiles: cutlass.Int32,
        seed_full_q_cluster: cutlass.Boolean,
        k_tile_begin: cutlass.Int32,
        score_start: cutlass.Int32,
        q_end: cutlass.Int32,
        q_cluster_begin: cutlass.Int32,
        seq_q: cutlass.Int32,
        seq_k: cutlass.Int32,
        sm_scale_log2e: cutlass.Float32,
        acc_pipe,
        tmem_tiled_copy: cute.TiledCopy,
        tTR_tAcc_staged: cute.Tensor,
        tTR_rAcc: cute.Tensor,
        row_m: cutlass.Int32,
        mTopkScore: cute.Tensor,
        kv_block_stride: cutlass.Int32,
        acc_base: cutlass.Int32 = None,
    ) -> None:
        """Drain accumulator ``acc_idx`` of the task segment (one math group:
        full tiles before ``num_full_acc_tiles``, boundary tiles from it on),
        as ``_math_wg`` drains it."""
        if acc_idx < num_full_acc_tiles:
            self._consume_transposed_tile(
                False, acc_idx, k_tile_begin,
                score_start, q_end, q_cluster_begin, seq_q, seq_k,
                seed_full_k_tiles, seed_full_q_cluster,
                sm_scale_log2e, acc_pipe, tmem_tiled_copy,
                tTR_tAcc_staged, tTR_rAcc, row_m,
                mTopkScore, kv_block_stride,
                None, None, None, acc_base,
            )
        else:
            self._consume_transposed_tile(
                True, acc_idx, k_tile_begin,
                score_start, q_end, q_cluster_begin, seq_q, seq_k,
                seed_full_k_tiles, seed_full_q_cluster,
                sm_scale_log2e, acc_pipe, tmem_tiled_copy,
                tTR_tAcc_staged, tTR_rAcc, row_m,
                mTopkScore, kv_block_stride,
                None, None, None, acc_base,
            )

    @cute.jit
    def _mma_producer_once(
        self,
        task_valid: cutlass.Boolean,
        num_k_tiles: cutlass.Int32,
        q_pipe,
        k_pipe,
        acc_pipe,
        tiled_mma: cute.TiledMma,
        tCrQ: cute.Tensor,
        tCrK: cute.Tensor,
        tCtAcc_staged: cute.Tensor,
        is_leader_cta: cutlass.Boolean,
        active_panels: cutlass.Int32,
        khalf_mbar=None,
        tile_base: cutlass.Int32 = None,
        segment: cutlass.Int32 = None,
    ) -> None:
        # ``active_panels``: Q panels holding at least one query of the task.
        # Later panels (e.g. the second panel of a <=8-query two-panel
        # launch) keep their accumulator handshakes but issue no MMA: their
        # rows are never stored, so the tensor pipe skips that work.
        # Segmented CTAs: this task segment's tiles follow the CTA's
        # ``tile_base`` earlier ones (pipeline states and K-half phases carry
        # over) and its Q panel sits in Q stage ``segment`` % 2; the caller
        # drains the accumulator stages after the last segment.
        if cutlass.const_expr(self.segmented):
            k_consumer_state = pipeline.PipelineState(
                self.k_stages,
                tile_base,
                tile_base % cutlass.Int32(self.k_stages),
                (tile_base // cutlass.Int32(self.k_stages)) & cutlass.Int32(1),
            )
            acc_producer_state = pipeline.PipelineState(
                self.acc_stages,
                tile_base,
                tile_base % cutlass.Int32(self.acc_stages),
                ((tile_base // cutlass.Int32(self.acc_stages)) & cutlass.Int32(1))
                ^ cutlass.Int32(1),
            )
        else:
            k_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer,
                self.k_stages,
            )
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer,
                self.acc_stages,
            )
        num_k_blocks = cute.size(tCrQ, mode=[2])
        if is_leader_cta and task_valid and num_k_tiles > cutlass.Int32(0):
            if cutlass.const_expr(self.segmented):
                q_consumer_state = pipeline.PipelineState(
                    self.q_barrier_stages,
                    segment,
                    segment % cutlass.Int32(self.q_barrier_stages),
                    (segment // cutlass.Int32(self.q_barrier_stages)) & cutlass.Int32(1),
                )
            else:
                q_consumer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.q_barrier_stages
                )
            if cutlass.const_expr(not self.separate_q_barriers):
                q_pipe.consumer_wait(q_consumer_state)
            for k_tile_idx in cutlass.range(num_k_tiles, unroll=1):
                if cutlass.const_expr(not self.kblock_split):
                    k_pipe.consumer_wait(k_consumer_state)
                for q_panel in cutlass.range_constexpr(self.q_stages):
                    if cutlass.const_expr(self.separate_q_barriers):
                        q_consumer_state = pipeline.PipelineState(
                            self.q_stages,
                            cutlass.Int32(q_panel),
                            cutlass.Int32(q_panel),
                            cutlass.Int32(0),
                        )
                        if k_tile_idx == cutlass.Int32(0):
                            q_pipe.consumer_wait(q_consumer_state)
                    acc_pipe.producer_acquire(acc_producer_state)
                    tCtAcc = tCtAcc_staged[(None, None, None, acc_producer_state.index)]
                    if cutlass.const_expr(q_panel == 0):
                        # A valid task always holds a query in its first panel.
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                            if cutlass.const_expr(
                                self.kblock_split
                                and k_block_idx % (num_k_blocks // 2) == 0
                            ):
                                # The math threads publish each K half of the
                                # tile on its own barrier: one pair per tile of
                                # a fused-dequant group, one phase per group.
                                cta_tile = k_tile_idx
                                if cutlass.const_expr(self.segmented):
                                    cta_tile = tile_base + k_tile_idx
                                cute.arch.mbarrier_wait(
                                    khalf_mbar
                                    + (
                                        (
                                            cta_tile
                                            % cutlass.Int32(FUSED_DEQUANT_MAX_TILES)
                                        )
                                        * cutlass.Int32(2)
                                        + cutlass.Int32(
                                            k_block_idx // (num_k_blocks // 2)
                                        )
                                    ),
                                    (
                                        cta_tile
                                        // cutlass.Int32(FUSED_DEQUANT_MAX_TILES)
                                    )
                                    & cutlass.Int32(1),
                                )
                            q_stage = q_panel
                            if cutlass.const_expr(self.segmented):
                                q_stage = q_consumer_state.index
                            cute.gemm(
                                tiled_mma,
                                tCtAcc,
                                tCrK[(None, None, k_block_idx, k_consumer_state.index)],
                                tCrQ[(None, None, k_block_idx, q_stage)],
                                tCtAcc,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    else:
                        if cutlass.Int32(q_panel) < active_panels:
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                            for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                                cute.gemm(
                                    tiled_mma,
                                    tCtAcc,
                                    tCrK[(None, None, k_block_idx, k_consumer_state.index)],
                                    tCrQ[(None, None, k_block_idx, q_panel)],
                                    tCtAcc,
                                )
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                    acc_pipe.producer_commit(acc_producer_state)
                    acc_producer_state.advance()
                # This completion signal follows all resident Q groups;
                # the K stage remains live until every group finishes reading.
                k_pipe.consumer_release(k_consumer_state)
                k_consumer_state.advance()
            if cutlass.const_expr(self.separate_q_barriers):
                for q_panel in cutlass.range_constexpr(self.q_stages):
                    q_consumer_state = pipeline.PipelineState(
                        self.q_stages,
                        cutlass.Int32(q_panel),
                        cutlass.Int32(q_panel),
                        cutlass.Int32(0),
                    )
                    q_pipe.consumer_release(q_consumer_state)
            else:
                q_pipe.consumer_release(q_consumer_state)
        if cutlass.const_expr(not self.segmented):
            if is_leader_cta:
                acc_pipe.producer_tail(acc_producer_state)

    @cute.jit
    def _math_wg_once(
        self,
        math_wg: cutlass.Constexpr[int],
        task_valid: cutlass.Boolean,
        q_cluster_begin: cutlass.Int32,
        score_start: cutlass.Int32,
        q_end: cutlass.Int32,
        seq_q: cutlass.Int32,
        seq_k: cutlass.Int32,
        num_k_tiles: cutlass.Int32,
        k_tile_begin: cutlass.Int32,
        sm_scale_log2e: cutlass.Float32,
        acc_pipe,
        tmem_tiled_copy: cute.TiledCopy,
        tTR_tAcc_staged: cute.Tensor,
        tTR_rAcc: cute.Tensor,
        row_m: cutlass.Int32,
        mTopkScore: cute.Tensor,
        kv_block_stride: cutlass.Int32,
        sel_row_addr: cutlass.Int32 = None,
        sel_mbar_addr: cutlass.Int32 = None,
        ptid: cutlass.Int32 = None,
        k_centers: cutlass.Int32 = None,
        page_row: cutlass.Int32 = None,
        sWork: cute.Tensor = None,
        mKPacked: cute.Tensor = None,
        mKScale: cute.Tensor = None,
        mPageTable: cute.Tensor = None,
        k_page_stride: cutlass.Int32 = None,
        scale_page_stride: cutlass.Int32 = None,
        sK: cute.Tensor = None,
        k_pipe=None,
        khalf_mbar=None,
        ring_base=None,
        ring_mbar=None,
        tile_base: cutlass.Int32 = None,
        use_register=None,
    ) -> None:
        # Invalid tasks keep q_end=0 semantics inside _math_wg (no writes).
        # ``use_register``: a ``ring_choice`` CTA's choice (``_register_chosen``).
        # ``tile_base``: tiles of a segmented CTA's earlier task segments.
        q_end_eff = cutlass.Int32(0)
        num_k_tiles_eff = cutlass.Int32(0)
        if task_valid:
            q_end_eff = q_end
            num_k_tiles_eff = num_k_tiles
        if cutlass.const_expr(self.fused_dequant):
            # The math threads stage K themselves: every group of
            # FUSED_DEQUANT_MAX_TILES tiles is staged, then its accumulators
            # are drained, so the stages and accumulators the next group
            # reuses are free once its staging starts. Contiguous plans give
            # every fused-dequant CTA at most one group (the latency
            # schedules' split counts), so their kernels hold one copy of the
            # group code with the group index folded; paged decode plans
            # balance any number of tiles per CTA.
            if cutlass.const_expr(not self.paged):
                self._produce_dequant_tiles(
                    ptid,
                    0,
                    k_tile_begin,
                    num_k_tiles_eff,
                    k_centers,
                    seq_k,
                    page_row,
                    sWork,
                    mKPacked,
                    mKScale,
                    mPageTable,
                    k_page_stride,
                    scale_page_stride,
                    sK,
                    k_pipe,
                    khalf_mbar,
                    tile_base=tile_base,
                )
                self._math_wg(
                    math_wg,
                    score_start,
                    q_end_eff,
                    seq_q,
                    seq_k,
                    q_cluster_begin,
                    num_k_tiles_eff,
                    k_tile_begin,
                    cutlass.Int32(0),
                    num_k_tiles_eff * cutlass.Int32(self.q_stages),
                    sm_scale_log2e,
                    acc_pipe,
                    tmem_tiled_copy,
                    tTR_tAcc_staged,
                    tTR_rAcc,
                    row_m,
                    mTopkScore,
                    kv_block_stride,
                    sel_row_addr,
                    sel_mbar_addr,
                )
            else:
                num_groups = (
                    num_k_tiles_eff + cutlass.Int32(FUSED_DEQUANT_MAX_TILES - 1)
                ) // cutlass.Int32(FUSED_DEQUANT_MAX_TILES)
                # Operands of the pipelined group loops (``_ring_tiles``,
                # ``_register_groups``).
                group_args = (
                    ptid, k_tile_begin, num_k_tiles_eff, num_groups, k_centers, seq_k,
                    seq_q, q_cluster_begin, score_start, q_end_eff, page_row, sWork,
                    mKPacked, mKScale, mPageTable, k_page_stride, scale_page_stride, sK,
                    k_pipe, khalf_mbar, ring_base, ring_mbar, tile_base, sm_scale_log2e,
                    acc_pipe, tmem_tiled_copy, tTR_tAcc_staged, tTR_rAcc, row_m,
                    mTopkScore, kv_block_stride, sel_row_addr, sel_mbar_addr,
                )
                if cutlass.const_expr(not self._pipelined_groups()):
                    # Two-panel, latency and cluster schedules:
                    # load -> stage -> drain per group. K-half staging CTAs
                    # look the next group's pages up before draining a group
                    # (``_lookahead_pages``), so its loads issue without a
                    # dependent page-table read; the order is unchanged.
                    seq_pages = None
                    if cutlass.const_expr(self.kblock_split):
                        seq_pages = cute.make_rmem_tensor(
                            (FUSED_DEQUANT_MAX_TILES,), cutlass.Int32
                        )
                        if num_groups > cutlass.Int32(0):
                            self._lookahead_pages(
                                ptid, cutlass.Int32(0), k_tile_begin, seq_k, sWork,
                                mPageTable, seq_pages,
                            )
                    for group in cutlass.range(num_groups, unroll=1):
                        if ptid == cutlass.Int32(0):
                            # Group progress for the L2 prefetch warp.
                            _store_shared_b32(
                                _shared_address(sWork.iterator)
                                + cutlass.Int32(WORK_GROUP * 4),
                                cutlass.Uint32(group),
                            )
                        self._produce_dequant_tiles(
                            ptid,
                            group,
                            k_tile_begin,
                            num_k_tiles_eff,
                            k_centers,
                            seq_k,
                            page_row,
                            sWork,
                            mKPacked,
                            mKScale,
                            mPageTable,
                            k_page_stride,
                            scale_page_stride,
                            sK,
                            k_pipe,
                            khalf_mbar,
                            None,
                            0,
                            seq_pages,
                            tile_base=tile_base,
                        )
                        if cutlass.const_expr(self.kblock_split):
                            if group + cutlass.Int32(1) < num_groups:
                                self._lookahead_pages(
                                    ptid, group + cutlass.Int32(1), k_tile_begin,
                                    seq_k, sWork, mPageTable, seq_pages,
                                )
                        group_end = (group + cutlass.Int32(1)) * cutlass.Int32(
                            FUSED_DEQUANT_MAX_TILES
                        )
                        if group_end > num_k_tiles_eff:
                            group_end = num_k_tiles_eff
                        self._math_wg(
                            math_wg,
                            score_start,
                            q_end_eff,
                            seq_q,
                            seq_k,
                            q_cluster_begin,
                            num_k_tiles_eff,
                            k_tile_begin,
                            group
                            * cutlass.Int32(FUSED_DEQUANT_MAX_TILES * self.q_stages),
                            group_end * cutlass.Int32(self.q_stages),
                            sm_scale_log2e,
                            acc_pipe,
                            tmem_tiled_copy,
                            tTR_tAcc_staged,
                            tTR_rAcc,
                            row_m,
                            mTopkScore,
                            kv_block_stride,
                            sel_row_addr,
                            sel_mbar_addr,
                            acc_base=tile_base,
                        )
                elif cutlass.const_expr(self.ring_staging and not self.ring_choice):
                    self._ring_tiles(math_wg, *group_args)
                elif cutlass.const_expr(self.ring_choice):
                    # The CTA's own work entry chose the register-pipelined
                    # staging (short CTAs, the schedule's own code first) or
                    # the ring (long CTAs; ``_register_chosen``).
                    if use_register:
                        self._register_groups(math_wg, *group_args)
                    else:
                        self._choice_ring_tiles(math_wg, *group_args)
                else:
                    self._register_groups(math_wg, *group_args)
        else:
            self._math_wg(
                math_wg,
                score_start,
                q_end_eff,
                seq_q,
                seq_k,
                q_cluster_begin,
                num_k_tiles_eff,
                k_tile_begin,
                cutlass.Int32(0),
                num_k_tiles_eff * cutlass.Int32(self.q_stages),
                sm_scale_log2e,
                acc_pipe,
                tmem_tiled_copy,
                tTR_tAcc_staged,
                tTR_rAcc,
                row_m,
                mTopkScore,
                kv_block_stride,
                sel_row_addr,
                sel_mbar_addr,
            )

    @cute.jit
    def _ring_tiles(
        self,
        math_wg: cutlass.Constexpr[int],
        ptid,
        k_tile_begin,
        num_k_tiles_eff,
        num_groups,
        k_centers,
        seq_k,
        seq_q,
        q_cluster_begin,
        score_start,
        q_end_eff,
        page_row,
        sWork,
        mKPacked,
        mKScale,
        mPageTable,
        k_page_stride,
        scale_page_stride,
        sK,
        k_pipe,
        khalf_mbar,
        ring_base,
        ring_mbar,
        tile_base,
        sm_scale_log2e,
        acc_pipe,
        tmem_tiled_copy,
        tTR_tAcc_staged,
        tTR_rAcc,
        row_m,
        mTopkScore,
        kv_block_stride,
        sel_row_addr,
        sel_mbar_addr,
    ) -> None:
        """Ring staging of a task segment's tiles (``_math_wg_once``).

        ``num_groups``, ``k_centers``, ``page_row``, the operand views and
        the selection addresses belong to ``_register_groups``; the ring
        reads the K load warp's copies instead."""
        # Ring staging: the K load warp keeps the next tiles'
        # pages in flight (``_ring_produce``). The math group
        # stages tile t from the ring, then drains tile t - 1,
        # whose MMA ran while tile t was staged: the drains no
        # longer wait at every group's end for the MMA of the
        # tile just staged, and tile t + 1's staging finds the K
        # stage of tile t - 1 released (two K stages) and, with
        # two accumulator stages, tile t - 1's stage drained.
        if cutlass.const_expr(
            self.num_math_wgs != 1 or self.q_stages != 1
        ):
            raise ValueError("lagged ring drains need one math group and one panel")
        (
            num_full_acc_tiles,
            seed_full_k_tiles,
            seed_full_q_cluster,
        ) = self._drain_bounds(
            seq_q, seq_k, q_cluster_begin, num_k_tiles_eff, k_tile_begin
        )
        drain_args = (
            num_full_acc_tiles,
            seed_full_k_tiles,
            seed_full_q_cluster,
            k_tile_begin,
            score_start,
            q_end_eff,
            q_cluster_begin,
            seq_q,
            seq_k,
            sm_scale_log2e,
            acc_pipe,
            tmem_tiled_copy,
            tTR_tAcc_staged,
            tTR_rAcc,
            row_m,
            mTopkScore,
            kv_block_stride,
            tile_base,
        )
        for tile in cutlass.range(num_k_tiles_eff, unroll=1):
            self._stage_ring_tile(
                ptid,
                tile,
                k_tile_begin,
                seq_k,
                sK,
                k_pipe,
                khalf_mbar,
                ring_base,
                ring_mbar,
                tile_base,
            )
            if tile > cutlass.Int32(0):
                self._drain_ring_tile(tile - cutlass.Int32(1), *drain_args)
        if num_k_tiles_eff > cutlass.Int32(0):
            self._drain_ring_tile(
                num_k_tiles_eff - cutlass.Int32(1), *drain_args
            )

    @cute.jit
    def _choice_ring_tiles(
        self,
        math_wg: cutlass.Constexpr[int],
        ptid,
        k_tile_begin,
        num_k_tiles_eff,
        num_groups,
        k_centers,
        seq_k,
        seq_q,
        q_cluster_begin,
        score_start,
        q_end_eff,
        page_row,
        sWork,
        mKPacked,
        mKScale,
        mPageTable,
        k_page_stride,
        scale_page_stride,
        sK,
        k_pipe,
        khalf_mbar,
        ring_base,
        ring_mbar,
        tile_base,
        sm_scale_log2e,
        acc_pipe,
        tmem_tiled_copy,
        tTR_tAcc_staged,
        tTR_rAcc,
        row_m,
        mTopkScore,
        kv_block_stride,
        sel_row_addr,
        sel_mbar_addr,
    ) -> None:
        """``_ring_tiles``' order for the long CTAs of a ``ring_choice``
        launch (tile t staged from the ring, then tile t - 1 drained), with
        one drain call site and the drain bounds computed once, so the ring
        adds little code beside the register path."""
        if cutlass.const_expr(self.num_math_wgs != 1 or self.q_stages != 1):
            raise ValueError("lagged ring drains need one math group and one panel")
        (
            num_full_acc_tiles,
            seed_full_k_tiles,
            seed_full_q_cluster,
        ) = self._drain_bounds(
            seq_q, seq_k, q_cluster_begin, num_k_tiles_eff, k_tile_begin
        )
        for step in cutlass.range(num_k_tiles_eff + cutlass.Int32(1), unroll=1):
            if step < num_k_tiles_eff:
                self._stage_ring_tile(
                    ptid, step, k_tile_begin, seq_k, sK, k_pipe, khalf_mbar,
                    ring_base, ring_mbar, tile_base,
                )
            if step > cutlass.Int32(0):
                self._drain_ring_tile(
                    step - cutlass.Int32(1), num_full_acc_tiles, seed_full_k_tiles,
                    seed_full_q_cluster, k_tile_begin, score_start, q_end_eff,
                    q_cluster_begin, seq_q, seq_k, sm_scale_log2e, acc_pipe,
                    tmem_tiled_copy, tTR_tAcc_staged, tTR_rAcc, row_m, mTopkScore,
                    kv_block_stride, tile_base,
                )

    @cute.jit
    def _register_groups(
        self,
        math_wg: cutlass.Constexpr[int],
        ptid,
        k_tile_begin,
        num_k_tiles_eff,
        num_groups,
        k_centers,
        seq_k,
        seq_q,
        q_cluster_begin,
        score_start,
        q_end_eff,
        page_row,
        sWork,
        mKPacked,
        mKScale,
        mPageTable,
        k_page_stride,
        scale_page_stride,
        sK,
        k_pipe,
        khalf_mbar,
        ring_base,
        ring_mbar,
        tile_base,
        sm_scale_log2e,
        acc_pipe,
        tmem_tiled_copy,
        tTR_tAcc_staged,
        tTR_rAcc,
        row_m,
        mTopkScore,
        kv_block_stride,
        sel_row_addr,
        sel_mbar_addr,
    ) -> None:
        """Register-pipelined staging of a task segment's tile groups
        (``_math_wg_once``); ``ring_base`` and ``ring_mbar`` are unused."""
        # Software pipeline over groups: group g + 1's packed loads are
        # issued into the register buffer right after group g is
        # staged, so they are in flight while group g's accumulators
        # drain. Staging order, barriers and stages are unchanged.
        buf = cute.make_rmem_tensor(
            (self._dequant_buf_words(),), cutlass.Uint32
        )
        # Pages of the next group whose packed loads issue, looked
        # up one group ahead of those loads (``_lookahead_pages``).
        pages_next = None
        if cutlass.const_expr(self.page_lookahead):
            pages_next = cute.make_rmem_tensor(
                (FUSED_DEQUANT_MAX_TILES,), cutlass.Int32
            )
        if num_groups > cutlass.Int32(0):
            self._produce_dequant_tiles(
                ptid,
                cutlass.Int32(0),
                k_tile_begin,
                num_k_tiles_eff,
                k_centers,
                seq_k,
                page_row,
                sWork,
                mKPacked,
                mKScale,
                mPageTable,
                k_page_stride,
                scale_page_stride,
                sK,
                k_pipe,
                khalf_mbar,
                buf,
                1,
                tile_base=tile_base,
            )
            if cutlass.const_expr(self.page_lookahead):
                if num_groups > cutlass.Int32(1):
                    self._lookahead_pages(
                        ptid, cutlass.Int32(1), k_tile_begin, seq_k,
                        sWork, mPageTable, pages_next,
                    )
        for group in cutlass.range(num_groups, unroll=1):
            if ptid == cutlass.Int32(0):
                # Group progress for the L2 prefetch warp.
                _store_shared_b32(
                    _shared_address(sWork.iterator)
                    + cutlass.Int32(WORK_GROUP * 4),
                    cutlass.Uint32(group),
                )
            self._produce_dequant_tiles(
                ptid,
                group,
                k_tile_begin,
                num_k_tiles_eff,
                k_centers,
                seq_k,
                page_row,
                sWork,
                mKPacked,
                mKScale,
                mPageTable,
                k_page_stride,
                scale_page_stride,
                sK,
                k_pipe,
                khalf_mbar,
                buf,
                2,
                tile_base=tile_base,
            )
            if group + cutlass.Int32(1) < num_groups:
                self._produce_dequant_tiles(
                    ptid,
                    group + cutlass.Int32(1),
                    k_tile_begin,
                    num_k_tiles_eff,
                    k_centers,
                    seq_k,
                    page_row,
                    sWork,
                    mKPacked,
                    mKScale,
                    mPageTable,
                    k_page_stride,
                    scale_page_stride,
                    sK,
                    k_pipe,
                    khalf_mbar,
                    buf,
                    1,
                    pages_next,
                    tile_base=tile_base,
                )
                if cutlass.const_expr(self.page_lookahead):
                    if group + cutlass.Int32(2) < num_groups:
                        self._lookahead_pages(
                            ptid, group + cutlass.Int32(2), k_tile_begin,
                            seq_k, sWork, mPageTable, pages_next,
                        )
            group_end = (group + cutlass.Int32(1)) * cutlass.Int32(
                FUSED_DEQUANT_MAX_TILES
            )
            if group_end > num_k_tiles_eff:
                group_end = num_k_tiles_eff
            self._math_wg(
                math_wg,
                score_start,
                q_end_eff,
                seq_q,
                seq_k,
                q_cluster_begin,
                num_k_tiles_eff,
                k_tile_begin,
                group
                * cutlass.Int32(FUSED_DEQUANT_MAX_TILES * self.q_stages),
                group_end * cutlass.Int32(self.q_stages),
                sm_scale_log2e,
                acc_pipe,
                tmem_tiled_copy,
                tTR_tAcc_staged,
                tTR_rAcc,
                row_m,
                mTopkScore,
                kv_block_stride,
                sel_row_addr,
                sel_mbar_addr,
                acc_base=tile_base,
            )

    @cute.jit
    def _center_reduce_scatter(
        self,
        center_bit: cutlass.Constexpr[int],
        center_rank: cutlass.Int32,
        scores: cute.Tensor,
    ) -> cute.Tensor:
        reduced = cute.make_rmem_tensor((cute.size(scores) // 2,), self.acc_dtype)
        for i in cutlass.range_constexpr(cute.size(scores) // 2):
            keep = scores[2 * i]
            send = scores[2 * i + 1]
            if (center_rank & cutlass.Int32(center_bit)) != cutlass.Int32(0):
                keep = scores[2 * i + 1]
                send = scores[2 * i]
            other = cute.arch.shuffle_sync_bfly(
                send, center_bit, mask=cutlass.Uint32(0xFFFFFFFF)
            )
            reduced[i] = cute.arch.fmax(keep, other)
        return reduced

    @cute.jit
    def _reduce_transposed_tile(
        self,
        boundary: cutlass.Constexpr[bool],
        score_start: cutlass.Int32,
        q_end: cutlass.Int32,
        q_cluster_begin: cutlass.Int32,
        seq_q: cutlass.Int32,
        seq_k: cutlass.Int32,
        k_tile_idx: cutlass.Int32,
        seed_full_k_tiles: cutlass.Int32,
        seed_full_q_cluster: cutlass.Boolean,
        sm_scale_log2e: cutlass.Float32,
        tTR_rAcc: cute.Tensor,
        headmax: cute.Tensor,
        row_m: cutlass.Int32,
        mTopkScore: cute.Tensor,
        kv_block_stride: cutlass.Int32,
        sel_row_addr: cutlass.Int32 = None,
        sel_mbar_addr: cutlass.Int32 = None,
        drain_half=None,
        headmax_given: cutlass.Constexpr[bool] = False,
    ) -> None:
        center_rank = row_m % cutlass.Int32(self.block_size)
        padded_queries = ((self.q_per_drain + 3) // 4) * 4
        # ``drain_half``: this math group owns queries [4 * half, 4 * half + 4)
        # of the drain (``split_drain_queries``); its four head maxima fill
        # the first four slots and yield one output query per lane.
        query_base = 0
        n_inputs = self.q_per_drain
        n_outputs = padded_queries // 4
        if cutlass.const_expr(drain_half is not None):
            if cutlass.const_expr(not (self.tmem_headmax or headmax_given)):
                raise ValueError("split drains need the SM103 head maximum")
            query_base = 4 * drain_half
            n_inputs = 4
            n_outputs = 1
        scores8 = cute.make_rmem_tensor((padded_queries,), self.acc_dtype)
        for query in cutlass.range_constexpr(n_inputs, padded_queries):
            scores8[query] = -cutlass.Float32.inf
        score = cutlass.Float32(0.0)
        # The runner admits only a finite positive sm_scale, and RN
        # multiplication by a finite positive scale is monotone: scaling the
        # exact SM103 sixteen-head maximum once equals scaling every head.
        if cutlass.const_expr(boundary):
            cta_in_pair = row_m // cutlass.Int32(self.cta_tile_centers)
            original_k_tile_idx = (
                k_tile_idx * cutlass.Int32(self.cta_group_size) + cta_in_pair
            )
            original_tile_end = (
                original_k_tile_idx + cutlass.Int32(1)
            ) * cutlass.Int32(self.cta_tile_centers)
            seed_use_credux = (
                seed_full_q_cluster and original_k_tile_idx < seed_full_k_tiles
            )
            if cutlass.const_expr(self.tmem_headmax or headmax_given):
                for query in cutlass.range_constexpr(n_inputs):
                    scores8[query] = headmax[(0, query_base + query)]
            else:
                # SM100 reduces centers first and, on tiles that cross a row's
                # visible bound, scales before the head maximum; by the same
                # monotonicity this equals the SM103 order.
                center64 = self._center_reduce_scatter(1, center_rank, tTR_rAcc)
                center32 = self._center_reduce_scatter(2, center_rank, center64)
                for query in cutlass.range_constexpr(self.q_per_drain):
                    q_local = q_cluster_begin + cutlass.Int32(query)
                    row_visible_k = visible_centers(
                        seq_q, seq_k, q_local, self.logical_block_size, self.block_size
                    )
                    scale_before_heads = original_tile_end > row_visible_k
                    score = center32[query * 4]
                    if scale_before_heads:
                        score = score * sm_scale_log2e
                    for head_group in cutlass.range_constexpr(1, 4):
                        other = center32[query * 4 + head_group]
                        if scale_before_heads:
                            other = other * sm_scale_log2e
                        score = cute.arch.fmax(score, other)
                    scores8[query] = score
        else:
            # A TMEM lane owns one center and all sixteen heads per query.
            for query in cutlass.range_constexpr(n_inputs):
                if cutlass.const_expr(self.tmem_headmax or headmax_given):
                    score = headmax[(0, query_base + query)]
                else:
                    score = tTR_rAcc[query * self.q_heads]
                    for head in cutlass.range_constexpr(1, self.q_heads):
                        score = cute.arch.fmax(
                            score, tTR_rAcc[query * self.q_heads + head]
                        )
                scores8[query] = score

        if cutlass.const_expr(
            self.tmem_headmax and self.q_per_drain == 1 and drain_half is None
        ):
            # One-query SM103 drains: the block maximum is a two-step
            # butterfly over the four center lanes. Center rank 0 (the only
            # lane that stores) takes max(max(c0, c1), max(c2, c3)), the
            # operands and order of the reduce-scatter below, so the scores
            # are bitwise equal, with one shuffle and no rank selects fewer.
            # Every lane of the warp joins both shuffles.
            block_max = scores8[0]
            block_max = cute.arch.fmax(
                block_max,
                cute.arch.shuffle_sync_bfly(
                    block_max, 1, mask=cutlass.Uint32(0xFFFFFFFF)
                ),
            )
            block_max = cute.arch.fmax(
                block_max,
                cute.arch.shuffle_sync_bfly(
                    block_max, 2, mask=cutlass.Uint32(0xFFFFFFFF)
                ),
            )
            scores2 = cute.make_rmem_tensor((1,), self.acc_dtype)
            scores2[0] = block_max
        else:
            scores4 = self._center_reduce_scatter(1, center_rank, scores8)
            scores2 = self._center_reduce_scatter(2, center_rank, scores4)
        block_id = (
            k_tile_idx * cutlass.Int32(self.blocks_per_n)
            + row_m // cutlass.Int32(self.block_size)
        )
        score_base = cutlass.Int64(
            score_start + q_cluster_begin + center_rank + cutlass.Int32(query_base)
        ) * cutlass.Int64(kv_block_stride) + cutlass.Int64(block_id)
        score_step = cutlass.Int64(4) * cutlass.Int64(kv_block_stride)
        if cutlass.const_expr(boundary):
            for output_idx in cutlass.range_constexpr(n_outputs):
                query_in_panel = center_rank + cutlass.Int32(
                    4 * output_idx + query_base
                )
                q_local = q_cluster_begin + query_in_panel
                row_visible_k = visible_centers(
                    seq_q, seq_k, q_local, self.logical_block_size, self.block_size
                )
                # Twelve- and fourteen-query panels straddle sixteen-query
                # groups, so each output query resolves its own group.
                if cutlass.const_expr(self.q_per_drain in (12, 14)):
                    seed_base = (
                        q_local // cutlass.Int32(self.clamp_group_queries)
                    ) * cutlass.Int32(self.clamp_group_queries)
                    query_seed_full = (
                        seed_base + cutlass.Int32(self.clamp_group_queries) <= seq_q
                    )
                    query_seed_k_tiles = visible_centers(
                        seq_q,
                        seq_k,
                        seed_base,
                        self.logical_block_size,
                        self.block_size,
                    ) // cutlass.Int32(self.cta_tile_centers)
                    seed_use_credux = (
                        query_seed_full and original_k_tile_idx < query_seed_k_tiles
                    )
                # No lane exits either scatter before the entire warp has joined.
                if query_in_panel < cutlass.Int32(self.q_per_drain) and q_local < q_end:
                    if block_id < kv_block_stride:
                        selected_score = cutlass.Float32(self.neg_inf)
                        if block_id * cutlass.Int32(self.block_size) < row_visible_k:
                            score = scores2[output_idx]
                            if seed_use_credux:
                                score = cute.arch.fmax(score, cutlass.Float32(self.neg_inf))
                            if (
                                cutlass.const_expr(self.tmem_headmax or headmax_given)
                                or original_tile_end <= row_visible_k
                            ):
                                score = score * sm_scale_log2e
                            selected_score = score
                            if cutlass.const_expr(self.finite_fp16_scores):
                                selected_score = _finite_fp16(score)
                            if cutlass.const_expr(self.init_blocks > 0):
                                if block_id < cutlass.Int32(self.init_blocks):
                                    selected_score = cutlass.Float32(self.neg_inf)
                            if cutlass.const_expr(self.local_window_centers > 0):
                                if (
                                    block_id * cutlass.Int32(self.block_size)
                                    + cutlass.Int32(self.local_window_centers)
                                    >= row_visible_k
                                ):
                                    selected_score = cutlass.Float32(self.neg_inf)
                        if cutlass.const_expr(self.cluster_select):
                            self._deliver_score(
                                sel_row_addr, sel_mbar_addr, q_local, block_id,
                                selected_score,
                            )
                        else:
                            topk_offset = (
                                score_base + cutlass.Int64(output_idx) * score_step
                            )
                            mTopkScore[topk_offset] = selected_score.to(
                                self.score_dtype
                            )
        else:
            # Full tiles end no later than the first query's visible bound, so
            # only the completeness of the aligned sixteen-query group decides
            # whether the neutral -1e30 max operand is applied.
            for output_idx in cutlass.range_constexpr(n_outputs):
                query_in_panel = center_rank + cutlass.Int32(
                    4 * output_idx + query_base
                )
                q_local = q_cluster_begin + query_in_panel
                if cutlass.const_expr(self.q_per_drain in (12, 14)):
                    seed_base = (
                        q_local // cutlass.Int32(self.clamp_group_queries)
                    ) * cutlass.Int32(self.clamp_group_queries)
                    seed_full_q_cluster = (
                        seed_base + cutlass.Int32(self.clamp_group_queries) <= seq_q
                    )
                if query_in_panel < cutlass.Int32(self.q_per_drain) and q_local < q_end:
                    score = scores2[output_idx]
                    if seed_full_q_cluster:
                        score = cute.arch.fmax(score, cutlass.Float32(self.neg_inf))
                    score = score * sm_scale_log2e
                    if cutlass.const_expr(self.finite_fp16_scores):
                        score = _finite_fp16(score)
                    if cutlass.const_expr(self.init_blocks > 0):
                        if block_id < cutlass.Int32(self.init_blocks):
                            score = cutlass.Float32(self.neg_inf)
                    if cutlass.const_expr(self.cluster_select):
                        self._deliver_score(
                            sel_row_addr, sel_mbar_addr, q_local, block_id, score
                        )
                    else:
                        topk_offset = (
                            score_base + cutlass.Int64(output_idx) * score_step
                        )
                        mTopkScore[topk_offset] = score.to(self.score_dtype)

    @cute.jit
    def _consume_transposed_tile(
        self,
        boundary: cutlass.Constexpr[bool],
        local_acc_idx: cutlass.Int32,
        k_tile_begin: cutlass.Int32,
        score_start: cutlass.Int32,
        q_end: cutlass.Int32,
        q_cluster_begin: cutlass.Int32,
        seq_q: cutlass.Int32,
        seq_k: cutlass.Int32,
        seed_full_k_tiles: cutlass.Int32,
        seed_full_q_cluster: cutlass.Boolean,
        sm_scale_log2e: cutlass.Float32,
        acc_pipe,
        tmem_tiled_copy: cute.TiledCopy,
        tTR_tAcc_staged: cute.Tensor,
        tTR_rAcc: cute.Tensor,
        row_m: cutlass.Int32,
        mTopkScore: cute.Tensor,
        kv_block_stride: cutlass.Int32,
        sel_row_addr: cutlass.Int32 = None,
        sel_mbar_addr: cutlass.Int32 = None,
        drain_half=None,
        acc_base: cutlass.Int32 = None,
    ) -> None:
        # Segmented CTAs: the CTA's accumulator count before this task
        # segment's is ``acc_base``.
        acc_idx = local_acc_idx
        if cutlass.const_expr(self.segmented):
            acc_idx = acc_base + local_acc_idx
        state = pipeline.PipelineState(
            self.acc_stages,
            acc_idx,
            acc_idx % cutlass.Int32(self.acc_stages),
            (acc_idx // cutlass.Int32(self.acc_stages)) & cutlass.Int32(1),
        )
        acc_pipe.consumer_wait(state)
        headmax = cute.make_rmem_tensor(
            (1, self.q_per_drain), self.acc_dtype
        )
        if cutlass.const_expr(self.tmem_headmax):
            # Only the exact FP32 sixteen-head maxima are needed: stream the
            # value half of each SM103 load-reduce through one scratch
            # fragment so the raw accumulators never stay live together.
            discarded_values = cute.make_rmem_tensor(
                tTR_rAcc[(None, 0, 0, 0)].layout, self.acc_dtype
            )
            load_begin = 0
            load_end = self.q_per_drain
            if cutlass.const_expr(drain_half is not None):
                load_begin = 4 * drain_half
                load_end = load_begin + 4
            # Fused-dequant (decode) drains: queries of the panel at or past
            # the task's end are never stored and their slots never meet
            # another query's in the center reduction, so skip their
            # load-reduce (a warp-uniform branch) and hold the neutral -inf.
            panel_queries = (
                q_end
                - q_cluster_begin
                - (local_acc_idx % cutlass.Int32(self.q_stages))
                * cutlass.Int32(self.q_per_drain)
            )
            for query in cutlass.range_constexpr(load_begin, load_end):
                if cutlass.const_expr(self._pipelined_groups()):
                    if cutlass.Int32(query) < panel_queries:
                        cute.copy_atom_call(
                            tmem_tiled_copy,
                            tTR_tAcc_staged[(None, query, 0, 0, state.index)],
                            (discarded_values, headmax[(None, query)]),
                        )
                    else:
                        headmax[(0, query)] = -cutlass.Float32.inf
                else:
                    # Tiled tasks over the E4M3 workspace fill their panels
                    # and their drains bound the schedule; the other decode
                    # schedules keep one unbranched load-reduce per query of
                    # the panel.
                    cute.copy_atom_call(
                        tmem_tiled_copy,
                        tTR_tAcc_staged[(None, query, 0, 0, state.index)],
                        (discarded_values, headmax[(None, query)]),
                    )
        else:
            cute.copy(
                tmem_tiled_copy,
                tTR_tAcc_staged[(None, None, None, None, state.index)],
                tTR_rAcc,
            )
        cute.arch.fence_view_async_tmem_load()
        with cute.arch.elect_one():
            acc_pipe.consumer_release(state)
        query_half = local_acc_idx % cutlass.Int32(self.q_stages)
        k_tile_idx = k_tile_begin + local_acc_idx // cutlass.Int32(self.q_stages)
        drain_q_begin = q_cluster_begin + query_half * cutlass.Int32(self.q_per_drain)
        if cutlass.const_expr(self.q_stages > 2 or self.q_per_drain == 12):
            # The neutral-clamp decision follows the drain's aligned
            # sixteen-query group, which may be partial at the end of the
            # sequence.
            original_q_cluster = (
                drain_q_begin // cutlass.Int32(self.clamp_group_queries)
            ) * cutlass.Int32(self.clamp_group_queries)
            seed_full_q_cluster = (
                original_q_cluster + cutlass.Int32(self.clamp_group_queries) <= seq_q
            )
            seed_first_visible = visible_centers(
                seq_q,
                seq_k,
                original_q_cluster,
                self.logical_block_size,
                self.block_size,
            )
            seed_full_k_tiles = seed_first_visible // cutlass.Int32(
                self.cta_tile_centers
            )
        self._reduce_transposed_tile(
            boundary,
            score_start,
            q_end,
            drain_q_begin,
            seq_q,
            seq_k,
            k_tile_idx,
            seed_full_k_tiles,
            seed_full_q_cluster,
            sm_scale_log2e,
            tTR_rAcc,
            headmax,
            row_m,
            mTopkScore,
            kv_block_stride,
            sel_row_addr,
            sel_mbar_addr,
            drain_half,
        )

    @cute.jit
    def _owned_acc_begin(
        self, math_wg: cutlass.Constexpr[int], acc_begin: cutlass.Int32
    ) -> cutlass.Int32:
        """First accumulator index >= acc_begin that math group ``math_wg`` drains."""
        return acc_begin + (
            cutlass.Int32(math_wg)
            - acc_begin % cutlass.Int32(self.num_math_wgs)
            + cutlass.Int32(self.num_math_wgs)
        ) % cutlass.Int32(self.num_math_wgs)

    @cute.jit
    def _math_wg(
        self,
        math_wg: cutlass.Constexpr[int],
        score_start: cutlass.Int32,
        q_end: cutlass.Int32,
        seq_q: cutlass.Int32,
        seq_k: cutlass.Int32,
        q_cluster_begin: cutlass.Int32,
        num_k_tiles: cutlass.Int32,
        k_tile_begin: cutlass.Int32,
        acc_lo: cutlass.Int32,
        acc_hi: cutlass.Int32,
        sm_scale_log2e: cutlass.Float32,
        acc_pipe,
        tmem_tiled_copy: cute.TiledCopy,
        tTR_tAcc_staged: cute.Tensor,
        tTR_rAcc: cute.Tensor,
        row_m: cutlass.Int32,
        mTopkScore: cute.Tensor,
        kv_block_stride: cutlass.Int32,
        sel_row_addr: cutlass.Int32 = None,
        sel_mbar_addr: cutlass.Int32 = None,
        acc_base: cutlass.Int32 = None,
    ) -> None:
        """Drain the accumulators [acc_lo, acc_hi) of this CTA's task that
        this math group owns (index modulo the group count, or all of them
        with split drains); a segmented CTA's segment follows ``acc_base``
        earlier accumulators."""
        first_visible_k = visible_centers(
            seq_q, seq_k, q_cluster_begin, self.logical_block_size, self.block_size
        )
        if cutlass.const_expr(self.q_per_cluster % self.clamp_group_queries != 0):
            # Tasks that are not a multiple of sixteen queries can begin inside
            # an aligned sixteen-query group. A full tile must also be full for
            # that group's first query, because the full-tile epilogue applies
            # the group's neutral clamp without a per-tile check.
            first_seed_q = (
                q_cluster_begin // cutlass.Int32(self.clamp_group_queries)
            ) * cutlass.Int32(self.clamp_group_queries)
            first_visible_k = visible_centers(
                seq_q, seq_k, first_seed_q, self.logical_block_size, self.block_size
            )
        if cutlass.const_expr(self.local_window_centers > 0):
            first_visible_k = first_visible_k - cutlass.Int32(
                self.local_window_centers
            )
        num_full_k_tiles = (
            first_visible_k // cutlass.Int32(self.n_block_size) - k_tile_begin
        )
        if num_full_k_tiles < cutlass.Int32(0):
            num_full_k_tiles = cutlass.Int32(0)
        if num_full_k_tiles > num_k_tiles:
            num_full_k_tiles = num_k_tiles
        original_q_cluster = (
            q_cluster_begin // cutlass.Int32(self.clamp_group_queries)
        ) * cutlass.Int32(self.clamp_group_queries)
        seed_first_visible = visible_centers(
            seq_q, seq_k, original_q_cluster, self.logical_block_size, self.block_size
        )
        seed_full_k_tiles = seed_first_visible // cutlass.Int32(self.cta_tile_centers)
        seed_full_q_cluster = (
            original_q_cluster + cutlass.Int32(self.clamp_group_queries) <= seq_q
        )

        num_full_acc_tiles = num_full_k_tiles * cutlass.Int32(self.q_stages)
        full_lo = acc_lo
        full_hi = acc_hi
        if full_hi > num_full_acc_tiles:
            full_hi = num_full_acc_tiles
        boundary_lo = acc_lo
        if boundary_lo < num_full_acc_tiles:
            boundary_lo = num_full_acc_tiles
        if cutlass.const_expr(self.split_drain_queries):
            # Both math groups drain every stage, each its half of the queries.
            for local_acc_idx in cutlass.range(full_lo, full_hi, 1, unroll=1):
                self._consume_transposed_tile(
                    False, local_acc_idx, k_tile_begin,
                    score_start, q_end, q_cluster_begin, seq_q, seq_k,
                    seed_full_k_tiles, seed_full_q_cluster,
                    sm_scale_log2e, acc_pipe, tmem_tiled_copy,
                    tTR_tAcc_staged, tTR_rAcc, row_m,
                    mTopkScore, kv_block_stride,
                    sel_row_addr, sel_mbar_addr, math_wg,
                )
            for boundary_acc_idx in cutlass.range(
                boundary_lo, acc_hi, 1, unroll=1
            ):
                self._consume_transposed_tile(
                    True, boundary_acc_idx, k_tile_begin,
                    score_start, q_end, q_cluster_begin, seq_q, seq_k,
                    seed_full_k_tiles, seed_full_q_cluster,
                    sm_scale_log2e, acc_pipe, tmem_tiled_copy,
                    tTR_tAcc_staged, tTR_rAcc, row_m,
                    mTopkScore, kv_block_stride,
                    sel_row_addr, sel_mbar_addr, math_wg,
                )
        else:
            for local_acc_idx in cutlass.range(
                self._owned_acc_begin(math_wg, full_lo),
                full_hi,
                self.num_math_wgs,
                unroll=1,
            ):
                self._consume_transposed_tile(
                    False, local_acc_idx, k_tile_begin,
                    score_start, q_end, q_cluster_begin, seq_q, seq_k,
                    seed_full_k_tiles, seed_full_q_cluster,
                    sm_scale_log2e, acc_pipe, tmem_tiled_copy,
                    tTR_tAcc_staged, tTR_rAcc, row_m,
                    mTopkScore, kv_block_stride,
                    sel_row_addr, sel_mbar_addr, None, acc_base,
                )
            # A wider query task can cross more than one causal frontier tile.
            # Every accumulator retains its usual modulo-consumer ownership.
            for boundary_acc_idx in cutlass.range(
                self._owned_acc_begin(math_wg, boundary_lo),
                acc_hi,
                self.num_math_wgs,
                unroll=1,
            ):
                self._consume_transposed_tile(
                    True, boundary_acc_idx, k_tile_begin,
                    score_start, q_end, q_cluster_begin, seq_q, seq_k,
                    seed_full_k_tiles, seed_full_q_cluster,
                    sm_scale_log2e, acc_pipe, tmem_tiled_copy,
                    tTR_tAcc_staged, tTR_rAcc, row_m,
                    mTopkScore, kv_block_stride,
                    sel_row_addr, sel_mbar_addr, None, acc_base,
                )

    @cute.jit
    def _pad_tail(
        self,
        task_valid: cutlass.Boolean,
        q_cluster_begin: cutlass.Int32,
        score_start: cutlass.Int32,
        q_end: cutlass.Int32,
        k_tile_begin: cutlass.Int32,
        num_split_k_tiles: cutlass.Int32,
        pad_end: cutlass.Int32,
        cta_rank: cutlass.Int32,
        mTopkScore: cute.Tensor,
        kv_block_stride: cutlass.Int32,
        q_row_begin: cutlass.Constexpr[int],
        q_row_end: cutlass.Constexpr[int],
    ) -> None:
        # Boundary epilogues fill all computed tiles. The rest of this CTA's
        # block range [computed end, pad_end) gets the sentinel; the Q and pad
        # warps each take half of the CTA's rows. Cluster-select CTAs write
        # each whole row, sentinel tail included, from the selecting CTA's
        # mailbox instead.
        if cutlass.const_expr(not self.cluster_select):
            if task_valid:
                lane = cute.arch.lane_idx()
                first_tail_block = (
                    k_tile_begin + num_split_k_tiles
                ) * cutlass.Int32(self.blocks_per_n)
                q_cta_begin = q_cluster_begin + cta_rank * cutlass.Int32(self.q_per_cta)
                for q_in_cta in cutlass.range(q_row_begin, q_row_end, 1, unroll=1):
                    q_local = q_cta_begin + q_in_cta
                    if q_local < q_end:
                        row_offset = cutlass.Int64(
                            score_start + q_local
                        ) * cutlass.Int64(kv_block_stride)
                        for block_id in range(
                            first_tail_block + lane,
                            pad_end,
                            cute.arch.WARP_SIZE,
                        ):
                            mTopkScore[row_offset + cutlass.Int64(block_id)] = (
                                cutlass.Float32(self.neg_inf).to(self.score_dtype)
                            )

    @cute.jit
    def _deliver_score(
        self,
        sel_row_addr: cutlass.Int32,
        sel_mbar_addr: cutlass.Int32,
        q_local: cutlass.Int32,
        block_id: cutlass.Int32,
        score: cutlass.Float32,
    ) -> None:
        # Cluster rank r selects the task's query r (tasks start at multiples
        # of the cluster size): push the FP32 score bits into its mailbox slot
        # ``block_id`` (st.async completing on its mailbox mbarrier), or store
        # them locally for this CTA's own row.
        _, cta_rank, _ = cute.arch.block_idx()
        select_rank = q_local % cutlass.Int32(self.cluster_select_ctas)
        slot_address = sel_row_addr + block_id * cutlass.Int32(4)
        bits = _float_bits(score)
        if select_rank == cutlass.Int32(cta_rank):
            _store_shared_b32(slot_address, bits)
        else:
            _store_async_peer_b32(slot_address, bits, sel_mbar_addr, select_rank)

    @cute.jit
    def _select_barrier(self):
        cute.arch.barrier(
            barrier_id=int(NamedBarrierIndexerSm100.Select),
            number_of_threads=self.select_threads,
        )

    @cute.jit
    def _select_exclusive_scan(
        self,
        value: cutlass.Int32,
        sScan: cute.Tensor,
        warp: cutlass.Int32,
        lane: cutlass.Int32,
    ) -> cutlass.Int32:
        """Exclusive prefix of ``value`` over the math threads (one barrier)."""

        inclusive = _warp_scan_inclusive(value, lane, 32)
        if lane == cutlass.Int32(31):
            sScan[warp] = inclusive
        self._select_barrier()
        prior = cutlass.Int32(0)
        if lane < warp:
            prior = sScan[lane]
        return _warp_sum_s32(prior) + inclusive - value

    @cute.jit
    def _cluster_select_row(
        self,
        stid: cutlass.Int32,
        q_local: cutlass.Int32,
        q_start: cutlass.Int32,
        score_start: cutlass.Int32,
        seq_q: cutlass.Int32,
        seq_k: cutlass.Int32,
        mTopkScore: cute.Tensor,
        kv_block_stride: cutlass.Int32,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        sHist: cute.Tensor,
        sBitmap: cute.Tensor,
        sRed: cute.Tensor,
        sScan: cute.Tensor,
        sPub: cute.Tensor,
        sCandKey: cute.Tensor,
        sCandId: cute.Tensor,
        sCandCount: cute.Tensor,
        sRow: cute.Tensor,
        sel_row_addr: cutlass.Int32,
        sel_mbar_addr: cutlass.Int32,
    ) -> None:
        """Exact top-128 of one score row by the CTA's math threads.

        The selection of the register-resident few-row TopK CTA (same keys,
        bound, adaptive integer histogram levels, exact rank of a small
        threshold bin, lowest-id tie cut and ballot-bitmap ordered emit), run
        by ``select_threads`` threads that each hold ``select_keys`` keys:
        integer counts only, deterministic.
        """
        threads = cutlass.const_expr(self.select_threads)
        num_warps = cutlass.const_expr(self.select_threads // 32)
        n_keys = cutlass.const_expr(self.select_keys)
        n_bins = cutlass.const_expr(FEW_ROW_BINS)
        bins_per_thread = cutlass.const_expr(FEW_ROW_BINS // self.select_threads)
        bitmap_words = cutlass.const_expr(self.select_threads * self.select_keys // 32)
        group_lanes = cutlass.const_expr(self.select_threads // 128)
        topk = cutlass.const_expr(128)
        need_max = cutlass.const_expr(127)
        warp = stid // cutlass.Int32(32)
        lane = stid % cutlass.Int32(32)

        # Every level owns a zeroed histogram; the bound barrier publishes it.
        for i in cutlass.range_constexpr(FEW_ROW_LEVELS * FEW_ROW_BINS // threads):
            sHist[stid + cutlass.Int32(i * threads)] = cutlass.Int32(0)
        if stid == cutlass.Int32(0):
            sCandCount[0] = cutlass.Int32(0)

        visible_tokens = seq_k - seq_q + q_local + cutlass.Int32(1)
        if visible_tokens < cutlass.Int32(0):
            visible_tokens = cutlass.Int32(0)
        if visible_tokens > seq_k:
            visible_tokens = seq_k
        visible_blocks = cute.ceil_div(visible_tokens, self.logical_block_size)
        # Blocks [0, frontier) are ranked; the frontier is forced.
        frontier = visible_blocks - cutlass.Int32(1)
        n_elig = frontier
        if n_elig < cutlass.Int32(0):
            n_elig = cutlass.Int32(0)
        need_total = n_elig
        if need_total > cutlass.Int32(need_max):
            need_total = cutlass.Int32(need_max)
        # Ranked rows (more than TopK visible blocks) rank the slots their
        # forced blocks leave (the forced blocks hold the sentinel) and place
        # the winners after the forced init blocks.
        win_base = cutlass.Int32(0)
        if cutlass.const_expr((self.init_blocks > 0 or self.local_blocks > 1)):
            if visible_blocks > cutlass.Int32(topk):
                need_total = cutlass.Int32(topk - self.init_blocks - self.local_blocks)
                win_base = cutlass.Int32(self.init_blocks)
        # TopK rows are global query rows; score rows follow the surface.
        q_global = q_start + q_local
        row_address = mTopkScore.iterator.toint() + cutlass.Int64(
            score_start + q_local
        ) * cutlass.Int64(kv_block_stride) * cutlass.Int64(4)

        # ---- 0. the row mailbox: peers' st.async segments (cluster-scope
        # acquire on the mailbox phase) and this CTA's own tiles (CTA barrier).
        _row_mbar_wait(sel_mbar_addr)
        self._select_barrier()
        # The score surface row: received scores below the visible bound,
        # the exact -1e30 sentinel at and beyond it (stride padding included).
        first_block = stid * cutlass.Int32(4)
        if first_block < kv_block_stride:
            w0, w1, w2, w3 = _load_shared_v4_b32(
                sel_row_addr + first_block * cutlass.Int32(4)
            )
            sentinel = _float_bits(cutlass.Float32(self.neg_inf))
            if first_block >= visible_blocks:
                w0 = sentinel
            if first_block + cutlass.Int32(1) >= visible_blocks:
                w1 = sentinel
            if first_block + cutlass.Int32(2) >= visible_blocks:
                w2 = sentinel
            if first_block + cutlass.Int32(3) >= visible_blocks:
                w3 = sentinel
            _store_global_v4_b32(
                row_address + cutlass.Int64(first_block) * cutlass.Int64(4),
                w0,
                w1,
                w2,
                w3,
            )

        # ---- 1. load the eligible keys (ineligible slots read as key 0).
        rKeys = cute.make_rmem_tensor((n_keys,), cutlass.Uint32)
        for j in cutlass.range_constexpr(n_keys):
            block_id = stid + cutlass.Int32(j * threads)
            key_bits = cutlass.Uint32(0)
            if block_id < n_elig:
                key_bits = sRow[block_id]
            rKeys[j] = key_bits
        thread_max = cutlass.Uint32(0)
        thread_min = cutlass.Uint32(0xFFFFFFFF)
        for j in cutlass.range_constexpr(n_keys):
            block_id = stid + cutlass.Int32(j * threads)
            key = cutlass.Uint32(0)
            if block_id < n_elig:
                bits = rKeys[j]
                # Order map of the TopK selectors: non-negative ->
                # bits | 0x80000000, negative -> -bits; every float maps
                # above 0.
                sign_fill = cutlass.Uint32(0) - (bits >> cutlass.Int32(31))
                key = (bits + sign_fill) ^ (sign_fill | cutlass.Uint32(0x80000000))
                if key < thread_min:
                    thread_min = key
                if key > thread_max:
                    thread_max = key
            rKeys[j] = key

        # ---- 2. bound: min over 128 lane groups of the group maxima.
        group_max = thread_max
        for step in cutlass.range_constexpr(int(group_lanes).bit_length() - 1):
            other = _shfl_bfly_u32(group_max, 1 << step)
            if other > group_max:
                group_max = other
        warp_bound = cute.arch.warp_redux_sync(group_max, "umin")
        warp_max = cute.arch.warp_redux_sync(thread_max, "umax")
        warp_min = cute.arch.warp_redux_sync(thread_min, "umin")
        if lane == cutlass.Int32(0):
            sRed[warp] = cutlass.Uint32(warp_bound)
            sRed[num_warps + warp] = cutlass.Uint32(warp_max)
            sRed[2 * num_warps + warp] = cutlass.Uint32(warp_min)
        self._select_barrier()
        lane_bound = cutlass.Uint32(0xFFFFFFFF)
        lane_max = cutlass.Uint32(0)
        lane_min = cutlass.Uint32(0xFFFFFFFF)
        if lane < cutlass.Int32(num_warps):
            lane_bound = sRed[lane]
            lane_max = sRed[num_warps + lane]
            lane_min = sRed[2 * num_warps + lane]
        bound = cutlass.Uint32(cute.arch.warp_redux_sync(lane_bound, "umin"))
        row_max = cutlass.Uint32(cute.arch.warp_redux_sync(lane_max, "umax"))
        row_min = cutlass.Uint32(cute.arch.warp_redux_sync(lane_min, "umin"))
        # An empty group (bound 0) leaves the plain key minimum.
        lo = bound
        if row_min > lo:
            lo = row_min
        hi = row_max

        # ---- 3. exact threshold by adaptive histogram levels.
        # Keys >= ``sel`` are selected; in tie mode keys == ``sel`` keep
        # only the ``tie_need`` lowest block ids.
        sel = cutlass.Uint32(1)
        done = cutlass.Int32(0)
        tie = cutlass.Int32(0)
        tie_need = cutlass.Int32(0)
        # Keys equal to ``sel`` are taken up to block id ``cut_id``; without
        # a cutoff every key equal to ``sel`` is taken.
        cut_id = cutlass.Int32(0x7FFFFFFF)
        need = need_total
        if n_elig <= need_total:
            done = cutlass.Int32(1)
        if cutlass.const_expr(self.init_blocks + self.local_blocks == topk):
            # Forced blocks fill every slot: a ranked row (no slot to rank,
            # where the threshold search below would find no bin) takes none
            # of its competitors.
            if need_total == cutlass.Int32(0):
                sel = cutlass.Uint32(0xFFFFFFFF)
                cut_id = cutlass.Int32(-1)
                done = cutlass.Int32(1)
        rCounts = cute.make_rmem_tensor((bins_per_thread,), cutlass.Int32)
        for level in cutlass.range_constexpr(FEW_ROW_LEVELS):
            if done == cutlass.Int32(0):
                span = hi - lo
                span_bits = cutlass.Int32(32) - cutlass.Int32(cute.arch.clz(span))
                shift = cutlass.Int32(0)
                if span_bits > cutlass.Int32(10):
                    shift = span_bits - cutlass.Int32(10)
                hist_base = cutlass.const_expr(level * FEW_ROW_BINS)
                for j in cutlass.range_constexpr(n_keys):
                    key = rKeys[j]
                    if key >= lo and key <= hi:
                        bin_idx = cutlass.Int32((key - lo) >> cutlass.Uint32(shift))
                        cute.arch.atomic_add(
                            (sHist.iterator + (hist_base + bin_idx)).llvm_ptr,
                            cutlass.Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
                self._select_barrier()
                # Thread t owns bins in descending order, so the scan counts
                # keys from the top of the range down.
                local = cutlass.Int32(0)
                for i in cutlass.range_constexpr(bins_per_thread):
                    bin_idx = cutlass.Int32(n_bins - 1) - (
                        stid * cutlass.Int32(bins_per_thread) + cutlass.Int32(i)
                    )
                    count = sHist[hist_base + bin_idx]
                    rCounts[i] = count
                    local = local + count
                exclusive = self._select_exclusive_scan(local, sScan, warp, lane)
                if exclusive < need and exclusive + local >= need:
                    running = exclusive
                    for i in cutlass.range_constexpr(bins_per_thread):
                        count = rCounts[i]
                        if running < need and running + count >= need:
                            sPub[0] = cutlass.Int32(n_bins - 1) - (
                                stid * cutlass.Int32(bins_per_thread)
                                + cutlass.Int32(i)
                            )
                            sPub[1] = running
                            sPub[2] = count
                        running = running + count
                self._select_barrier()
                found_bin = sPub[0]
                found_above = sPub[1]
                found_count = sPub[2]
                need_rem = need - found_above
                bin_lo = lo + (cutlass.Uint32(found_bin) << cutlass.Uint32(shift))
                if found_count == need_rem:
                    sel = bin_lo
                    done = cutlass.Int32(1)
                elif found_count <= cutlass.Int32(FEW_ROW_RANK_CAPACITY):
                    # Gather the bin's keys (any order), then every warp
                    # ranks them by (key descending, block id ascending) and
                    # takes the need_rem-th as the exact cutoff: keys above
                    # it, or equal with a block id at or below it, are
                    # selected.
                    width = (cutlass.Uint32(1) << cutlass.Uint32(shift)) - cutlass.Uint32(1)
                    bin_hi = hi
                    if hi - bin_lo > width:
                        bin_hi = bin_lo + width
                    for j in cutlass.range_constexpr(n_keys):
                        key = rKeys[j]
                        if key >= bin_lo and key <= bin_hi:
                            slot = cute.arch.atomic_add(
                                (sCandCount.iterator + 0).llvm_ptr,
                                cutlass.Int32(1),
                                sem="relaxed",
                                scope="cta",
                            )
                            sCandKey[slot] = key
                            sCandId[slot] = stid + cutlass.Int32(j * threads)
                    self._select_barrier()
                    cand_key = cutlass.Uint32(0)
                    cand_id = cutlass.Int32(0x7FFFFFFF)
                    if lane < found_count:
                        cand_key = sCandKey[lane]
                        cand_id = sCandId[lane]
                    rank = cutlass.Int32(0)
                    for c in cutlass.range(found_count, unroll=1):
                        other_key = sCandKey[c]
                        other_id = sCandId[c]
                        if other_key > cand_key or (
                            other_key == cand_key and other_id < cand_id
                        ):
                            rank = rank + cutlass.Int32(1)
                    is_cut = lane < found_count and rank == need_rem - cutlass.Int32(1)
                    cut_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(is_cut))
                    cut_slot = cutlass.Int32(
                        cute.arch.bfind(cut_bits & (cutlass.Uint32(0) - cut_bits))
                    )
                    sel = sCandKey[cut_slot]
                    cut_id = sCandId[cut_slot]
                    done = cutlass.Int32(1)
                elif shift == cutlass.Int32(0):
                    sel = bin_lo
                    tie = cutlass.Int32(1)
                    tie_need = need_rem
                    done = cutlass.Int32(1)
                else:
                    width = (cutlass.Uint32(1) << cutlass.Uint32(shift)) - cutlass.Uint32(1)
                    if hi - bin_lo > width:
                        hi = bin_lo + width
                    lo = bin_lo
                    need = need_rem

        # Exact ties at ``sel``: the tie_need-th lowest tied block id.
        if tie != cutlass.Int32(0):
            for j in cutlass.range_constexpr(n_keys):
                is_tie = rKeys[j] == sel
                tie_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(is_tie))
                if lane == cutlass.Int32(0):
                    sBitmap[warp + cutlass.Int32(j * num_warps)] = tie_bits
            self._select_barrier()
            word_bits = cutlass.Uint32(0)
            if stid < cutlass.Int32(bitmap_words):
                word_bits = sBitmap[stid]
            word_count = cutlass.Int32(cute.arch.popc(word_bits))
            word_before = self._select_exclusive_scan(word_count, sScan, warp, lane)
            if word_before < tie_need and word_before + word_count >= tie_need:
                bit_pos = cutlass.Int32(
                    _find_nth_set_bit(word_bits, tie_need - word_before)
                )
                sPub[3] = stid * cutlass.Int32(32) + bit_pos
            self._select_barrier()
            cut_id = sPub[3]

        # ---- 4. ordered emit of the selection bitmap.
        out_row = mTopkIdx.iterator.toint() + cutlass.Int64(q_global) * cutlass.Int64(
            topk * 4
        )
        if cutlass.const_expr(n_keys <= FEW_ROW_COUNT_EMIT_KEYS):
            # Each warp publishes the winner count of each of its bitmap words
            # (word ``warp + j * num_warps`` holds blocks [32 * word, +32));
            # after one barrier every warp sums, per key slot, the counts of
            # all lower slots and of the lower warps of its own slot, and
            # every selected key writes its own slot: the ascending positions
            # of a scan of the bitmap.
            for j in cutlass.range_constexpr(n_keys):
                key = rKeys[j]
                block_id = stid + cutlass.Int32(j * threads)
                # Without ties ``cut_id`` admits every key equal to ``sel``.
                take = key > sel or (key == sel and block_id <= cut_id)
                sel_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(take))
                if lane == cutlass.Int32(0):
                    sBitmap[warp + cutlass.Int32(j * num_warps)] = cutlass.Uint32(
                        cute.arch.popc(sel_bits)
                    )
            self._select_barrier()
            lanes_below = (cutlass.Uint32(1) << cutlass.Uint32(lane)) - cutlass.Uint32(1)
            slot_base = win_base
            for j in cutlass.range_constexpr(n_keys):
                word_count = cutlass.Int32(0)
                if lane < cutlass.Int32(num_warps):
                    word_count = cutlass.Int32(
                        sBitmap[lane + cutlass.Int32(j * num_warps)]
                    )
                lower_count = cutlass.Int32(0)
                if lane < warp:
                    lower_count = word_count
                slot_total = _warp_sum_s32(word_count)
                slot_lower = _warp_sum_s32(lower_count)
                key = rKeys[j]
                block_id = stid + cutlass.Int32(j * threads)
                take = key > sel or (key == sel and block_id <= cut_id)
                sel_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(take))
                if take:
                    slot = (
                        slot_base
                        + slot_lower
                        + cutlass.Int32(cute.arch.popc(sel_bits & lanes_below))
                    )
                    _store_global_b32(
                        out_row + cutlass.Int64(slot) * cutlass.Int64(4),
                        block_id,
                    )
                slot_base = slot_base + slot_total
        else:
            for j in cutlass.range_constexpr(n_keys):
                key = rKeys[j]
                block_id = stid + cutlass.Int32(j * threads)
                # Without ties ``cut_id`` admits every key equal to ``sel``.
                take = key > sel or (key == sel and block_id <= cut_id)
                sel_bits = cutlass.Uint32(cute.arch.vote_ballot_sync(take))
                if lane == cutlass.Int32(0):
                    sBitmap[warp + cutlass.Int32(j * num_warps)] = sel_bits
            self._select_barrier()
            word_bits = cutlass.Uint32(0)
            if stid < cutlass.Int32(bitmap_words):
                word_bits = sBitmap[stid]
            word_count = cutlass.Int32(cute.arch.popc(word_bits))
            pos = self._select_exclusive_scan(word_count, sScan, warp, lane) + win_base
            # Long rows leave few winners per word: each word's owner writes
            # its set bits in ascending order.
            while word_bits != cutlass.Uint32(0):
                lowest = word_bits & (cutlass.Uint32(0) - word_bits)
                bit_idx = cutlass.Int32(cute.arch.bfind(lowest))
                _store_global_b32(
                    out_row + cutlass.Int64(pos) * cutlass.Int64(4),
                    stid * cutlass.Int32(32) + bit_idx,
                )
                pos = pos + cutlass.Int32(1)
                word_bits = word_bits ^ lowest
        if stid == cutlass.Int32(0):
            slot = need_total + win_base
            if cutlass.const_expr((self.init_blocks > 0 or self.local_blocks > 1)):
                if visible_blocks > cutlass.Int32(topk):
                    for i in cutlass.range_constexpr(self.init_blocks):
                        _store_global_b32(
                            out_row + cutlass.Int64(i) * cutlass.Int64(4), cutlass.Int32(i)
                        )
                    for j in cutlass.range_constexpr(self.local_blocks - 1):
                        _store_global_b32(
                            out_row + cutlass.Int64(slot + cutlass.Int32(j)) * cutlass.Int64(4),
                            frontier + cutlass.Int32(j + 1 - self.local_blocks),
                        )
                    slot = slot + cutlass.Int32(self.local_blocks - 1)
            if frontier >= cutlass.Int32(0):
                _store_global_b32(
                    out_row + cutlass.Int64(slot) * cutlass.Int64(4),
                    frontier,
                )
                slot = slot + cutlass.Int32(1)
            while slot < cutlass.Int32(topk):
                _store_global_b32(
                    out_row + cutlass.Int64(slot) * cutlass.Int64(4),
                    cutlass.Int32(-1),
                )
                slot = slot + cutlass.Int32(1)
            length = visible_blocks
            if length > cutlass.Int32(topk):
                length = cutlass.Int32(topk)
            mTopkLength[q_global] = length

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        q_tma_atom: cute.CopyAtom,
        q_tma_tensor: cute.Tensor,
        k_tma_atom: cute.CopyAtom,
        k_tma_tensor: cute.Tensor,
        cta_layout_vmnk: cute.Layout,
        q_smem_layout: cute.ComposedLayout,
        k_smem_layout: cute.ComposedLayout,
        mTopkScore: cute.Tensor,
        mWork: cute.Tensor,
        sm_scale_log2e: cutlass.Float32,
        kv_block_stride: cutlass.Int32,
        mKPacked: cute.Tensor,
        mKScale: cute.Tensor,
        mPageTable: cute.Tensor,
        k_page_stride: cutlass.Int32,
        scale_page_stride: cutlass.Int32,
        k_centers: cutlass.Int32,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        _, k_split_idx, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if cutlass.const_expr(self.cluster_select):
            # Scoring is per CTA; the launch cluster only joins the select.
            cta_rank = cutlass.Int32(0)
        else:
            cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cta_in_cluster_coord_vmnk = cta_layout_vmnk.get_flat_coord(cta_rank)
        mma_tile_coord_v = cta_rank
        is_leader_cta = cta_rank == 0

        if warp_idx == self.q_load_warp_id:
            cpasync.prefetch_descriptor(q_tma_atom)
        if cutlass.const_expr(not self.fused_dequant):
            if warp_idx == self.k_load_warp_id:
                cpasync.prefetch_descriptor(k_tma_atom)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sWork = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((WORK_WORDS * self.work_entries,)),
            byte_alignment=16,
        )
        work_mbar = storage.work_mbar.ptr
        self._stage_work_entry(mWork, sWork, work_mbar, warp_idx)
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierIndexerSm100.TmemPtr),
            num_threads=self.tmem_user_threads,
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buffer,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.mma_warp_id,
            is_two_cta=False,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar,
        )
        if cutlass.const_expr(self.early_tmem_release):
            # The columns are claimed before the metadata loads and barrier
            # setup, so the dependents (a TopK kernel that allocates no TMEM)
            # are released at entry, still only after this CTA holds them.
            tmem.allocate(self.tmem_alloc_cols)
            if cutlass.const_expr(self.use_pdl):
                if warp_idx == self.mma_warp_id:
                    cute.arch.griddepcontrol_launch_dependents()
        sQ = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=q_smem_layout.outer,
            byte_alignment=128,
            swizzle=q_smem_layout.inner,
        )
        sK = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=k_smem_layout.outer,
            byte_alignment=128,
            swizzle=k_smem_layout.inner,
        )
        ring_base = None
        ring_mbar = None
        if cutlass.const_expr(self.ring_staging):
            sRing = smem.allocate_tensor(
                element_type=cutlass.Uint8,
                layout=cute.make_layout((self.ring_slots * self.ring_slot_bytes,)),
                byte_alignment=128,
            )
            ring_base = _shared_address(sRing.iterator)
            ring_mbar = storage.ring_mbar_ptr.data_ptr()
        sSelHist = None
        sSelBitmap = None
        sSelRed = None
        sSelScan = None
        sSelPub = None
        sSelCandKey = None
        sSelCandId = None
        sSelCandCount = None
        sSelRow = None
        sSelMbar = None
        if cutlass.const_expr(self.cluster_select):
            sSelHist = smem.allocate_tensor(
                element_type=cutlass.Int32,
                layout=cute.make_layout((FEW_ROW_LEVELS * FEW_ROW_BINS,)),
                byte_alignment=128,
            )
            sSelBitmap = smem.allocate_tensor(
                element_type=cutlass.Uint32,
                layout=cute.make_layout(
                    (self.select_threads * self.select_keys // 32,)
                ),
                byte_alignment=128,
            )
            sSelRed = smem.allocate_tensor(
                element_type=cutlass.Uint32,
                layout=cute.make_layout((3 * (self.select_threads // 32),)),
                byte_alignment=16,
            )
            sSelScan = smem.allocate_tensor(
                element_type=cutlass.Int32,
                layout=cute.make_layout((self.select_threads // 32,)),
                byte_alignment=16,
            )
            sSelPub = smem.allocate_tensor(
                element_type=cutlass.Int32,
                layout=cute.make_layout((4,)),
                byte_alignment=16,
            )
            sSelCandKey = smem.allocate_tensor(
                element_type=cutlass.Uint32,
                layout=cute.make_layout((FEW_ROW_RANK_CAPACITY,)),
                byte_alignment=16,
            )
            sSelCandId = smem.allocate_tensor(
                element_type=cutlass.Int32,
                layout=cute.make_layout((FEW_ROW_RANK_CAPACITY,)),
                byte_alignment=16,
            )
            sSelCandCount = smem.allocate_tensor(
                element_type=cutlass.Int32,
                layout=cute.make_layout((4,)),
                byte_alignment=16,
            )
            # Row mailbox: every scoring CTA pushes the selected row's scores
            # here (st.async on the mailbox mbarrier); the CTA's own tiles
            # land with plain shared stores.
            sSelRow = smem.allocate_tensor(
                element_type=cutlass.Uint32,
                layout=cute.make_layout((self.select_max_blocks,)),
                byte_alignment=16,
            )
            sSelMbar = smem.allocate_tensor(
                element_type=cutlass.Int64,
                layout=cute.make_layout((2,)),
                byte_alignment=16,
            )
        if cutlass.const_expr(not self.paged):
            self._prefetch_operands_l2(
                warp_idx,
                kv_block_stride,
                tiled_mma,
                q_tma_atom,
                q_tma_tensor,
                sQ,
                k_tma_atom,
                k_tma_tensor,
                sK,
                cta_layout_vmnk,
                cta_in_cluster_coord_vmnk,
                mma_tile_coord_v,
                mKPacked,
                mKScale,
                k_centers,
            )

        sel_row_addr = cutlass.Int32(0)
        sel_mbar_addr = cutlass.Int32(0)
        if cutlass.const_expr(self.cluster_select):
            # The selecting CTA of query row r is cluster rank r. Its mailbox
            # expects one 128-byte row segment per K tile computed by another
            # CTA of the cluster (every computed tile stores all 32 blocks of
            # every stored query row exactly once). The init is armed and
            # published to the cluster before any operand wait.
            sel_row_addr = _shared_address(sSelRow.iterator)
            sel_mbar_addr = _shared_address(sSelMbar.iterator)
            if warp_idx == cutlass.Int32(0):
                if tidx == cutlass.Int32(0):
                    (
                        task_valid,
                        q_cluster_begin,
                        _,
                        _,
                        q_end,
                        _,
                        _,
                        _,
                        num_split_k_tiles,
                        _,
                        task_tiles,
                        _,
                        _,
                    ) = self._work_fields(sWork, work_mbar, warp_uniform=False)
                    remote_tiles = cutlass.Int32(0)
                    if task_valid and q_cluster_begin + cutlass.Int32(k_split_idx) < q_end:
                        remote_tiles = task_tiles - num_split_k_tiles
                    _row_mbar_init(
                        sel_mbar_addr,
                        remote_tiles * cutlass.Int32(self.blocks_per_n * 4),
                    )
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

        tma_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        mma_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        q_tma_bytes = (
            cute.size_in_bytes(
                self.io_dtype, cute.select(q_smem_layout, mode=[0, 1, 2])
            )
            * self.cta_group_size
        )
        k_tma_bytes = (
            cute.size_in_bytes(
                self.io_dtype, cute.select(k_smem_layout, mode=[0, 1, 2])
            )
            * self.cta_group_size
        )
        q_tma_tx_bytes = q_tma_bytes
        if cutlass.const_expr(not self.separate_q_barriers):
            q_tma_tx_bytes = q_tma_bytes * self.q_stages
        q_pipe = pipeline.PipelineTmaUmma.create(
            num_stages=self.q_barrier_stages,
            producer_group=tma_group,
            consumer_group=mma_group,
            tx_count=q_tma_tx_bytes,
            barrier_storage=storage.q_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )
        if cutlass.const_expr(self.fused_dequant):
            # Every math thread converts part of each tile with ordinary
            # shared stores; one elected lane per math warp arrives on the
            # stage's full barrier (with ``kblock_split``, on the tile's two
            # K-half barriers instead), or every math thread with the
            # per-thread staging.
            k_pipe = pipeline.PipelineAsyncUmma.create(
                num_stages=self.k_stages,
                producer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    self.staging_arrivals,
                ),
                consumer_group=mma_group,
                barrier_storage=storage.k_mbar_ptr.data_ptr(),
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
        else:
            k_pipe = pipeline.PipelineTmaUmma.create(
                num_stages=self.k_stages,
                producer_group=tma_group,
                consumer_group=mma_group,
                tx_count=k_tma_bytes,
                barrier_storage=storage.k_mbar_ptr.data_ptr(),
                cta_layout_vmnk=cta_layout_vmnk,
                defer_sync=True,
            )
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            num_stages=self.acc_stages,
            producer_group=mma_group,
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                self.cta_group_size
                * len(self.math_wg0_warp_ids)
                * (2 if self.split_drain_queries else 1),
            ),
            barrier_storage=storage.acc_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )
        khalf_mbar = None
        if cutlass.const_expr(self.kblock_split):
            # One barrier per K half of each tile of a fused-dequant group
            # (one phase per group): every math warp arrives once (elected
            # lane) after all of its threads staged their share of the half,
            # or every math thread with the per-thread staging.
            khalf_mbar = storage.khalf_mbar_ptr.data_ptr()
            if tidx == cutlass.Int32(0):
                for i in cutlass.range_constexpr(self.khalf_barriers):
                    cute.arch.mbarrier_init(
                        khalf_mbar + cutlass.Int32(i),
                        self.staging_arrivals,
                    )
                if cutlass.const_expr(self.ring_staging):
                    # The ring barriers (below) share this init fence.
                    self._init_ring_barriers(ring_mbar)
                cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.ring_staging and not self.kblock_split):
            if tidx == cutlass.Int32(0):
                self._init_ring_barriers(ring_mbar)
                cute.arch.mbarrier_init_fence()
        pipeline_init_arrive(cluster_shape_mn=cta_layout_vmnk, is_relaxed=True)

        mQ = q_tma_tensor
        mK = k_tma_tensor
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        q_mcast_mask = cpasync.create_tma_multicast_mask(
            cta_layout_vmnk, cta_in_cluster_coord_vmnk, mcast_mode=1
        )
        k_mcast_mask = cpasync.create_tma_multicast_mask(
            cta_layout_vmnk, cta_in_cluster_coord_vmnk, mcast_mode=2
        )

        tCrQ = tiled_mma.make_fragment_B(sQ)
        tCrK = tiled_mma.make_fragment_A(sK)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler_mnk[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))

        pipeline_init_wait(cluster_shape_mn=cta_layout_vmnk)

        if cutlass.const_expr(not self.early_tmem_release):
            # TMEM holds no operand data: allocate it while the stream
            # predecessor may still run, off the post-wait critical path.
            tmem.allocate(self.tmem_alloc_cols)
            if cutlass.const_expr(self.use_pdl):
                # Dependents may launch only once this CTA holds its TMEM
                # columns, signalled by the allocator warp after tcgen05.alloc:
                # a dependent CTA can then never take the columns first and
                # wait on this grid while this CTA blocks in its allocation.
                if warp_idx == self.mma_warp_id:
                    cute.arch.griddepcontrol_launch_dependents()

        # A PDL launch may overlap its stream predecessor. Every role finishes
        # its register reconfiguration and TMEM retrieval and reads its work
        # fields (plan-owned) first, then waits for that grid before its
        # first Q/K read or score write, so the operand loads issue as soon
        # as the wait returns.
        if warp_idx == self.q_load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            if cutlass.const_expr(self.segmented):
                self._q_role_segmented(
                    sWork, work_mbar, tiled_mma, q_tma_atom, q_tma_tensor, mQ, sQ,
                    cta_layout_vmnk, cta_in_cluster_coord_vmnk, mma_tile_coord_v,
                    q_mcast_mask, q_pipe, mTopkScore, kv_block_stride,
                )
            else:
                (
                    task_valid,
                    q_cluster_begin,
                    q_start,
                    score_start,
                    q_end,
                    _,
                    _,
                    k_tile_begin,
                    num_split_k_tiles,
                    pad_end,
                    _,
                    _,
                    _,
                ) = self._work_fields(sWork, work_mbar)
                if cutlass.const_expr(self.paged):
                    self._prefetch_paged_q_l2(
                        task_valid,
                        q_start,
                        q_cluster_begin,
                        num_split_k_tiles,
                        tiled_mma,
                        q_tma_atom,
                        q_tma_tensor,
                        sQ,
                        cta_layout_vmnk,
                        cta_in_cluster_coord_vmnk,
                        mma_tile_coord_v,
                    )
                self._pdl_wait(task_valid, kv_block_stride)
                self._q_producer_once(
                    task_valid,
                    q_cluster_begin,
                    q_start,
                    score_start,
                    q_end,
                    num_split_k_tiles,
                    k_tile_begin,
                    pad_end,
                    tiled_mma,
                    q_tma_atom,
                    mQ,
                    sQ,
                    cta_layout_vmnk,
                    cta_in_cluster_coord_vmnk,
                    mma_tile_coord_v,
                    q_mcast_mask,
                    q_pipe,
                    mTopkScore,
                    kv_block_stride,
                )
        elif warp_idx == self.k_load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            if cutlass.const_expr(self.segmented):
                self._k_role_segmented(
                    sWork, work_mbar, mKPacked, mKScale, mPageTable, k_page_stride,
                    scale_page_stride, ring_base, ring_mbar, k_pipe, kv_block_stride,
                )
            else:
                (
                    task_valid,
                    _,
                    _,
                    _,
                    _,
                    _,
                    seq_k,
                    k_tile_begin,
                    num_split_k_tiles,
                    _,
                    _,
                    k_base,
                    page_row,
                ) = self._work_fields(sWork, work_mbar)
                if cutlass.const_expr(self.paged and self.fused_dequant):
                    self._prefetch_paged_k_l2(
                        task_valid,
                        num_split_k_tiles,
                        sWork,
                        mKPacked,
                        mKScale,
                        k_page_stride,
                        scale_page_stride,
                    )
                use_register = None
                if cutlass.const_expr(self.ring_choice):
                    # Chosen before the wait, off the post-wait path.
                    use_register = self._register_chosen(
                        sWork, task_valid, num_split_k_tiles
                    )
                self._pdl_wait(task_valid, kv_block_stride)
                ring_args = (
                    task_valid,
                    k_tile_begin,
                    num_split_k_tiles,
                    seq_k,
                    page_row,
                    sWork,
                    mKPacked,
                    mKScale,
                    mPageTable,
                    k_page_stride,
                    scale_page_stride,
                    ring_base,
                    ring_mbar,
                )
                prefetch_args = (
                    task_valid,
                    k_tile_begin,
                    num_split_k_tiles,
                    seq_k,
                    page_row,
                    sWork,
                    mKPacked,
                    mKScale,
                    mPageTable,
                    k_page_stride,
                    scale_page_stride,
                )
                if cutlass.const_expr(self.ring_choice):
                    # The CTA's choice (``_register_chosen``): the L2 prefetch
                    # of the register-pipelined staging, or the ring copies.
                    if use_register:
                        self._prefetch_paged_groups(*prefetch_args)
                    else:
                        self._ring_produce(*ring_args)
                elif cutlass.const_expr(self.ring_staging):
                    self._ring_produce(*ring_args)
                if cutlass.const_expr(self.fused_dequant):
                    if cutlass.const_expr(self.paged and not self.ring_staging):
                        self._prefetch_paged_groups(*prefetch_args)
                    # The math threads stage K; this warp only drains the stage
                    # releases of the tiles they publish before the CTA exits.
                    k_tail_state = pipeline.make_pipeline_state(
                        pipeline.PipelineUserType.Producer,
                        self.k_stages,
                    )
                    if task_valid and num_split_k_tiles > cutlass.Int32(0):
                        for _ in cutlass.range(num_split_k_tiles, unroll=1):
                            k_tail_state.advance()
                    k_pipe.producer_tail(k_tail_state)
                else:
                    self._k_producer_once(
                        task_valid,
                        k_base,
                        k_tile_begin,
                        num_split_k_tiles,
                        tiled_mma,
                        k_tma_atom,
                        mK,
                        sK,
                        cta_layout_vmnk,
                        cta_in_cluster_coord_vmnk,
                        mma_tile_coord_v,
                        k_mcast_mask,
                        k_pipe,
                    )
        elif warp_idx == self.empty_warp_ids[0]:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            if cutlass.const_expr(self.segmented):
                self._pad_role_segmented(
                    sWork, work_mbar, cta_rank, mTopkScore, kv_block_stride
                )
            else:
                (
                    task_valid,
                    q_cluster_begin,
                    _,
                    score_start,
                    q_end,
                    _,
                    _,
                    k_tile_begin,
                    num_split_k_tiles,
                    pad_end,
                    _,
                    _,
                    _,
                ) = self._work_fields(sWork, work_mbar)
                self._pdl_wait(task_valid, kv_block_stride)
                self._pad_tail(
                    task_valid,
                    q_cluster_begin,
                    score_start,
                    q_end,
                    k_tile_begin,
                    num_split_k_tiles,
                    pad_end,
                    cta_rank,
                    mTopkScore,
                    kv_block_stride,
                    (self.q_per_cta + 1) // 2,
                    self.q_per_cta,
                )
        else:
            # Only TMEM users (math and MMA warps) join this retrieve barrier.
            # Q/K and pad warps start their SMEM/GMEM work during allocation.
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tmem.relinquish_alloc_permit()
            tCtAcc_staged = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            if cutlass.const_expr(self.tmem_headmax):
                tmem_atom = cute.make_copy_atom(
                    tcgen05.copy.LdRed32x32bOp(
                        tcgen05.Repetition.x16,
                        tcgen05.Pack.NONE,
                        tcgen05.TmemLoadRedOp.MAX,
                        False,
                    ),
                    self.acc_dtype,
                )
            else:
                tmem_atom = cute.make_copy_atom(
                    tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), self.acc_dtype
                )
            tmem_tiled_copy = tcgen05.make_tmem_copy(
                tmem_atom, tCtAcc_staged[(None, None, None, 0)]
            )
            math_tid = tidx % cutlass.Int32(self.math_threads)
            tmem_thr_copy = tmem_tiled_copy.get_slice(math_tid)
            tTR_tAcc_staged = tmem_thr_copy.partition_S(tCtAcc_staged)
            tCcC = thr_mma.partition_C(
                cute.make_identity_tensor(self.mma_tiler_mnk[:2])
            )
            tTR_cC = tmem_thr_copy.partition_D(tCcC)
            tTR_rAcc = cute.make_rmem_tensor(tTR_cC.shape, self.acc_dtype)
            row_m = tTR_cC[0][0]

            # Keep literal WG ranks so CuTe specializes each math consumer path.
            if warp_idx <= self.math_wg0_warp_ids[-1]:
                self._math_role(
                    0, sWork, work_mbar, sm_scale_log2e, acc_pipe, tmem_tiled_copy,
                    tTR_tAcc_staged, tTR_rAcc, row_m, mTopkScore, kv_block_stride,
                    sel_row_addr, sel_mbar_addr, tidx, k_centers, mKPacked,
                    mKScale, mPageTable, k_page_stride, scale_page_stride, sK,
                    k_pipe, khalf_mbar, ring_base, ring_mbar,
                )
            elif warp_idx <= self.math_wg1_warp_ids[-1]:
                self._math_role(
                    1, sWork, work_mbar, sm_scale_log2e, acc_pipe, tmem_tiled_copy,
                    tTR_tAcc_staged, tTR_rAcc, row_m, mTopkScore, kv_block_stride,
                    sel_row_addr, sel_mbar_addr, tidx, k_centers, mKPacked,
                    mKScale, mPageTable, k_page_stride, scale_page_stride, sK,
                    k_pipe, khalf_mbar, ring_base, ring_mbar,
                )
            elif warp_idx <= self.math_wg2_warp_ids[-1]:
                self._math_role(
                    2, sWork, work_mbar, sm_scale_log2e, acc_pipe, tmem_tiled_copy,
                    tTR_tAcc_staged, tTR_rAcc, row_m, mTopkScore, kv_block_stride,
                    sel_row_addr, sel_mbar_addr, tidx, k_centers, mKPacked,
                    mKScale, mPageTable, k_page_stride, scale_page_stride, sK,
                    k_pipe, khalf_mbar, ring_base, ring_mbar,
                )
            elif warp_idx == self.mma_warp_id:
                cute.arch.setmaxregister_decrease(self.num_regs_other)
                if cutlass.const_expr(self.segmented):
                    self._mma_role_segmented(
                        sWork, work_mbar, q_pipe, k_pipe, acc_pipe, tiled_mma, tCrQ,
                        tCrK, tCtAcc_staged, is_leader_cta, khalf_mbar, kv_block_stride,
                    )
                else:
                    (
                        task_valid,
                        q_cluster_begin,
                        _,
                        _,
                        q_end,
                        _,
                        _,
                        _,
                        num_split_k_tiles,
                        _,
                        _,
                        _,
                        _,
                    ) = self._work_fields(sWork, work_mbar)
                    active_panels = cutlass.Int32(0)
                    if task_valid:
                        active_panels = (
                            q_end - q_cluster_begin + cutlass.Int32(self.q_per_drain - 1)
                        ) // cutlass.Int32(self.q_per_drain)
                    self._pdl_wait(task_valid, kv_block_stride)
                    self._mma_producer_once(
                        task_valid,
                        num_split_k_tiles,
                        q_pipe,
                        k_pipe,
                        acc_pipe,
                        tiled_mma,
                        tCrQ,
                        tCrK,
                        tCtAcc_staged,
                        is_leader_cta,
                        active_panels,
                        khalf_mbar,
                    )

        if cutlass.const_expr(self.cluster_select):
            # Every role has waited for the staged work entry, so the select
            # fields are read without another wait, ahead of the barrier.
            (
                task_valid,
                q_cluster_begin,
                q_start,
                score_start,
                q_end,
                seq_q,
                seq_k,
                _,
                _,
                _,
                _,
                _,
                _,
            ) = self._work_fields(sWork, work_mbar, wait=False)
            # The selection never reads TMEM: release it first (the CTA-wide
            # barrier orders every math group's TMEM loads before the free),
            # so no barrier or deallocation trails the selection.
            pipeline.sync(barrier_id=int(NamedBarrierIndexerSm100.Final))
            tmem.free(tmem.retrieve_ptr(self.acc_dtype))
            # Each selecting CTA waits only for its own row mailbox; no
            # cluster-wide barrier and no global round trip of the scores.
            if warp_idx < cutlass.Int32(self.select_threads // 32):
                q_local = q_cluster_begin + cutlass.Int32(k_split_idx)
                if task_valid and q_local < q_end:
                    self._cluster_select_row(
                        tidx,
                        q_local,
                        q_start,
                        score_start,
                        seq_q,
                        seq_k,
                        mTopkScore,
                        kv_block_stride,
                        mTopkIdx,
                        mTopkLength,
                        sSelHist,
                        sSelBitmap,
                        sSelRed,
                        sSelScan,
                        sSelPub,
                        sSelCandKey,
                        sSelCandId,
                        sSelCandCount,
                        sSelRow,
                        sel_row_addr,
                        sel_mbar_addr,
                    )
        else:
            # The MMA warp's producer_tail waits only for the last accumulator
            # stage, so this CTA-wide barrier is what orders every math
            # group's TMEM loads before the allocator warp frees the columns.
            pipeline.sync(barrier_id=int(NamedBarrierIndexerSm100.Final))
            tmem.free(tmem.retrieve_ptr(self.acc_dtype))


class _PersistentQ16Sm103(_InferenceIndexerGemmSm100Impl):
    """Persistent SM103 schedule over sixteen-query (N=256) panels.

    This class holds the shared persistent work decomposition and the one-CTA
    kernel. The dispatcher launches only the paired and single-panel
    subclasses; the one-CTA four-panel configuration set up here is never
    launched on its own. A task is ``q_stages`` panels of one request that
    share every K tile, and the two FP32 accumulator stages fill all 512 TMEM
    columns, so one math group drains a panel while the MMA writes the next.
    One CTA per SM owns a balanced contiguous range of the (query task, K
    tile) sequence of the plan's task table (requests in order, each
    request's tasks by query). Every K tile writes its own dense score
    blocks, so a range that splits a task needs no cross-CTA combination. A
    CTA reloads Q only when its range enters the next task, and each panel
    slot is released after its final MMA so the reload overlaps the remaining
    panels of that K tile.
    """

    def __init__(self, **common):
        super().__init__(q_stages=4, full_q_reuse=True, **common)
        # 128 KiB of Q panels plus four 16 KiB K stages.
        self.k_stages = 4
        self.task_queries = self.q_per_cluster
        self.persistent_ctas = self.target_clusters

    @cute.jit
    def _stage_persist_range(
        self,
        mPersistWork: cute.Tensor,
        sRange: cute.Tensor,
        range_mbar,
        tidx: cutlass.Int32,
    ) -> None:
        """Copy this CTA's (or CTA pair's) work range into shared memory.

        One bulk copy at kernel entry completing on ``range_mbar``; roles
        wait for it in ``_persist_fields`` right before use.
        """
        if tidx == cutlass.Int32(0):
            bidx, _, _ = cute.arch.block_idx()
            cute.arch.mbarrier_init(range_mbar, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.mbarrier_arrive_and_expect_tx(range_mbar, PERSIST_WORDS * 4)
            _bulk_load_row(
                _shared_address(sRange.iterator),
                mPersistWork.iterator.toint()
                + cutlass.Int64(
                    cutlass.Int32(bidx) // cutlass.Int32(self.cta_group_size)
                )
                * cutlass.Int64(PERSIST_WORDS * 4),
                cutlass.Int32(PERSIST_WORDS * 4),
                _shared_address(range_mbar),
            )

    @cute.jit
    def _persist_fields(
        self, sRange: cute.Tensor, range_mbar
    ) -> tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32]:
        """``(w_begin, w_end, first task)`` of this CTA (both CTAs of a pair)."""
        cute.arch.mbarrier_wait(range_mbar, cutlass.Int32(0))
        return (
            sRange[PERSIST_W_BEGIN],
            sRange[PERSIST_W_END],
            sRange[PERSIST_FIRST_TASK],
        )

    @cute.jit
    def _task_span(
        self, mTasks: cute.Tensor, task: cutlass.Int32
    ) -> tuple[cutlass.Int32, cutlass.Int32]:
        """``(first work index, K tiles)`` of ``task``."""
        row = task * cutlass.Int32(TASK_WORDS)
        return mTasks[row + TASK_TILE_PREFIX], mTasks[row + TASK_TILES]

    @cute.jit
    def _q_producer_persistent(
        self,
        w_begin: cutlass.Int32,
        w_end: cutlass.Int32,
        first_task: cutlass.Int32,
        mTasks: cute.Tensor,
        tiled_mma: cute.TiledMma,
        tma_atom_q: cute.CopyAtom,
        mQ: cute.Tensor,
        sQ: cute.Tensor,
        cta_layout_vmnk: cute.Layout,
        cta_in_cluster_coord_vmnk: cute.Coord,
        mma_tile_coord_v: cutlass.Int32,
        q_mcast_mask: cutlass.Int16,
        q_pipe,
    ) -> None:
        producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer,
            self.q_barrier_stages,
        )
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        if w_begin < w_end:
            task = first_task
            w = w_begin
            while w < w_end:
                row = task * cutlass.Int32(TASK_WORDS)
                task_base, task_tiles = self._task_span(mTasks, task)
                q_row_base = (
                    mTasks[row + TASK_Q_START] + mTasks[row + TASK_Q_BEGIN]
                ) * cutlass.Int32(self.q_heads)
                mQ_task = cute.domain_offset((q_row_base, 0), mQ)
                gQ = cute.local_tile(
                    mQ_task,
                    cute.slice_(self.mma_tiler_mnk, (0, None, None)),
                    (None, None),
                )
                tCgQ = thr_mma.partition_B(gQ)
                tQsQ, tQgQ = cpasync.tma_partition(
                    tma_atom_q,
                    cta_in_cluster_coord_vmnk[1],
                    cute.make_layout(cute.size(cta_layout_vmnk, mode=[1])),
                    cute.group_modes(sQ, 0, 3),
                    cute.group_modes(tCgQ, 0, 3),
                )
                # Each panel slot is reacquired once the previous task's
                # final MMA on that panel completes.
                for q_panel in cutlass.range_constexpr(self.q_stages):
                    q_pipe.producer_acquire(producer_state)
                    cute.copy(
                        tma_atom_q,
                        tQgQ[(None, q_panel, 0)],
                        tQsQ[(None, producer_state.index)],
                        tma_bar_ptr=q_pipe.producer_get_barrier(producer_state),
                        mcast_mask=q_mcast_mask,
                    )
                    producer_state.advance()
                seg_end = task_base + task_tiles
                if seg_end > w_end:
                    seg_end = w_end
                w = seg_end
                task = task + cutlass.Int32(1)
        q_pipe.producer_tail(producer_state)

    @cute.jit
    def _k_producer_persistent(
        self,
        w_begin: cutlass.Int32,
        w_end: cutlass.Int32,
        first_task: cutlass.Int32,
        mTasks: cute.Tensor,
        tiled_mma: cute.TiledMma,
        tma_atom_k: cute.CopyAtom,
        mK: cute.Tensor,
        sK: cute.Tensor,
        cta_layout_vmnk: cute.Layout,
        cta_in_cluster_coord_vmnk: cute.Coord,
        mma_tile_coord_v: cutlass.Int32,
        k_mcast_mask: cutlass.Int16,
        k_pipe,
    ) -> None:
        producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer,
            self.k_stages,
        )
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        if w_begin < w_end:
            task = first_task
            w = w_begin
            while w < w_end:
                task_base, task_tiles = self._task_span(mTasks, task)
                # The request's centers start at its workspace slot.
                k_base = mTasks[task * cutlass.Int32(TASK_WORDS) + TASK_K_BASE]
                mK_task = cute.domain_offset((k_base, 0), mK)
                gK = cute.local_tile(
                    mK_task,
                    cute.slice_(self.mma_tiler_mnk, (None, 0, None)),
                    (None, None),
                )
                tCgK = thr_mma.partition_A(gK)
                tKsK, tKgK = cpasync.tma_partition(
                    tma_atom_k,
                    cta_in_cluster_coord_vmnk[2],
                    cute.make_layout(cute.size(cta_layout_vmnk, mode=[2])),
                    cute.group_modes(sK, 0, 3),
                    cute.group_modes(tCgK, 0, 3),
                )
                seg_end = task_base + task_tiles
                if seg_end > w_end:
                    seg_end = w_end
                k_tile_begin = w - task_base
                for k_tile_idx in cutlass.range(seg_end - w, unroll=1):
                    k_pipe.producer_acquire(producer_state)
                    cute.copy(
                        tma_atom_k,
                        tKgK[(None, k_tile_begin + k_tile_idx, 0)],
                        tKsK[(None, producer_state.index)],
                        tma_bar_ptr=k_pipe.producer_get_barrier(producer_state),
                        mcast_mask=k_mcast_mask,
                    )
                    producer_state.advance()
                w = seg_end
                task = task + cutlass.Int32(1)
        k_pipe.producer_tail(producer_state)

    @cute.jit
    def _mma_persistent(
        self,
        w_begin: cutlass.Int32,
        w_end: cutlass.Int32,
        first_task: cutlass.Int32,
        mTasks: cute.Tensor,
        q_pipe,
        k_pipe,
        acc_pipe,
        tiled_mma: cute.TiledMma,
        tCrQ: cute.Tensor,
        tCrK: cute.Tensor,
        tCtAcc_staged: cute.Tensor,
    ) -> None:
        k_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer,
            self.k_stages,
        )
        acc_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer,
            self.acc_stages,
        )
        num_k_blocks = cute.size(tCrQ, mode=[2])
        if w_begin < w_end:
            task = first_task
            w = w_begin
            segment = cutlass.Int32(0)
            while w < w_end:
                task_base, task_tiles = self._task_span(mTasks, task)
                seg_end = task_base + task_tiles
                if seg_end > w_end:
                    seg_end = w_end
                num_k_tiles = seg_end - w
                last_k_tile = num_k_tiles - cutlass.Int32(1)
                q_phase = segment & cutlass.Int32(1)
                for k_tile_idx in cutlass.range(num_k_tiles, unroll=1):
                    k_pipe.consumer_wait(k_consumer_state)
                    for q_panel in cutlass.range_constexpr(self.q_stages):
                        if cutlass.const_expr(self.q_barrier_stages == self.q_stages):
                            # Every segment refills all panel slots in order.
                            q_slot = cutlass.Int32(q_panel)
                            q_consumer_state = pipeline.PipelineState(
                                self.q_stages,
                                segment * cutlass.Int32(self.q_stages)
                                + cutlass.Int32(q_panel),
                                q_slot,
                                q_phase,
                            )
                        else:
                            # Fewer panels than slots: consecutive segments
                            # rotate through the slots, so the next task's
                            # panels load while this task's tiles finish.
                            q_count = segment * cutlass.Int32(
                                self.q_stages
                            ) + cutlass.Int32(q_panel)
                            q_slot = q_count % cutlass.Int32(self.q_barrier_stages)
                            q_consumer_state = pipeline.PipelineState(
                                self.q_barrier_stages,
                                q_count,
                                q_slot,
                                (q_count // cutlass.Int32(self.q_barrier_stages))
                                & cutlass.Int32(1),
                            )
                        if k_tile_idx == cutlass.Int32(0):
                            q_pipe.consumer_wait(q_consumer_state)
                        acc_pipe.producer_acquire(acc_producer_state)
                        tCtAcc = tCtAcc_staged[
                            (None, None, None, acc_producer_state.index)
                        ]
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                        for k_block_idx in cutlass.range_constexpr(num_k_blocks):
                            if cutlass.const_expr(
                                self.q_barrier_stages == self.q_stages
                            ):
                                tCrQ_panel = tCrQ[(None, None, k_block_idx, q_panel)]
                            else:
                                tCrQ_panel = tCrQ[(None, None, k_block_idx, q_slot)]
                            cute.gemm(
                                tiled_mma,
                                tCtAcc,
                                tCrK[(None, None, k_block_idx, k_consumer_state.index)],
                                tCrQ_panel,
                                tCtAcc,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        acc_pipe.producer_commit(acc_producer_state)
                        acc_producer_state.advance()
                        if k_tile_idx == last_k_tile:
                            # The commit completes after this panel's final
                            # MMA, freeing its slot for the next task.
                            q_pipe.consumer_release(q_consumer_state)
                    k_pipe.consumer_release(k_consumer_state)
                    k_consumer_state.advance()
                w = seg_end
                task = task + cutlass.Int32(1)
                segment = segment + cutlass.Int32(1)
        acc_pipe.producer_tail(acc_producer_state)

    @cute.jit
    def _consume_tile_persistent(
        self,
        boundary: cutlass.Constexpr[bool],
        acc_base: cutlass.Int32,
        local_acc_idx: cutlass.Int32,
        k_tile_begin: cutlass.Int32,
        score_start: cutlass.Int32,
        q_end: cutlass.Int32,
        q_cluster_begin: cutlass.Int32,
        seq_q: cutlass.Int32,
        seq_k: cutlass.Int32,
        sm_scale_log2e: cutlass.Float32,
        acc_pipe,
        tmem_tiled_copy: cute.TiledCopy,
        tTR_tAcc_staged: cute.Tensor,
        tTR_rAcc: cute.Tensor,
        row_m: cutlass.Int32,
        mTopkScore: cute.Tensor,
        kv_block_stride: cutlass.Int32,
    ) -> None:
        # The accumulator ring continues across this CTA's task segments.
        acc_idx = acc_base + local_acc_idx
        state = pipeline.PipelineState(
            self.acc_stages,
            acc_idx,
            acc_idx % cutlass.Int32(self.acc_stages),
            (acc_idx // cutlass.Int32(self.acc_stages)) & cutlass.Int32(1),
        )
        acc_pipe.consumer_wait(state)
        headmax = cute.make_rmem_tensor((1, self.q_per_drain), self.acc_dtype)
        # Stream the value half of each exact SM103 load-reduce through one
        # scratch fragment and retain only the FP32 sixteen-head maximum.
        discarded_values = cute.make_rmem_tensor(
            tTR_rAcc[(None, 0, 0, 0)].layout, self.acc_dtype
        )
        for query in cutlass.range_constexpr(self.q_per_drain):
            cute.copy_atom_call(
                tmem_tiled_copy,
                tTR_tAcc_staged[(None, query, 0, 0, state.index)],
                (discarded_values, headmax[(None, query)]),
            )
        cute.arch.fence_view_async_tmem_load()
        with cute.arch.elect_one():
            acc_pipe.consumer_release(state)
        query_panel = local_acc_idx % cutlass.Int32(self.q_stages)
        k_tile_idx = k_tile_begin + local_acc_idx // cutlass.Int32(self.q_stages)
        drain_q_begin = q_cluster_begin + query_panel * cutlass.Int32(self.q_per_drain)
        # The neutral-clamp decision follows the drain's aligned sixteen-query
        # group, which may be partial at the end of the sequence.
        original_q_cluster = (
            drain_q_begin // cutlass.Int32(self.clamp_group_queries)
        ) * cutlass.Int32(self.clamp_group_queries)
        seed_full_q_cluster = (
            original_q_cluster + cutlass.Int32(self.clamp_group_queries) <= seq_q
        )
        seed_first_visible = visible_centers(
            seq_q, seq_k, original_q_cluster, self.logical_block_size, self.block_size
        )
        seed_full_k_tiles = seed_first_visible // cutlass.Int32(self.cta_tile_centers)
        self._reduce_transposed_tile(
            boundary,
            score_start,
            q_end,
            drain_q_begin,
            seq_q,
            seq_k,
            k_tile_idx,
            seed_full_k_tiles,
            seed_full_q_cluster,
            sm_scale_log2e,
            tTR_rAcc,
            headmax,
            row_m,
            mTopkScore,
            kv_block_stride,
        )

    @cute.jit
    def _math_segment(
        self,
        math_wg: cutlass.Constexpr[int],
        acc_base: cutlass.Int32,
        score_start: cutlass.Int32,
        q_end: cutlass.Int32,
        seq_q: cutlass.Int32,
        seq_k: cutlass.Int32,
        q_cluster_begin: cutlass.Int32,
        num_k_tiles: cutlass.Int32,
        k_tile_begin: cutlass.Int32,
        sm_scale_log2e: cutlass.Float32,
        acc_pipe,
        tmem_tiled_copy: cute.TiledCopy,
        tTR_tAcc_staged: cute.Tensor,
        tTR_rAcc: cute.Tensor,
        row_m: cutlass.Int32,
        mTopkScore: cute.Tensor,
        kv_block_stride: cutlass.Int32,
    ) -> None:
        first_visible_k = visible_centers(
            seq_q, seq_k, q_cluster_begin, self.logical_block_size, self.block_size
        )
        if cutlass.const_expr(self.local_window_centers > 0):
            first_visible_k = first_visible_k - cutlass.Int32(
                self.local_window_centers
            )
        num_full_k_tiles = (
            first_visible_k // cutlass.Int32(self.n_block_size) - k_tile_begin
        )
        if num_full_k_tiles < cutlass.Int32(0):
            num_full_k_tiles = cutlass.Int32(0)
        if num_full_k_tiles > num_k_tiles:
            num_full_k_tiles = num_k_tiles
        num_full_acc_tiles = num_full_k_tiles * cutlass.Int32(self.q_stages)
        num_acc_tiles = num_k_tiles * cutlass.Int32(self.q_stages)
        if cutlass.const_expr(self.q_stages % self.num_math_wgs == 0):
            # Every segment starts at a multiple of q_stages accumulators, so
            # the modulo ownership of accumulator stages is the same in each
            # segment.
            for local_acc_idx in cutlass.range(
                math_wg, num_full_acc_tiles, self.num_math_wgs, unroll=1
            ):
                self._consume_tile_persistent(
                    False,
                    acc_base,
                    local_acc_idx,
                    k_tile_begin,
                    score_start,
                    q_end,
                    q_cluster_begin,
                    seq_q,
                    seq_k,
                    sm_scale_log2e,
                    acc_pipe,
                    tmem_tiled_copy,
                    tTR_tAcc_staged,
                    tTR_rAcc,
                    row_m,
                    mTopkScore,
                    kv_block_stride,
                )
            full_tile_remainder = num_full_acc_tiles % cutlass.Int32(self.num_math_wgs)
            boundary_rank = (
                cutlass.Int32(math_wg)
                - full_tile_remainder
                + cutlass.Int32(self.num_math_wgs)
            ) % cutlass.Int32(self.num_math_wgs)
        else:
            # A segment may start at any accumulator count. Select the local
            # indices whose global stage this group owns, so each stage is
            # drained by one group in order and barrier parities never alias.
            first_acc_idx = (
                cutlass.Int32(math_wg)
                - acc_base % cutlass.Int32(self.num_math_wgs)
                + cutlass.Int32(self.num_math_wgs)
            ) % cutlass.Int32(self.num_math_wgs)
            for local_acc_idx in cutlass.range(
                first_acc_idx, num_full_acc_tiles, self.num_math_wgs, unroll=1
            ):
                self._consume_tile_persistent(
                    False,
                    acc_base,
                    local_acc_idx,
                    k_tile_begin,
                    score_start,
                    q_end,
                    q_cluster_begin,
                    seq_q,
                    seq_k,
                    sm_scale_log2e,
                    acc_pipe,
                    tmem_tiled_copy,
                    tTR_tAcc_staged,
                    tTR_rAcc,
                    row_m,
                    mTopkScore,
                    kv_block_stride,
                )
            full_tile_remainder = num_full_acc_tiles % cutlass.Int32(self.num_math_wgs)
            boundary_rank = (
                first_acc_idx - full_tile_remainder + cutlass.Int32(self.num_math_wgs)
            ) % cutlass.Int32(self.num_math_wgs)
        boundary_acc_idx = num_full_acc_tiles + boundary_rank
        for boundary_acc_idx in cutlass.range(
            boundary_acc_idx, num_acc_tiles, self.num_math_wgs, unroll=1
        ):
            self._consume_tile_persistent(
                True,
                acc_base,
                boundary_acc_idx,
                k_tile_begin,
                score_start,
                q_end,
                q_cluster_begin,
                seq_q,
                seq_k,
                sm_scale_log2e,
                acc_pipe,
                tmem_tiled_copy,
                tTR_tAcc_staged,
                tTR_rAcc,
                row_m,
                mTopkScore,
                kv_block_stride,
            )

    @cute.jit
    def _math_persistent(
        self,
        math_wg: cutlass.Constexpr[int],
        w_begin: cutlass.Int32,
        w_end: cutlass.Int32,
        first_task: cutlass.Int32,
        mTasks: cute.Tensor,
        sm_scale_log2e: cutlass.Float32,
        acc_pipe,
        tmem_tiled_copy: cute.TiledCopy,
        tTR_tAcc_staged: cute.Tensor,
        tTR_rAcc: cute.Tensor,
        row_m: cutlass.Int32,
        mTopkScore: cute.Tensor,
        kv_block_stride: cutlass.Int32,
    ) -> None:
        if w_begin < w_end:
            task = first_task
            w = w_begin
            while w < w_end:
                row = task * cutlass.Int32(TASK_WORDS)
                task_base, task_tiles = self._task_span(mTasks, task)
                seg_end = task_base + task_tiles
                if seg_end > w_end:
                    seg_end = w_end
                self._math_segment(
                    math_wg,
                    (w - w_begin) * cutlass.Int32(self.q_stages),
                    mTasks[row + TASK_SCORE_START],
                    mTasks[row + TASK_Q_END],
                    mTasks[row + TASK_SEQ_Q],
                    mTasks[row + TASK_SEQ_K],
                    mTasks[row + TASK_Q_BEGIN],
                    seg_end - w,
                    w - task_base,
                    sm_scale_log2e,
                    acc_pipe,
                    tmem_tiled_copy,
                    tTR_tAcc_staged,
                    tTR_rAcc,
                    row_m,
                    mTopkScore,
                    kv_block_stride,
                )
                w = seg_end
                task = task + cutlass.Int32(1)

    @cute.jit
    def _pad_persistent(
        self,
        has_work: cutlass.Boolean,
        num_tasks: cutlass.Int32,
        mTasks: cute.Tensor,
        q_pipe,
        mTopkScore: cute.Tensor,
        kv_block_stride: cutlass.Int32,
    ) -> None:
        # Every row slot beyond its task's computed K tiles, up to the row's
        # end, holds the invalid sentinel. Tasks are dealt round-robin over
        # CTAs, independently of the compute ranges, so each tail is written
        # exactly once.
        lane = cute.arch.lane_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        if cutlass.const_expr(q_pipe is not None):
            if has_work:
                # Start the tail stream after this CTA's first Q panels landed
                # so it does not compete with the startup operand loads.
                q_pipe.consumer_wait(
                    pipeline.PipelineState(
                        self.q_barrier_stages,
                        cutlass.Int32(self.q_stages - 1),
                        cutlass.Int32(self.q_stages - 1),
                        cutlass.Int32(0),
                    )
                )
        for task in cutlass.range(
            cutlass.Int32(bidx), num_tasks, cutlass.Int32(gdim), unroll=1
        ):
            row = task * cutlass.Int32(TASK_WORDS)
            first_tail_block = mTasks[row + TASK_TILES] * cutlass.Int32(
                self.blocks_per_n
            )
            row_end = mTasks[row + TASK_ROW_END]
            score_start = mTasks[row + TASK_SCORE_START]
            q_task_begin = mTasks[row + TASK_Q_BEGIN]
            q_end = mTasks[row + TASK_Q_END]
            for q_in_task in cutlass.range(self.task_queries, unroll=1):
                q_local = q_task_begin + q_in_task
                if q_local < q_end:
                    row_offset = cutlass.Int64(score_start + q_local) * cutlass.Int64(
                        kv_block_stride
                    )
                    for block_id in range(
                        first_tail_block + lane,
                        row_end,
                        cute.arch.WARP_SIZE,
                    ):
                        mTopkScore[row_offset + cutlass.Int64(block_id)] = (
                            cutlass.Float32(self.neg_inf).to(self.score_dtype)
                        )

    @cute.jit
    def _launch_persistent(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mTopkScore: cute.Tensor,
        mTasks: cute.Tensor,
        mPersistWork: cute.Tensor,
        num_tasks: cutlass.Int32,
        sm_scale: cutlass.Float32,
        stream: cuda.CUstream = None,
    ):
        cta_group = (
            tcgen05.CtaGroup.TWO if self.cta_group_size == 2 else tcgen05.CtaGroup.ONE
        )
        op = tcgen05.MmaF8F6F4Op(
            self.io_dtype,
            self.io_dtype,
            self.acc_dtype,
            self.mma_inst_shape_mnk,
            cta_group,
            tcgen05.OperandSource.SMEM,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
        )
        tiled_mma = cute.make_tiled_mma(op)

        q_smem_layout = sm100_utils.make_smem_layout_b(
            tiled_mma,
            self.mma_tiler_mnk,
            self.io_dtype,
            # One SMEM slot per Q barrier stage (equal to the panel count
            # unless consecutive tasks rotate through spare slots).
            self.q_barrier_stages,
        )
        k_smem_layout = sm100_utils.make_smem_layout_a(
            tiled_mma,
            self.mma_tiler_mnk,
            self.io_dtype,
            self.k_stages,
        )

        cta_layout_mnk = cute.make_layout(self.cluster_shape_mnk)
        cta_layout_vmnk = cute.tiled_divide(cta_layout_mnk, (tiled_mma.thr_id,))

        if cutlass.const_expr(self.cta_group_size == 2):
            # Paired loads signal the leader CTA's transaction barriers.
            tma_load_op = cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.TWO)
        else:
            tma_load_op = cpasync.CopyBulkTensorTileG2SMulticastOp(
                tcgen05.CtaGroup.ONE
            )
        q_tma_atom, q_tma_tensor = cute.nvgpu.make_tiled_tma_atom_B(
            tma_load_op,
            mQ,
            cute.select(q_smem_layout, mode=[0, 1, 2]),
            self.mma_tiler_mnk,
            tiled_mma,
            cta_layout_vmnk.shape,
        )
        k_tma_atom, k_tma_tensor = cute.nvgpu.make_tiled_tma_atom_A(
            tma_load_op,
            mK,
            cute.select(k_smem_layout, mode=[0, 1, 2]),
            self.mma_tiler_mnk,
            tiled_mma,
            cta_layout_vmnk.shape,
        )

        @cute.struct
        class SharedStorage:
            q_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.q_barrier_stages * 2]
            k_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.k_stages * 2]
            acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.acc_stages * 2]
            range_mbar: cutlass.Int64
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buffer: cutlass.Int32

        self.shared_storage = SharedStorage
        sm_scale_log2e = sm_scale * cutlass.Float32(self.log2_e)
        kv_block_stride = cutlass.Int32(cute.size(mTopkScore, mode=[1]))
        mTopkScoreFlat = cute.make_tensor(
            mTopkScore.iterator,
            cute.make_layout(cute.size(mTopkScore)),
        )
        self.kernel(
            tiled_mma,
            q_tma_atom,
            q_tma_tensor,
            k_tma_atom,
            k_tma_tensor,
            cta_layout_vmnk,
            q_smem_layout,
            k_smem_layout,
            mTopkScoreFlat,
            mTasks,
            mPersistWork,
            num_tasks,
            sm_scale_log2e,
            kv_block_stride,
        ).launch(
            grid=(self.persistent_ctas, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape_mnk,
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        q_tma_atom: cute.CopyAtom,
        q_tma_tensor: cute.Tensor,
        k_tma_atom: cute.CopyAtom,
        k_tma_tensor: cute.Tensor,
        cta_layout_vmnk: cute.Layout,
        q_smem_layout: cute.ComposedLayout,
        k_smem_layout: cute.ComposedLayout,
        mTopkScore: cute.Tensor,
        mTasks: cute.Tensor,
        mPersistWork: cute.Tensor,
        num_tasks: cutlass.Int32,
        sm_scale_log2e: cutlass.Float32,
        kv_block_stride: cutlass.Int32,
    ):
        paired = self.cta_group_size == 2
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cta_in_cluster_coord_vmnk = cta_layout_vmnk.get_flat_coord(cta_rank)
        mma_tile_coord_v = cta_rank % cutlass.Int32(self.cta_group_size)
        is_leader_cta = mma_tile_coord_v == cutlass.Int32(0)

        if warp_idx == self.q_load_warp_id:
            cpasync.prefetch_descriptor(q_tma_atom)
        if warp_idx == self.k_load_warp_id:
            cpasync.prefetch_descriptor(k_tma_atom)

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        # The work range and task table are plan-owned (read before the wait).
        sRange = smem.allocate_tensor(
            element_type=cutlass.Int32,
            layout=cute.make_layout((PERSIST_WORDS,)),
            byte_alignment=16,
        )
        range_mbar = storage.range_mbar.ptr
        self._stage_persist_range(mPersistWork, sRange, range_mbar, tidx)

        sQ = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=q_smem_layout.outer,
            byte_alignment=128,
            swizzle=q_smem_layout.inner,
        )
        sK = smem.allocate_tensor(
            element_type=self.io_dtype,
            layout=k_smem_layout.outer,
            byte_alignment=128,
            swizzle=k_smem_layout.inner,
        )
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=int(NamedBarrierIndexerSm100.TmemPtr),
            num_threads=self.tmem_user_threads,
        )
        if cutlass.const_expr(paired):
            tmem = utils.TmemAllocator(
                storage.tmem_holding_buffer,
                barrier_for_retrieve=tmem_alloc_barrier,
                allocator_warp_id=self.mma_warp_id,
                is_two_cta=True,
                two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
            )
        else:
            tmem = utils.TmemAllocator(
                storage.tmem_holding_buffer,
                barrier_for_retrieve=tmem_alloc_barrier,
                allocator_warp_id=self.mma_warp_id,
                is_two_cta=False,
                two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar,
            )

        tma_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        mma_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        # A pair's leader transaction barrier counts both CTAs' halves.
        q_tma_bytes = (
            cute.size_in_bytes(
                self.io_dtype, cute.select(q_smem_layout, mode=[0, 1, 2])
            )
            * self.cta_group_size
        )
        k_tma_bytes = (
            cute.size_in_bytes(
                self.io_dtype, cute.select(k_smem_layout, mode=[0, 1, 2])
            )
            * self.cta_group_size
        )
        q_pipe = pipeline.PipelineTmaUmma.create(
            num_stages=self.q_barrier_stages,
            producer_group=tma_group,
            consumer_group=mma_group,
            tx_count=q_tma_bytes,
            barrier_storage=storage.q_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )
        k_pipe = pipeline.PipelineTmaUmma.create(
            num_stages=self.k_stages,
            producer_group=tma_group,
            consumer_group=mma_group,
            tx_count=k_tma_bytes,
            barrier_storage=storage.k_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )
        # Both CTAs' math warps of a pair release the leader's accumulator.
        acc_pipe = pipeline.PipelineUmmaAsync.create(
            num_stages=self.acc_stages,
            producer_group=mma_group,
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                self.cta_group_size * len(self.math_wg0_warp_ids),
            ),
            barrier_storage=storage.acc_mbar_ptr.data_ptr(),
            cta_layout_vmnk=cta_layout_vmnk,
            defer_sync=True,
        )
        pipeline_init_arrive(cluster_shape_mn=cta_layout_vmnk, is_relaxed=True)

        mQ = q_tma_tensor
        mK = k_tma_tensor
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        q_mcast_mask = cpasync.create_tma_multicast_mask(
            cta_layout_vmnk, cta_in_cluster_coord_vmnk, mcast_mode=1
        )
        k_mcast_mask = cpasync.create_tma_multicast_mask(
            cta_layout_vmnk, cta_in_cluster_coord_vmnk, mcast_mode=2
        )

        tCrQ = tiled_mma.make_fragment_B(sQ)
        tCrK = tiled_mma.make_fragment_A(sK)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler_mnk[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.acc_stages))

        pipeline_init_wait(cluster_shape_mn=cta_layout_vmnk)

        if cutlass.const_expr(self.use_pdl):
            # A PDL launch may overlap its stream predecessor; order every role's
            # Q/K reads and score writes after that grid.
            cute.arch.griddepcontrol_wait()

        tmem.allocate(self.tmem_alloc_cols)
        if cutlass.const_expr(self.use_pdl):
            # Dependents may launch only once this CTA holds its TMEM columns,
            # signalled by the allocator warp after tcgen05.alloc: a dependent
            # CTA can then never take the columns first and wait on this grid
            # while this CTA blocks in its allocation.
            if warp_idx == self.mma_warp_id:
                cute.arch.griddepcontrol_launch_dependents()
        if warp_idx == self.q_load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            w_begin, w_end, first_task = self._persist_fields(sRange, range_mbar)
            self._q_producer_persistent(
                w_begin,
                w_end,
                first_task,
                mTasks,
                tiled_mma,
                q_tma_atom,
                mQ,
                sQ,
                cta_layout_vmnk,
                cta_in_cluster_coord_vmnk,
                mma_tile_coord_v,
                q_mcast_mask,
                q_pipe,
            )
        elif warp_idx == self.k_load_warp_id:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            w_begin, w_end, first_task = self._persist_fields(sRange, range_mbar)
            self._k_producer_persistent(
                w_begin,
                w_end,
                first_task,
                mTasks,
                tiled_mma,
                k_tma_atom,
                mK,
                sK,
                cta_layout_vmnk,
                cta_in_cluster_coord_vmnk,
                mma_tile_coord_v,
                k_mcast_mask,
                k_pipe,
            )
        elif warp_idx == self.empty_warp_ids[0]:
            cute.arch.setmaxregister_decrease(self.num_regs_other)
            # Only a single CTA's (or a pair leader's) Q barriers receive
            # transactions, so a pair's tail stream starts without them.
            w_begin, w_end, _ = self._persist_fields(sRange, range_mbar)
            has_work = w_begin < w_end
            if cutlass.const_expr(paired):
                has_work = cutlass.Boolean(False)
            self._pad_persistent(
                has_work,
                num_tasks,
                mTasks,
                q_pipe,
                mTopkScore,
                kv_block_stride,
            )
        else:
            # Only TMEM users (math and MMA warps) join this retrieve barrier.
            # Q/K and pad warps start their SMEM/GMEM work during allocation.
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tmem.relinquish_alloc_permit()
            tCtAcc_staged = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            tmem_atom = cute.make_copy_atom(
                tcgen05.copy.LdRed32x32bOp(
                    tcgen05.Repetition.x16,
                    tcgen05.Pack.NONE,
                    tcgen05.TmemLoadRedOp.MAX,
                    False,
                ),
                self.acc_dtype,
            )
            tmem_tiled_copy = tcgen05.make_tmem_copy(
                tmem_atom, tCtAcc_staged[(None, None, None, 0)]
            )
            math_tid = tidx % cutlass.Int32(self.math_threads)
            tmem_thr_copy = tmem_tiled_copy.get_slice(math_tid)
            tTR_tAcc_staged = tmem_thr_copy.partition_S(tCtAcc_staged)
            tCcC = thr_mma.partition_C(
                cute.make_identity_tensor(self.mma_tiler_mnk[:2])
            )
            tTR_cC = tmem_thr_copy.partition_D(tCcC)
            tTR_rAcc = cute.make_rmem_tensor(tTR_cC.shape, self.acc_dtype)
            # Center row within the CTA's (or pair's) center tile.
            row_m = tTR_cC[0][0]

            # Keep literal WG ranks so CuTe specializes each math consumer path.
            if warp_idx <= self.math_wg0_warp_ids[-1]:
                cute.arch.setmaxregister_increase(self.num_regs_math)
                w_begin, w_end, first_task = self._persist_fields(sRange, range_mbar)
                self._math_persistent(
                    0,
                    w_begin,
                    w_end,
                    first_task,
                    mTasks,
                    sm_scale_log2e,
                    acc_pipe,
                    tmem_tiled_copy,
                    tTR_tAcc_staged,
                    tTR_rAcc,
                    row_m,
                    mTopkScore,
                    kv_block_stride,
                )
            elif warp_idx <= self.math_wg1_warp_ids[-1]:
                cute.arch.setmaxregister_increase(self.num_regs_math)
                w_begin, w_end, first_task = self._persist_fields(sRange, range_mbar)
                self._math_persistent(
                    1,
                    w_begin,
                    w_end,
                    first_task,
                    mTasks,
                    sm_scale_log2e,
                    acc_pipe,
                    tmem_tiled_copy,
                    tTR_tAcc_staged,
                    tTR_rAcc,
                    row_m,
                    mTopkScore,
                    kv_block_stride,
                )
            elif warp_idx == self.mma_warp_id:
                cute.arch.setmaxregister_decrease(self.num_regs_other)
                if is_leader_cta:
                    w_begin, w_end, first_task = self._persist_fields(
                        sRange, range_mbar
                    )
                    self._mma_persistent(
                        w_begin,
                        w_end,
                        first_task,
                        mTasks,
                        q_pipe,
                        k_pipe,
                        acc_pipe,
                        tiled_mma,
                        tCrQ,
                        tCrK,
                        tCtAcc_staged,
                    )

        # The MMA warp's producer_tail waits only for the last accumulator
        # stage, so this CTA-wide barrier is what orders every math group's
        # TMEM loads before the allocator warp frees the columns. The 2-CTA
        # free of a pair arrives on the peer's dealloc mbarrier and waits
        # until the peer has arrived on this CTA's, so neither CTA deallocates
        # before both passed their barrier.
        pipeline.sync(barrier_id=int(NamedBarrierIndexerSm100.Final))
        tmem.free(tmem.retrieve_ptr(self.acc_dtype))


class _PersistentQ16PairSm103(_PersistentQ16Sm103):
    """Persistent sixty-four-query schedule on paired SMs (cta_group::2).

    The leader CTA issues one collective M=256 MMA per panel over 256 centers
    (64 dense blocks): each CTA of the pair loads its own 128-center half of
    the K tile and its own eight-query half of every 16-query Q panel, so each
    SM reads half of the shared N=256 operand from shared memory per MMA.
    Every CTA runs the one-CTA epilogue on its own 128 TMEM lanes (centers) x
    256 columns (16 queries x 16 heads): exact FP32 head maxima via the SM103
    load-reduce, FP32 center maxima, positive scaling after the maxima, one
    rounding at the store. Pairs own contiguous ranges of the
    (64-query task, 256-center tile) sequence.
    """

    def __init__(self, **common):
        super().__init__(**common)
        self.cta_group_size = 2
        self.n_block_size = self.cta_tile_centers * self.cta_group_size
        self.blocks_per_n = self.n_block_size // self.block_size
        self.cluster_shape_mnk = (self.cta_group_size, 1, 1)
        self.mma_tiler_mnk = (
            self.n_block_size,
            self.q_per_drain * self.q_heads,
            self.head_dim,
        )
        self.mma_inst_shape_mnk = (
            self.mma_tiler_mnk[0],
            self.mma_tiler_mnk[1],
            32,
        )
        # Per CTA: four 16 KiB half-panels of Q and six 16 KiB K halves.
        self.k_stages = 6
        # One SM-filling CTA per SM, limited to the SMs that have a peer.
        self.persistent_ctas = self.cta_group_size * min(
            self.target_clusters // self.cta_group_size, self.max_cta_pairs
        )


class _PersistentQ16x1Sm103(_PersistentQ16Sm103):
    """Persistent single-panel schedule below the paired-schedule threshold.

    Each task is a single N=256 panel (sixteen queries by sixteen heads), so
    the balanced (task, K tile) ranges are split at the granularity of one
    panel MMA instead of a 64-query task. Two Q slots alternate between
    consecutive tasks, letting the next panel load while the current task
    finishes; eight K stages cover the shorter per-tile MMA time.
    """

    def __init__(self, **common):
        super().__init__(**common)
        self.q_stages = 1
        self.q_barrier_stages = 2
        self.q_per_cluster = self.q_stages * self.q_per_drain
        self.acc_work_per_k_tile = self.q_per_cluster // 8
        self.q_per_cta = self.q_per_cluster
        # Two 32 KiB Q slots plus eight 16 KiB K stages.
        self.k_stages = 8
        self.task_queries = self.q_per_cluster


_CLUSTER_VARIANT_ORDER = tuple(sorted(_CLUSTER_VARIANTS))


# Streaming one-panel decode schedules dealt with ``BALANCED_EXACT`` (the
# four-query three-CTA ring keeps the plain deal).
_EXACT_DEAL_SCHEDULES = frozenset(
    (
        ScoreVariant.TINY_FUSED,
        ScoreVariant.TINY_FUSED_SEQ,
        ScoreVariant.TINY_FUSED_Q4,
        ScoreVariant.TINY_FUSED_Q1,
        ScoreVariant.TINY_FUSED_LA1_T3,
        ScoreVariant.TINY_FUSED_LA8,
        ScoreVariant.TINY_FUSED_Q4_RC,
        ScoreVariant.TINY_FUSED_Q1_RC,
    )
)
# Segmented CTAs only pay off when a CTA's capacity share is longer than this
# many K tiles (four tile groups).
SEGMENT_MIN_SHARE_TILES = 16
# Decode plans of five to eight queries per request above the 4096-block TopK
# tier run the ring-staged eight-query panel from this many requests on;
# smaller plans keep the sequential eight-query panel.
RING_DECODE_MIN_TASKS = 32
# Many-request ring decode above the 4096-block tier (RL / agentic steps:
# hundreds of requests with uneven long prefixes): the one-query ring panel
# (three CTAs per SM) splits every task into ``splits`` equal partitions of
# its score row (``ScheduleMode.UNIFORM``), and the CTAs launch longest task
# first. Once the segmented grid would need more than one CTA per task (past
# the resident ones), its schedule falls back to one-task CTAs, so its
# critical path is the longest request; the longest-first partitions instead
# fill the SMs as list scheduling does.
# Splits make about this many CTAs per resident CTA, within
# [UNIFORM_DECODE_MIN_SPLITS, UNIFORM_DECODE_MAX_SPLITS].
UNIFORM_DECODE_CTAS_PER_RESIDENT = 4
UNIFORM_DECODE_MIN_SPLITS = 2
UNIFORM_DECODE_MAX_SPLITS = 8
# Four-query ring decode plans of RING_DECODE_MIN_TASKS to half the resident
# CTAs' tasks at or above this TopK tier (1M-token capacity) deal exactly over
# one wave of resident CTAs.
RING_EXACT_MIN_TIER = 65536
# Whole-wave exact deals of the eight-query ring panel, the two-panel
# streaming schedule and the four-query ring: at least this many CTAs per
# task below the 1M-token tier, and WAVE_DEAL_CTAS_PER_TASK_1M at it.
WAVE_DEAL_CTAS_PER_TASK = 4
WAVE_DEAL_CTAS_PER_TASK_1M = 8


# The schedule each per-thread staging variant deals and launches as.
_THREAD_STAGING_SCHEDULE = {
    ScoreVariant.LATENCY_ONE_FUSED_THREADS: ScoreVariant.LATENCY_ONE_FUSED,
    ScoreVariant.LATENCY_ONE_FUSED_SPLIT_THREADS: ScoreVariant.LATENCY_ONE_FUSED_SPLIT,
    ScoreVariant.TINY_FUSED_SEQ_THREADS: ScoreVariant.TINY_FUSED_SEQ,
}


def _compiled_variants(variants, candidates) -> tuple:
    """The ``candidates`` a launch site compiles: all, or those in ``variants``."""
    if variants is None:
        return tuple(candidates)
    return tuple(c for c in candidates if c in variants)


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _topk_tier(kv_block_stride: int) -> int:
    """The smallest TopK selector tier (score blocks per row) that covers score
    rows of ``kv_block_stride`` blocks, whether the caller passes the tier
    bound or an exact max_kv_len as the capacity."""
    for tier in TOPK_BITMAP_TIERS:
        if kv_block_stride <= tier:
            return tier
    return TOPK_BITMAP_TIERS[-1]


class InferenceIndexerGemmSm100(_InferenceIndexerGemmSm100Impl):
    """Dense block-score GEMM: host schedule choice plus one launch per variant.

    ``plan_*`` choose a ``ScoreLaunch`` on the host from public metadata only
    (per-request query counts, the score-row stride of the capacity, device
    capacity), never from device data; ``launch`` runs the chosen variant on
    the work tables of the plan's schedule kernel. On SM103, at least half a
    64-query task per SM selects the paired persistent schedule; otherwise
    more than eight queries with at least ``min_persist16_tiles_per_sm``
    single-panel tiles per SM select the single-panel persistent schedule.
    All other SM103 launches and every SM100 launch use the tiled schedules.
    The SM and CTA-pair counts read at construction (``device_capacity``)
    shape thresholds and grids, so compiled kernels must be keyed on them.
    """

    # Tiled-variant margins as (numerator, denominator) of the baseline cost:
    # a clear gain must save ten percent, a small gain five percent, and the
    # twelve-query variant may cost up to five percent more because the cost
    # model does not credit its wider MMA.
    CLEAR_GAIN = (9, 10)
    SMALL_GAIN = (19, 20)
    Q12_TOLERANCE = (21, 20)
    # Partition depth that amortizes the 56- and twelve-query prologues.
    MIN_LONG_PARTITION_TILES = 16
    MIN_Q12_SPLITS = 4
    # Decode tasks of at most this many queries run the fused schedules.
    DECODE_MAX_QUERIES = 16

    def __init__(
        self,
        *,
        causal: bool = True,
        use_pdl: bool = False,
        score_dtype: type[cutlass.Numeric] = cutlass.Float32,
        early_tmem_release: bool = False,
        paged: bool = False,
        scale_split: bool = False,
        init_blocks: int = 0,
        local_blocks: int = 1,
    ):
        common = dict(
            causal=causal,
            use_pdl=use_pdl,
            score_dtype=score_dtype,
            early_tmem_release=early_tmem_release,
            paged=paged,
            scale_split=scale_split,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
        )
        # The base object provides the narrow schedule and common launch state.
        super().__init__(q_stages=2, **common)
        # SM103 plans from its own schedule set (one-panel streaming decode,
        # cluster score+select, fused tiled and persistent schedules); SM100
        # plans the tiled schedules over the E4M3 workspace and the fused
        # decode schedules.
        cc_major, cc_minor = self.compute_capability
        self.sm103_schedules = cc_major == 10 and cc_minor >= 3
        self._wide = _InferenceIndexerGemmSm100Impl(q_stages=4, **common)
        self._q12 = _InferenceIndexerGemmSm100Impl(q_stages=2, q12_panel=True, **common)
        self._triple = _InferenceIndexerGemmSm100Impl(q_stages=3, **common)
        self._reuse = _InferenceIndexerGemmSm100Impl(
            q_stages=7, packed_q_reuse=True, **common
        )
        self._latency = _InferenceIndexerGemmSm100Impl(
            q_stages=2, low_latency=True, **common
        )
        self._tiny = _InferenceIndexerGemmSm100Impl(q_stages=1, **common)
        self._mid = _InferenceIndexerGemmSm100Impl(q_stages=5, **common)
        # Fused-dequant schedules stage K from the packed NVFP4 operand (no
        # K dequant kernel); CTAs owning more than FUSED_DEQUANT_MAX_TILES
        # tiles stage them in groups.
        # TINY_FUSED (eight-query panels) looks its pages up inline.
        self._tiny_fused = _InferenceIndexerGemmSm100Impl(
            q_stages=1,
            fused_dequant=True,
            kblock_split=True,
            page_lookahead=False,
            **common,
        )
        # The one-panel streaming decode schedules below are SM103 paged-plan
        # only (four- and one-query panels, register pipelining, ring
        # staging, three CTAs per SM; only ``plan_decode`` of a paged plan
        # selects them): SM100 and contiguous plans build, compile and
        # dispatch none of them.
        self.one_panel_decode = self.sm103_schedules and paged
        if self.one_panel_decode:
            # Decode tasks of at most four queries (PIPELINE_MAX_QUERIES): one
            # four-query panel (N=64), or one one-query panel (N=16) when every
            # request holds a single query (each MMA then reads a quarter of
            # the four-query panel's Q operand). On the 4096-block tier the
            # schedules look their pages up inline; above it, CTAs own many
            # groups and stage them through the K-load warp's ring with three
            # CTAs per SM.
            self._tiny_fused_q4 = _InferenceIndexerGemmSm100Impl(
                q_stages=1,
                fused_dequant=True,
                kblock_split=True,
                page_lookahead=False,
                quad_panel=True,
                **common,
            )
            self._tiny_fused_la_t3 = _InferenceIndexerGemmSm100Impl(
                q_stages=1,
                fused_dequant=True,
                kblock_split=True,
                quad_panel=True,
                ring_staging=True,
                three_per_sm=True,
                **common,
            )
            self._tiny_fused_la1_t3 = _InferenceIndexerGemmSm100Impl(
                q_stages=1,
                fused_dequant=True,
                kblock_split=True,
                single_panel=True,
                ring_staging=True,
                three_per_sm=True,
                **common,
            )
            # The ring-staged eight-query panel (N=128) with two CTAs per SM,
            # for many-request launches of five to eight queries per request.
            self._tiny_fused_la8 = _InferenceIndexerGemmSm100Impl(
                q_stages=1,
                fused_dequant=True,
                kblock_split=True,
                ring_staging=True,
                **common,
            )
            self._tiny_fused_q1 = _InferenceIndexerGemmSm100Impl(
                q_stages=1,
                fused_dequant=True,
                kblock_split=True,
                page_lookahead=False,
                single_panel=True,
                **common,
            )
            # Their segmented forms, for launches whose CTAs hold long shares.
            self._tiny_fused_la1_t3_seg = _InferenceIndexerGemmSm100Impl(
                q_stages=1,
                fused_dequant=True,
                kblock_split=True,
                single_panel=True,
                ring_staging=True,
                three_per_sm=True,
                segmented=True,
                **common,
            )
            self._tiny_fused_q1_seg = _InferenceIndexerGemmSm100Impl(
                q_stages=1,
                fused_dequant=True,
                kblock_split=True,
                page_lookahead=False,
                single_panel=True,
                segmented=True,
                **common,
            )
            # The 4096-tier panels above with a per-CTA ring choice
            # (``ring_choice``), for plans whose capacity share can reach
            # RING_MIN_CTA_TILES tiles per CTA.
            self._tiny_fused_q4_rc = _InferenceIndexerGemmSm100Impl(
                q_stages=1,
                fused_dequant=True,
                kblock_split=True,
                page_lookahead=False,
                quad_panel=True,
                ring_staging=True,
                ring_choice=True,
                **common,
            )
            self._tiny_fused_q1_rc = _InferenceIndexerGemmSm100Impl(
                q_stages=1,
                fused_dequant=True,
                kblock_split=True,
                page_lookahead=False,
                single_panel=True,
                ring_staging=True,
                ring_choice=True,
                **common,
            )
            self._tiny_fused_q1_seg_rc = _InferenceIndexerGemmSm100Impl(
                q_stages=1,
                fused_dequant=True,
                kblock_split=True,
                page_lookahead=False,
                single_panel=True,
                segmented=True,
                ring_staging=True,
                ring_choice=True,
                **common,
            )
            self._tiny_fused_seq = _InferenceIndexerGemmSm100Impl(
                q_stages=1,
                fused_dequant=True,
                kblock_split=True,
                pipelined=False,
                **common,
            )
            # The eight-query single-request decode launch (the bs=1 decode
            # shape) runs LATENCY_ONE_FUSED, its split-drain form and
            # TINY_FUSED_SEQ as built below and above with the per-thread
            # staging (``thread_staging``).
            self._latency_one_fused_threads = _InferenceIndexerGemmSm100Impl(
                q_stages=1,
                low_latency=True,
                fused_dequant=True,
                kblock_split=True,
                thread_staging=True,
                **common,
            )
            self._latency_one_fused_split_threads = _InferenceIndexerGemmSm100Impl(
                q_stages=1,
                low_latency=True,
                fused_dequant=True,
                split_drain=True,
                kblock_split=True,
                thread_staging=True,
                **common,
            )
            self._tiny_fused_seq_threads = _InferenceIndexerGemmSm100Impl(
                q_stages=1,
                fused_dequant=True,
                kblock_split=True,
                pipelined=False,
                thread_staging=True,
                **common,
            )
        self._narrow_fused = _InferenceIndexerGemmSm100Impl(
            q_stages=2, fused_dequant=True, **common
        )
        self._latency_fused = _InferenceIndexerGemmSm100Impl(
            q_stages=2, low_latency=True, fused_dequant=True, **common
        )
        # One eight-query panel with the two math groups of the low-latency
        # CTA draining alternate K tiles: launches of at most eight queries
        # on the one-CTA-per-SM schedule issue no MMA or epilogue work for an
        # empty second panel.
        self._latency_one_fused = _InferenceIndexerGemmSm100Impl(
            q_stages=1,
            low_latency=True,
            fused_dequant=True,
            kblock_split=True,
            **common,
        )
        # The same CTA with split drains: both math groups drain every
        # accumulator stage, four queries each, so a one-tile partition does
        # not idle one group through its only epilogue, and on partitions of
        # up to three tiles the last tile's drain, issued once its MMA
        # completes, is shared by both groups.
        self._latency_one_fused_split = _InferenceIndexerGemmSm100Impl(
            q_stages=1,
            low_latency=True,
            fused_dequant=True,
            split_drain=True,
            kblock_split=True,
            **common,
        )
        # Short FP32 decode launches score and select in one cluster kernel;
        # SM103 only, where the low-latency schedule has the two math groups
        # that run the selection.
        self.cluster_select_enabled = (
            self.sm103_schedules and score_dtype == cutlass.Float32
        )
        if self.cluster_select_enabled:
            # Key slots per select thread follow the score-row stride, as in
            # the few-row TopK: one slot up to 256 blocks, four up to 1024 (on
            # the eight-query one-panel cluster, one more per 256 blocks).
            # Rows of at most 256 blocks run one eight-CTA cluster per
            # eight-query panel: each CTA scores at most one K tile of one
            # panel with both math groups draining it (four queries each) and
            # selects one query row, so a sixteen-query request issues no
            # second panel of MMAs behind the first on any CTA.
            self._cluster_select_short = _InferenceIndexerGemmSm100Impl(
                q_stages=1,
                low_latency=True,
                fused_dequant=True,
                cluster_select=True,
                cluster_select_keys=1,
                cluster_select_ctas=8,
                split_drain=True,
                kblock_split=True,
                **common,
            )
            self._cluster_select = _InferenceIndexerGemmSm100Impl(
                q_stages=2,
                low_latency=True,
                fused_dequant=True,
                cluster_select=True,
                cluster_select_keys=4,
                **common,
            )
            # Requests of at most eight queries on score-row strides of
            # 257-1024 blocks: one eight-query panel per CTA of the
            # sixteen-CTA cluster, with both math groups draining every tile
            # (four queries each), so no CTA loads or drains an empty second
            # panel and a CTA owning two K tiles splits both drains over the
            # two groups. Ranks at or above the query count only score.
            self._cluster_select_one = _InferenceIndexerGemmSm100Impl(
                q_stages=1,
                low_latency=True,
                fused_dequant=True,
                cluster_select=True,
                cluster_select_keys=4,
                cluster_select_ctas=CLUSTER_SELECT_CTAS,
                split_drain=True,
                kblock_split=True,
                **common,
            )
            # The same one-panel cluster with fewer key slots per select
            # thread on shorter strides (two up to 512 blocks, three up to
            # 768), so no per-key selection pass walks slots past every row's
            # end.
            self._cluster_select_one_keys2 = _InferenceIndexerGemmSm100Impl(
                q_stages=1,
                low_latency=True,
                fused_dequant=True,
                cluster_select=True,
                cluster_select_keys=2,
                cluster_select_ctas=CLUSTER_SELECT_CTAS,
                split_drain=True,
                kblock_split=True,
                **common,
            )
            self._cluster_select_one_keys3 = _InferenceIndexerGemmSm100Impl(
                q_stages=1,
                low_latency=True,
                fused_dequant=True,
                cluster_select=True,
                cluster_select_keys=3,
                cluster_select_ctas=CLUSTER_SELECT_CTAS,
                split_drain=True,
                kblock_split=True,
                **common,
            )
        self._pair = _PersistentQ16PairSm103(**common)
        self._persist16 = _PersistentQ16x1Sm103(**common)
        # Below the paired threshold, balanced single-panel ranges pay a
        # longer prologue than the tiled grids; use them only when every SM
        # receives at least this many 16-query x 128-center tiles.
        self.min_persist16_tiles_per_sm = 64
        # Use the paired persistent ranges once there is at least half a
        # 64-query task per SM. Smaller problems keep the single-panel or
        # tiled schedules, whose shorter tasks balance better.
        self.min_persistent_queries = (
            self._persist16.persistent_ctas * self._pair.task_queries + 1
        ) // 2
        self._variants = {
            ScoreVariant.NARROW: self,
            ScoreVariant.WIDE: self._wide,
            ScoreVariant.Q12: self._q12,
            ScoreVariant.TRIPLE: self._triple,
            ScoreVariant.REUSE: self._reuse,
            ScoreVariant.LATENCY: self._latency,
            ScoreVariant.TINY: self._tiny,
            ScoreVariant.MID: self._mid,
            ScoreVariant.TINY_FUSED: self._tiny_fused,
            ScoreVariant.NARROW_FUSED: self._narrow_fused,
            ScoreVariant.LATENCY_FUSED: self._latency_fused,
            ScoreVariant.LATENCY_ONE_FUSED: self._latency_one_fused,
            ScoreVariant.LATENCY_ONE_FUSED_SPLIT: self._latency_one_fused_split,
            ScoreVariant.PAIR: self._pair,
            ScoreVariant.PERSIST16: self._persist16,
        }
        if self.one_panel_decode:
            self._variants.update(
                {
                    ScoreVariant.TINY_FUSED_SEQ: self._tiny_fused_seq,
                    ScoreVariant.TINY_FUSED_Q4: self._tiny_fused_q4,
                    ScoreVariant.TINY_FUSED_Q1: self._tiny_fused_q1,
                    ScoreVariant.TINY_FUSED_LA1_T3: self._tiny_fused_la1_t3,
                    ScoreVariant.TINY_FUSED_Q1_SEG: self._tiny_fused_q1_seg,
                    ScoreVariant.TINY_FUSED_Q4_RC: self._tiny_fused_q4_rc,
                    ScoreVariant.TINY_FUSED_Q1_RC: self._tiny_fused_q1_rc,
                    ScoreVariant.TINY_FUSED_Q1_SEG_RC: self._tiny_fused_q1_seg_rc,
                    ScoreVariant.TINY_FUSED_LA1_T3_SEG: self._tiny_fused_la1_t3_seg,
                    ScoreVariant.TINY_FUSED_LA_T3: self._tiny_fused_la_t3,
                    ScoreVariant.TINY_FUSED_LA8: self._tiny_fused_la8,
                    ScoreVariant.LATENCY_ONE_FUSED_THREADS: self._latency_one_fused_threads,
                    ScoreVariant.LATENCY_ONE_FUSED_SPLIT_THREADS: (
                        self._latency_one_fused_split_threads
                    ),
                    ScoreVariant.TINY_FUSED_SEQ_THREADS: self._tiny_fused_seq_threads,
                }
            )
        if self.cluster_select_enabled:
            self._variants.update(
                {
                    ScoreVariant.CLUSTER_SHORT: self._cluster_select_short,
                    ScoreVariant.CLUSTER: self._cluster_select,
                    ScoreVariant.CLUSTER_ONE: self._cluster_select_one,
                    ScoreVariant.CLUSTER_ONE_KEYS2: self._cluster_select_one_keys2,
                    ScoreVariant.CLUSTER_ONE_KEYS3: self._cluster_select_one_keys3,
                }
            )

    # ------------------------------------------------------------------
    # Host schedule choice
    # ------------------------------------------------------------------

    @staticmethod
    def _cost_within(cost: int, baseline: int, margin: tuple[int, int]) -> bool:
        # cost <= baseline * numerator / denominator, in exact integers.
        numerator, denominator = margin
        return cost * denominator <= baseline * numerator

    @staticmethod
    def num_tasks(q_lens: tuple[int, ...], task_queries: int) -> int:
        """Query tasks of ``task_queries`` queries over requests of ``q_lens``."""
        return sum(_ceil_div(q, task_queries) for q in q_lens if q > 0)

    def _uniform(
        self,
        variant: ScoreVariant,
        q_lens: tuple[int, ...],
        kv_block_stride: int,
        k_dequant: bool,
    ) -> ScoreLaunch:
        impl = self._variants[variant]
        tasks, splits, _ = impl.host_schedule(
            self.num_tasks(q_lens, impl.q_per_cluster), kv_block_stride
        )
        return self._uniform_launch(variant, tasks, splits, k_dequant)

    def _uniform_launch(
        self, variant: ScoreVariant, tasks: int, splits: int, k_dequant: bool
    ) -> ScoreLaunch:
        impl = self._variants[variant]
        return ScoreLaunch(
            variant=variant,
            task_queries=impl.q_per_cluster,
            tile_centers=impl.n_block_size,
            mode=ScheduleMode.UNIFORM,
            grid_x=tasks,
            grid_y=splits,
            target=0,
            k_dequant=k_dequant,
        )

    def _persistent_launch(self, variant: ScoreVariant) -> ScoreLaunch:
        impl = self._variants[variant]
        return ScoreLaunch(
            variant=variant,
            task_queries=impl.task_queries,
            tile_centers=impl.n_block_size,
            mode=ScheduleMode.PERSISTENT,
            grid_x=impl.persistent_ctas,
            grid_y=1,
            target=0,
            k_dequant=True,
        )

    def plan_cluster_select(
        self, q_lens: tuple[int, ...], kv_block_stride: int
    ) -> ScoreLaunch | None:
        """One cluster per decode task scores and selects (no TopK kernel), if it fits.

        Every request must fit one task of the cluster variant's query width
        (sixteen queries), every row one cluster's select capacity, and all
        clusters one wave of the device.
        """
        if not self.cluster_select_enabled or not q_lens:
            return None
        max_q = max(q_lens)
        if max_q > self._cluster_select.q_per_cluster or kv_block_stride > (
            self._cluster_select.select_max_blocks
        ):
            return None
        if kv_block_stride <= self._cluster_select_short.select_max_blocks:
            variant = ScoreVariant.CLUSTER_SHORT
        elif max_q <= self._cluster_select_one.q_per_cluster:
            if kv_block_stride <= self._cluster_select_one_keys2.select_max_blocks:
                variant = ScoreVariant.CLUSTER_ONE_KEYS2
            elif kv_block_stride <= self._cluster_select_one_keys3.select_max_blocks:
                variant = ScoreVariant.CLUSTER_ONE_KEYS3
            else:
                variant = ScoreVariant.CLUSTER_ONE
        else:
            variant = ScoreVariant.CLUSTER
        impl = self._variants[variant]
        tasks = self.num_tasks(q_lens, impl.q_per_cluster)
        if len(q_lens) > 1 and tasks * impl.cluster_select_ctas > impl.target_clusters:
            return None
        return self._uniform_launch(variant, tasks, impl.cluster_select_ctas, False)

    def plan_tiled(
        self, q_lens: tuple[int, ...], kv_block_stride: int
    ) -> ScoreLaunch:
        """Whole-wave cost model over the requests' query tasks.

        On SM103, launches whose CTAs each own at most
        FUSED_DEQUANT_MAX_TILES K tiles convert their K tiles from the
        packed operand themselves; every other launch reads the K
        dequant E4M3 copy through a tiled or persistent schedule. For one request
        this is the bs=1 dispatch of the score GEMM.
        """
        total_q = sum(q_lens)
        tasks_of = lambda impl: self.num_tasks(q_lens, impl.q_per_cluster)  # noqa: E731
        if not self.sm103_schedules:
            return self._plan_tiled_workspace(q_lens, kv_block_stride)
        num_score_tiles = _ceil_div(kv_block_stride, self.blocks_per_n)
        narrow_tasks, narrow_splits, narrow_cost = self.host_schedule(
            tasks_of(self), kv_block_stride
        )
        _, _, wide_cost = self._wide.host_schedule(tasks_of(self._wide), kv_block_stride)
        _, _, triple_cost = self._triple.host_schedule(
            tasks_of(self._triple), kv_block_stride
        )
        latency_tasks, latency_splits, latency_cost = self._latency.host_schedule(
            tasks_of(self._latency), kv_block_stride
        )
        tiny_tasks, tiny_splits, _ = self._tiny.host_schedule(
            tasks_of(self._tiny), kv_block_stride
        )
        latency_partition_tiles = _ceil_div(num_score_tiles, latency_splits)
        narrow_partition_tiles = _ceil_div(num_score_tiles, narrow_splits)
        tiny_partition_tiles = _ceil_div(num_score_tiles, tiny_splits)
        use_latency = (
            latency_partition_tiles <= self.split_startup_tiles
            and latency_splits <= narrow_splits
            and self._cost_within(latency_cost, narrow_cost, self.CLEAR_GAIN)
            and self._cost_within(latency_cost, wide_cost, self.CLEAR_GAIN)
            and self._cost_within(latency_cost, triple_cost, self.CLEAR_GAIN)
        )
        single_task = total_q <= self._narrow_fused.q_per_cluster
        fused_tiny = (
            total_q <= self._tiny_fused.q_per_cluster
            and tiny_partition_tiles <= FUSED_DEQUANT_MAX_TILES
        )
        fused_latency = (
            single_task
            and use_latency
            and latency_partition_tiles <= FUSED_DEQUANT_MAX_TILES
        )
        fused_narrow = (
            single_task
            and not use_latency
            and narrow_partition_tiles <= FUSED_DEQUANT_MAX_TILES
        )
        # Several query tasks on the one-CTA-per-SM latency schedule with at
        # most FUSED_DEQUANT_MAX_TILES K tiles per CTA: every CTA converts its
        # own K tiles from the packed operand (the CTAs of different tasks
        # each convert their copy), so no K dequant kernel and kernel boundary
        # precede the scores.
        fused_latency_tasks = (
            not single_task
            and use_latency
            and latency_partition_tiles <= FUSED_DEQUANT_MAX_TILES
        )
        # Launches of at most eight queries take the one-CTA-per-SM latency
        # schedule (one panel; both math groups drain every K tile, four
        # queries each, or alternate K tiles on four-tile partitions)
        # whenever it uses no more CTAs than the two-per-SM one-panel
        # schedule.
        one_tasks, one_splits, _ = self._latency_one_fused.host_schedule(
            tasks_of(self._latency_one_fused), kv_block_stride
        )
        one_partition_tiles = _ceil_div(num_score_tiles, one_splits)
        # The selector that follows a one-panel launch runs one CTA per query
        # row, and a CTA of this one-CTA-per-SM schedule leaves no room for
        # one on its SM: when the grid would cover more than the SMs those
        # rows leave free, deepen the partition (still within the
        # fused-dequant stages) so every selector CTA launches and sets up
        # under the PDL wait instead of behind the score CTAs.
        one_cta_cap = self._latency_one_fused.target_clusters - total_q
        if total_q <= self._tiny_fused.q_per_cluster and one_splits > one_cta_cap:
            capped_tiles = _ceil_div(num_score_tiles, one_cta_cap)
            if capped_tiles <= FUSED_DEQUANT_MAX_TILES:
                one_partition_tiles = capped_tiles
                one_splits = _ceil_div(num_score_tiles, capped_tiles)
        latency_one_panel = (
            total_q <= self._tiny_fused.q_per_cluster
            and latency_splits <= tiny_splits
            # The launch below uses the one-panel partition.
            and one_partition_tiles <= FUSED_DEQUANT_MAX_TILES
        )
        # Nine to sixteen queries: when one eight-query panel per CTA keeps
        # the two-panel partition depth and both halves fit one wave, the
        # halves run on separate CTAs, so no CTA issues a second panel of
        # MMAs and drains behind the first on its tensor core.
        split_one_panel = (
            total_q > self._tiny_fused.q_per_cluster
            and (fused_latency or fused_narrow)
            and (
                (fused_latency and one_partition_tiles <= latency_partition_tiles)
                or (fused_narrow and one_partition_tiles <= narrow_partition_tiles)
            )
            and one_tasks * one_splits <= self._latency_one_fused.target_clusters
        )
        # Launches of at most eight queries split the drains over both math
        # groups on partitions of up to three tiles (a four-tile partition
        # already balances whole tiles across the groups); the
        # nine-to-sixteen-query halves only on one-tile partitions.
        if (latency_one_panel and one_partition_tiles <= 3) or (
            split_one_panel and one_partition_tiles <= 1
        ):
            return self._uniform_launch(
                ScoreVariant.LATENCY_ONE_FUSED_SPLIT, one_tasks, one_splits, False
            )
        if latency_one_panel or split_one_panel:
            return self._uniform_launch(
                ScoreVariant.LATENCY_ONE_FUSED, one_tasks, one_splits, False
            )
        if fused_tiny:
            return self._uniform_launch(
                ScoreVariant.TINY_FUSED, tiny_tasks, tiny_splits, False
            )
        if fused_latency or fused_latency_tasks:
            return self._uniform_launch(
                ScoreVariant.LATENCY_FUSED, latency_tasks, latency_splits, False
            )
        if fused_narrow:
            return self._uniform_launch(
                ScoreVariant.NARROW_FUSED, narrow_tasks, narrow_splits, False
            )
        # The K dequant stage, then the persistent or tiled schedules.
        p16_tiles = self.num_tasks(
            q_lens, self._persist16.task_queries
        ) * _ceil_div(kv_block_stride, self.blocks_per_n)
        if total_q >= self.min_persistent_queries:
            return self._persistent_launch(ScoreVariant.PAIR)
        if total_q > self._tiny.q_per_cluster and p16_tiles >= (
            self._persist16.persistent_ctas * self.min_persist16_tiles_per_sm
        ):
            return self._persistent_launch(ScoreVariant.PERSIST16)
        return self._plan_tiled_workspace(q_lens, kv_block_stride)

    def _plan_tiled_workspace(
        self, q_lens: tuple[int, ...], kv_block_stride: int
    ) -> ScoreLaunch:
        """Pick a tiled variant over the E4M3 workspace (written by the K
        dequant stage) from the whole-wave cost model.

        In order: the one-panel variant when eight queries cover the launch;
        the low-latency variant for shallow partitions; the three-panel,
        56-query, five-panel and twelve-query variants when their modeled
        cost passes each variant's margin against the two- and four-panel
        schedules; the four-panel variant from 32 queries if it is no
        costlier; otherwise the two-panel variant.
        """
        total_q = sum(q_lens)
        tasks_of = lambda impl: self.num_tasks(q_lens, impl.q_per_cluster)  # noqa: E731
        narrow_tasks, narrow_splits, narrow_cost = self.host_schedule(
            tasks_of(self), kv_block_stride
        )
        wide_tasks, wide_splits, wide_cost = self._wide.host_schedule(
            tasks_of(self._wide), kv_block_stride
        )
        q12_tasks, q12_splits, q12_cost = self._q12.host_schedule(
            tasks_of(self._q12), kv_block_stride
        )
        triple_tasks, triple_splits, triple_cost = self._triple.host_schedule(
            tasks_of(self._triple), kv_block_stride
        )
        reuse_tasks, reuse_splits, reuse_cost = self._reuse.host_schedule(
            tasks_of(self._reuse), kv_block_stride
        )
        latency_tasks, latency_splits, latency_cost = self._latency.host_schedule(
            tasks_of(self._latency), kv_block_stride
        )
        tiny_tasks, tiny_splits, _ = self._tiny.host_schedule(
            tasks_of(self._tiny), kv_block_stride
        )
        mid_tasks, mid_splits, mid_cost = self._mid.host_schedule(
            tasks_of(self._mid), kv_block_stride
        )
        num_score_tiles = _ceil_div(kv_block_stride, self.blocks_per_n)
        q12_partition_tiles = _ceil_div(num_score_tiles, q12_splits)
        reuse_partition_tiles = _ceil_div(num_score_tiles, reuse_splits)
        latency_partition_tiles = _ceil_div(num_score_tiles, latency_splits)
        mid_fills_wave = mid_tasks * self.max_wave_splits >= self._mid.target_clusters
        mid_query_underfill = mid_tasks * 2 < self._mid.target_clusters
        use_mid = (
            total_q >= self._mid.q_per_cluster
            and mid_fills_wave
            and mid_query_underfill
            and self._cost_within(mid_cost, narrow_cost, self.CLEAR_GAIN)
            and self._cost_within(mid_cost, wide_cost, self.CLEAR_GAIN)
        )
        # The 56-query mode must amortize its larger prologue and improve
        # modeled work by at least ten percent against the narrow, wide,
        # and intermediate schedules.
        use_reuse = (
            total_q >= self._reuse.q_per_cluster
            and reuse_partition_tiles >= self.MIN_LONG_PARTITION_TILES
            and self._cost_within(reuse_cost, narrow_cost, self.CLEAR_GAIN)
            and self._cost_within(reuse_cost, wide_cost, self.CLEAR_GAIN)
            and self._cost_within(reuse_cost, mid_cost, self.CLEAR_GAIN)
        )
        triple_fills_wave = (
            triple_tasks * self.max_wave_splits >= self._triple.target_clusters
        )
        use_triple = (
            total_q >= self._triple.q_per_cluster
            and triple_fills_wave
            and self._cost_within(triple_cost, narrow_cost, self.SMALL_GAIN)
            and self._cost_within(triple_cost, wide_cost, self.SMALL_GAIN)
            and (
                not use_mid or self._cost_within(triple_cost, mid_cost, self.SMALL_GAIN)
            )
            and (
                not use_reuse
                or self._cost_within(triple_cost, reuse_cost, self.SMALL_GAIN)
            )
        )
        # On SM103, twelve-query panels trade two-CTA residency for a wider
        # N=192 MMA. Use them only on long partitions and within a small
        # modeled margin of both ordinary schedules; the wider MMA is not
        # credited by the accumulator-tile cost model.
        use_q12 = (
            total_q >= self._q12.q_per_cluster
            and q12_splits >= self.MIN_Q12_SPLITS
            and q12_partition_tiles >= self.MIN_LONG_PARTITION_TILES
            and self._cost_within(q12_cost, narrow_cost, self.Q12_TOLERANCE)
            and self._cost_within(q12_cost, wide_cost, self.Q12_TOLERANCE)
        )
        if total_q <= self._tiny.q_per_cluster:
            # One eight-query MMA covers the complete query extent.
            return self._uniform_launch(ScoreVariant.TINY, tiny_tasks, tiny_splits, True)
        if (
            # One CTA saves startup work only while the partition is no
            # deeper than the startup estimate used by the wave model.
            latency_partition_tiles <= self.split_startup_tiles
            and latency_splits < narrow_splits
            and self._cost_within(latency_cost, narrow_cost, self.CLEAR_GAIN)
            and self._cost_within(latency_cost, wide_cost, self.CLEAR_GAIN)
            and self._cost_within(latency_cost, triple_cost, self.CLEAR_GAIN)
            and (not use_mid or self._cost_within(latency_cost, mid_cost, self.CLEAR_GAIN))
            and (
                not use_reuse
                or self._cost_within(latency_cost, reuse_cost, self.CLEAR_GAIN)
            )
        ):
            # Shallow work keeps the aggregate four-stage/two-consumer
            # capacity in one CTA, avoiding a second allocation/prologue.
            return self._uniform_launch(
                ScoreVariant.LATENCY, latency_tasks, latency_splits, True
            )
        if use_triple:
            return self._uniform_launch(
                ScoreVariant.TRIPLE, triple_tasks, triple_splits, True
            )
        if use_reuse:
            return self._uniform_launch(ScoreVariant.REUSE, reuse_tasks, reuse_splits, True)
        if use_mid:
            return self._uniform_launch(ScoreVariant.MID, mid_tasks, mid_splits, True)
        if use_q12:
            return self._uniform_launch(ScoreVariant.Q12, q12_tasks, q12_splits, True)
        if total_q >= self._wide.q_per_cluster and wide_cost <= narrow_cost:
            return self._uniform_launch(ScoreVariant.WIDE, wide_tasks, wide_splits, True)
        return self._uniform_launch(ScoreVariant.NARROW, narrow_tasks, narrow_splits, True)

    def plan_decode(
        self, q_lens: tuple[int, ...], kv_block_stride: int
    ) -> ScoreLaunch:
        """Split-KV decode tasks (at most sixteen queries each) balanced over SMs.

        Every decode task stages its K tiles from the packed operand (fused
        dequant, no K dequant stage, on SM100 and SM103): the schedule kernel
        deals the plan's total K tiles over one wave of CTAs in proportion to
        each task's tiles, so long and short requests finish together
        (``BALANCED``). When the plan's capacity fits one wave of shallow
        partitions, the one-CTA-per-SM latency schedules (two math groups per
        CTA) run it; otherwise the streaming schedules (two or three CTAs per
        SM) hide each other's staging.
        """
        max_q = max(q_lens)
        tiles_per_task = _ceil_div(kv_block_stride, self.blocks_per_n)
        one_panel = max_q <= self._tiny_fused.q_per_cluster
        if not self.sm103_schedules:
            # SM100 CTAs hold one SM each (three register-reduce math groups):
            # the fused tiled schedules of one or two panels.
            variant = ScoreVariant.TINY_FUSED if one_panel else ScoreVariant.NARROW_FUSED
            impl = self._variants[variant]
            tasks = self.num_tasks(q_lens, impl.q_per_cluster)
            return ScoreLaunch(
                variant=variant,
                task_queries=impl.q_per_cluster,
                tile_centers=impl.n_block_size,
                mode=ScheduleMode.BALANCED,
                grid_x=impl.target_clusters + tasks,
                grid_y=1,
                target=impl.target_clusters,
                k_dequant=False,
            )
        if one_panel:
            pipelined = ScoreVariant.TINY_FUSED_Q4
            if kv_block_stride > SELECTOR_ROOM_MIN_STRIDE:
                # Keyed on the TopK tier that follows (as the selector room),
                # not on this step's lengths.
                pipelined = ScoreVariant.TINY_FUSED_LA_T3
            if max_q == 1:
                # Single-query requests (decode): the one-query panel, three
                # ring-staged CTAs per SM above the 4096-block tier. When the
                # plan's capacity gives the CTAs long shares (more than
                # SEGMENT_MIN_SHARE_TILES each), segmented CTAs deal them
                # evenly across requests; shorter shares keep the
                # one-request CTAs, which carry no segment bookkeeping.
                # Keyed on the capacity and the task count, not on this
                # step's lengths.
                above = pipelined == ScoreVariant.TINY_FUSED_LA_T3
                pipelined = ScoreVariant.TINY_FUSED_LA1_T3 if above else ScoreVariant.TINY_FUSED_Q1
                share = _ceil_div(
                    len(q_lens) * tiles_per_task, self._variants[pipelined].target_clusters
                )
                if share > SEGMENT_MIN_SHARE_TILES:
                    pipelined = (
                        ScoreVariant.TINY_FUSED_LA1_T3_SEG if above else ScoreVariant.TINY_FUSED_Q1_SEG
                    )
            ring_choice = {
                ScoreVariant.TINY_FUSED_Q4: ScoreVariant.TINY_FUSED_Q4_RC,
                ScoreVariant.TINY_FUSED_Q1: ScoreVariant.TINY_FUSED_Q1_RC,
                ScoreVariant.TINY_FUSED_Q1_SEG: ScoreVariant.TINY_FUSED_Q1_SEG_RC,
            }
            if self.one_panel_decode and pipelined in ring_choice:
                # On the 4096-block tier the CTAs choose the ring from their
                # own work entries once the plan's capacity share can reach
                # RING_MIN_CTA_TILES tiles per CTA; plans of fewer tasks keep
                # the register-staged panels unchanged. Keyed on the task
                # count and the TopK tier, not on this step's lengths.
                rc_impl = self._variants[ring_choice[pipelined]]
                rc_share = _ceil_div(
                    self.num_tasks(q_lens, rc_impl.q_per_cluster) * tiles_per_task,
                    rc_impl.target_clusters,
                )
                if rc_share >= RING_MIN_CTA_TILES:
                    pipelined = ring_choice[pipelined]
            wide = ScoreVariant.TINY_FUSED_SEQ
            if (
                self.one_panel_decode
                and kv_block_stride > SELECTOR_ROOM_MIN_STRIDE
                and sum(1 for q in q_lens if q > 0) >= RING_DECODE_MIN_TASKS
            ):
                # Plans of at least RING_DECODE_MIN_TASKS requests of five to
                # eight queries above the 4096-block tier stream through the
                # ring-staged eight-query panel (the four-query panel's ring
                # tier). Keyed on the TopK tier and the request count, not on
                # this step's lengths.
                wide = ScoreVariant.TINY_FUSED_LA8
            latency, latency_split, streaming = (
                ScoreVariant.LATENCY_ONE_FUSED,
                ScoreVariant.LATENCY_ONE_FUSED_SPLIT,
                pipelined
                if max_q <= PIPELINE_MAX_QUERIES
                else wide,
            )
            if self.one_panel_decode and len(q_lens) == 1 and max_q > PIPELINE_MAX_QUERIES:
                # One request of five to eight queries (the bs=1 eight-query
                # decode shape): the same schedules with the per-thread staging.
                latency, latency_split, streaming = (
                    ScoreVariant.LATENCY_ONE_FUSED_THREADS,
                    ScoreVariant.LATENCY_ONE_FUSED_SPLIT_THREADS,
                    ScoreVariant.TINY_FUSED_SEQ_THREADS,
                )
        else:
            latency, latency_split, streaming = (
                ScoreVariant.LATENCY_FUSED,
                None,
                ScoreVariant.NARROW_FUSED,
            )
        latency_impl = self._variants[latency]
        tasks = self.num_tasks(q_lens, latency_impl.q_per_cluster)
        capacity_tiles = tasks * tiles_per_task
        shallow = capacity_tiles <= latency_impl.target_clusters * FUSED_DEQUANT_MAX_TILES
        if shallow:
            variant = latency
            if (
                latency_split is not None
                and _ceil_div(capacity_tiles, latency_impl.target_clusters) <= 3
            ):
                variant = latency_split
        else:
            variant = streaming
        return self._balanced_launch(variant, q_lens, kv_block_stride)

    def _balanced_launch(
        self,
        variant: ScoreVariant,
        q_lens: tuple[int, ...],
        kv_block_stride: int = 0,
    ) -> ScoreLaunch:
        """``BALANCED`` launch of ``variant``.

        The schedule deals chunk = ceil(total tiles / target) tiles per CTA
        and gives every task ceil(tiles / chunk) CTAs, so up to target + tasks
        CTAs hold work.

        The one-CTA-per-SM latency schedules of two panels, and of one panel
        over more query rows than the selector-room bound, deal over all
        resident CTAs (target = resident CTAs, grid = target + tasks): their
        grid's last CTAs wait for a free SM, which holds the dependent
        selector back until this grid's CTAs have started, and dealing over
        fewer CTAs only deepens their partitions.

        The other schedules deal over target_clusters - tasks so every dealt
        CTA is resident at once (no CTA waits behind a full one for a second
        wave); when that would halve the dealing width, the width stays at
        half the resident CTAs instead. Streaming launches of many tasks
        whose TopK tier is the 4096-block one hold back half a CTA per task
        instead of one: their requests rarely span many CTAs each, so a full
        CTA per task would only deepen every partition. Keyed on the task
        count and the TopK tier that follows, not on this step's lengths.
        """
        impl = self._variants[variant]
        tasks = self.num_tasks(q_lens, impl.q_per_cluster)
        resident = impl.target_clusters
        total_q = sum(q_lens)
        above_tier = kv_block_stride > SELECTOR_ROOM_MIN_STRIDE
        selector_room = above_tier and total_q <= self._tiny_fused.q_per_cluster
        # A per-thread staging variant deals exactly as its schedule.
        schedule = _THREAD_STAGING_SCHEDULE.get(variant, variant)
        if (
            self.sm103_schedules
            and above_tier
            and schedule
            in (
                ScoreVariant.TINY_FUSED_LA1_T3,
                ScoreVariant.TINY_FUSED_LA1_T3_SEG,
            )
        ):
            uniform = self._uniform_decode_launch(variant, tasks)
            if uniform is not None:
                return uniform
        if schedule == ScoreVariant.LATENCY_FUSED or (
            schedule == ScoreVariant.LATENCY_ONE_FUSED and not selector_room
        ):
            return ScoreLaunch(
                variant=variant,
                task_queries=impl.q_per_cluster,
                tile_centers=impl.n_block_size,
                mode=ScheduleMode.BALANCED,
                grid_x=impl.target_clusters + tasks,
                grid_y=1,
                target=impl.target_clusters,
                k_dequant=False,
            )
        if selector_room and schedule in (
            ScoreVariant.LATENCY_ONE_FUSED,
            ScoreVariant.LATENCY_ONE_FUSED_SPLIT,
            ScoreVariant.TINY_FUSED,
            ScoreVariant.TINY_FUSED_SEQ,
            ScoreVariant.TINY_FUSED_Q4,
            ScoreVariant.TINY_FUSED_Q1,
            ScoreVariant.TINY_FUSED_LA1_T3,
            ScoreVariant.TINY_FUSED_Q1_SEG,
            ScoreVariant.TINY_FUSED_LA1_T3_SEG,
            ScoreVariant.TINY_FUSED_LA_T3,
            ScoreVariant.TINY_FUSED_LA8,
            ScoreVariant.TINY_FUSED_Q4_RC,
            ScoreVariant.TINY_FUSED_Q1_RC,
            ScoreVariant.TINY_FUSED_Q1_SEG_RC,
        ):
            # The selector that follows a one-panel launch above the
            # 4096-block tier runs one CTA per query row: the grid leaves one
            # CTA slot per selector row free (an SM on the one-CTA-per-SM
            # schedules), so every selector CTA launches and sets up under
            # the PDL wait instead of behind the score CTAs. Keyed on the TopK
            # tier that follows (strides above the 4096-block tier), not on
            # this step's lengths.
            resident = max(resident - total_q, 1)
        # The eight-query ring panel and the two-panel streaming schedule
        # (nine to sixteen queries) take the same whole-wave exact deal on
        # SM103: their plain deal over half the resident CTAs (or one wave of
        # roughly one CTA per task) leaves the uneven long requests' chunks
        # on the critical path.
        wave_dealt = schedule == ScoreVariant.TINY_FUSED_LA_T3 or (
            self.sm103_schedules
            and schedule in (ScoreVariant.TINY_FUSED_LA8, ScoreVariant.NARROW_FUSED)
        )
        tier_1m = _topk_tier(kv_block_stride) >= RING_EXACT_MIN_TIER
        if (
            wave_dealt
            and above_tier
            and (
                2 * tasks > impl.target_clusters
                # At the 1M-token tier the two-panel schedule takes the
                # exact deal from RING_DECODE_MIN_TASKS tasks on as well:
                # the plain deal over resident - tasks CTAs leaves its
                # longest chunks a quarter above the exact deal's.
                or (
                    tier_1m
                    and schedule == ScoreVariant.NARROW_FUSED
                    and tasks >= RING_DECODE_MIN_TASKS
                )
            )
        ):
            # Many requests above the 4096-block tier on the four-query ring
            # panel: the half-resident plain deal would leave chunks of twice
            # the even share (a long request's CTAs, or one CTA per task when
            # tasks exceed the width). Deal exactly over whole waves of the
            # resident CTAs, at least four times the tasks: the smallest
            # chunk whose per-task CTA counts fit the grid, so chunks stay
            # short and the waves level the uneven requests. Keyed on the
            # task count and the TopK tier, not on this step's lengths.
            per_task = WAVE_DEAL_CTAS_PER_TASK_1M if tier_1m else WAVE_DEAL_CTAS_PER_TASK
            ctas = impl.target_clusters * _ceil_div(per_task * tasks, impl.target_clusters)
            return ScoreLaunch(
                variant=variant,
                task_queries=impl.q_per_cluster,
                tile_centers=impl.n_block_size,
                mode=ScheduleMode.BALANCED_EXACT,
                grid_x=ctas,
                grid_y=1,
                target=ctas,
                k_dequant=False,
            )
        if impl.segmented or (schedule in _EXACT_DEAL_SCHEDULES and tasks < resident):
            # Streaming one-panel decode deals over exactly the resident CTAs,
            # so no dealt CTA waits for a second wave: segmented CTAs take
            # even shares of the concatenated tiles (``SEGMENTED``), the others
            # the smallest chunk whose per-task CTA counts fit the CTAs
            # (``BALANCED_EXACT``). Keyed on the task count, not on this
            # step's lengths.
            # A segmented grid also keeps one CTA per task beyond the tasks,
            # which its exact-dealing fallback needs.
            ctas = max(resident, tasks + 1) if impl.segmented else resident
            if impl.segmented and above_tier and 2 * tasks > resident:
                # Many requests above the 4096-block tier: whole waves of the
                # resident CTAs, at least twice the tasks, so the even shares
                # stay short and the exact-dealing fallback (some CTA would
                # cross more than SEGMENT_MAX_ENTRIES tasks) can still split
                # the long requests instead of giving each one CTA. Keyed on
                # the task count and the TopK tier, not on this step's lengths.
                ctas = resident * _ceil_div(2 * tasks, resident)
            return ScoreLaunch(
                variant=variant,
                task_queries=impl.q_per_cluster,
                tile_centers=impl.n_block_size,
                mode=ScheduleMode.SEGMENTED if impl.segmented else ScheduleMode.BALANCED_EXACT,
                grid_x=ctas,
                grid_y=1,
                target=ctas,
                k_dequant=False,
            )
        if (
            schedule == ScoreVariant.TINY_FUSED_LA_T3
            and _topk_tier(kv_block_stride) >= RING_EXACT_MIN_TIER
            and tasks >= RING_DECODE_MIN_TASKS
            and 2 * tasks <= resident
        ):
            # Many-request four-query steps at the 1M-token tier that fit one
            # wave: the plain deal over resident - tasks CTAs leaves the
            # longest tasks chunks above the exact deal's, which fits every
            # task's CTAs into the resident CTAs. Keyed on the task count and
            # the TopK tier, not on this step's lengths.
            return ScoreLaunch(
                variant=variant,
                task_queries=impl.q_per_cluster,
                tile_centers=impl.n_block_size,
                mode=ScheduleMode.BALANCED_EXACT,
                grid_x=resident,
                grid_y=1,
                target=resident,
                k_dequant=False,
            )
        held = tasks
        if (
            schedule
            in (
                ScoreVariant.TINY_FUSED,
                ScoreVariant.TINY_FUSED_SEQ,
                ScoreVariant.TINY_FUSED_Q4,
                ScoreVariant.TINY_FUSED_Q1,
                ScoreVariant.TINY_FUSED_LA1_T3,
                ScoreVariant.TINY_FUSED_LA_T3,
                ScoreVariant.TINY_FUSED_LA8,
                ScoreVariant.TINY_FUSED_Q4_RC,
                ScoreVariant.TINY_FUSED_Q1_RC,
                ScoreVariant.NARROW_FUSED,
            )
            and not above_tier
            and tasks > impl.target_clusters // 16
        ):
            held = (tasks + 1) // 2
        target = max(resident - held, (impl.target_clusters + 1) // 2, 1)
        if impl.num_math_wgs > 1 and not impl.split_drain_queries and impl.kblock_split:
            # Math groups that drain alternate tiles share each K-half slot's
            # barrier phase with the next group of the slot; a CTA of fewer
            # than two full groups never reuses a slot across groups.
            chunk = _ceil_div(tasks * _ceil_div(kv_block_stride, self.blocks_per_n), target)
            assert chunk < 2 * FUSED_DEQUANT_MAX_TILES, (
                "alternate-drain decode CTAs must own fewer than two full tile groups"
            )
        return ScoreLaunch(
            variant=variant,
            task_queries=impl.q_per_cluster,
            tile_centers=impl.n_block_size,
            mode=ScheduleMode.BALANCED,
            grid_x=target + tasks,
            grid_y=1,
            target=target,
            k_dequant=False,
        )

    def _uniform_decode_launch(
        self, variant: ScoreVariant, tasks: int
    ) -> ScoreLaunch | None:
        """Longest-first ``UNIFORM`` launch of a many-request ring decode plan.

        Above the 4096-block tier, the one-query ring panel (segmented or
        not) from one task per resident CTA on splits every task into the same
        number of partitions; the schedule orders the tasks longest first and
        the flat grid (``launch``) starts their CTAs in that order. Keyed on
        the task count, the TopK tier and the SM count, not on this step's
        lengths; returns None for the other plans.
        """
        variant = ScoreVariant.TINY_FUSED_LA1_T3
        impl = self._variants[variant]
        resident = impl.target_clusters
        if tasks < resident:
            return None
        splits = _ceil_div(UNIFORM_DECODE_CTAS_PER_RESIDENT * resident, tasks)
        splits = min(max(splits, UNIFORM_DECODE_MIN_SPLITS), UNIFORM_DECODE_MAX_SPLITS)
        return ScoreLaunch(
            variant=variant,
            task_queries=impl.q_per_cluster,
            tile_centers=impl.n_block_size,
            mode=ScheduleMode.UNIFORM,
            grid_x=tasks,
            grid_y=splits,
            target=0,
            k_dequant=False,
        )

    # ------------------------------------------------------------------
    # Launch
    # ------------------------------------------------------------------

    @cute.jit
    def launch(
        self,
        variant: cutlass.Int32,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mTopkScore: cute.Tensor,
        mWork: cute.Tensor,
        mTasks: cute.Tensor,
        mPersistWork: cute.Tensor,
        num_tasks: cutlass.Int32,
        sm_scale: cutlass.Float32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        mKPacked: cute.Tensor,
        mKScale: cute.Tensor,
        mPageTable: cute.Tensor,
        k_page_stride: cutlass.Int32,
        scale_page_stride: cutlass.Int32,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        stream: cuda.CUstream = None,
        variants: cutlass.Constexpr = None,
    ):
        """Launch ``variant`` (a ``ScoreVariant``) on the plan's work tables.

        ``variants`` limits the variants this call site compiles (all when
        None); the plan only selects variants of the call site's family.
        """
        tiled = _compiled_variants(
            variants,
            (
                ScoreVariant.NARROW,
                ScoreVariant.WIDE,
                ScoreVariant.Q12,
                ScoreVariant.TRIPLE,
                ScoreVariant.REUSE,
                ScoreVariant.LATENCY,
                ScoreVariant.TINY,
                ScoreVariant.MID,
            )
        )
        fused = _compiled_variants(
            variants,
            (
                ScoreVariant.TINY_FUSED,
                ScoreVariant.NARROW_FUSED,
                ScoreVariant.LATENCY_FUSED,
                ScoreVariant.LATENCY_ONE_FUSED,
                ScoreVariant.LATENCY_ONE_FUSED_SPLIT,
            )
        )
        persistent = _compiled_variants(
            variants, (ScoreVariant.PAIR, ScoreVariant.PERSIST16)
        )
        clusters = _compiled_variants(variants, _CLUSTER_VARIANT_ORDER)
        for candidate in cutlass.range_constexpr(len(tiled)):
            if variant == cutlass.Int32(int(tiled[candidate])):
                self._variants[tiled[candidate]]._launch(
                    mQ, mK, mTopkScore, mWork, sm_scale, grid_x, grid_y, stream
                )
        for candidate in cutlass.range_constexpr(len(fused)):
            if variant == cutlass.Int32(int(fused[candidate])):
                self._variants[fused[candidate]]._launch(
                    mQ, mK, mTopkScore, mWork, sm_scale, grid_x, grid_y,
                    stream, mKPacked, mKScale, mPageTable, k_page_stride,
                    scale_page_stride,
                )
        if cutlass.const_expr(self.one_panel_decode and ScoreVariant.TINY_FUSED in fused):
            # The SM103 one-panel decode variants share TINY_FUSED's call
            # sites (SM100 and contiguous plans compile only the fused
            # variants above); first the sequential one.
            if variant == cutlass.Int32(int(ScoreVariant.TINY_FUSED_SEQ)):
                self._tiny_fused_seq._launch(
                    mQ, mK, mTopkScore, mWork, sm_scale, grid_x, grid_y,
                    stream, mKPacked, mKScale, mPageTable, k_page_stride,
                    scale_page_stride,
                )
            # So do the four-query one-panel variants.
            if variant == cutlass.Int32(int(ScoreVariant.TINY_FUSED_Q4)):
                self._tiny_fused_q4._launch(
                    mQ, mK, mTopkScore, mWork, sm_scale, grid_x, grid_y,
                    stream, mKPacked, mKScale, mPageTable, k_page_stride,
                    scale_page_stride,
                )
            # And the one-query panel variants.
            if variant == cutlass.Int32(int(ScoreVariant.TINY_FUSED_Q1)):
                self._tiny_fused_q1._launch(
                    mQ, mK, mTopkScore, mWork, sm_scale, grid_x, grid_y,
                    stream, mKPacked, mKScale, mPageTable, k_page_stride,
                    scale_page_stride,
                )
            # The three-CTA one-query ring panel runs flat grids: CTA x runs
            # work entry x, so the longest-first ``UNIFORM`` partitions of a
            # task launch together (the other modes' grids are one row
            # already).
            if variant == cutlass.Int32(int(ScoreVariant.TINY_FUSED_LA1_T3)):
                self._tiny_fused_la1_t3._launch(
                    mQ, mK, mTopkScore, mWork, sm_scale, grid_x * grid_y,
                    cutlass.Int32(1), stream, mKPacked, mKScale, mPageTable,
                    k_page_stride, scale_page_stride,
                )
            if variant == cutlass.Int32(int(ScoreVariant.TINY_FUSED_Q1_SEG)):
                self._tiny_fused_q1_seg._launch(
                    mQ, mK, mTopkScore, mWork, sm_scale, grid_x, grid_y,
                    stream, mKPacked, mKScale, mPageTable, k_page_stride,
                    scale_page_stride,
                )
            if variant == cutlass.Int32(int(ScoreVariant.TINY_FUSED_LA1_T3_SEG)):
                self._tiny_fused_la1_t3_seg._launch(
                    mQ, mK, mTopkScore, mWork, sm_scale, grid_x, grid_y,
                    stream, mKPacked, mKScale, mPageTable, k_page_stride,
                    scale_page_stride,
                )
            if variant == cutlass.Int32(int(ScoreVariant.TINY_FUSED_LA_T3)):
                self._tiny_fused_la_t3._launch(
                    mQ, mK, mTopkScore, mWork, sm_scale, grid_x, grid_y,
                    stream, mKPacked, mKScale, mPageTable, k_page_stride,
                    scale_page_stride,
                )
            # The 4096-tier panels with the per-CTA ring choice.
            if variant == cutlass.Int32(int(ScoreVariant.TINY_FUSED_Q4_RC)):
                self._tiny_fused_q4_rc._launch(
                    mQ, mK, mTopkScore, mWork, sm_scale, grid_x, grid_y,
                    stream, mKPacked, mKScale, mPageTable, k_page_stride,
                    scale_page_stride,
                )
            if variant == cutlass.Int32(int(ScoreVariant.TINY_FUSED_Q1_RC)):
                self._tiny_fused_q1_rc._launch(
                    mQ, mK, mTopkScore, mWork, sm_scale, grid_x, grid_y,
                    stream, mKPacked, mKScale, mPageTable, k_page_stride,
                    scale_page_stride,
                )
            if variant == cutlass.Int32(int(ScoreVariant.TINY_FUSED_Q1_SEG_RC)):
                self._tiny_fused_q1_seg_rc._launch(
                    mQ, mK, mTopkScore, mWork, sm_scale, grid_x, grid_y,
                    stream, mKPacked, mKScale, mPageTable, k_page_stride,
                    scale_page_stride,
                )
            if variant == cutlass.Int32(int(ScoreVariant.TINY_FUSED_LA8)):
                self._tiny_fused_la8._launch(
                    mQ, mK, mTopkScore, mWork, sm_scale, grid_x, grid_y,
                    stream, mKPacked, mKScale, mPageTable, k_page_stride,
                    scale_page_stride,
                )
        if cutlass.const_expr(self.sm103_schedules):
            for candidate in cutlass.range_constexpr(len(persistent)):
                if variant == cutlass.Int32(int(persistent[candidate])):
                    self._variants[persistent[candidate]]._launch_persistent(
                        mQ, mK, mTopkScore, mTasks, mPersistWork, num_tasks,
                        sm_scale, stream,
                    )
        if cutlass.const_expr(self.cluster_select_enabled):
            for candidate in cutlass.range_constexpr(len(clusters)):
                cluster = clusters[candidate]
                if variant == cutlass.Int32(int(cluster)):
                    self._variants[cluster]._launch(
                        mQ, mK, mTopkScore, mWork, sm_scale, grid_x, grid_y,
                        stream, mKPacked, mKScale, mPageTable, k_page_stride,
                        scale_page_stride, mTopkIdx, mTopkLength,
                    )
        if cutlass.const_expr(self.one_panel_decode and ScoreVariant.TINY_FUSED in fused):
            # The per-thread staging variants of the eight-query single-request
            # decode launch share TINY_FUSED's call sites too; they are
            # issued after every other schedule of the call site.
            if variant == cutlass.Int32(int(ScoreVariant.LATENCY_ONE_FUSED_THREADS)):
                self._latency_one_fused_threads._launch(
                    mQ, mK, mTopkScore, mWork, sm_scale, grid_x, grid_y,
                    stream, mKPacked, mKScale, mPageTable, k_page_stride,
                    scale_page_stride,
                )
            if variant == cutlass.Int32(
                int(ScoreVariant.LATENCY_ONE_FUSED_SPLIT_THREADS)
            ):
                self._latency_one_fused_split_threads._launch(
                    mQ, mK, mTopkScore, mWork, sm_scale, grid_x, grid_y,
                    stream, mKPacked, mKScale, mPageTable, k_page_stride,
                    scale_page_stride,
                )
            if variant == cutlass.Int32(int(ScoreVariant.TINY_FUSED_SEQ_THREADS)):
                self._tiny_fused_seq_threads._launch(
                    mQ, mK, mTopkScore, mWork, sm_scale, grid_x, grid_y,
                    stream, mKPacked, mKScale, mPageTable, k_page_stride,
                    scale_page_stride,
                )


__all__ = ["InferenceIndexerGemmSm100", "ScoreLaunch", "ScoreVariant"]
