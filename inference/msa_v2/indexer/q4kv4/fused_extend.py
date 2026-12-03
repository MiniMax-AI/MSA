# ruff: noqa: PLR0402, PLR1730
# Keep the project CuTe imports and explicit DSL control flow.
"""Persistent paged NVFP4 P32 index scores with the exact TopK selected by dedicated select warps (SM103).

The thirty-two-query family of ``_Q4PersistentSm100`` (four eight-query panels, the same MMA / K / Q / scale
roles and therefore bitwise the same scores) without a score table, on 896 threads:

* drain warps 0-7 (eight head-max loads per TMEM round trip; four when a segment has fewer than four live panels)
  only turn every K tile's center maxima into ring entries (``center maximum * scale`` rounded once to FP16 with
  saturation, the rows s and s + 16 of one select warp in one word, which the select warp orders exactly as the FP16
  score table would hold and order them; the block id is the position) and push them through a shared-memory key ring
  of 32 blocks per row and stage, split into two halves (panels 0 / 2 and 1 / 3) with their own full / empty
  mbarriers: within a tile each half is written by one drain group and read by eight select warps, so the
  two drain groups never wait for each other. A drain group releases both of a tile's accumulator stages before it
  waits for its ring half-stage, so ring back-pressure stalls the drain's stores, not the score MMA;
* select warps 12-27 (sixteen, two rows each: rows s and s + 16) take each stage, release it, and select their
  rows online (``fused_extend_select``, the exact selection library; on-chip selection: one ballot per row and
  tile, a gate that only rises to an exact cut of blocks already scored, an exact compaction when a buffer fills);
  every select warp also quantizes Q (the two-kernel Q role, one half of one (panel, K step) unit each);
* the segment finishes (exact cut, emit) and the piece merge of split tasks run on the select warps while the drains
  already fill the ring with the next segment; nothing of the selection runs on the drain;
* the score MMA reads matrix A (the K tile) from Tensor Memory. The scale-transposition warp copies each
  K tile from its K stage into one of two TMEM A buffers (``tcgen05.cp``, the MMA's own shared-memory descriptors), next
  to the tile's K scales, so the four panel jobs of a tile read only their Q panel from shared memory (the same MMAs,
  operands and accumulation order as the shared-memory form); the K stage is released as soon as those copies
  complete, so the K producer runs ahead by the K stages' worth of tiles instead of waiting for each tile's MMAs.

Piece merge (a task that the persistent ranges split over several CTAs, ``_pieces_sorted``): every piece cuts each row
exactly to at most 128 keys (a superset of its local top-``need``), sorts them and publishes the ascending 128-key list,
then arrives on a self-resetting counter; the last arriver merges the other pieces' lists into its own with bitonic
merges (the 128 largest of two sorted lists; after the first batch the list with the largest key goes next, and a list
whose largest key is below the running ``need``-th key is skipped, unloaded once the lists' largest keys are known) and
emits the ``need`` largest keys. A task split over exactly two pieces (``_pieces_pair``) sorts nothing: each piece
publishes a stable cut of at most ``PAIR_CAPACITY`` keys in block order, and the last arriver cuts the union exactly and
emits it piece by piece. Up to ``SINGLE_LEVEL_PIECES`` pieces merge at their last arriver; longer rows use a two-level
tree (group counters per group-first slot; the group's last arriver publishes the group's result into the group's first
slot and arrives on the row counter). Targets, slots and group counters follow from the CTA ranges by O(1) arithmetic on
device; no CTA waits for another.

Every task walks its K tiles in ascending block order (the score GEMM's own order); no step depends on how the
scores are distributed.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from inference.msa_v2.indexer.common.schedule import (
    PERSIST_WORDS,
    TASK_PAGE_ROW,
    TASK_Q_BEGIN,
    TASK_Q_END,
    TASK_Q_START,
    TASK_SCORE_START,
    TASK_SEQ_K,
    TASK_TILE_PREFIX,
    TASK_TILES,
    TASK_WORDS,
)
from inference.msa_v2.indexer.common.nvfp4_mma import (
    ld_shared_u32,
    shared_address,
    tcgen05_fence_after,
    tcgen05_fence_before,
    tmem_alloc_warp,
    tmem_dealloc_warp,
)
from inference.msa_v2.indexer.q4kv4.score import (
    ACC_FREE,
    ACC_FULL,
    K_FREE,
    K_LOADED,
    K_READY,
    Q_FREE,
    Q_FULL,
    SMEM_CAPACITY,
    _issue_head_max_sm103_x4,
    _prefetch_l1,
    _Q4PersistentSm100,
    _release_tied8,
    _load_q32_global_na,
    _store_shared_pair,
    _store_shared_u8,
    _wait_head_max_x4,
    _wait_head_max_x8,
)
from inference.msa_v2.indexer.q4kv4.fused_extend_select import (
    MEDIAN_ACCEPT,
    ExactTopkSelect,
    atom_add_gpu,
    fence_acq_rel_gpu,
    global_address,
    keep_store_addr_u32,
    lanemask_lt,
    ld_relaxed_gpu,
    ld_relaxed_gpu_v4_u32_if,
    red_max_gpu,
    st_global,
    shfl_bfly_u32,
    shfl_idx_u32,
    smem_address,
    st_global_v4_b32,
    st_relaxed_gpu,
    umax32,
    warp_barrier,
    _redux_u32,
)

@dsl_user_op
def _issue_head_max_x8_shared(base, t0, t1, t2, t3, t4, t5, t6, t7, *, loc=None, ip=None):
    """The eight head-max loads of one eight-query job (``base`` + 16 k) without the wait, passing eight values through
    unchanged (tied operands, so work on them is scheduled after the loads). Only each load's reduction is read; every
    load has its own sixteen staging registers (a load's destination registers are undefined until ``tcgen05.wait::ld``,
    so loads in flight together never share them): eight loads in flight hold 8 * 17 registers."""
    decls = " ".join(f".reg .f32 s{k}_<16>;" for k in range(8))
    loads = " ".join(
        f"add.u32 tad, $16, {16 * k}; tcgen05.ld.red.sync.aligned.32x32b.x16.max.f32 "
        + "{" + ", ".join(f"s{k}_{i}" for i in range(16)) + "}"
        + f", ${k}, [tad];"
        for k in range(8)
    )
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 16),
        [cutlass.Int32(base).ir_value(loc=loc, ip=ip)]
        + [cutlass.Float32(t).ir_value(loc=loc, ip=ip) for t in (t0, t1, t2, t3, t4, t5, t6, t7)],
        f"{{ .reg .b32 tad; {decls} {loads} }}",
        ",".join(["=f"] * 16) + ",r," + ",".join(str(i) for i in range(8, 16)),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(16)]


@dsl_user_op
def _wait_hinted_at(bar_addr, phase, ns: int, *, loc=None, ip=None):
    """Wait for the phase of parity ``phase`` of the shared mbarrier at shared address ``bar_addr`` with ``try_wait``
    and a suspend-time hint of ``ns``: the waiting warp is suspended until the phase completes (or the hint expires,
    then it waits again) instead of re-polling, so its scheduler's issue slots go to the warps sharing it."""
    llvm.inline_asm(
        None,
        [cutlass.Int32(bar_addr).ir_value(loc=loc, ip=ip), cutlass.Int32(phase).ir_value(loc=loc, ip=ip)],
        "{ .reg .pred P1; LAB_WAIT: "
        f"mbarrier.try_wait.parity.shared::cta.b64 P1, [$0], $1, {int(ns)}; "
        "@P1 bra.uni DONE; bra.uni LAB_WAIT; DONE: }",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _wait_spin_at(bar_addr, phase, *, loc=None, ip=None):
    """Wait for the phase of parity ``phase`` of the shared mbarrier at shared address ``bar_addr`` with ``try_wait``
    and no suspend-time hint."""
    llvm.inline_asm(
        None,
        [cutlass.Int32(bar_addr).ir_value(loc=loc, ip=ip), cutlass.Int32(phase).ir_value(loc=loc, ip=ip)],
        "{ .reg .pred P1; LAB_WAIT: mbarrier.try_wait.parity.shared::cta.b64 P1, [$0], $1; "
        "@P1 bra.uni DONE; bra.uni LAB_WAIT; DONE: }",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_v4(address, v0, v1, v2, v3, *, loc=None, ip=None):
    """``st.shared.v4.b32`` of four words at shared byte address ``address`` (16-byte aligned)."""
    llvm.inline_asm(
        None,
        [cutlass.Int32(address).ir_value(loc=loc, ip=ip)]
        + [cutlass.Uint32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _commit_arrive(bar_addr, *, loc=None, ip=None):
    """``tcgen05.commit`` of the issuing thread's prior asynchronous tcgen05 operations to the shared mbarrier at
    shared address ``bar_addr`` (one arrival once they complete)."""
    llvm.inline_asm(
        None,
        [cutlass.Int32(bar_addr).ir_value(loc=loc, ip=ip)],
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$0];",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _half2_sat(a, b, *, loc=None, ip=None):
    """Two FP32 scores rounded once to FP16 with saturation (``cvt.rn.satfinite.f16x2.f32``), ``a`` in [31:16] and ``b``
    in [15:0]: an input of magnitude above 65504, infinities included, becomes +-65504 and any other input is rounded
    to nearest, i.e. the clamp-then-round value of the FP16 score table (NaN stays NaN; ``_half2_order`` maps it)."""
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [cutlass.Float32(a).ir_value(loc=loc, ip=ip), cutlass.Float32(b).ir_value(loc=loc, ip=ip)],
            "cvt.rn.satfinite.f16x2.f32 $0, $1, $2;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _hmax2(a, b, *, loc=None, ip=None):
    """``max.f16x2``: per half, the larger value (a NaN half yields the other operand's half, as ``max.f32``)."""
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [cutlass.Uint32(a).ir_value(loc=loc, ip=ip), cutlass.Uint32(b).ir_value(loc=loc, ip=ip)],
            "max.f16x2 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _half2_scaled(hi, lo, scale, *, loc=None, ip=None):
    """``_half2_sat(hi * scale, lo * scale)``: both products by one ``mul.rn.f32x2`` (each rounded as ``mul.rn.f32``),
    then rounded once to FP16 with saturation, ``hi`` in [31:16] and ``lo`` in [15:0]."""
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [cutlass.Float32(hi).ir_value(loc=loc, ip=ip), cutlass.Float32(lo).ir_value(loc=loc, ip=ip),
             cutlass.Float32(scale).ir_value(loc=loc, ip=ip)],
            "{ .reg .b64 x, s, y; .reg .f32 h, l; mov.b64 x, {$2, $1}; mov.b64 s, {$3, $3}; "
            "mul.rn.f32x2 y, x, s; mov.b64 {l, h}, y; cvt.rn.satfinite.f16x2.f32 $0, h, l; }",
            "=r,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _arrive_at(bar_addr, off: int = 0, *, loc=None, ip=None):
    """``mbarrier.arrive`` on the shared mbarrier at shared byte address ``bar_addr + off`` (``off``: a constant)."""
    llvm.inline_asm(
        None,
        [cutlass.Int32(bar_addr).ir_value(loc=loc, ip=ip)],
        f"mbarrier.arrive.shared::cta.b64 _, [$0+{int(off)}];",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mma_job_tmem_at(free_bar, free_phase, d_tmem, a_t0, a_t1, b0, b1, sfa0, sfa1, sfb0, sfb1, commit_bar, *, loc=None,
                     ip=None):
    """One eight-query job of a P32 tile with the K operand (matrix A) read from Tensor Memory: wait for the
    accumulator stage's release (``free_bar`` / ``free_phase``), issue the two K steps' ``kind::mxf4nvf4`` MMAs (step 0
    overwrites the accumulator, step 1 accumulates; ``a_t0`` / ``a_t1``: the TMEM addresses of the tile's two K steps,
    copied there by ``_cp_a_128x256b``; ``b0`` / ``b1``: the Q panel's shared-memory descriptors), then commit on
    ``commit_bar``. The same MMAs, instruction descriptor, scales and commit as the two-kernel score GEMM's job; only
    matrix A comes from Tensor Memory, so the job reads 4 KB of shared memory per K step (the Q panel) instead of
    8 KB."""
    llvm.inline_asm(
        None,
        [cutlass.Int32(free_bar).ir_value(loc=loc, ip=ip), cutlass.Int32(free_phase).ir_value(loc=loc, ip=ip),
         cutlass.Int32(d_tmem).ir_value(loc=loc, ip=ip),
         cutlass.Int32(a_t0).ir_value(loc=loc, ip=ip), cutlass.Int32(a_t1).ir_value(loc=loc, ip=ip),
         cutlass.Int64(b0).ir_value(loc=loc, ip=ip), cutlass.Int64(b1).ir_value(loc=loc, ip=ip),
         cutlass.Int32(sfa0).ir_value(loc=loc, ip=ip), cutlass.Int32(sfa1).ir_value(loc=loc, ip=ip),
         cutlass.Int32(sfb0).ir_value(loc=loc, ip=ip), cutlass.Int32(sfb1).ir_value(loc=loc, ip=ip),
         cutlass.Int32(commit_bar).ir_value(loc=loc, ip=ip)],
        "{ .reg .pred P1, e, pz, po; .reg .b32 id; "
        "setp.ne.b32 pz, $1, $1; setp.eq.b32 po, $1, $1; mov.b32 id, 0x08200480; "
        "LAB_WAIT: mbarrier.try_wait.parity.shared::cta.b64 P1, [$0], $1; @P1 bra.uni DONE; bra.uni LAB_WAIT; DONE: "
        "tcgen05.fence::after_thread_sync; elect.sync _|e, 0xffffffff; "
        "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X [$2], [$3], $5, id, [$7], [$9], pz; "
        "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::4X [$2], [$4], $6, id, [$8], [$10], po; "
        "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$11]; }",
        "r,r,r,r,r,l,l,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_a_128x256b(taddr, desc, *, loc=None, ip=None):
    """``tcgen05.cp.cta_group::1.128x256b``: one K step of a K tile (128 rows of 32 bytes, the shared-memory operand
    layout described by the 64-bit descriptor ``desc``, the same descriptor the score MMA reads it with) into the eight
    TMEM columns at ``taddr`` (row r in lane r), as matrix A of ``_mma_job_tmem_at``. Issued by one thread."""
    llvm.inline_asm(
        None,
        [cutlass.Int32(taddr).ir_value(loc=loc, ip=ip), cutlass.Int64(desc).ir_value(loc=loc, ip=ip)],
        "tcgen05.cp.cta_group::1.128x256b [$0], $1;",
        "r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _desc64(lo, hi: int, *, loc=None, ip=None):
    """64-bit UMMA shared-memory descriptor from its low word ``lo`` and the constant high word ``hi``."""
    return cutlass.Int64(
        llvm.inline_asm(
            T.i64(), [cutlass.Int32(lo).ir_value(loc=loc, ip=ip)], f"mov.b64 $0, {{$1, {hi:#x}}};", "=l,r",
            has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )


@dsl_user_op
def _append_bits_at(waddr, key, passed, bits, lt, off: int, *, loc=None, ip=None):
    """Warp append of 32-bit keys on a running shared write address from a ballot already taken: a lane whose
    ``passed`` is nonzero stores its key at ``waddr + off + 4 (passing lanes below)`` (``bits``: the warp's ballot of
    ``passed``; ``off``: the row's constant byte offset); returns ``waddr + 4 (passing lanes)`` (warp-uniform)."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(waddr).ir_value(loc=loc, ip=ip), cutlass.Uint32(key).ir_value(loc=loc, ip=ip),
             cutlass.Uint32(passed).ir_value(loc=loc, ip=ip), cutlass.Uint32(bits).ir_value(loc=loc, ip=ip),
             cutlass.Uint32(lt).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; .reg .b32 m, a; setp.ne.u32 p, $3, 0; "
            f"and.b32 m, $4, $5; popc.b32 m, m; mad.lo.s32 a, m, 4, $1; @p st.shared.b32 [a+{int(off)}], $2; "
            "popc.b32 m, $4; mad.lo.s32 $0, m, 4, $1; }",
            "=r,r,r,r,r,r",
            has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )


@dsl_user_op
def _half2_order(h, *, loc=None, ip=None):
    """16-bit order keys (the TopK kernel's FP16 order) of the two ``_half2_sat`` halves of ``h``, in place:
    ``max.f16x2`` with -65504 (a NaN half becomes -65504, as the table's FP32 clamp makes it; a no-op for every other
    value), -0.0 turned into +0.0 by adding +0.0 (round to nearest: the two zeros share one key), then each half x
    mapped to ``x ^ 0x8000`` (sign clear) or ``x ^ 0xFFFF`` (sign set): the sign mask of each half is its high byte's
    sign replicated by ``prmt`` (selectors 0x9 / 0xB)."""
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [cutlass.Uint32(h).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 x, lo, z, m, c; mov.b32 lo, 0xFBFFFBFF; mov.b32 z, 0; max.f16x2 x, $1, lo; "
            "add.rn.f16x2 x, x, z; prmt.b32 m, x, 0, 0xBB99; mov.b32 c, 0x80008000; lop3.b32 $0, x, m, c, 0x1E; }",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _prmt(a, b, sel: int, *, loc=None, ip=None):
    """``prmt.b32 d, a, b, sel`` (bytes 0-3 of ``a``, 4-7 of ``b``)."""
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [cutlass.Uint32(a).ir_value(loc=loc, ip=ip), cutlass.Uint32(b).ir_value(loc=loc, ip=ip)],
            f"prmt.b32 $0, $1, $2, {int(sel)};",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_shared_b16(address, value, *, loc=None, ip=None):
    """``st.shared.b16`` of the low 16 bits of ``value`` at shared byte address ``address`` (2-byte aligned)."""
    llvm.inline_asm(
        None,
        [cutlass.Int32(address).ir_value(loc=loc, ip=ip), cutlass.Uint32(value).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 v; cvt.u16.u32 v, $1; st.shared.b16 [$0], v; }",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _pinned(value, *, loc=None, ip=None):
    """An opaque copy of a 32-bit value: the compiler keeps it in a register for the loop that uses it instead of
    recomputing it there (the per-segment constants of the select warps' tile loop)."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(), [cutlass.Int32(value).ir_value(loc=loc, ip=ip)], "mov.b32 $0, $1;", "=r,r",
            has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )


TOPK = 128
# TMEM buffers of matrix A (one K tile each): the score MMA reads matrix A from Tensor Memory.
A_TMEM_BUFS = 2
# High word of the UMMA shared-memory descriptors of the K and Q operands (SBO 512 B, version 1, 64-byte swizzle) and
# the kind::mxf4nvf4 instruction descriptor (M 128, N 128) of a P32 job; asserted against the two-kernel values.
DESC_HI64 = 0x80004020
JOB_IDESC = 0x08200480
# Suspend-time hint of the drains' key-ring waits and the A buffer waits (``_wait_hinted_at``): a waiting warp sleeps
# until a barrier of the CTA changes and then re-checks its phase, so it resumes as soon as its phase completes. The
# wide drain's ACC_FULL waits poll without a hint (``_wait_spin_at``): with three accumulator stages the drain's release
# of a stage gates the score MMA, so the drain resumes without a suspend round trip.
WAIT_HINT_NS = 1000000
RING_ROWS = 32
RING_BLOCKS = 32
RING_STAGE = RING_ROWS * RING_BLOCKS
# Warp roles: 0-7 drain (eight head-max loads per TMEM round trip; four with fewer live panels), 8-11 control (8 idle,
# 9 K producer, 10 MMA and TMEM allocation, 11 scale transposition), 12-27 select (16 warps, two rows each; every
# select warp also quantizes Q, one half of one (panel, K step) unit).
DRAIN_WARPS = 8
SELECT_WARP_BASE = 12
SELECT_WARPS = 16
# Q quantization: every select warp takes one half (four of the eight queries) of one (panel, K step) unit,
# so the Q burst at a segment end is half as long per warp as with eight full-unit warps.
Q_WARPS = 16
# Rows per select warp: select warp s owns rows s + 16 k.
ROWS_PER_WARP = RING_ROWS // SELECT_WARPS
# Keys one piece (or one group merge) publishes at most: its exact local top-need.
PUB_CAPACITY = 128
# Keys one piece of a task split over exactly two pieces publishes at most (_pieces_pair): its stable cut to at most
# this many keys keeps a superset of its local top-need in block order. Publish slots hold this many keys.
PAIR_CAPACITY = 192
# Pieces one merge takes at most (two-level tree beyond): a task of at most SINGLE_LEVEL_PIECES pieces merges
# at one level; longer rows use groups of GROUP_PIECES pieces.
SINGLE_LEVEL_PIECES = 16
GROUP_PIECES = 8
# Interleaved two-row piece merges (_merge_sorted_slots_x2): slots per load round trip and row.
MERGE_SLOTS_X2 = 2
# One-row merges (_merge_sorted_slots_x1): slots per load round trip.
MERGE_SLOTS_X1 = 4
# Cost-balanced ranges (_stage_range): K tiles one task segment costs on top of its own tiles (the select warps'
# segment finish: exact cut + emit or the piece merge of the rows); a property of the kernel, the same for every
# shape.
SEGMENT_COST = 16
# setmaxnreg splits of the 896 threads launched with 72 registers each (the CTA pool is 896 * 72 = 64512; an increase
# only succeeds inside that pool): drain warps (8) / control warps (4) / select warps (16):
# 8 * 32 * 160 + 4 * 32 * 24 + 16 * 32 * 40 = 64512. The drain's 160 registers hold one job's eight head-max loads in
# flight (each load lands in its own sixteen registers); the control roles fit 24; the select role (selection,
# finishes, merges, Q quantization) fits 40 after the first segment's Q, which it quantizes with the launch's 72.
REGS_DRAIN = 160
REGS_CTRL = 24
REGS_SELECT = 40
# Named barrier of the register handoff: the select warps arrive after their setmaxnreg decrease, the drain warps wait
# on it before their increase (barrier 0 is the CTA barrier).
REG_HANDOFF_BAR = 1
REG_HANDOFF_THREADS = 32 * (DRAIN_WARPS + SELECT_WARPS)
# Shared memory split: 6 K stages, a 16-stage key ring (two FP16 scores per word) and 480-key candidate buffers. A
# deeper ring keeps the drains running through a segment finish, larger buffers need fewer exact cuts per appended key
# (every key that passes a row's gate is appended, and a cut runs once a buffer holds capacity - 32 keys), and K
# stages beyond a few only add load lookahead.
K_STAGES = 6
RING_STAGES = 16
CAPACITY = 480
assert 8 * 32 * REGS_DRAIN + 4 * 32 * REGS_CTRL + 16 * 32 * REGS_SELECT == 896 * 72


class Q4P32FusedSm103(_Q4PersistentSm100):
    """P32 score GEMM (SM103) whose drain packs keys for sixteen select warps."""

    def __init__(
        self,
        *,
        scale_split=True,
        init_blocks=0,
        local_blocks=1,
        k_stages=K_STAGES,
        ring_stages=RING_STAGES,
        capacity=CAPACITY,
    ):
        super().__init__(
            scale_split=scale_split,
            score_dtype=cutlass.Float16,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            sm103=True,
            task_queries=32,
        )
        assert self.panels == 4 and self.pair_drain and self.quant_warps == 4 and self.meta_prefetch
        # The wide drain's steady loop (_drain_role) walks the ACC_FULL slots g, g + 2, g + 4 of its group with a
        # three-tile period: three accumulator stages and six ACC_FULL slots (one per (group, stage) pair).
        assert self.acc_stages == 3 and self.full_slots == 6
        # The two-kernel Q role, dealt over the sixteen select warps (one half of one (panel, K step) unit each):
        # the same codes and scales land in the same slots (_produce_q_segment deals its units over ``quant_warps``).
        self.quant_warps = Q_WARPS
        self.threads_per_cta = 32 * (SELECT_WARP_BASE + SELECT_WARPS)
        self.init_blocks = int(init_blocks)
        self.local_blocks = int(local_blocks)
        self.need = TOPK - self.init_blocks - self.local_blocks
        # A non-final compaction keeps between need and ``keep`` keys: a wide window ends the 32-bit key search in few
        # passes, and each cut still frees at least capacity - 32 - keep slots.
        keep = 192
        if keep > capacity - 32:
            keep = None
        self.sel = ExactTopkSelect(
            init_blocks=self.init_blocks,
            local_blocks=self.local_blocks,
            capacity=capacity,
            keep_limit=keep,
        )
        # Publish slots hold a two-piece task's cut (PAIR_CAPACITY keys) or a sorted PUB_CAPACITY-key list.
        assert PAIR_CAPACITY % 32 == 0 and PUB_CAPACITY <= PAIR_CAPACITY <= capacity - 32
        self.k_stages = int(k_stages)
        # The scale-transposition warp copies a tile's K scales into the K scale buffer of its TMEM A buffer
        # (tcgen05.cp; A_TMEM_BUFS buffers, guarded by the A_FREE barriers) and commits them on the K stage's K_SF
        # barrier, so the MMA warp only waits and issues.
        self.sfa_bufs = A_TMEM_BUFS
        self.sfb_col = self.sfa_col + self.sfa_bufs * 8
        self.tmem_cols_used = self.sfb_col + 16 * self.panels
        # Matrix A of the score MMA (the K tile, 128 rows x 64 bytes) is read from Tensor Memory: the
        # scale-transposition warp copies each tile into one of A_TMEM_BUFS TMEM buffers of 16 columns (two K steps of
        # eight) next to the tile's K scales; the jobs of the tile's four panels then read only their Q panel from
        # shared memory.
        self.a_col = self.tmem_cols_used
        self.tmem_cols_used = self.a_col + A_TMEM_BUFS * 16
        assert self.tmem_cols_used <= 512
        self.tmem_alloc_cols = 512
        self.ring_stages = int(ring_stages)
        assert 2 <= self.ring_stages
        # The select warps track the ring position as one running count (_select_segment).
        assert self.ring_stages & (self.ring_stages - 1) == 0
        # Key ring word (32 bits; the block id is the position): the two FP16 scores (rounded once with saturation,
        # ``_half2_sat``) of the row pair (s, s + 16) of select warp s, row s in bits [15:0] and row s + 16 (panel + 2)
        # in bits [31:16], 16 pair rows x 32 blocks per stage; a select warp reads one word per block. Word of row s
        # (pair row s): 32 s + (block ^ 8 (s % 4)).
        self.ring_dtype = cutlass.Uint32
        self.ring_elem_bytes = 4
        self.ring_stage_words = RING_STAGE // 2
        base_bytes = (
            (3 * self.k_stages + 4 + self.acc_stages + self.full_slots + A_TMEM_BUFS) * 8
            + 4
            + 32
            + 1024
            + self.k_stages * (8192 + 1024 + 1024)
            + 2 * self.q_slot_bytes
            + 2 * self.qsf_slot_bytes
        )
        select_bytes = (
            4 * self.ring_stages * 8
            + 128
            + self.ring_stages * self.ring_stage_words * self.ring_elem_bytes
            + 16
            + RING_ROWS * capacity * self.sel.key_bytes
            + 64
        )
        self.smem_bytes = base_bytes + select_bytes
        if self.smem_bytes > SMEM_CAPACITY:
            raise ValueError(
                f"fused P32 with {self.k_stages} K stages, ring {self.ring_stages}, capacity {capacity}"
                f" needs {self.smem_bytes} B of shared memory"
            )
        # No score table: no sentinel tails (warp 8 idles).
        self.co_resident = False
        # _issue_tiles_full builds the jobs' descriptors from these constants: the two-kernel values.
        assert self.acc_cols == 128 and self.panel_bytes % 16 == 0
        assert DESC_HI64 == (512 >> 4) | (1 << 14) | (4 << 29)
        assert JOB_IDESC == (1 << 7) | (1 << 10) | ((self.acc_cols >> 3) << 17) | ((128 >> 4) << 24)

    # ------------------------------------------------------------------
    # Launch
    # ------------------------------------------------------------------

    @cute.jit
    def fused_call(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mScale: cute.Tensor,
        mPages: cute.Tensor,
        mTasks: cute.Tensor,
        mPersist: cute.Tensor,
        mRowVisible: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        mCounter: cute.Tensor,
        mGate: cute.Tensor,
        mPub: cute.Tensor,
        mPubCount: cute.Tensor,
        num_tasks: cutlass.Int32,
        grid_x: cutlass.Int32,
        sm_scale: cutlass.Float32,
        k_stride: cutlass.Int32,
        scale_stride: cutlass.Int32,
        stream: cuda.CUstream = None,
    ):
        @cute.struct
        class Storage:
            k_loaded: cute.struct.MemRange[cutlass.Int64, self.k_stages]
            k_ready: cute.struct.MemRange[cutlass.Int64, self.k_stages]
            k_free: cute.struct.MemRange[cutlass.Int64, self.k_stages]
            k_sf: cute.struct.MemRange[cutlass.Int64, self.k_stages]
            a_free: cute.struct.MemRange[cutlass.Int64, A_TMEM_BUFS]
            q_full: cute.struct.MemRange[cutlass.Int64, 2]
            q_free: cute.struct.MemRange[cutlass.Int64, 2]
            acc_full: cute.struct.MemRange[cutlass.Int64, self.full_slots]
            acc_free: cute.struct.MemRange[cutlass.Int64, self.acc_stages]
            ring_full: cute.struct.MemRange[cutlass.Int64, 2 * self.ring_stages]
            ring_empty: cute.struct.MemRange[cutlass.Int64, 2 * self.ring_stages]
            tmem_holder: cutlass.Int32

        self.storage_type = Storage
        k_view = cute.make_tensor(
            mK.iterator,
            cute.make_layout(
                (128, 16, cute.size(mK, mode=[0])),
                stride=(1, 128, cutlass.Int64(k_stride)),
            ),
        )
        page_layout = cute.make_composed_layout(
            cute.make_swizzle(3, 4, 3),
            0,
            cute.make_layout((128, 16, 1), stride=(1, 128, 2048)),
        )
        k_atom, k_tensor = cute.nvgpu.cpasync.make_tiled_tma_atom(
            cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
            k_view,
            page_layout,
            (128, 16, 1),
        )
        self.fused_kernel(
            k_atom,
            mQ,
            k_tensor,
            mScale,
            mPages,
            mTasks,
            mPersist,
            mRowVisible,
            mTopkIdx,
            mTopkLength,
            mCounter,
            mGate,
            mPub,
            mPubCount,
            num_tasks,
            sm_scale * cutlass.Float32(self.log2_e),
            scale_stride,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=True,
        )

    # ------------------------------------------------------------------
    # Drain (warps 0-7): keys of every tile into the key ring
    # ------------------------------------------------------------------

    @cute.jit
    def _ring_job(self, lo, hi, scale, index, sRing, panel: cutlass.Constexpr[int]):
        """A drain lane's two center maxima of one job of panel ``panel`` (task rows 8 panel + r: ``lo``, and
        8 panel + r + 4: ``hi``) into the key ring; ``index``: the word of row 8 (panel % 2) + r of the stage. Both
        scores are rounded once to FP16 (``_half2_sat``) and stored in half ``panel // 2`` of the row-pair words
        ``index`` and ``index`` + 4 rows (the other half belongs to panel ``panel`` +- 2)."""
        h = _half2_sat(hi * scale, lo * scale)
        byte = smem_address(sRing.iterator) + (
            index + cutlass.Int32((panel % 2) * 8 * RING_BLOCKS)
        ) * cutlass.Int32(4) + cutlass.Int32(2 * (panel // 2))
        _st_shared_b16(byte, h)
        _st_shared_b16(byte + cutlass.Int32(4 * 4 * RING_BLOCKS), h >> cutlass.Uint32(16))

    @cute.jit
    def _center_max4_h2(self, p0, p1, p2, p3, row_m):
        """``_q4_center_max4_flat`` on packed FP16 pairs: ``p q`` holds this lane's center's FP16 scores of queries
        q (bits [15:0]) and q + 4 (bits [31:16]); returns the four-center maxima of queries ``row_m % 4`` and
        ``row_m % 4 + 4`` packed the same way (the same shuffle pattern, ``max.f16x2`` per half). Every score is
        ``head maximum * scale`` rounded once to FP16 with saturation, a monotone map, so the maximum of the rounded
        scores is the rounded score of the FP32 maximum, bit for bit (NaN halves are ignored unless all are NaN, as
        ``max.f32`` ignores them)."""
        center_rank = row_m % cutlass.Int32(self.block_size)
        a0 = p0
        a1 = p1
        a2 = p2
        a3 = p3
        if (center_rank & cutlass.Int32(1)) != cutlass.Int32(0):
            a0 = p1
            a1 = p0
            a2 = p3
            a3 = p2
        b0 = a0
        b1 = a1
        b2 = a2
        b3 = a3
        if (center_rank & cutlass.Int32(2)) != cutlass.Int32(0):
            b0 = a2
            b1 = a3
            b2 = a0
            b3 = a1
        r1 = shfl_bfly_u32(b1, 1)
        r2 = shfl_bfly_u32(b2, 2)
        r3 = shfl_bfly_u32(b3, 3)
        return _hmax2(_hmax2(b0, r1), _hmax2(r2, r3))

    @cute.jit
    def _ring_lane(self, row_m):
        """Ring element of this drain lane's first output: row ``rank``
        (task row 8 p + rank + 4 o + 16 j keeps ``row % 4 == rank``), block
        ``row_m // 4`` at slot ``block ^ 8 rank`` (conflict-free stores and
        row loads)."""
        rank = row_m % cutlass.Int32(self.block_size)
        blk = row_m // cutlass.Int32(self.block_size)
        return rank * cutlass.Int32(RING_BLOCKS) + (blk ^ (rank << cutlass.Int32(3)))

    @cute.jit
    def _narrow_job(self, full_slot, acc, phase, index0, scale, sRing, lane_tmem, bars, row_m,
                    panel: cutlass.Constexpr[int]):
        """One eight-query job of panel ``panel`` with the narrow drain (segments with fewer than four live panels):
        two TMEM round trips of four head-max loads (the same eight maxima as one wide batch); the first output is
        reduced under the second round trip, the stage is released after it, then both outputs' FP16 halves are stored
        (``_ring_job``). ``index0``: the stage's word of this lane's row r (``_ring_lane``)."""
        # lane_tmem is warp-uniform (_drain_role) and so is the accumulator stage: no per-job shuffle.
        address = lane_tmem + acc * self.acc_cols
        self._bar_wait(bars[ACC_FULL] + full_slot, phase)
        tcgen05_fence_after()
        a = _issue_head_max_sm103_x4(
            address, address + cutlass.Int32(16), address + cutlass.Int32(32), address + cutlass.Int32(48)
        )
        h0, h1, h2, h3 = _wait_head_max_x4(a[0], a[1], a[2], a[3])
        b = _issue_head_max_sm103_x4(
            address + cutlass.Int32(64), address + cutlass.Int32(80),
            address + cutlass.Int32(96), address + cutlass.Int32(112),
        )
        lo = self._q4_center_max4_flat(h0, h1, h2, h3, row_m)
        g0, g1, g2, g3 = _wait_head_max_x4(b[0], b[1], b[2], b[3])
        tcgen05_fence_before()
        cute.arch.mbarrier_arrive(bars[ACC_FREE] + acc)
        hi = self._q4_center_max4_flat(g0, g1, g2, g3, row_m)
        self._ring_job(lo, hi, scale, index0, sRing, panel)

    @cute.jit
    def _wide_pair_at(self, full0, free0, tmem0, phase0, full1, free1, tmem1, phase1, index0, scale, sRing, row_m,
                      empty, ephase, wait_empty: cutlass.Constexpr[bool]):
        """``_wide_pair`` with the two jobs' ACC_FULL / ACC_FREE barrier addresses, TMEM accumulator addresses and phase
        parities given (the period-aligned steady drain loop holds them loop-invariant)."""
        z = cutlass.Float32(0.0)
        _wait_spin_at(full0, phase0)
        tcgen05_fence_after()
        a = _issue_head_max_x8_shared(tmem0, z, z, z, z, z, z, z, z)
        h = _wait_head_max_x8(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7])
        tcgen05_fence_before()
        h = _release_tied8(free0, *h)
        # The first job's scores (rows s and s + 4 of panel p, queries q and q + 4 packed per center: each head maximum
        # scaled and rounded once to FP16) and their four-center maxima, right after its stage's release, before the
        # second job's accumulator is awaited.
        ma = self._center_max4_h2(
            _half2_scaled(h[4], h[0], scale), _half2_scaled(h[5], h[1], scale),
            _half2_scaled(h[6], h[2], scale), _half2_scaled(h[7], h[3], scale), row_m,
        )
        _wait_spin_at(full1, phase1)
        tcgen05_fence_after()
        b = _issue_head_max_x8_shared(tmem1, z, z, z, z, z, z, z, z)
        g = _wait_head_max_x8(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7])
        tcgen05_fence_before()
        g = _release_tied8(free1, *g)
        mb = self._center_max4_h2(
            _half2_scaled(g[4], g[0], scale), _half2_scaled(g[5], g[1], scale),
            _half2_scaled(g[6], g[2], scale), _half2_scaled(g[7], g[3], scale), row_m,
        )
        # Both accumulator stages are released before the ring stage's own release is awaited: a full key ring stalls
        # the drain's stores, not the score MMA.
        if cutlass.const_expr(wait_empty):
            _wait_hinted_at(empty, ephase, WAIT_HINT_NS)
        # Row-pair words: (second job's row, first job's row) of queries r and r + 4.
        sRing[index0] = _prmt(ma, mb, 0x5410)
        sRing[index0 + cutlass.Int32(4 * RING_BLOCKS)] = _prmt(ma, mb, 0x7632)

    @cute.jit
    def _wide_pair(self, fslot0, acc0, phase0, fslot1, acc1, phase1, index0, scale, sRing, lane_tmem, bars, row_m,
                   empty, ephase, wait_empty: cutlass.Constexpr[bool]):
        """This group's two jobs of a four-panel tile (panels p and p + 2) with the wide drain: each job's
        eight head maxima in one TMEM round trip (``_issue_head_max_x8_shared``), its stage released as soon as they
        landed (tied to the maxima); the first job's outputs are reduced under the second job's round trip, and the
        lane's two row-pair words (rows s, s + 16 and s + 4, s + 20; ``index0``: the first) are stored after the second
        release, once the ring stage is free (``wait_empty``: the stage was used before in the range; ``empty`` /
        ``ephase``: its release barrier and parity). The same maxima, reductions and FP16 values as ``_narrow_job``."""
        address0 = cute.arch.make_warp_uniform(lane_tmem + acc0 * self.acc_cols)
        address1 = cute.arch.make_warp_uniform(lane_tmem + acc1 * self.acc_cols)
        self._wide_pair_at(
            shared_address(bars[ACC_FULL] + fslot0), shared_address(bars[ACC_FREE] + acc0), address0, phase0,
            shared_address(bars[ACC_FULL] + fslot1), shared_address(bars[ACC_FREE] + acc1), address1, phase1,
            index0, scale, sRing, row_m, empty, ephase, wait_empty,
        )

    @cute.jit
    def _drain_role(self, group, w_begin, w_end, first_task, mTasks, sRing, ring_full, ring_empty, scale, tbase,
                    bars, row_m):
        task = cutlass.Int32(0)
        task_base = cutlass.Int32(0)
        end = cutlass.Int32(0)
        job = cutlass.Int32(0)
        fslot = cutlass.Int32(group)
        fphase = cutlass.Int32(0)
        acc = cutlass.Int32(group)
        rstage = cutlass.Int32(0)
        rphase = cutlass.Int32(0)
        lane_tmem = cute.arch.make_warp_uniform(tbase + ((row_m // 32 * 32) << 16))
        lane_part = self._ring_lane(row_m)
        task = first_task
        w = w_begin
        while w < w_end:
            task_base, end = self._chunk_segment(mTasks, task, w_end)
            q_count, n_live = self._live_queries(mTasks, task * cutlass.Int32(TASK_WORDS))
            if n_live == cutlass.Int32(self.panels):
                # Every panel live: a tile holds four jobs and the groups take alternate jobs, so this group takes
                # the same two panels of every tile of the segment (p0 and p0 + 2, in the score MMA's job order): the
                # same jobs, accumulator stages and ring slots as the general loop below, without its per-panel tests.
                p0 = cutlass.Int32(group) ^ (job & cutlass.Int32(1))
                part0 = lane_part + p0 * cutlass.Int32(8 * RING_BLOCKS)
                # This group fills ring half p0 (panels p0 and p0 + 2) of every tile of the segment: its full and empty
                # barriers (half h, stage s: index h * ring_stages + s).
                full_h = ring_full + p0 * cutlass.Int32(self.ring_stages)
                empty_h = cute.arch.make_warp_uniform(
                    shared_address(ring_empty) + p0 * cutlass.Int32(8 * self.ring_stages)
                )
                # A stage is reused (and must first be released by the select warps) from the range's tile
                # ring_stages on: the range's first ring_stages tiles run without the release barrier, every later
                # tile with it, so the steady-state loop carries no range-start test.
                w_sync = w_begin + cutlass.Int32(self.ring_stages)
                mid = w
                if mid < w_sync:
                    mid = w_sync
                if mid > end:
                    mid = end
                for work in cutlass.range(w, mid, unroll=1):
                    stage_part = rstage * cutlass.Int32(self.ring_stage_words) + part0
                    fslot1, fphase1, acc1 = self._group_ring_next(fslot, fphase, acc)
                    self._wide_pair(
                        fslot, acc, fphase, fslot1, acc1, fphase1, stage_part,
                        scale, sRing, lane_tmem, bars, row_m,
                        empty_h, rphase, False,
                    )
                    fslot, fphase, acc = self._group_ring_next(fslot1, fphase1, acc1)
                    cute.arch.mbarrier_arrive(full_h + rstage)
                    rstage, rphase = self._ring_next(rstage, rphase, self.ring_stages)
                # The group's jobs walk the ACC_FULL slots g, g + 2, g + 4 (accumulator stages (g + 2 k) mod 3) with
                # exactly two parity flips per three tiles: once the group is at slot g (after at most two tiles), every
                # three tiles reuse the same slots, stages and parities, so a three-tile loop body takes them as
                # loop-invariant addresses instead of advancing the ring positions job by job.
                rot = (fslot - cutlass.Int32(group)) >> cutlass.Int32(1)
                peel_end = mid + rot
                if peel_end > end:
                    peel_end = end
                for work in cutlass.range(mid, peel_end, unroll=1):
                    stage_part = rstage * cutlass.Int32(self.ring_stage_words) + part0
                    fslot1, fphase1, acc1 = self._group_ring_next(fslot, fphase, acc)
                    self._wide_pair(
                        fslot, acc, fphase, fslot1, acc1, fphase1, stage_part,
                        scale, sRing, lane_tmem, bars, row_m,
                        empty_h + rstage * cutlass.Int32(8), rphase ^ cutlass.Int32(1), True,
                    )
                    fslot, fphase, acc = self._group_ring_next(fslot1, fphase1, acc1)
                    cute.arch.mbarrier_arrive(full_h + rstage)
                    rstage, rphase = self._ring_next(rstage, rphase, self.ring_stages)
                steady_end = peel_end + ((end - peel_end) // cutlass.Int32(3)) * cutlass.Int32(3)
                if steady_end > peel_end:
                    # Slot g + 2 i (i = 0, 1, 2): its ACC_FULL barrier, accumulator stage (g + 2 i) mod 3 (TMEM columns,
                    # ACC_FREE barrier); jobs 0-2 of the period wait parity fphase, jobs 3-5 its complement.
                    gi = cutlass.Int32(group)
                    full_g = cute.arch.make_warp_uniform(shared_address(bars[ACC_FULL] + gi))
                    free_b = cute.arch.make_warp_uniform(shared_address(bars[ACC_FREE]))
                    a0 = gi
                    a1 = gi + cutlass.Int32(2)
                    if a1 >= cutlass.Int32(3):
                        a1 = a1 - cutlass.Int32(3)
                    a2 = gi + cutlass.Int32(1)
                    if a2 >= cutlass.Int32(3):
                        a2 = a2 - cutlass.Int32(3)
                    t0 = cute.arch.make_warp_uniform(lane_tmem + a0 * self.acc_cols)
                    t1 = cute.arch.make_warp_uniform(lane_tmem + a1 * self.acc_cols)
                    t2 = cute.arch.make_warp_uniform(lane_tmem + a2 * self.acc_cols)
                    f0 = free_b + a0 * cutlass.Int32(8)
                    f1 = free_b + a1 * cutlass.Int32(8)
                    f2 = free_b + a2 * cutlass.Int32(8)
                    ph = fphase
                    ph1 = fphase ^ cutlass.Int32(1)
                    for work in cutlass.range(peel_end, steady_end, 3, unroll=1):
                        stage_part = rstage * cutlass.Int32(self.ring_stage_words) + part0
                        self._wide_pair_at(
                            full_g, f0, t0, ph, full_g + cutlass.Int32(16), f1, t1, ph, stage_part,
                            scale, sRing, row_m,
                            empty_h + rstage * cutlass.Int32(8), rphase ^ cutlass.Int32(1), True,
                        )
                        cute.arch.mbarrier_arrive(full_h + rstage)
                        rstage, rphase = self._ring_next(rstage, rphase, self.ring_stages)
                        stage_part = rstage * cutlass.Int32(self.ring_stage_words) + part0
                        self._wide_pair_at(
                            full_g + cutlass.Int32(32), f2, t2, ph, full_g, f0, t0, ph1, stage_part,
                            scale, sRing, row_m,
                            empty_h + rstage * cutlass.Int32(8), rphase ^ cutlass.Int32(1), True,
                        )
                        cute.arch.mbarrier_arrive(full_h + rstage)
                        rstage, rphase = self._ring_next(rstage, rphase, self.ring_stages)
                        stage_part = rstage * cutlass.Int32(self.ring_stage_words) + part0
                        self._wide_pair_at(
                            full_g + cutlass.Int32(16), f1, t1, ph1, full_g + cutlass.Int32(32), f2, t2, ph1,
                            stage_part, scale, sRing, row_m,
                            empty_h + rstage * cutlass.Int32(8), rphase ^ cutlass.Int32(1), True,
                        )
                        cute.arch.mbarrier_arrive(full_h + rstage)
                        rstage, rphase = self._ring_next(rstage, rphase, self.ring_stages)
                for work in cutlass.range(steady_end, end, unroll=1):
                    stage_part = rstage * cutlass.Int32(self.ring_stage_words) + part0
                    fslot1, fphase1, acc1 = self._group_ring_next(fslot, fphase, acc)
                    self._wide_pair(
                        fslot, acc, fphase, fslot1, acc1, fphase1, stage_part,
                        scale, sRing, lane_tmem, bars, row_m,
                        empty_h + rstage * cutlass.Int32(8), rphase ^ cutlass.Int32(1), True,
                    )
                    fslot, fphase, acc = self._group_ring_next(fslot1, fphase1, acc1)
                    cute.arch.mbarrier_arrive(full_h + rstage)
                    rstage, rphase = self._ring_next(rstage, rphase, self.ring_stages)
                job = job + (end - w) * cutlass.Int32(self.panels)
                w = end
            for work in cutlass.range(w, end, unroll=1):
                # This group fills ring half h of the tile (the panels whose jobs have its parity: panels p and p + 2
                # share a parity, so each half has one writer per tile; a half without live panels is still released).
                h = cutlass.Int32(group) ^ (job & cutlass.Int32(1))
                # The stage's previous tile (ring_stages tiles back) must have been read by the half's select warps.
                if work - w_begin >= cutlass.Int32(self.ring_stages):
                    _wait_hinted_at(
                        shared_address(ring_empty + h * cutlass.Int32(self.ring_stages) + rstage),
                        rphase ^ cutlass.Int32(1), WAIT_HINT_NS,
                    )
                stage_part = rstage * cutlass.Int32(self.ring_stage_words) + lane_part
                # The group's jobs of this tile in the score MMA's job order (job parity picks the group).
                for panel in cutlass.range_constexpr(self.panels):
                    if cutlass.const_expr(panel == 0):
                        if (job & cutlass.Int32(1)) == cutlass.Int32(group):
                            self._narrow_job(
                                fslot, acc, fphase, stage_part, scale, sRing, lane_tmem, bars, row_m, panel,
                            )
                            fslot, fphase, acc = self._group_ring_next(fslot, fphase, acc)
                        job = job + cutlass.Int32(1)
                    else:
                        if cutlass.Int32(panel) < n_live:
                            if (job & cutlass.Int32(1)) == cutlass.Int32(group):
                                self._narrow_job(
                                    fslot, acc, fphase, stage_part, scale, sRing, lane_tmem, bars, row_m, panel,
                                )
                                fslot, fphase, acc = self._group_ring_next(fslot, fphase, acc)
                            job = job + cutlass.Int32(1)
                cute.arch.mbarrier_arrive(ring_full + h * cutlass.Int32(self.ring_stages) + rstage)
                rstage, rphase = self._ring_next(rstage, rphase, self.ring_stages)
            w = end
            task += cutlass.Int32(1)

    # ------------------------------------------------------------------
    # K scales (warp 11) and MMA issue (warp 10)
    # ------------------------------------------------------------------

    @cute.jit
    def _transpose_scales_tmem(self, count, raw_base, ksf_base, bars, k_sf, tbase, lane, k_base, a_free):
        """The two-kernel ``_transpose_scales`` (the same words in the same MMA scale layout), then, once the previous
        tile of TMEM A buffer ``tile % 2`` has finished its MMAs (the buffer's A_FREE phase, committed by the MMA warp
        after that tile's jobs), the tile's K scales copied into the buffer's scale columns by the two-kernel
        ``_lean_sfa`` (its K_READY wait is this warp's own arrival) and its K operand (both K steps) into the buffer's
        A columns (``_cp_a_128x256b``, the score MMA's own shared-memory descriptors). Both copies are committed on the
        K stage's K_SF barrier (``tcgen05.commit``: one arrival once they complete) and, with them, the stage's
        K_FREE: nothing reads the K stage after the copies, so the K producer's next load into it waits for the copies,
        not for the MMAs."""
        # SW128 on pairs of 64-byte rows differs from SW64 by swapping adjacent rows 8..15 of each 16-row group. The
        # block's four-center maximum is invariant, but scales must follow the operand rows.
        source_row = lane ^ ((lane >> cutlass.Int32(3)) & cutlass.Int32(1))
        ksf_lo0 = ksf_base >> cutlass.Int32(4)
        k_lo0 = k_base >> cutlass.Int32(4)
        a_base = tbase + cutlass.Int32(self.a_col)
        slot = cutlass.Int32(0)
        phase = cutlass.Int32(0)
        abuf = cutlass.Int32(0)
        aphase = cutlass.Int32(0)
        for index in cutlass.range(count, unroll=1):
            self._bar_wait(bars[K_LOADED] + slot, phase)
            for step in cutlass.range_constexpr(2):
                words = []
                for page in cutlass.range_constexpr(4):
                    offset = source_row * cutlass.Int32(8) + cutlass.Int32(step * 4)
                    if cutlass.const_expr(self.scale_split):
                        offset = source_row * cutlass.Int32(4) + cutlass.Int32(step * 128)
                    words.append(ld_shared_u32(raw_base + slot * 1024 + page * 256 + offset))
                _st_shared_v4(ksf_base + slot * 1024 + step * 512 + lane * 16, words[0], words[1], words[2], words[3])
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.mbarrier_arrive(bars[K_READY] + slot)
            # The A buffer (its K scale columns and its matrix A columns) is free once the MMAs of its previous tile
            # (two tiles back) completed.
            _wait_hinted_at(a_free + abuf * cutlass.Int32(8), aphase ^ cutlass.Int32(1), WAIT_HINT_NS)
            self._lean_sfa(slot, phase, abuf, ksf_lo0, tbase, bars)
            a_lo = k_lo0 + slot * cutlass.Int32(512)
            a_t = a_base + abuf * cutlass.Int32(16)
            with cute.arch.elect_one():
                _cp_a_128x256b(a_t, _desc64(a_lo, DESC_HI64))
                _cp_a_128x256b(a_t + cutlass.Int32(8), _desc64(a_lo + cutlass.Int32(2), DESC_HI64))
            abuf, aphase = self._ring_next(abuf, aphase, A_TMEM_BUFS)
            with cute.arch.elect_one():
                _commit_arrive(k_sf + slot * cutlass.Int32(8))
                # Nothing reads the K stage after these copies (the MMAs read matrix A and the K scales from the tile's
                # TMEM A buffer): the stage is released once they complete, not after the tile's MMAs.
                _commit_arrive(shared_address(bars[K_FREE]) + slot * cutlass.Int32(8))
            slot, phase = self._ring_next(slot, phase, self.k_stages)

    @cute.jit
    def _mma_issue(self, w_begin, w_end, first_task, mTasks, q_base, qsf_base, tbase, bars, k_sf, a_free):
        """The two-kernel ``_mma_lean`` (the same MMAs, operands, commits and barrier sequence) with the K scales of
        each tile already in TMEM (``_transpose_scales_tmem``): a tile waits for its stage's K_SF barrier instead of
        copying its scales. The tile's K operand and K scales are in TMEM A buffer ``tile % 2`` (copied under the
        same K_SF commit), the jobs read matrix A from there (``_mma_job_tmem_at``), and the tile's A_FREE barrier is
        committed after its jobs (the scale-transposition warp releases the K stage itself)."""
        task = cutlass.Int32(0)
        task_base = cutlass.Int32(0)
        end = cutlass.Int32(0)
        full_addr = shared_address(bars[ACC_FULL])
        kslot = cutlass.Int32(0)
        kphase = cutlass.Int32(0)
        acc = cutlass.Int32(0)
        aphase = cutlass.Int32(0)
        fslot = cutlass.Int32(0)
        segment = cutlass.Int32(0)
        abuf = cutlass.Int32(0)
        sfa0 = tbase + cutlass.Int32(self.sfa_col)
        w = w_begin
        task = first_task
        while w < w_end:
            task_base, end = self._chunk_segment(mTasks, task, w_end)
            qslot = segment % cutlass.Int32(2)
            qphase = (segment // cutlass.Int32(2)) & cutlass.Int32(1)
            q_count, n_live = self._live_queries(mTasks, task * cutlass.Int32(TASK_WORDS))
            self._bar_wait(bars[Q_FULL] + qslot, qphase)
            tcgen05_fence_after()
            with cute.arch.elect_one():
                for panel in cutlass.range_constexpr(self.panels):
                    if cutlass.const_expr(panel == 0):
                        self._stage_panel_scales(qslot, panel, qsf_base, tbase)
                    else:
                        if cutlass.Int32(panel) < n_live:
                            self._stage_panel_scales(qslot, panel, qsf_base, tbase)
            q_lo = (q_base + qslot * cutlass.Int32(self.q_slot_bytes)) >> cutlass.Int32(4)
            b_lo = [q_lo + cutlass.Int32((panel * self.panel_bytes) >> 4) for panel in range(self.panels)]
            sfb0 = tbase + cutlass.Int32(self.sfb_col) + qslot * cutlass.Int32(8 * self.panels)
            sfb_t = [sfb0 + cutlass.Int32(8 * panel) for panel in range(self.panels)]
            if n_live == cutlass.Int32(self.panels):
                kslot, kphase, acc, aphase, fslot, abuf = self._issue_tiles_full(
                    end - w, kslot, kphase, acc, aphase, fslot, b_lo, sfb_t, sfa0, tbase,
                    full_addr, bars, k_sf, a_free, abuf,
                )
            else:
                kslot, kphase, acc, aphase, fslot, abuf = self._issue_tiles(
                    end - w, n_live, kslot, kphase, acc, aphase, fslot, b_lo, sfb_t, sfa0, tbase,
                    full_addr, bars, k_sf, a_free, abuf,
                )
            with cute.arch.elect_one():
                _commit_arrive(shared_address(bars[Q_FREE] + qslot))
            w = end
            task += cutlass.Int32(1)
            segment += cutlass.Int32(1)

    @cute.jit
    def _issue_tiles_full(self, count, kslot, kphase, acc, aphase, fslot, b_lo, sfb_t, sfa0, tbase,
                          full_addr, bars, k_sf, a_free, abuf):
        """``_issue_tiles`` for segments with every panel present: the same jobs (stages, slots, operands, commits and
        barrier sequence), each job issued by ``_mma_job_tmem_at`` with its descriptors built beforehand (the Q
        panels' once per segment)."""
        free_base = shared_address(bars[ACC_FREE])
        b0 = [_desc64(b_lo[panel], DESC_HI64) for panel in range(self.panels)]
        b1 = [_desc64(b_lo[panel] + cutlass.Int32(2), DESC_HI64) for panel in range(self.panels)]
        sfb1 = [sfb_t[panel] + cutlass.Int32(4) for panel in range(self.panels)]
        for i in cutlass.range(count, unroll=1):
            _wait_spin_at(k_sf + kslot * cutlass.Int32(8), kphase)
            tcgen05_fence_after()
            sfa_t = sfa0 + abuf * cutlass.Int32(8)
            sfa_t1 = sfa_t + cutlass.Int32(4)
            a_t0 = tbase + cutlass.Int32(self.a_col) + abuf * cutlass.Int32(16)
            a_t1 = a_t0 + cutlass.Int32(8)
            for panel in cutlass.range_constexpr(self.panels):
                _mma_job_tmem_at(
                    free_base + acc * cutlass.Int32(8), aphase ^ cutlass.Int32(1),
                    tbase + acc * cutlass.Int32(self.acc_cols),
                    a_t0, a_t1, b0[panel], b1[panel], sfa_t, sfa_t1, sfb_t[panel], sfb1[panel],
                    full_addr + fslot * cutlass.Int32(8),
                )
                acc, aphase = self._ring_next(acc, aphase, self.acc_stages)
                fslot = fslot + cutlass.Int32(1)
                if fslot == cutlass.Int32(self.full_slots):
                    fslot = cutlass.Int32(0)
            with cute.arch.elect_one():
                # The tile's A buffer is free for the tile after next once these MMAs complete (its K stage was
                # released by the scale-transposition warp after the copies).
                _commit_arrive(a_free + abuf * cutlass.Int32(8))
            abuf = abuf ^ cutlass.Int32(1)
            kslot, kphase = self._ring_next(kslot, kphase, self.k_stages)
        return kslot, kphase, acc, aphase, fslot, abuf

    @cute.jit
    def _issue_tiles(self, count, n_live, kslot, kphase, acc, aphase, fslot, b_lo, sfb_t, sfa0, tbase, full_addr,
                     bars, k_sf, a_free, abuf):
        """``count`` tiles of a segment with fewer than four live panels: per tile its stage's K_SF wait, the live
        panels' jobs, then the tile's A_FREE commit (the scale-transposition warp releases the K stage itself)."""
        for i in cutlass.range(count, unroll=1):
            # The tile's K operand and K scales are in its TMEM A buffer once the K stage's K_SF phase completes.
            _wait_spin_at(k_sf + kslot * cutlass.Int32(8), kphase)
            tcgen05_fence_after()
            sfa_t = sfa0 + abuf * cutlass.Int32(8)
            free_base = shared_address(bars[ACC_FREE])
            a_t0 = tbase + cutlass.Int32(self.a_col) + abuf * cutlass.Int32(16)
            for panel in cutlass.range_constexpr(self.panels):
                if cutlass.const_expr(panel == 0):
                    acc, aphase, fslot = self._tmem_job(
                        acc, aphase, fslot, a_t0, b_lo[panel], sfa_t, sfb_t[panel], tbase, full_addr, free_base,
                    )
                else:
                    if cutlass.Int32(panel) < n_live:
                        acc, aphase, fslot = self._tmem_job(
                            acc, aphase, fslot, a_t0, b_lo[panel], sfa_t, sfb_t[panel], tbase, full_addr,
                            free_base,
                        )
            with cute.arch.elect_one():
                _commit_arrive(a_free + abuf * cutlass.Int32(8))
            abuf = abuf ^ cutlass.Int32(1)
            kslot, kphase = self._ring_next(kslot, kphase, self.k_stages)
        return kslot, kphase, acc, aphase, fslot, abuf

    @cute.jit
    def _tmem_job(self, acc, aphase, fslot, a_t0, b_lo, sfa_t, sfb_t, tbase, full_addr, free_base):
        """One job of ``_issue_tiles`` with matrix A in Tensor Memory (``_mma_job_tmem_at``): the same stage, slot,
        operands and commit as a job of the two-kernel score GEMM; returns the next job's ring positions."""
        _mma_job_tmem_at(
            free_base + acc * cutlass.Int32(8), aphase ^ cutlass.Int32(1), tbase + acc * cutlass.Int32(self.acc_cols),
            a_t0, a_t0 + cutlass.Int32(8), _desc64(b_lo, DESC_HI64), _desc64(b_lo + cutlass.Int32(2), DESC_HI64),
            sfa_t, sfa_t + cutlass.Int32(4), sfb_t, sfb_t + cutlass.Int32(4), full_addr + fslot * cutlass.Int32(8),
        )
        acc, aphase = self._ring_next(acc, aphase, self.acc_stages)
        fslot = fslot + cutlass.Int32(1)
        if fslot == cutlass.Int32(self.full_slots):
            fslot = cutlass.Int32(0)
        return acc, aphase, fslot

    # ------------------------------------------------------------------
    # Q (select warps 0-15)
    # ------------------------------------------------------------------

    @cute.jit
    def _produce_q_segment(self, qw, task, segment, mTasks, mQ, q_base, qsf_base, bars, lane,
                           nb: cutlass.Constexpr[int] = 4):
        """The two-kernel ``_produce_q_segment`` (multi-panel, meta-prefetch branch) with every (panel, K step)
        unit quantized by ``_quantize_unit8`` (the same rounds with ``nb`` 256-bit loads in flight: four at the
        select role's 40 registers, eight before it releases registers): the same codes and scales land in the
        same slots."""
        row = task * cutlass.Int32(TASK_WORDS)
        slot = segment % cutlass.Int32(2)
        phase = (segment // cutlass.Int32(2)) & cutlass.Int32(1)
        self._bar_wait(bars[Q_FREE] + slot, phase ^ cutlass.Int32(1))
        query = mTasks[row + TASK_Q_START] + mTasks[row + TASK_Q_BEGIN]
        q_count, n_live = self._live_queries(mTasks, row)
        # Half units (panel, K step, query half), dealt round-robin over the quantization warps.
        for unit in cutlass.range(qw, 4 * n_live, self.quant_warps, unroll=1):
            panel = unit // cutlass.Int32(4)
            step = (unit // cutlass.Int32(2)) % cutlass.Int32(2)
            half = unit % cutlass.Int32(2)
            self._quantize_unit8(
                mQ,
                query + panel * cutlass.Int32(8),
                q_count - panel * cutlass.Int32(8),
                q_base + slot * self.q_slot_bytes + panel * self.panel_bytes,
                qsf_base + slot * self.qsf_slot_bytes + panel * cutlass.Int32(1024),
                step,
                half,
                lane,
                nb,
            )
        # Every quantization warp arrives once per segment, units or not.
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.mbarrier_arrive(bars[Q_FULL] + slot)

    @cute.jit
    def _quantize_unit8(self, mQ, query_row, query_count, q_panel_base, sf_panel_base, step, half, lane,
                        nb: cutlass.Constexpr[int] = 4):
        """``_Q4PersistentSm100._quantize_unit8_coalesced`` (predicated form), one query half (rounds
        ``8 half .. 8 half + 7``, queries ``4 half .. 4 half + 3``) of its sixteen rounds, in batches of ``nb``
        256-bit loads in flight (four at the select role's 40 registers, eight before it decreases): every round
        loads, quantizes and stores exactly as there (absent queries load nothing and store zeros)."""
        group = lane % cutlass.Int32(4)
        h8 = lane // cutlass.Int32(4)
        byte = step * cutlass.Int32(32) + group * cutlass.Int32(8)
        source = (
            mQ.iterator.toint()
            + cutlass.Int64(query_row) * cutlass.Int64(4096)
            + cutlass.Int64(h8 * cutlass.Int32(256) + step * cutlass.Int32(128) + group * cutlass.Int32(32))
        )
        # Round r = 8 half + i (i = nb part + k): query 4 half + i // 2 (the run-time part 4 half is even, so
        # query % 2 == (i // 2) % 2 and the head half 8 (r % 2) == 8 (k % 2), nb even, are trace-time values).
        q_half = half * cutlass.Int32(4)
        source = source + cutlass.Int64(q_half) * cutlass.Int64(4096)
        for part in cutlass.range_constexpr(8 // nb):
            batch = []
            for k in cutlass.range_constexpr(nb):
                qc = (part * nb + k) // 2
                head_base = 8 * (k % 2)
                batch.append(
                    _load_q32_global_na(
                        source + cutlass.Int64(qc * 4096 + head_base * 256),
                        q_half + cutlass.Int32(qc) < query_count,
                    )
                )
            for k in cutlass.range_constexpr(nb):
                qc = (part * nb + k) // 2
                query = q_half + cutlass.Int32(qc)
                head = h8 + cutlass.Int32(8 * (k % 2))
                lo, hi, sc = self._quantize_words(batch[k])
                swizzled = byte ^ (
                    ((head >> cutlass.Int32(1)) & cutlass.Int32(3)) << cutlass.Int32(4)
                )
                _store_shared_pair(
                    q_panel_base + (query * cutlass.Int32(16) + head) * cutlass.Int32(64) + swizzled,
                    lo,
                    hi,
                )
                _store_shared_u8(
                    sf_panel_base
                    + step * cutlass.Int32(512)
                    + (cutlass.Int32(16 * (qc % 2)) + head) * cutlass.Int32(16)
                    + (query // cutlass.Int32(2)) * cutlass.Int32(4)
                    + group,
                    sc,
                )

    # ------------------------------------------------------------------
    # Select (warps 12-27): rows s + 16 k of select warp s
    # ------------------------------------------------------------------

    @cute.jit
    def _stage_range(self, mPersist, mTasks, num_tasks, sRange, lane):
        """Warp 8, before the CTA barrier: this CTA's range of the window's (task, K tile) sequence into ``sRange``
        (w_begin, w_end, first task, total cost), stored by lane 0; the barrier orders it before every read.

        Every window balances a cost instead of bare tiles (computed on the device from the plan's task table and
        grid): every task segment costs SEGMENT_COST tiles on top of its tiles (the segment's finish: exact cut and
        emit or piece merge of its rows on the select warps), i.e. position ``w`` of task ``t`` has the cumulative
        cost ``F(w) = w + SEGMENT_COST * (t + 1)`` and CTA ``c`` takes the positions with
        ``floor(c * FT / grid) <= F(w) < floor((c + 1) * FT / grid)``, ``FT = tiles + SEGMENT_COST * tasks``.
        Ranges stay contiguous and every task keeps its natural tile order; only where the ranges are cut changes."""
        cta, _, _ = cute.arch.block_idx()
        cta = cutlass.Int32(cta)
        gdim, _, _ = cute.arch.grid_dim()
        gdim = cutlass.Int32(gdim)
        pb = cta * cutlass.Int32(PERSIST_WORDS)
        # Persist row of the schedule: [0] w_begin, [1] w_end, [2] first task.
        w_begin = mPersist[pb]
        w_end = mPersist[pb + cutlass.Int32(1)]
        first = mPersist[pb + cutlass.Int32(2)]
        fcost = cutlass.Int32(0)
        if num_tasks > cutlass.Int32(0):
            cw_begin, cw_end, cfirst, cfcost = self._cost_range(mTasks, num_tasks, cta, gdim, lane)
            # FT >= grid keeps the cost boundaries strictly increasing: every CTA between a task's first and last CTA
            # then holds a piece of it (the piece merge arrival targets count exactly those CTAs). The plan claims
            # only windows with at least one task per CTA (num_tasks >= grid), so FT >= SEGMENT_COST * grid >= grid;
            # the schedule's balanced range (the persist row read above, total cost 0) is the kernel's fallback for a
            # window outside that precondition.
            if cfcost >= gdim:
                w_begin = cw_begin
                w_end = cw_end
                first = cfirst
                fcost = cfcost
        if lane == cutlass.Int32(0):
            sRange[0] = w_begin
            sRange[1] = w_end
            sRange[2] = first
            sRange[3] = fcost

    @cute.jit
    def _persist_fields(self, sRange):
        """``(w_begin, w_end, first task)`` of this CTA. ``_stage_range`` stores the range before the CTA barrier
        that every role passes before its first read, so no mbarrier wait is needed."""
        return sRange[0], sRange[1], sRange[2]

    @cute.jit
    def _cost_place(self, x, t_star, p_star, l_star):
        """``(w, task of w)``: the first position whose cumulative cost reaches ``x`` (see ``_stage_range``), from
        the last task ``t_star`` with ``G_t <= x`` (-1: none)."""
        w = cutlass.Int32(0)
        task = cutlass.Int32(0)
        if t_star >= cutlass.Int32(0):
            off = x - p_star - cutlass.Int32(SEGMENT_COST) * (t_star + cutlass.Int32(1))
            if off < l_star:
                w = p_star + off
                task = t_star
            else:
                w = p_star + l_star
                task = t_star + cutlass.Int32(1)
        return w, task

    @cute.jit
    def _cost_range(self, mTasks, n, cta, gdim, lane):
        """``(w_begin, w_end, first task, FT)`` of the cost-balanced rule (``_stage_range``). Both range ends
        ``x0 = floor(c * FT / grid)`` and ``x1 = floor((c + 1) * FT / grid)`` are placed by one 32-ary warp search
        of the last task ``t`` with ``G_t = prefix_t + SEGMENT_COST * (t + 1) <= x`` (G increases strictly with t);
        the first step's loads do not depend on the targets and go out with the last task's."""
        cost = cutlass.Int32(SEGMENT_COST)
        # The first search step probes tasks lane * ceil(n / 32) for both ends (both start on [0, n)): its loads depend
        # on n only and are issued with the last task's, so the range costs one load round trip.
        t_first = lane * ((n + cutlass.Int32(31)) // cutlass.Int32(32))
        p_first = cutlass.Int32(0)
        l_first = cutlass.Int32(0)
        if t_first < n:
            p_first = mTasks[t_first * cutlass.Int32(TASK_WORDS) + TASK_TILE_PREFIX]
            l_first = mTasks[t_first * cutlass.Int32(TASK_WORDS) + TASK_TILES]
        last = (n - cutlass.Int32(1)) * cutlass.Int32(TASK_WORDS)
        p_last = mTasks[last + TASK_TILE_PREFIX]
        l_last = mTasks[last + TASK_TILES]
        fcost = p_last + l_last + cost * n
        x0 = cutlass.Int32((cutlass.Int64(cta) * cutlass.Int64(fcost)) // cutlass.Int64(gdim))
        x1 = cutlass.Int32((cutlass.Int64(cta + cutlass.Int32(1)) * cutlass.Int64(fcost)) // cutlass.Int64(gdim))
        lo0 = cutlass.Int32(0)
        hi0 = n
        lo1 = cutlass.Int32(0)
        hi1 = n
        f0 = cutlass.Int32(0)
        f1 = cutlass.Int32(0)
        ts0 = cutlass.Int32(-1)
        ps0 = cutlass.Int32(0)
        ls0 = cutlass.Int32(0)
        ts1 = cutlass.Int32(-1)
        ps1 = cutlass.Int32(0)
        ls1 = cutlass.Int32(0)
        pending = cutlass.Int32(1)
        step = cutlass.Int32(0)
        while pending != cutlass.Int32(0):
            s0 = (hi0 - lo0 + cutlass.Int32(31)) // cutlass.Int32(32)
            s1 = (hi1 - lo1 + cutlass.Int32(31)) // cutlass.Int32(32)
            ta = lo0 + lane * s0
            tb = lo1 + lane * s1
            pa = p_first
            la = l_first
            pb = p_first
            lb = l_first
            ok0 = cutlass.Boolean(False)
            ok1 = cutlass.Boolean(False)
            if step != cutlass.Int32(0):
                if ta < hi0:
                    pa = mTasks[ta * cutlass.Int32(TASK_WORDS) + TASK_TILE_PREFIX]
                    la = mTasks[ta * cutlass.Int32(TASK_WORDS) + TASK_TILES]
                if tb < hi1:
                    pb = mTasks[tb * cutlass.Int32(TASK_WORDS) + TASK_TILE_PREFIX]
                    lb = mTasks[tb * cutlass.Int32(TASK_WORDS) + TASK_TILES]
            step = step + cutlass.Int32(1)
            if ta < hi0:
                if pa + cost * (ta + cutlass.Int32(1)) <= x0:
                    ok0 = cutlass.Boolean(True)
            if tb < hi1:
                if pb + cost * (tb + cutlass.Int32(1)) <= x1:
                    ok1 = cutlass.Boolean(True)
            c0 = cutlass.Int32(cute.arch.popc(cutlass.Uint32(cute.arch.vote_ballot_sync(ok0))))
            c1 = cutlass.Int32(cute.arch.popc(cutlass.Uint32(cute.arch.vote_ballot_sync(ok1))))
            src0 = c0 - cutlass.Int32(1)
            src1 = c1 - cutlass.Int32(1)
            if src0 < cutlass.Int32(0):
                src0 = cutlass.Int32(0)
            if src1 < cutlass.Int32(0):
                src1 = cutlass.Int32(0)
            q0 = cutlass.Int32(shfl_idx_u32(cutlass.Uint32(pa), src0))
            r0 = cutlass.Int32(shfl_idx_u32(cutlass.Uint32(la), src0))
            q1 = cutlass.Int32(shfl_idx_u32(cutlass.Uint32(pb), src1))
            r1 = cutlass.Int32(shfl_idx_u32(cutlass.Uint32(lb), src1))
            if f0 == cutlass.Int32(0):
                if c0 == cutlass.Int32(0):
                    f0 = cutlass.Int32(1)
                elif s0 == cutlass.Int32(1):
                    ts0 = lo0 + src0
                    ps0 = q0
                    ls0 = r0
                    f0 = cutlass.Int32(1)
                else:
                    lo0 = lo0 + src0 * s0
                    if lo0 + s0 < hi0:
                        hi0 = lo0 + s0
            if f1 == cutlass.Int32(0):
                if c1 == cutlass.Int32(0):
                    f1 = cutlass.Int32(1)
                elif s1 == cutlass.Int32(1):
                    ts1 = lo1 + src1
                    ps1 = q1
                    ls1 = r1
                    f1 = cutlass.Int32(1)
                else:
                    lo1 = lo1 + src1 * s1
                    if lo1 + s1 < hi1:
                        hi1 = lo1 + s1
            pending = (cutlass.Int32(1) - f0) | (cutlass.Int32(1) - f1)
            if f0 != cutlass.Int32(0):
                hi0 = lo0
            if f1 != cutlass.Int32(0):
                hi1 = lo1
        w_begin, first = self._cost_place(x0, ts0, ps0, ls0)
        w_end, last_task = self._cost_place(x1, ts1, ps1, ls1)
        if w_begin >= w_end:
            first = cutlass.Int32(0)
        return w_begin, w_end, first, fcost

    @cute.jit
    def _cta_of(self, pos, task, per, extra, fcost):
        """CTA whose range holds position ``pos`` of ``task``: the schedule's balanced range
        (``_persistent_work``) when ``fcost`` is 0, else the cost-balanced range of ``_stage_range`` (the
        largest c with ``floor(c * FT / grid) <= F(pos)``)."""
        c = cutlass.Int32(0)
        if fcost > cutlass.Int32(0):
            gdim, _, _ = cute.arch.grid_dim()
            f = pos + cutlass.Int32(SEGMENT_COST) * (task + cutlass.Int32(1))
            c = cutlass.Int32(
                ((cutlass.Int64(f) + cutlass.Int64(1)) * cutlass.Int64(gdim) - cutlass.Int64(1)) // cutlass.Int64(fcost)
            )
        else:
            big = extra * (per + cutlass.Int32(1))
            if pos < big:
                c = pos // (per + cutlass.Int32(1))
            else:
                c = extra + (pos - big) // per
        return c

    # Row state of a select warp: its rows s + 16 k keep (count, gate, competing end, ring key) in registers
    # (trace-time indices only); a run-time row index reaches them through select chains.

    @cute.jit
    def _pick(self, rCnt, rGate, j):
        cnt = rCnt[0]
        gate = rGate[0]
        for i in cutlass.range_constexpr(1, ROWS_PER_WARP):
            if j == cutlass.Int32(i):
                cnt = rCnt[i]
                gate = rGate[i]
        return cnt, gate

    @cute.jit
    def _pick_i32(self, rTab, j):
        val = rTab[0]
        for i in cutlass.range_constexpr(1, ROWS_PER_WARP):
            if j == cutlass.Int32(i):
                val = rTab[i]
        return val

    @cute.jit
    def _put(self, rCnt, rGate, j, cnt, gate):
        for i in cutlass.range_constexpr(ROWS_PER_WARP):
            if j == cutlass.Int32(i):
                rCnt[i] = cnt
                rGate[i] = gate

    @cute.jit
    def _segment_init(self, sw, task, mTasks, mRowVisible, rCnt, rGate, rEnd, rVis, mGate, certified):
        row = task * cutlass.Int32(TASK_WORDS)
        q_begin = mTasks[row + TASK_Q_BEGIN]
        q_count = mTasks[row + TASK_Q_END] - q_begin
        out0 = mTasks[row + TASK_SCORE_START] + q_begin
        for j in cutlass.range_constexpr(ROWS_PER_WARP):
            r = sw + cutlass.Int32(SELECT_WARPS * j)
            # Visible blocks of the row (0 outside the task), kept for the segment's finish.
            v = cutlass.Int32(0)
            if r < q_count:
                v = mRowVisible[out0 + r]
            rVis[j] = v
            e = cutlass.Int32(self.init_blocks)
            if cutlass.const_expr(self.need > 0):
                e = self.sel.competing_end(v)
            # Competing blocks [init, end) of the row, as their count: block b competes exactly when
            # (unsigned)(b - init) < end - init.
            rEnd[j] = e - cutlass.Int32(self.init_blocks)
            rCnt[j] = cutlass.Int32(0)
            rGate[j] = self.sel.make_key(1)
            if cutlass.const_expr(self.need > 0):
                if certified:
                    # Certified gate (_certify_gate): the task's other piece, once it cut this row to at least need
                    # keys, raised the row's global gate to its cut threshold, a lower bound of the row's need-th key
                    # from blocks actually scored, so this piece appends only keys at or above it (0: not raised).
                    g = ld_relaxed_gpu(self.sel.gate_addr(mGate, task * cutlass.Int32(RING_ROWS) + r), cutlass.Uint32)
                    rGate[j] = umax32(cutlass.Uint32(1), g)

    @cute.jit
    def _select_segment(self, sw, w, end, task_base, sRing, ring_full, sCand, rCnt, rGate, rEnd, rKey, rstage,
                        rphase, lane):
        """The segment's tiles from the key ring: the rows' entries into registers, the stage released, then per row
        the straight-line pass (key, competing mask, one ballot of the gate test, the appends where the tile's keys
        fit; the lane's own gate test predicates its store) and the exact compaction of the rows that overflow."""
        cap = cutlass.Int32(self.sel.capacity)
        lt = lanemask_lt()
        # This lane's ring word of the row pair (s, s + 16) in stage 0 (block lane at slot lane ^ 8 (s % 4)).
        lane_slot = _pinned(sw * cutlass.Int32(RING_BLOCKS) + (lane ^ ((sw & cutlass.Int32(3)) << cutlass.Int32(3))))
        # Shared byte address of this lane's ring word in stage 0 (a stage is ring_stage_words words on).
        ring_byte = _pinned(smem_address(sRing.iterator) + lane_slot * cutlass.Int32(4))
        # Block of this lane in tile ``work``: 32 work + blk_base.
        blk_base = _pinned(lane - task_base * cutlass.Int32(RING_BLOCKS))
        # The rows' competing counts, held in registers through the segment's tiles.
        for j in cutlass.range_constexpr(ROWS_PER_WARP):
            rEnd[j] = _pinned(rEnd[j])
        # Every row enters a tile with at most capacity - 32 keys, so the tile's (at most 32) appends always
        # fit; a row past that fill after the tile is compacted (to at most the keep limit) before the next one.
        fill = cutlass.Int32(self.sel.capacity - 32)
        row_addr = []
        for j in cutlass.range_constexpr(ROWS_PER_WARP):
            row_addr.append(_pinned(
                smem_address(sCand.iterator)
                + (sw + cutlass.Int32(SELECT_WARPS * j)) * cap * cutlass.Int32(self.sel.key_bytes)
            ))
        # This lane's block, advanced by one tile per iteration, as its id part (0xFFFF - block) and competing offset
        # (block - init).
        blk0 = w * cutlass.Int32(RING_BLOCKS) + blk_base
        idp = cutlass.Uint32(_pinned(cutlass.Int32(0xFFFF) - blk0))
        comp = cutlass.Uint32(_pinned(blk0 - cutlass.Int32(self.init_blocks)))
        # Each row's next append address, relative to row 0's buffer (row j's buffer starts row_step bytes on, a
        # constant store offset), so one maximum of the two tests both rows' fill.
        row_step = SELECT_WARPS * self.sel.capacity * self.sel.key_bytes
        rWa = cute.make_rmem_tensor((ROWS_PER_WARP,), cutlass.Int32)
        fill_addr = row_addr[0] + fill * cutlass.Int32(4)
        for j in cutlass.range_constexpr(ROWS_PER_WARP):
            rWa[j] = row_addr[0] + rCnt[j] * cutlass.Int32(4)
        # Ring half of this warp's rows (s and s + 16: panels s // 8 and s // 8 + 2): its full / empty barriers.
        full_s = ring_full + ((sw >> cutlass.Int32(3)) & cutlass.Int32(1)) * cutlass.Int32(self.ring_stages)
        # The previous segment's finish read the rows' buffers (cuts, sorts, emits) in every lane; this segment's
        # appends overwrite them from other lanes: order the two across the warp.
        warp_barrier()
        # The ring position as one running count (stage: its low bits, parity: the next bit; the ring holds
        # a power-of-two number of stages). Per tile both rows' gate ballots come first; a tile none of whose keys
        # reaches either row's gate (or competes) appends nothing and leaves both fills unchanged.
        lg = cutlass.const_expr(self.ring_stages.bit_length() - 1)
        full_b = _pinned(shared_address(full_s))
        rc0 = rstage + (rphase << cutlass.Int32(lg))
        rc_end = rc0 + (end - w)
        # The stage's full barrier address and pass parity, carried from tile to tile in (vector) registers; the
        # stage's empty barrier is a constant offset on (ring_empty follows ring_full: 2 ring_stages barriers),
        # and its ring word is linear in the barrier address (ring_stage_words / 2 bytes per barrier byte).
        empty_off = cutlass.const_expr(2 * self.ring_stages * 8)
        rb_scale = cutlass.const_expr(self.ring_stage_words // 2)
        fb = _pinned(full_b + rstage * cutlass.Int32(8))
        fb_end = _pinned(full_b + cutlass.Int32(8 * self.ring_stages))
        rb_off = _pinned(ring_byte - full_b * cutlass.Int32(rb_scale))
        pbit = _pinned(rphase)
        for rc in cutlass.range(rc0, rc_end, unroll=1):
            _wait_spin_at(fb, pbit)
            rKey[0] = ld_shared_u32(fb * cutlass.Int32(rb_scale) + rb_off)
            # The keys are in registers: the half-stage is free for its drain group.
            _arrive_at(fb, empty_off)
            if cutlass.const_expr(self.need > 0):
                # Both rows' FP16 scores in one ring word (row 1 in [31:16], row 0 in [15:0]), ordered as one packed
                # pair, each key then placed in [31:16] over the block's id part by one byte permute.
                kp = _half2_order(rKey[0])
                keys = []
                passed = []
                bits = []
                for j in cutlass.range_constexpr(ROWS_PER_WARP):
                    key = _prmt(kp, idp, 0x3254 if j == 1 else 0x1054)
                    # Appended when it reaches the gate and the block competes ([init, end) of the row).
                    ok = cutlass.Uint32(0)
                    if key >= rGate[j] and comp < cutlass.Uint32(rEnd[j]):
                        ok = cutlass.Uint32(1)
                    keys.append(key)
                    passed.append(ok)
                    bits.append(cutlass.Uint32(cute.arch.vote_ballot_sync(ok != cutlass.Uint32(0))))
                idp = idp - cutlass.Uint32(RING_BLOCKS)
                comp = comp + cutlass.Uint32(RING_BLOCKS)
                if (bits[0] | bits[1]) != cutlass.Uint32(0):
                    for j in cutlass.range_constexpr(ROWS_PER_WARP):
                        rWa[j] = _append_bits_at(rWa[j], keys[j], passed[j], bits[j], lt, j * row_step)
                    if umax32(cutlass.Uint32(rWa[0]), cutlass.Uint32(rWa[1])) > cutlass.Uint32(fill_addr):
                        for j in cutlass.range(ROWS_PER_WARP, unroll=1):
                            wa, gate = self._pick(rWa, rGate, j)
                            cnt = (wa - row_addr[0]) >> cutlass.Int32(2)
                            if cnt > fill:
                                # Exact compaction (the gate rises to the smallest kept key); more than fill keys,
                                # so the first fill / 32 registers are all occupied.
                                cnt, gate = self.sel.compact(
                                    sCand, (sw + cutlass.Int32(SELECT_WARPS) * j) * cap, cnt, gate, lane,
                                    self.sel.keep_limit, MEDIAN_ACCEPT, (self.sel.capacity - 32) // 32,
                                )
                                self._put(rWa, rGate, j, row_addr[0] + cnt * cutlass.Int32(4), gate)
            fb = fb + cutlass.Int32(8)
            if fb == fb_end:
                fb = full_b
                pbit = pbit ^ cutlass.Int32(1)
        rstage = rc_end & cutlass.Int32(self.ring_stages - 1)
        rphase = (rc_end >> cutlass.Int32(lg)) & cutlass.Int32(1)
        for j in cutlass.range_constexpr(ROWS_PER_WARP):
            rCnt[j] = (rWa[j] - row_addr[0]) >> cutlass.Int32(2)
        return rstage, rphase

    @cute.jit
    def _select_role(
        self, sw, w_begin, w_end, first_task, num_tasks, mTasks, mQ, q_base, qsf_base, bars,
        sRing, ring_full, sCand, mRowVisible, mTopkIdx, mTopkLength, mCounter, mGate, mPub, mPubCount, sRange, lane,
    ):
        """Select warp ``sw``: per segment its two rows from the key ring, then the segment's finish (exact cut
        and emit, or the piece merge of a split task) while the drains already fill the ring with the next segment.
        Every select warp also quantizes Q: the range's first two segments up front (the first before the select warps
        release registers), then two segments ahead (the slot of segment s + 2 is released by segment s's MMAs,
        which precede segment s's last tile in the ring)."""
        task = cutlass.Int32(0)
        task_base = cutlass.Int32(0)
        end = cutlass.Int32(0)
        rstage = cutlass.Int32(0)
        rphase = cutlass.Int32(0)
        segment = cutlass.Int32(0)
        rCnt = cute.make_rmem_tensor((ROWS_PER_WARP,), cutlass.Int32)
        rEnd = cute.make_rmem_tensor((ROWS_PER_WARP,), cutlass.Int32)
        rGate = cute.make_rmem_tensor((ROWS_PER_WARP,), self.sel.key_dtype)
        rKey = cute.make_rmem_tensor((ROWS_PER_WARP,), cutlass.Uint32)
        rVis = cute.make_rmem_tensor((ROWS_PER_WARP,), cutlass.Int32)
        cta, _, _ = cute.arch.block_idx()
        cta = cutlass.Int32(cta)
        quant = sw < cutlass.Int32(Q_WARPS)
        # Total cost of the cost-balanced ranges (0: the schedule's balanced ranges), staged with the range.
        fcost = sRange[3]
        task = first_task
        w = w_begin
        if w < w_end:
            # Q of the range's first segment before the select warps release registers: eight 256-bit loads in
            # flight per lane (one round trip instead of two), so the first MMAs start sooner.
            if quant:
                self._prefetch_q(sw, task, mTasks, mQ, lane)
                self._produce_q_segment(sw, task, segment, mTasks, mQ, q_base, qsf_base, bars, lane, 8)
        # setmaxnreg: every select warp decreases here together (the drain warps' increase waits for it), then arrives
        # on the register handoff barrier the drain warps sleep on (``REG_HANDOFF_BAR``).
        cute.arch.setmaxregister_decrease(REGS_SELECT)
        cute.arch.barrier_arrive(barrier_id=REG_HANDOFF_BAR, number_of_threads=REG_HANDOFF_THREADS)
        # The schedule's balance (``_persistent_work``: ``per`` tiles per CTA, the first ``extra`` CTAs one more),
        # read once for every segment finish of the range (after the first Q: its load does not delay the first MMAs).
        gdim, _, _ = cute.arch.grid_dim()
        gdim = cutlass.Int32(gdim)
        total = cutlass.Int32(0)
        if num_tasks > cutlass.Int32(0):
            last_row = (num_tasks - cutlass.Int32(1)) * cutlass.Int32(TASK_WORDS)
            total = mTasks[last_row + TASK_TILE_PREFIX] + mTasks[last_row + TASK_TILES]
        per = total // gdim
        extra = total - per * gdim
        if w < w_end:
            # Q of the range's second segment.
            task_base, end = self._chunk_segment(mTasks, task, w_end)
            if end < w_end:
                if quant:
                    self._prefetch_q(sw, task + cutlass.Int32(1), mTasks, mQ, lane)
                    self._produce_q_segment(
                        sw, task + cutlass.Int32(1), segment + cutlass.Int32(1), mTasks, mQ, q_base, qsf_base,
                        bars, lane,
                    )
        while w < w_end:
            task_base, end = self._chunk_segment(mTasks, task, w_end)
            # The BF16 rows segment + 2 quantizes after this segment's tiles head for L2 now.
            if quant:
                if end < w_end:
                    nb, ne = self._chunk_segment(mTasks, task + cutlass.Int32(1), w_end)
                    if ne < w_end:
                        self._prefetch_q(sw, task + cutlass.Int32(2), mTasks, mQ, lane)
            # The range's last segment, when it holds its task's start, is the first piece of a task that the next
            # range continues; that range took its piece first (its first segment), so its certified gate is usually
            # already raised when this one starts.
            certified = task_base >= w_begin and end == w_end
            self._segment_init(sw, task, mTasks, mRowVisible, rCnt, rGate, rEnd, rVis, mGate, certified)
            rstage, rphase = self._select_segment(
                sw, w, end, task_base, sRing, ring_full, sCand, rCnt, rGate, rEnd, rKey, rstage, rphase, lane,
            )
            # Q of segment + 2: its slot is released by this segment's MMAs (done: this segment's last tile
            # has passed the ring).
            if quant:
                if end < w_end:
                    nb, ne = self._chunk_segment(mTasks, task + cutlass.Int32(1), w_end)
                    if ne < w_end:
                        self._produce_q_segment(
                            sw, task + cutlass.Int32(2), segment + cutlass.Int32(2), mTasks, mQ, q_base,
                            qsf_base, bars, lane,
                        )
            self._finish_segment(
                sw, task, task_base, w_begin, w_end, per, extra, fcost, cta, num_tasks, mTasks, rVis,
                mTopkIdx, mTopkLength, mCounter, mGate, mPub, mPubCount, sCand, rCnt, rGate, lane,
            )
            w = end
            task += cutlass.Int32(1)
            segment += cutlass.Int32(1)

    @cute.jit
    def _finish_segment(
        self, wi, task, task_base, w_begin, w_end, per, extra, fcost, cta, num_tasks, mTasks, rVis,
        mTopkIdx, mTopkLength, mCounter, mGate, mPub, mPubCount, sCand, rCnt, rGate, lane,
    ):
        row = task * cutlass.Int32(TASK_WORDS)
        q_begin = mTasks[row + TASK_Q_BEGIN]
        q_count = mTasks[row + TASK_Q_END] - q_begin
        out0 = mTasks[row + TASK_SCORE_START] + q_begin
        tiles = mTasks[row + TASK_TILES]
        cap = cutlass.Int32(self.sel.capacity)
        holds_start = task_base >= w_begin
        whole = holds_start and task_base + tiles <= w_end
        # Visible blocks of the warp's rows (lane j: row wi + 16 j; 0 outside the task), read at segment init.
        vis_lane = cutlass.Int32(0)
        if lane < cutlass.Int32(ROWS_PER_WARP):
            vis_lane = self._pick_i32(rVis, lane)
        # Short rows (V <= 128, or need == 0): the forced / visible blocks, written by the piece holding the
        # task start.
        if holds_start:
            for j in cutlass.range(ROWS_PER_WARP, unroll=1):
                r = wi + cutlass.Int32(SELECT_WARPS) * j
                if r < q_count:
                    visible = cutlass.Int32(shfl_idx_u32(cutlass.Uint32(vis_lane), j))
                    ranked = visible > cutlass.Int32(TOPK)
                    if cutlass.const_expr(self.need == 0):
                        ranked = cutlass.Boolean(False)
                    if not ranked:
                        if visible > cutlass.Int32(TOPK):
                            self.sel.emit_ranked_sorted(
                                mTopkIdx, mTopkLength, out0 + r, visible, sCand, r * cap, lane
                            )
                        else:
                            self.sel.emit_short(mTopkIdx, mTopkLength, out0 + r, visible, lane)
        if cutlass.const_expr(self.need > 0):
            if whole:
                for j in cutlass.range(ROWS_PER_WARP, unroll=1):
                    r = wi + cutlass.Int32(SELECT_WARPS) * j
                    if r < q_count:
                        visible = cutlass.Int32(shfl_idx_u32(cutlass.Uint32(vis_lane), j))
                        if visible > cutlass.Int32(TOPK):
                            cnt, gate = self._pick(rCnt, rGate, j)
                            cnt, gate = self.sel.finalize(sCand, r * cap, cnt, gate, lane)
                            self.sel.emit_ranked_sorted(
                                mTopkIdx, mTopkLength, out0 + r, visible, sCand, r * cap, lane
                            )
            else:
                # A task split over exactly two pieces (a rule of the CTA ranges: its first and last tile lie in
                # adjacent ranges) finishes without sorting (_pieces_pair); longer splits merge sorted lists.
                first_c = self._cta_of(task_base, task, per, extra, fcost)
                last_c = self._cta_of(task_base + tiles - cutlass.Int32(1), task, per, extra, fcost)
                if last_c - first_c == cutlass.Int32(1):
                    self._pieces_pair(
                        wi, task, first_c, cta, out0, vis_lane, mTopkIdx, mTopkLength, mCounter, mGate, mPub,
                        mPubCount, sCand, rCnt, rGate, lane,
                    )
                else:
                    self._pieces_sorted(
                        wi, task, task_base, tiles, per, extra, fcost, cta, num_tasks, out0, vis_lane,
                        mTopkIdx, mTopkLength, mCounter, mPub, sCand, rCnt, rGate, lane,
                    )

    @cute.jit
    def _certify_gate(self, mGate, idx_lane, ranked_lane, rCnt, rGate, lane):
        """FP16 task split over two pieces, after a piece's cut: lane j raises row j's global gate (``red.max``) to the
        row's gate when the piece kept at least need keys: then at least need of the row's scored keys are at or above
        it, so it is a lower bound of the row's need-th key (the other piece may start from it, _segment_init). A task
        of more pieces keeps its gates at 0. The same lane later resets the gate when it is the row's last arriver, so
        the raise precedes the reset in its program order, and every piece raises before it arrives."""
        if ranked_lane:
            cnt_l, gate_l = self._pick(rCnt, rGate, lane)
            if cnt_l >= cutlass.Int32(self.need):
                red_max_gpu(self.sel.gate_addr(mGate, idx_lane), gate_l)

    @cute.jit
    def _slot_of(self, c, first_c):
        """Publish slot of the piece of CTA ``c`` in a task starting in CTA ``first_c``: two per CTA (the
        task whose start it holds, and the one it continues)."""
        s = c * cutlass.Int32(2)
        if c == first_c:
            s = s + cutlass.Int32(1)
        return s

    @cute.jit
    def _pieces_pair(
        self, wi, task, first_c, cta, out0, vis_lane, mTopkIdx, mTopkLength, mCounter, mGate, mPub, mPubCount, sCand,
        rCnt, rGate, lane,
    ):
        """Piece merge of the warp's ranked rows of a task split over exactly two pieces (FP16 keys), without sorting.
        Each piece cuts every row stably to at most PAIR_CAPACITY keys (a superset of its local top-need, still in
        block order: appends follow the blocks and every cut is stable), publishes them (the rest of the slot the
        empty key 0) with their count and arrives on the row counter (target 2). The last arriver loads the other
        piece's whole slot in one round trip (its count: the nonzero keys), finds the row's exact need-th largest key
        over both pieces (every winner is in its piece's local top-need, so in the published or buffered keys) and
        writes the winners piece by piece in block order: the piece holding the task start covers the lower blocks,
        so the output ids ascend without a sort. Exact for every input and independent of the arrival order (the
        winners are a set function of the keys)."""
        cap = cutlass.Int32(self.sel.capacity)
        need = cutlass.Int32(self.need)
        ranked_lane = cutlass.Boolean(False)
        if lane < cutlass.Int32(ROWS_PER_WARP):
            if vis_lane > cutlass.Int32(TOPK):
                ranked_lane = cutlass.Boolean(True)
        ranked = cutlass.Int32(cute.arch.vote_ballot_sync(ranked_lane))
        row_lane = wi + cutlass.Int32(SELECT_WARPS) * lane
        idx_lane = task * cutlass.Int32(RING_ROWS) + row_lane
        holds_start = cta == first_c
        other_c = first_c
        if holds_start:
            other_c = first_c + cutlass.Int32(1)
        my_slot = self._slot_of(cta, first_c)
        other_slot = self._slot_of(other_c, first_c)
        # Early last-arriver check, issued before the cuts (its round trip overlaps them).
        seen = cutlass.Int32(0)
        if ranked_lane:
            seen = ld_relaxed_gpu(self._counter_addr(mCounter, idx_lane), cutlass.Int32)
        for j in cutlass.range(ROWS_PER_WARP, unroll=1):
            if ((ranked >> j) & cutlass.Int32(1)) != cutlass.Int32(0):
                cnt, gate = self._pick(rCnt, rGate, j)
                cnt, gate = self.sel.compact(
                    sCand, (wi + cutlass.Int32(SELECT_WARPS) * j) * cap, cnt, gate, lane, PAIR_CAPACITY
                )
                self._put(rCnt, rGate, j, cnt, gate)
        early_lane = ranked_lane and seen == cutlass.Int32(1)
        early = cutlass.Int32(cute.arch.vote_ballot_sync(early_lane))
        # A row already known to be its counter's last arriver (the other piece arrived) certifies nothing: no piece
        # starts from its gate any more, and it resets the gate itself.
        self._certify_gate(mGate, idx_lane, ranked_lane and not early_lane, rCnt, rGate, lane)
        cute.arch.sync_warp()
        for j in cutlass.range_constexpr(ROWS_PER_WARP):
            if ((ranked >> j) & cutlass.Int32(1)) != cutlass.Int32(0):
                if ((early >> j) & cutlass.Int32(1)) == cutlass.Int32(0):
                    r = wi + cutlass.Int32(SELECT_WARPS * j)
                    cnt = rCnt[j]
                    slot = my_slot * cutlass.Int32(RING_ROWS) + r
                    saddr = self._slot_addr(mPub, slot)
                    # The whole slot: the cut's keys, then the empty key 0 (a merger loads the slot without its count).
                    for c in cutlass.range_constexpr(PAIR_CAPACITY // 32):
                        e = cutlass.Int32(c * 32) + lane
                        k = cutlass.Uint32(0)
                        if e < cnt:
                            k = cutlass.Uint32(sCand[r * cap + e])
                        st_relaxed_gpu(saddr + cutlass.Int64(e) * cutlass.Int64(4), k)
                    if lane == cutlass.Int32(0):
                        st_relaxed_gpu(global_address(mPubCount.iterator) + cutlass.Int64(slot) * cutlass.Int64(4), cnt)
        # The release of the published slots before the arrival; a warp that published nothing (every ranked row is
        # its counter's last arriver) has nothing to release.
        if early != ranked:
            fence_acq_rel_gpu()
        cute.arch.sync_warp()
        last_lane = cutlass.Boolean(False)
        if ranked_lane:
            if seen == cutlass.Int32(1):
                last_lane = cutlass.Boolean(True)
                st_relaxed_gpu(self._counter_addr(mCounter, idx_lane), cutlass.Int32(0))
            else:
                prior = atom_add_gpu(self._counter_addr(mCounter, idx_lane), cutlass.Int32(1))
                if prior == cutlass.Int32(1):
                    last_lane = cutlass.Boolean(True)
                    st_relaxed_gpu(self._counter_addr(mCounter, idx_lane), cutlass.Int32(0))
            if last_lane:
                # Both pieces raised the row's gate before arriving: the last arriver zeroes it for the next call.
                st_relaxed_gpu(self.sel.gate_addr(mGate, idx_lane), cutlass.Uint32(0))
        lastmask = cutlass.Int32(cute.arch.vote_ballot_sync(last_lane))
        if lastmask != cutlass.Int32(0):
            fence_acq_rel_gpu()
            lt = lanemask_lt()
            npr = cutlass.const_expr(PAIR_CAPACITY // 32)
            for j in cutlass.range(ROWS_PER_WARP, unroll=1):
                if ((lastmask >> j) & cutlass.Int32(1)) != cutlass.Int32(0):
                    r = wi + cutlass.Int32(SELECT_WARPS) * j
                    visible = cutlass.Int32(shfl_idx_u32(cutlass.Uint32(vis_lane), j))
                    cnt = self._pick_i32(rCnt, j)
                    oslot = other_slot * cutlass.Int32(RING_ROWS) + r
                    oaddr = self._slot_addr(mPub, oslot)
                    # The other piece's slot holds its keys then empty keys 0 (every real key is above 0): all of it is
                    # loaded in one round trip and its count is the number of nonzero keys.
                    ocnt = cutlass.Int32(0)
                    # Registers 0 .. npr - 1: the first piece's keys (block order), npr .. 2 npr - 1: the second's.
                    rK = cute.make_rmem_tensor((2 * PAIR_CAPACITY // 32,), cutlass.Uint32)
                    mx = cutlass.Uint32(0)
                    for c in cutlass.range_constexpr(npr):
                        e = cutlass.Int32(c * 32) + lane
                        own = cutlass.Uint32(0)
                        if e < cnt:
                            own = cutlass.Uint32(sCand[r * cap + e])
                        oth = ld_relaxed_gpu(oaddr + cutlass.Int64(e) * cutlass.Int64(4), cutlass.Uint32)
                        ocnt = ocnt + cutlass.Int32(
                            cute.arch.popc(cutlass.Uint32(cute.arch.vote_ballot_sync(oth != cutlass.Uint32(0))))
                        )
                        first = oth
                        second = own
                        if holds_start:
                            first = own
                            second = oth
                        rK[c] = first
                        rK[npr + c] = second
                        mx = umax32(mx, umax32(own, oth))
                    total = cnt + ocnt
                    # The exact cut in two stages: a wide-window cut of the union to at most PAIR_CAPACITY keys (the
                    # need-th key is among them), the kept keys moved stably to the front of the row's buffer (its own
                    # keys are in registers by now; block order kept), then the exact cut to need over
                    # PAIR_CAPACITY / 32 registers.
                    lo_w = cutlass.Uint32(1)
                    kept_w = total
                    if total > cutlass.Int32(PAIR_CAPACITY):
                        lo_w, kept_w = self.sel._search_u32(rK, 2 * npr, mx, total, cutlass.Int32(PAIR_CAPACITY), None,
                                                            True)
                    row_addr = smem_address(sCand.iterator) + r * cap * cutlass.Int32(4)
                    cute.arch.sync_warp()
                    waddr = row_addr
                    for c in cutlass.range_constexpr(2 * npr):
                        waddr = keep_store_addr_u32(waddr, rK[c], lo_w, lt)
                    cute.arch.sync_warp()
                    rS = cute.make_rmem_tensor((PAIR_CAPACITY // 32,), cutlass.Uint32)
                    mxs = cutlass.Uint32(0)
                    for c in cutlass.range_constexpr(npr):
                        e = cutlass.Int32(c * 32) + lane
                        ks = cutlass.Uint32(0)
                        if e < kept_w:
                            ks = cutlass.Uint32(sCand[r * cap + e])
                        rS[c] = ks
                        mxs = umax32(mxs, ks)
                    lower = lo_w
                    if kept_w > need:
                        lower, kept = self.sel._search_u32(rS, npr, mxs, kept_w, need, lo_w)
                    # Winners in block order at output slots init .. init + need - 1; forced blocks around them.
                    out_row = global_address(mTopkIdx.iterator) + cutlass.Int64(out0 + r) * cutlass.Int64(TOPK * 4)
                    pos = cutlass.Int32(self.init_blocks)
                    for c in cutlass.range_constexpr(npr):
                        k = rS[c]
                        keep = k >= lower
                        bits = cutlass.Uint32(cute.arch.vote_ballot_sync(keep))
                        if keep:
                            st_global(
                                out_row
                                + cutlass.Int64(pos + cutlass.Int32(cute.arch.popc(bits & lt))) * cutlass.Int64(4),
                                cutlass.Int32(self.sel.key_block(k)),
                            )
                        pos = pos + cutlass.Int32(cute.arch.popc(bits))
                    for c in cutlass.range_constexpr(TOPK // 32):
                        s = cutlass.Int32(c * 32) + lane
                        if s < cutlass.Int32(self.init_blocks):
                            st_global(out_row + cutlass.Int64(s) * cutlass.Int64(4), s)
                        if s >= cutlass.Int32(self.init_blocks + self.need):
                            st_global(out_row + cutlass.Int64(s) * cutlass.Int64(4), visible - cutlass.Int32(TOPK) + s)
                    if lane == cutlass.Int32(0):
                        mTopkLength[out0 + r] = cutlass.Int32(TOPK)

    @cute.jit
    def _slot_addr(self, mPub, slot):
        return global_address(mPub.iterator) + cutlass.Int64(slot) * cutlass.Int64(PAIR_CAPACITY * 4)

    @cute.jit
    def _pieces_sorted(
        self, wi, task, task_base, tiles, per, extra, fcost, cta, num_tasks, out0, vis_lane,
        mTopkIdx, mTopkLength, mCounter, mPub, sCand, rCnt, rGate, lane,
    ):
        """Piece merge of the warp's ranked rows of a split task, FP16 keys (32-bit, unique per row). Every piece cuts
        each row exactly to at most PUB_CAPACITY (128) keys (a superset of its local top-need), sorts them into an
        ascending 128-key list (bitonic network; the list stays in registers) and publishes it (one 16-byte store per
        lane; empty keys 0 fill a list), then arrives (lane j: the warp's row j) on the row counter or, for rows of
        more than SINGLE_LEVEL_PIECES pieces, on their group's counter (two-level tree). In a two-level tree the
        warp's two rows are finished one after the other, in an order set by the parity of the piece's CTA (even CTAs
        row wi first, odd CTAs row wi + 16 first): a row is then usually last-arrived by a piece that finished it
        second, so the rows of one warp tend to have last arrivers of opposite parity and the merges and emits of a
        task's rows spread over two CTAs instead of one (single-level tasks finish both rows together, one
        interleaved sort). A last arriver merges the other slots into its list with bitonic merges (the 128 largest
        of two sorted lists; both rows' networks interleaved when the piece is the last arriver of both, one row's
        otherwise) and either publishes the group's list into the group's first slot and arrives on the row counter,
        or emits its rows: the winners are a list's ``need`` largest keys. Exact for every input (each list holds
        every key of its pieces that can be among the row's ``need`` largest) and independent of the arrival order
        (the emitted top-need is a set function of the published keys). A piece that reads ``target - 1`` arrivals on
        its counter before publishing a row is that row's last arriver: it publishes nothing, resets the counter and
        merges."""
        cap = cutlass.Int32(self.sel.capacity)
        first_c = self._cta_of(task_base, task, per, extra, fcost)
        last_c = self._cta_of(task_base + tiles - cutlass.Int32(1), task, per, extra, fcost)
        n_pieces = last_c - first_c + cutlass.Int32(1)
        my_slot = self._slot_of(cta, first_c)
        ranked_lane = cutlass.Boolean(False)
        if lane < cutlass.Int32(ROWS_PER_WARP):
            if vis_lane > cutlass.Int32(TOPK):
                ranked_lane = cutlass.Boolean(True)
        ranked = cutlass.Int32(cute.arch.vote_ballot_sync(ranked_lane))
        r0 = wi
        r1 = wi + cutlass.Int32(SELECT_WARPS)
        row_lane = wi + cutlass.Int32(SELECT_WARPS) * lane
        idx_lane = task * cutlass.Int32(RING_ROWS) + row_lane
        # Level one: the row counter (<= SINGLE_LEVEL_PIECES pieces) or the counter of this piece's group.
        two_level = n_pieces > cutlass.Int32(SINGLE_LEVEL_PIECES)
        gi = (cta - first_c) // cutlass.Int32(GROUP_PIECES)
        c0 = first_c + gi * cutlass.Int32(GROUP_PIECES)
        lo = first_c
        hi = last_c
        target = n_pieces
        cidx = idx_lane
        if two_level:
            lo = c0
            hi = c0 + cutlass.Int32(GROUP_PIECES - 1)
            if hi > last_c:
                hi = last_c
            target = hi - lo + cutlass.Int32(1)
            cidx = (
                num_tasks * cutlass.Int32(RING_ROWS)
                + self._slot_of(c0, first_c) * cutlass.Int32(RING_ROWS)
                + row_lane
            )
        # Both rows' ascending 128-key lists; they stay in registers for the merges.
        v0 = cute.make_rmem_tensor((4,), cutlass.Uint32)
        v1 = cute.make_rmem_tensor((4,), cutlass.Uint32)
        vt = cute.make_rmem_tensor((4,), cutlass.Uint32)
        lastmask = cutlass.Int32(0)
        # Early last-arriver check, issued before the cut and sort (its round trip overlaps them).
        seen1 = cutlass.Int32(0)
        if ranked_lane:
            seen1 = ld_relaxed_gpu(self._counter_addr(mCounter, cidx), cutlass.Int32)
        # Every ranked row cut exactly to at most 128 keys (one row at a time: the cut is data dependent).
        for j in cutlass.range(ROWS_PER_WARP, unroll=1):
            if ((ranked >> j) & cutlass.Int32(1)) != cutlass.Int32(0):
                cnt, gate = self._pick(rCnt, rGate, j)
                # Single-level pieces publish with the one-stage cut of small buffers (see PUBLISH_REGS).
                if two_level:
                    cnt, gate = self.sel.compact(sCand, (wi + cutlass.Int32(SELECT_WARPS) * j) * cap, cnt, gate,
                                                 lane, PUB_CAPACITY)
                else:
                    cnt, gate = self.sel.compact(sCand, (wi + cutlass.Int32(SELECT_WARPS) * j) * cap, cnt, gate,
                                                 lane, PUB_CAPACITY, one_stage_publish=True)
                self._put(rCnt, rGate, j, cnt, gate)
        # Both rows sorted by one interleaved network.
        cute.arch.sync_warp()
        n0 = rCnt[0]
        n1 = rCnt[1]
        rk0 = (ranked & cutlass.Int32(1)) != cutlass.Int32(0)
        rk1 = (ranked & cutlass.Int32(2)) != cutlass.Int32(0)
        for q in cutlass.range_constexpr(4):
            e = cutlass.Int32(q * 32) + lane
            k0 = cutlass.Uint32(0)
            k1 = cutlass.Uint32(0)
            if rk0 and e < n0:
                k0 = cutlass.Uint32(sCand[r0 * cap + e])
            if rk1 and e < n1:
                k1 = cutlass.Uint32(sCand[r1 * cap + e])
            v0[q] = k0
            v1[q] = k1
        self.sel.bitonic128_multi([v0, v1], lane)
        early1 = cutlass.Int32(cute.arch.vote_ballot_sync(ranked_lane and seen1 == target - cutlass.Int32(1)))
        if rk0 and (early1 & cutlass.Int32(1)) == cutlass.Int32(0):
            st_global_v4_b32(
                self._slot_addr(mPub, my_slot * cutlass.Int32(RING_ROWS) + r0)
                + cutlass.Int64(lane * cutlass.Int32(16)),
                cutlass.Int32(v0[0]), cutlass.Int32(v0[1]), cutlass.Int32(v0[2]), cutlass.Int32(v0[3]),
            )
        if rk1 and (early1 & cutlass.Int32(2)) == cutlass.Int32(0):
            st_global_v4_b32(
                self._slot_addr(mPub, my_slot * cutlass.Int32(RING_ROWS) + r1)
                + cutlass.Int64(lane * cutlass.Int32(16)),
                cutlass.Int32(v1[0]), cutlass.Int32(v1[1]), cutlass.Int32(v1[2]), cutlass.Int32(v1[3]),
            )
        # The release of the published lists before the arrival; a warp that published nothing (every ranked row
        # is its counter's last arriver) has nothing to release.
        if early1 != ranked:
            fence_acq_rel_gpu()
        cute.arch.sync_warp()
        last_lane1 = cutlass.Boolean(False)
        if ranked_lane:
            if seen1 == target - cutlass.Int32(1):
                last_lane1 = cutlass.Boolean(True)
                st_relaxed_gpu(self._counter_addr(mCounter, cidx), cutlass.Int32(0))
            else:
                prior1 = atom_add_gpu(self._counter_addr(mCounter, cidx), cutlass.Int32(1))
                if prior1 == target - cutlass.Int32(1):
                    last_lane1 = cutlass.Boolean(True)
                    st_relaxed_gpu(self._counter_addr(mCounter, cidx), cutlass.Int32(0))
        lastmask = cutlass.Int32(cute.arch.vote_ballot_sync(last_lane1))
        if lastmask != cutlass.Int32(0):
            fence_acq_rel_gpu()
            n_groups = (n_pieces + cutlass.Int32(GROUP_PIECES - 1)) // cutlass.Int32(GROUP_PIECES)
            l0 = (lastmask & cutlass.Int32(1)) != cutlass.Int32(0)
            l1 = (lastmask & cutlass.Int32(2)) != cutlass.Int32(0)
            vis0 = cutlass.Int32(shfl_idx_u32(cutlass.Uint32(vis_lane), cutlass.Int32(0)))
            vis1 = cutlass.Int32(shfl_idx_u32(cutlass.Uint32(vis_lane), cutlass.Int32(1)))
            # Two-level: the row counter's early check (lane j: row j), issued before the group merge.
            last_row_lane = cutlass.Boolean(False)
            if lane < cutlass.Int32(ROWS_PER_WARP):
                if ((lastmask >> lane) & cutlass.Int32(1)) != cutlass.Int32(0):
                    last_row_lane = cutlass.Boolean(True)
            rseen = cutlass.Int32(0)
            if two_level:
                if last_row_lane:
                    rseen = ld_relaxed_gpu(self._counter_addr(mCounter, idx_lane), cutlass.Int32)
            # The pieces of [lo, hi] except this one: lane i holds piece lo + i (at most SINGLE_LEVEL_PIECES or
            # GROUP_PIECES pieces, within a warp).
            c_l = lo + lane
            self._merge_rows(
                v0, v1, l0, l1, mPub, self._slot_of(c_l, first_c) * cutlass.Int32(RING_ROWS) + r0,
                c_l <= hi and c_l != cta, lane,
            )
            if two_level:
                # A group merger that reads every other group arrived on its row counter is the row's last: it
                # publishes nothing and resets the row counter; the others publish the group's list into the group's
                # first slot and arrive (target: the row's groups).
                early_row_lane = cutlass.Boolean(False)
                if last_row_lane:
                    if rseen == n_groups - cutlass.Int32(1):
                        early_row_lane = cutlass.Boolean(True)
                erow = cutlass.Int32(cute.arch.vote_ballot_sync(early_row_lane))
                gslot = self._slot_of(c0, first_c) * cutlass.Int32(RING_ROWS)
                if l0 and (erow & cutlass.Int32(1)) == cutlass.Int32(0):
                    st_global_v4_b32(
                        self._slot_addr(mPub, gslot + r0) + cutlass.Int64(lane * cutlass.Int32(16)),
                        cutlass.Int32(v0[0]), cutlass.Int32(v0[1]), cutlass.Int32(v0[2]), cutlass.Int32(v0[3]),
                    )
                if l1 and (erow & cutlass.Int32(2)) == cutlass.Int32(0):
                    st_global_v4_b32(
                        self._slot_addr(mPub, gslot + r1) + cutlass.Int64(lane * cutlass.Int32(16)),
                        cutlass.Int32(v1[0]), cutlass.Int32(v1[1]), cutlass.Int32(v1[2]), cutlass.Int32(v1[3]),
                    )
                fence_acq_rel_gpu()
                cute.arch.sync_warp()
                row_last_lane = cutlass.Boolean(False)
                if last_row_lane:
                    if early_row_lane:
                        row_last_lane = cutlass.Boolean(True)
                        st_relaxed_gpu(self._counter_addr(mCounter, idx_lane), cutlass.Int32(0))
                    else:
                        prior2 = atom_add_gpu(self._counter_addr(mCounter, idx_lane), cutlass.Int32(1))
                        if prior2 == n_groups - cutlass.Int32(1):
                            row_last_lane = cutlass.Boolean(True)
                            st_relaxed_gpu(self._counter_addr(mCounter, idx_lane), cutlass.Int32(0))
                rlmask = cutlass.Int32(cute.arch.vote_ballot_sync(row_last_lane))
                if rlmask != cutlass.Int32(0):
                    fence_acq_rel_gpu()
                    m0 = (rlmask & cutlass.Int32(1)) != cutlass.Int32(0)
                    m1 = (rlmask & cutlass.Int32(2)) != cutlass.Int32(0)
                    # Lane g holds group g's first slot (a row has at most grid / GROUP_PIECES <= 32 groups).
                    g_l = lane
                    self._merge_rows(
                        v0, v1, m0, m1, mPub,
                        self._slot_of(first_c + g_l * cutlass.Int32(GROUP_PIECES), first_c) * cutlass.Int32(RING_ROWS)
                        + r0,
                        g_l < n_groups and g_l != gi, lane,
                    )
                    self._emit_rows(mTopkIdx, mTopkLength, out0 + r0, out0 + r1, vis0, vis1, m0, m1, v0, v1, lane)
            else:
                self._emit_rows(mTopkIdx, mTopkLength, out0 + r0, out0 + r1, vis0, vis1, l0, l1, v0, v1, lane)

    @cute.jit
    def _merge_rows(self, v0, v1, f0, f1, mPub, slot_lane, valid_lane, lane):
        """``_merge_sorted_slots_x2`` for the flagged rows: both rows' networks interleaved when both flags are set,
        only the flagged row's otherwise (row 1's slot is SELECT_WARPS slots after row 0's slot ``slot_lane``)."""
        if f0 and f1:
            self._merge_sorted_slots_x2(v0, v1, f0, f1, mPub, slot_lane, valid_lane, lane)
        else:
            if f0:
                self._merge_sorted_slots_x1(v0, mPub, slot_lane, valid_lane, lane)
            if f1:
                self._merge_sorted_slots_x1(v1, mPub, slot_lane + cutlass.Int32(SELECT_WARPS), valid_lane, lane)

    @cute.jit
    def _emit_rows(self, mTopkIdx, mTopkLength, row0, row1, vis0, vis1, f0, f1, v0, v1, lane):
        """``emit_ranked_list_multi`` of the flagged rows (one interleaved sort when both are flagged)."""
        if f0 and f1:
            self.sel.emit_ranked_list_multi(mTopkIdx, mTopkLength, [row0, row1], [vis0, vis1], [f0, f1], [v0, v1], lane)
        else:
            if f0:
                self.sel.emit_ranked_list_multi(mTopkIdx, mTopkLength, [row0], [vis0], [f0], [v0], lane)
            if f1:
                self.sel.emit_ranked_list_multi(mTopkIdx, mTopkLength, [row1], [vis1], [f1], [v1], lane)

    @cute.jit
    def _merge_sorted_slots_x1(self, v, mPub, slot_lane, valid_lane, lane):
        """``_merge_sorted_slots_x2`` for one row: merge into the ascending 128-key list ``v`` the published sorted
        slots ``slot_lane`` of the lanes with ``valid_lane`` (the same order and drop rule, one network), MERGE_SLOTS_X1
        slots per load round trip (one row's loads take half the registers of two rows')."""
        cut = cutlass.const_expr(TOPK - self.need)
        m = cutlass.Uint32(0)
        if valid_lane:
            m = ld_relaxed_gpu(self._slot_addr(mPub, slot_lane) + cutlass.Int64(31 * 16 + 12), cutlass.Uint32)
        mask = cutlass.Uint32(cute.arch.vote_ballot_sync(valid_lane))
        ordered = cutlass.Int32(0)
        while mask != cutlass.Uint32(0):
            bs = []
            present = []
            for i in cutlass.range_constexpr(MERGE_SLOTS_X1):
                has = mask != cutlass.Uint32(0)
                pick = mask & (cutlass.Uint32(0) - mask)
                if ordered != cutlass.Int32(0):
                    pend = ((mask >> cutlass.Uint32(lane)) & cutlass.Uint32(1)) != cutlass.Uint32(0)
                    p = cutlass.Uint32(0)
                    if pend:
                        p = m
                    best = _redux_u32(p, "max")
                    tie = cutlass.Uint32(cute.arch.vote_ballot_sync(pend and p == best))
                    pick = tie & (cutlass.Uint32(0) - tie)
                li = cutlass.Int32(cute.arch.popc(pick - cutlass.Uint32(1)))
                pres = cutlass.Int32(1)
                if not has:
                    li = cutlass.Int32(0)
                    pres = cutlass.Int32(0)
                mask = mask ^ pick
                sl = cutlass.Int32(shfl_idx_u32(cutlass.Uint32(slot_lane), li))
                # Lane-reversed load (see _merge_sorted_slots_x2).
                addr = self._slot_addr(mPub, sl) + cutlass.Int64((cutlass.Int32(31) - lane) * cutlass.Int32(16))
                bs.append(ld_relaxed_gpu_v4_u32_if(addr, pres))
                present.append(has)
            for i in cutlass.range_constexpr(MERGE_SLOTS_X1):
                b = bs[i]
                want = shfl_idx_u32(b[3], cutlass.Int32(0)) >= shfl_idx_u32(v[cut % 4], cutlass.Int32(cut // 4))
                if present[i] and want:
                    self.sel.merge_sorted128_multi([v], [b], lane, True)
            # Pending slots that cannot change the row's top-need any more are dropped unloaded.
            c = shfl_idx_u32(v[cut % 4], cutlass.Int32(cut // 4))
            keep = cutlass.Boolean(False)
            if m >= c:
                keep = cutlass.Boolean(True)
            mask = mask & cutlass.Uint32(cute.arch.vote_ballot_sync(keep))
            ordered = cutlass.Int32(1)

    @cute.jit
    def _merge_sorted_slots_x2(self, v0, v1, f0, f1, mPub, slot_lane, valid_lane, lane):
        """Merge into the ascending 128-key lists ``v0`` / ``v1`` (the warp's rows; row 1's slot is SELECT_WARPS slots
        after row 0's slot ``slot_lane``) the published sorted slots of the lanes with ``valid_lane``, for the rows
        whose flag ``f0`` / ``f1`` is set (warp-uniform; a row without its flag loads nothing and merges empty lists,
        the identity). MERGE_SLOTS_X2 slots per load round trip, every load issued before the batch's first merge, the
        two rows' networks interleaved. Every slot's largest keys (its lists' last entries) arrive with the first batch
        (the lowest lanes); after it the pending slot with the largest key goes next (the lowest lane on ties), and a
        pending slot whose largest key is below the ``need``-th key of every flagged row is dropped unloaded (a row's
        ``need``-th key only rises as slots merge). A slot whose largest key is below a row's ``need``-th key holds none
        of that row's top-need; an entry is merged when it can change either row's top-need (a merge yields the exact
        top-128 of the union, so it never changes a row's top-need wrongly): the emitted top-need never depends on which
        entries were skipped or on the merge order."""
        cut = cutlass.const_expr(TOPK - self.need)
        row1 = cutlass.Int64(SELECT_WARPS * PAIR_CAPACITY * 4)
        g0 = cutlass.Int32(0)
        if f0:
            g0 = cutlass.Int32(1)
        g1 = cutlass.Int32(0)
        if f1:
            g1 = cutlass.Int32(1)
        # This lane's slot's largest keys (element 127: lane 31's fourth word of each list), in flight with the
        # first batch's loads.
        m0 = cutlass.Uint32(0)
        m1 = cutlass.Uint32(0)
        if valid_lane:
            top = self._slot_addr(mPub, slot_lane) + cutlass.Int64(31 * 16 + 12)
            if f0:
                m0 = ld_relaxed_gpu(top, cutlass.Uint32)
            if f1:
                m1 = ld_relaxed_gpu(top + row1, cutlass.Uint32)
        mask = cutlass.Uint32(cute.arch.vote_ballot_sync(valid_lane))
        ordered = cutlass.Int32(0)
        while mask != cutlass.Uint32(0):
            b0s = []
            b1s = []
            present = []
            for i in cutlass.range_constexpr(MERGE_SLOTS_X2):
                has = mask != cutlass.Uint32(0)
                # The lowest pending lane (first batch) or the pending lane with the largest key; lane 0's slot when
                # none is left (a valid address, never merged).
                pick = mask & (cutlass.Uint32(0) - mask)
                if ordered != cutlass.Int32(0):
                    pend = ((mask >> cutlass.Uint32(lane)) & cutlass.Uint32(1)) != cutlass.Uint32(0)
                    p = cutlass.Uint32(0)
                    if pend:
                        p = umax32(m0, m1)
                    best = _redux_u32(p, "max")
                    tie = cutlass.Uint32(cute.arch.vote_ballot_sync(pend and p == best))
                    pick = tie & (cutlass.Uint32(0) - tie)
                li = cutlass.Int32(cute.arch.popc(pick - cutlass.Uint32(1)))
                pres = cutlass.Int32(1)
                if not has:
                    li = cutlass.Int32(0)
                    pres = cutlass.Int32(0)
                mask = mask ^ pick
                sl = cutlass.Int32(shfl_idx_u32(cutlass.Uint32(slot_lane), li))
                # Each lane loads the slot's 16 bytes of lane 31 - lane: the list arrives lane-reversed (element
                # 4 (31 - lane) + r in register r), so the merge pairs element e with 127 - e without a shuffle.
                addr = self._slot_addr(mPub, sl) + cutlass.Int64((cutlass.Int32(31) - lane) * cutlass.Int32(16))
                b0s.append(ld_relaxed_gpu_v4_u32_if(addr, g0 & pres))
                b1s.append(ld_relaxed_gpu_v4_u32_if(addr + row1, g1 & pres))
                present.append(has)
            for i in cutlass.range_constexpr(MERGE_SLOTS_X2):
                b0 = b0s[i]
                b1 = b1s[i]
                # The slot's largest key (element 127) is register 3 of lane 0 (lane-reversed load).
                want0 = shfl_idx_u32(b0[3], cutlass.Int32(0)) >= shfl_idx_u32(v0[cut % 4], cutlass.Int32(cut // 4))
                want1 = shfl_idx_u32(b1[3], cutlass.Int32(0)) >= shfl_idx_u32(v1[cut % 4], cutlass.Int32(cut // 4))
                if present[i] and (want0 or want1):
                    self.sel.merge_sorted128_multi([v0, v1], [b0, b1], lane, True)
            # Pending slots that cannot change a flagged row's top-need any more are dropped unloaded.
            c0 = shfl_idx_u32(v0[cut % 4], cutlass.Int32(cut // 4))
            c1 = shfl_idx_u32(v1[cut % 4], cutlass.Int32(cut // 4))
            keep = cutlass.Boolean(False)
            if g0 == cutlass.Int32(1):
                if m0 >= c0:
                    keep = cutlass.Boolean(True)
            if g1 == cutlass.Int32(1):
                if m1 >= c1:
                    keep = cutlass.Boolean(True)
            mask = mask & cutlass.Uint32(cute.arch.vote_ballot_sync(keep))
            ordered = cutlass.Int32(1)

    @cute.jit
    def _counter_addr(self, mCounter, index):
        return global_address(mCounter.iterator) + cutlass.Int64(index) * cutlass.Int64(4)

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Kernel
    # ------------------------------------------------------------------

    @cute.kernel
    def fused_kernel(
        self, k_atom: cute.CopyAtom, mQ: cute.Tensor, mK: cute.Tensor,
        mScale: cute.Tensor, mPages: cute.Tensor, mTasks: cute.Tensor,
        mPersist: cute.Tensor, mRowVisible: cute.Tensor, mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor, mCounter: cute.Tensor, mGate: cute.Tensor,
        mPub: cute.Tensor, mPubCount: cute.Tensor, num_tasks: cutlass.Int32,
        scale: cutlass.Float32, scale_stride: cutlass.Int32,
    ):
        self._fused_body(k_atom, mQ, mK, mScale, mPages, mTasks, mPersist, mRowVisible,
                         mTopkIdx, mTopkLength, mCounter, mGate, mPub, mPubCount, num_tasks,
                         scale, scale_stride)

    @cute.jit
    def _fused_body(
        self,
        k_atom: cute.CopyAtom,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mScale: cute.Tensor,
        mPages: cute.Tensor,
        mTasks: cute.Tensor,
        mPersist: cute.Tensor,
        mRowVisible: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        mCounter: cute.Tensor,
        mGate: cute.Tensor,
        mPub: cute.Tensor,
        mPubCount: cute.Tensor,
        num_tasks: cutlass.Int32,
        scale: cutlass.Float32,
        scale_stride: cutlass.Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        st = smem.allocate(self.storage_type)
        bars = (
            st.k_loaded.data_ptr(),
            st.k_ready.data_ptr(),
            st.k_free.data_ptr(),
            st.q_full.data_ptr(),
            st.q_free.data_ptr(),
            st.acc_full.data_ptr(),
            st.acc_free.data_ptr(),
        )
        ring_full = st.ring_full.data_ptr()
        ring_empty = st.ring_empty.data_ptr()
        k_sf = st.k_sf.data_ptr()
        a_free = st.a_free.data_ptr()
        holder = shared_address(st.tmem_holder.ptr)
        # The CTA's range and cost (words 0-3, _stage_range).
        sRange = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((2 * PERSIST_WORDS,)), byte_alignment=16
        )
        sK = smem.allocate_tensor(
            cutlass.Uint8,
            cute.make_layout((self.k_stages * 8192,)),
            byte_alignment=1024,
        )
        k_target = cute.make_tensor(
            cute.recast_ptr(sK.iterator, cute.make_swizzle(3, 4, 3)),
            cute.make_layout(
                (128, 16, 1, 4, self.k_stages), stride=(1, 128, 2048, 2048, 8192)
            ),
        )
        k_tiles = cute.local_tile(mK, (128, 16, 1), (None, None, None))
        k_dst, k_src = cute.nvgpu.cpasync.tma_partition(
            k_atom,
            0,
            cute.make_layout(1),
            cute.group_modes(k_target, 0, 3),
            cute.group_modes(k_tiles, 0, 3),
        )
        sRaw = smem.allocate_tensor(
            cutlass.Uint8, cute.make_layout((self.k_stages * 1024,)), byte_alignment=128
        )
        sKSf = smem.allocate_tensor(
            cutlass.Uint8, cute.make_layout((self.k_stages * 1024,)), byte_alignment=128
        )
        sQ = smem.allocate_tensor(
            cutlass.Uint8,
            cute.make_layout((2 * self.q_slot_bytes,)),
            byte_alignment=1024,
        )
        sQSf = smem.allocate_tensor(
            cutlass.Uint8,
            cute.make_layout((2 * self.qsf_slot_bytes,)),
            byte_alignment=128,
        )
        sRing = smem.allocate_tensor(
            self.ring_dtype,
            cute.make_layout((self.ring_stages * self.ring_stage_words,)),
            byte_alignment=128,
        )
        sCand = smem.allocate_tensor(
            self.sel.key_dtype,
            cute.make_layout((RING_ROWS * self.sel.capacity,)),
            byte_alignment=16,
        )
        if tid == cutlass.Int32(0):
            for i in cutlass.range_constexpr(self.k_stages):
                cute.arch.mbarrier_init(bars[K_LOADED] + i, 1)
                cute.arch.mbarrier_init(bars[K_READY] + i, 32)
                cute.arch.mbarrier_init(bars[K_FREE] + i, 1)
                cute.arch.mbarrier_init(k_sf + i, 1)
            for i in cutlass.range_constexpr(A_TMEM_BUFS):
                # A buffer i: one arrival (tcgen05.commit) once the MMAs of the tile that read it complete.
                cute.arch.mbarrier_init(a_free + i, 1)
            for i in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(bars[Q_FULL] + i, 32 * self.quant_warps)
                cute.arch.mbarrier_init(bars[Q_FREE] + i, 1)
            for i in cutlass.range_constexpr(self.acc_stages):
                cute.arch.mbarrier_init(bars[ACC_FULL] + i, 1)
                cute.arch.mbarrier_init(bars[ACC_FREE] + i, 128)
            for i in cutlass.range_constexpr(self.acc_stages, self.full_slots):
                cute.arch.mbarrier_init(bars[ACC_FULL] + i, 1)
            for i in cutlass.range_constexpr(2 * self.ring_stages):
                # Ring half h, stage s (index h * ring_stages + s): the half's drain group (four warps) stores, then
                # arrives; the half's select warps (eight) read, then arrive.
                cute.arch.mbarrier_init(ring_full + i, 32 * (DRAIN_WARPS // 2))
                cute.arch.mbarrier_init(ring_empty + i, 32 * (SELECT_WARPS // 2))
            cute.arch.mbarrier_init_fence()
        # Warp 8 computes the CTA's range (global loads of plan-owned tables) and stores it before the CTA
        # barrier, which orders the stores before every read (_persist_fields).
        if warp == cutlass.Int32(8):
            self._stage_range(mPersist, mTasks, num_tasks, sRange, lane)
        # The TMEM allocation (warp 10) runs alongside the range computation (warp 8) and the barrier
        # initialization (thread 0): one CTA barrier orders all three before every role.
        if warp == cutlass.Int32(10):
            tmem_alloc_warp(holder, self.tmem_alloc_cols)
        tcgen05_fence_before()
        cute.arch.barrier()
        tcgen05_fence_after()
        tbase = cutlass.Int32(ld_shared_u32(holder))
        w_begin, w_end, first = self._persist_fields(sRange)
        k_base = shared_address(sK.iterator)
        raw_base = shared_address(sRaw.iterator)
        ksf_base = shared_address(sKSf.iterator)
        q_base = shared_address(sQ.iterator)
        qsf_base = shared_address(sQSf.iterator)
        if warp != cutlass.Int32(11):
            # Plan-owned data only before the wait: the first task's row
            # (and, for the K producer, its first page IDs) into L1.
            if w_begin < w_end:
                row0 = first * cutlass.Int32(TASK_WORDS)
                if lane == cutlass.Int32(0):
                    _prefetch_l1(
                        mTasks.iterator.toint() + cutlass.Int64(row0) * cutlass.Int64(4)
                    )
                if warp == cutlass.Int32(9):
                    last_page = (
                        mTasks[row0 + TASK_SEQ_K] - cutlass.Int32(1)
                    ) // cutlass.Int32(128)
                    logical = (
                        w_begin - mTasks[row0 + TASK_TILE_PREFIX]
                    ) * cutlass.Int32(4) + lane
                    if logical > last_page:
                        logical = last_page
                    _prefetch_l1(
                        mPages.iterator.toint()
                        + (
                            cutlass.Int64(mTasks[row0 + TASK_PAGE_ROW])
                            + cutlass.Int64(logical)
                        )
                        * cutlass.Int64(4)
                    )
            # Index Q / cache, the outputs and the piece merge workspace follow the
            # wait; the scale transposition touches shared memory only.
            cute.arch.griddepcontrol_wait()
            if warp == cutlass.Int32(10):
                cute.arch.griddepcontrol_launch_dependents()
        # Select warps branch off first: their role code is reached only from here, so it runs with the launch's
        # registers until the select role's own decrease (after the first segment's Q).
        if warp >= cutlass.Int32(SELECT_WARP_BASE):
            wb, we, ft = self._persist_fields(sRange)
            self._select_role(
                warp - cutlass.Int32(SELECT_WARP_BASE), wb, we, ft, num_tasks, mTasks, mQ, q_base, qsf_base,
                bars, sRing, ring_full, sCand, mRowVisible, mTopkIdx, mTopkLength, mCounter, mGate,
                mPub, mPubCount, sRange, lane,
            )
        else:
            # setmaxnreg: one instruction per warpgroup, every warp of it together. The control warpgroup's roles
            # diverge below, so it decreases first.
            if warp // cutlass.Int32(4) == cutlass.Int32(2):
                cute.arch.setmaxregister_decrease(REGS_CTRL)
            # Warp 8 (the sentinel-tail warp of the table route) has no work: no score table.
            if warp == cutlass.Int32(9):
                wb, we, ft = self._persist_fields(sRange)
                self._produce_k(
                    wb,
                    we,
                    ft,
                    mTasks,
                    k_atom,
                    k_src,
                    k_dst,
                    mScale,
                    mPages,
                    raw_base,
                    scale_stride,
                    bars,
                    lane,
                )
            elif warp == cutlass.Int32(11):
                wb, we, ft = self._persist_fields(sRange)
                self._transpose_scales_tmem(
                    we - wb, raw_base, ksf_base, bars, shared_address(k_sf), tbase, lane, k_base,
                    shared_address(a_free),
                )
            elif warp == cutlass.Int32(10):
                wb, we, ft = self._persist_fields(sRange)
                self._mma_issue(
                    wb, we, ft, mTasks, q_base, qsf_base, tbase, bars, shared_address(k_sf), shared_address(a_free),
                )
            elif warp < cutlass.Int32(DRAIN_WARPS):
                # The increase succeeds once the select warps released their registers: the drain warps wait for that
                # on a named barrier (no issue slots) instead of retrying the allocation while the select warps
                # quantize the range's first Q, which the first MMAs wait for.
                cute.arch.barrier(barrier_id=REG_HANDOFF_BAR, number_of_threads=REG_HANDOFF_THREADS)
                cute.arch.setmaxregister_increase(REGS_DRAIN)
                wb, we, ft = self._persist_fields(sRange)
                self._drain_role(
                    warp // cutlass.Int32(4), wb, we, ft, mTasks, sRing, ring_full, ring_empty, scale, tbase, bars,
                    tid % 128,
                )
        # Every role leaves through here; its warp may have taken lane-divergent branches: reconverge it before the
        # aligned CTA barrier.
        cute.arch.sync_warp()
        tcgen05_fence_before()
        cute.arch.barrier()
        if warp == cutlass.Int32(10):
            tmem_dealloc_warp(tbase, self.tmem_alloc_cols)


class Q4FusedExtendSm103:
    """The fused P32 window launch: score GEMM + exact TopK in one kernel (no separate TopK kernel)."""

    def __init__(
        self,
        *,
        scale_split=True,
        init_blocks=0,
        local_blocks=1,
        k_stages=K_STAGES,
        ring_stages=RING_STAGES,
        capacity=CAPACITY,
    ):
        self.gemm = Q4P32FusedSm103(
            scale_split=scale_split,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            k_stages=k_stages,
            ring_stages=ring_stages,
            capacity=capacity,
        )

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mKPacked: cute.Tensor,
        mKScale: cute.Tensor,
        mPageTable: cute.Tensor,
        mTasks: cute.Tensor,
        mPersistWork: cute.Tensor,
        mRowVisible: cute.Tensor,
        mTopkIdx: cute.Tensor,
        mTopkLength: cute.Tensor,
        mCounter: cute.Tensor,
        mGate: cute.Tensor,
        mPub: cute.Tensor,
        mPubCount: cute.Tensor,
        num_tasks: cutlass.Int32,
        grid_x: cutlass.Int32,
        sm_scale: cutlass.Float32,
        k_page_stride: cutlass.Int32,
        scale_page_stride: cutlass.Int32,
        stream: cuda.CUstream = None,
    ):
        self.gemm.fused_call(
            mQ,
            mKPacked,
            mKScale,
            mPageTable,
            mTasks,
            mPersistWork,
            mRowVisible,
            mTopkIdx,
            mTopkLength,
            mCounter,
            mGate,
            mPub,
            mPubCount,
            num_tasks,
            grid_x,
            sm_scale,
            k_page_stride,
            scale_page_stride,
            stream,
        )
