"""Exact TopK block-selection primitives of the fused Q4KV4 extend kernel (SM103, CuTe DSL, FP16 scores).

They replace the score-table write of the two-kernel route's score kernel plus its TopK kernel
(``common/topk.py``) with an online exact selection that runs where the scores are produced.

Contract reproduced bit for bit (the TopK kernel, ``common/topk.py`` docstring):

* a row with ``V`` visible blocks ranks the competing blocks ``[init, V - local)`` (the forced
  blocks never compete; the TopK kernel ranks ``[0, V - 1)`` with the sentinel stored on the forced blocks,
  which is the same set under its precondition) by their exact stored FP16 score; ``-0.0`` ties ``+0.0``;
  infinities are ordinary values; exact ties keep the lowest block id;
* ``need = 128 - init - local`` winners; output row = ``[0, init)`` | winners ascending |
  ``[V - local, V - 1)`` | ``V - 1``; ``topk_length = min(V, 128)``; rows with ``V <= 128`` emit
  ``0 .. V - 1`` then ``-1`` padding without reading a score.

Keys (one key per (row, block); unique per row, so the selection is a total order and its result does
not depend on the order in which blocks are offered or pieces arrive): ``Uint32 key = key16(score_fp16) << 16 |
(0xFFFF - block)``. ``key16`` is an order-preserving map of the stored value (``-0.0`` and ``+0.0`` share one key); a
larger key is a better block and, for equal scores, the smaller block id has the larger key. Block ids are below
65536 (the largest tier). The empty-slot key is 0, strictly below every real key: ``key16(-inf) = 0x03FF``, so the
smallest real key is above ``0x03FF0000``. Gates start at 1.

Mechanisms (no step depends on how scores are distributed):

* On-chip selection, owner-local (one warp owns one row's candidate buffer in shared memory): the caller appends
  the lanes' keys that reach the row's gate (one ballot per tile); when the buffer cannot take the next tile,
  ``compact`` cuts it exactly to its ``kept`` largest keys
  (``need <= kept <= keep_limit``, default half the buffer) and raises the gate to the smallest kept
  key. The gate is therefore always the ``kept``-th largest key of blocks actually scored: a proven
  lower bound of the row's final cut (exact-safe; nothing below it can win, so there is no repair
  pass). ``finalize`` cuts to exactly ``need`` keys. Compactions are stable (buffer order kept).
* Exact cut (``_search_u32`` / ``_compact_u32``): a 4-ary search, three thresholds and three counts in one packed
  reduction, keeps the part holding rank ``need`` and snaps both bounds to the nearest keys inside it. Keys are
  searched whole (keys are unique, a tied value is a run of consecutive keys). Counts are exact integers, so the
  threshold does not depend on the order of the keys.
* Piece merge (one row split over several CTAs, run by ``fused_extend``): every piece cuts its row to a superset of
  its exact local top-``need`` and writes its whole publish slot (a task split over two pieces: a stable cut of at
  most ``PAIR_CAPACITY`` = 192 keys in block order; longer splits: an ascending 128-key list; empty keys 0 fill the
  slot), then arrives on the row's counter (a release). The piece whose arrival returns ``target - 1`` is
  the last arriver: it resets the counter for the next call and merges every other slot. No CTA waits for another
  CTA and nothing spins: the other pieces simply finish. The caller computes ``target`` (pieces of the row) and
  the slot of each piece ON DEVICE from its schedule (they change with ``seq_lens`` and refresh), gives every
  window (separate launch) its own counter / gate / slot segment, and touches no counter, gate or slot before
  ``griddepcontrol.wait`` in a PDL launch (a dependent launch may otherwise race the previous call's reset). The
  same counters compose into a two-level tree: group last arrivers publish their group's superset into the
  group's first slot and arrive on the row counter.
* Emit: the forced init blocks, the winners ascending, the local window and the frontier in the TopK kernel's
  order, one 16-byte store per lane. ``emit_ranked_sorted`` emits a buffer in block order (one warp that appended
  its row in ascending order, every compaction stable); ``emit_ranked_list_multi`` emits merged sorted lists;
  ``emit_short`` writes rows of at most 128 visible blocks like the TopK kernel's ``_store_short_row``.

Unsigned min/max are explicit PTX (``umin32`` / ``umax32``): ``cutlass.min`` / ``cutlass.max`` emit a
signed min/max when their first operand is a trace-time constant.

Workspace (per window): ``counter[rows]`` int32 and ``gate[rows]`` uint32 live in the window's zero buffer, which
``plan`` and every ``refresh`` clear with a stream memset and every complete call leaves zero; the publish slots
``pub_keys[slots, 192]`` uint32 and ``pub_count[slots]`` int32 live in the scratch buffer, which is never zeroed
(every piece writes its whole slot before it arrives, and a merger reads only the slots of pieces that arrived).

Preconditions: every block of a row is offered at most once per call (keys stay unique); the scores
are not NaN; all 32 lanes of a warp call the warp-level primitives together with warp-uniform
``count`` / ``gate`` / ``base`` values.
"""

from typing import Optional

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

TOPK = 128
# Safety bound of the exact cut's search passes. Each pass keeps one of four parts of the remaining key range and
# snaps both bounds to keys, so a 32-bit key set needs at most 16 passes; the bound is never reached by a correct key
# set.
MAX_CUT_PASSES = 40
ID_MASK = 0xFFFF
# Cuts below the keep limit (final / publish cuts) run their narrow passes over SMALL_REGS registers per lane
# (SMALL_REGS * 32 >= keep_limit keys) after a window cut of the whole buffer.
SMALL_REGS = 6
# Window of the first stage of a final / publish cut (at most SMALL_REGS * 32).
FINAL_WINDOW = 192
# Publish cuts (a limit above need and below FINAL_WINDOW: any kept count between need and the limit is valid) that
# ask for it (``compact(one_stage_publish=True)``) and hold more than SMALL_REGS * 32 and at most PUBLISH_REGS * 32
# keys skip the first stage and run the narrow stage over PUBLISH_REGS registers (one stage over the buffer's keys
# instead of a whole-buffer window cut followed by a narrow cut); smaller buffers keep the SMALL_REGS narrow cut, larger
# buffers and exact cuts (limit == need, whose narrow stage must reach need exactly) the two stages.
PUBLISH_REGS = 7
# Keys a buffer's own compaction may keep when its first (middle-of-range) pass already meets need (at most
# capacity - 64, so the buffer still takes a tile's appends before its next compaction).
MEDIAN_ACCEPT = 256
WARP = 32


# --------------------------------------------------------------------------------------------
# PTX helpers
# --------------------------------------------------------------------------------------------


@dsl_user_op
def lanemask_lt(*, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            T.i32(),
            [],
            "mov.u32 $0, %lanemask_lt;",
            "=r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def umin32(a, b, *, loc=None, ip=None):
    """Unsigned 32-bit min (explicit ``min.u32``: ``cutlass.min`` emits a SIGNED min when its
    first operand is a trace-time constant)."""
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [cutlass.Uint32(a).ir_value(loc=loc, ip=ip), cutlass.Uint32(b).ir_value(loc=loc, ip=ip)],
            "min.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def count_ge_u32(n, key, t, *, loc=None, ip=None):
    """``n + (key >= t)`` (unsigned compare) as one compare and one predicated add."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(n).ir_value(loc=loc, ip=ip), cutlass.Uint32(key).ir_value(loc=loc, ip=ip),
             cutlass.Uint32(t).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; setp.ge.u32 p, $2, $3; @p add.s32 $0, $0, 1; }",
            "=r,0,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def count3_ge_u32(n, key, t1, t2, t3, *, loc=None, ip=None):
    """``n + (key >= t1) + (key >= t2) << 10 + (key >= t3) << 20`` (unsigned compares): the three packed 10-bit counts
    of a 4-ary search pass, as three compares and three predicated adds."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(n).ir_value(loc=loc, ip=ip), cutlass.Uint32(key).ir_value(loc=loc, ip=ip),
             cutlass.Uint32(t1).ir_value(loc=loc, ip=ip), cutlass.Uint32(t2).ir_value(loc=loc, ip=ip),
             cutlass.Uint32(t3).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p1, p2, p3; setp.ge.u32 p1, $2, $3; setp.ge.u32 p2, $2, $4; setp.ge.u32 p3, $2, $5; "
            "@p1 add.s32 $0, $0, 1; @p2 add.s32 $0, $0, 1024; @p3 add.s32 $0, $0, 1048576; }",
            "=r,0,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def umax32(a, b, *, loc=None, ip=None):
    """Unsigned 32-bit max (``max.u32``)."""
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [cutlass.Uint32(a).ir_value(loc=loc, ip=ip), cutlass.Uint32(b).ir_value(loc=loc, ip=ip)],
            "max.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def warp_sum_s32(value, *, loc=None, ip=None):
    """Full-warp integer sum (``redux.sync.add.s32``)."""
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [cutlass.Int32(value).ir_value(loc=loc, ip=ip)],
            "redux.sync.add.s32 $0, $1, 0xffffffff;",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _redux_u32(value, op: str, *, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [cutlass.Uint32(value).ir_value(loc=loc, ip=ip)],
            f"redux.sync.{op}.u32 $0, $1, 0xffffffff;",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shfl_idx_u32(value, src_lane, *, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [cutlass.Uint32(value).ir_value(loc=loc, ip=ip), cutlass.Int32(src_lane).ir_value(loc=loc, ip=ip)],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shfl_bfly_u32(value, offset: int, *, loc=None, ip=None):
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [cutlass.Uint32(value).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(offset)}, 0x1f, 0xffffffff;",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def fence_acq_rel_gpu(*, loc=None, ip=None):
    llvm.inline_asm(
        None, [], "fence.acq_rel.gpu;", "", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def warp_barrier(*, loc=None, ip=None):
    """``bar.warp.sync`` over the warp's active lanes (mask from ``activemask``): orders the shared-memory accesses of
    the lanes before it against those after it (a lane reading entries another lane stored, or overwriting entries
    another lane read). The register mask keeps it a barrier instruction in the compiled code."""
    llvm.inline_asm(
        None, [], "{ .reg .b32 m; activemask.b32 m; bar.warp.sync m; }", "", has_side_effects=True,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def global_address(pointer, *, loc=None, ip=None):
    """Integer address of a global-memory pointer (``tensor.iterator + offset``)."""
    return cutlass.Int64(llvm.ptrtoint(cutlass.Int64.mlir_type, pointer.llvm_ptr, loc=loc, ip=ip))


@dsl_user_op
def smem_address(pointer, *, loc=None, ip=None):
    """32-bit shared-window address of a shared-memory pointer."""
    return cutlass.Int32(llvm.ptrtoint(cutlass.Int32.mlir_type, pointer.llvm_ptr, loc=loc, ip=ip))


@dsl_user_op
def ld_relaxed_gpu(address, dtype, *, loc=None, ip=None):
    """``ld.relaxed.gpu.global`` of a 32-bit word of type ``dtype`` (strong: never a stale L1 line)."""
    return dtype(
        llvm.inline_asm(
            dtype.mlir_type,
            [cutlass.Int64(address).ir_value(loc=loc, ip=ip)],
            "ld.relaxed.gpu.global.b32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_relaxed_gpu(address, value, *, loc=None, ip=None):
    """``st.relaxed.gpu.global`` of a 32-bit word."""
    llvm.inline_asm(
        None,
        [cutlass.Int64(address).ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
        "st.relaxed.gpu.global.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global(address, value, *, loc=None, ip=None):
    """Plain (weak) global store of a 32-bit word."""
    llvm.inline_asm(
        None,
        [cutlass.Int64(address).ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
        "st.global.b32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def red_max_gpu(address, value, *, loc=None, ip=None):
    """``red.relaxed.gpu.global.max.u32``: raise a global gate word."""
    llvm.inline_asm(
        None,
        [cutlass.Int64(address).ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
        "red.relaxed.gpu.global.max.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def atom_add_gpu(address, value, *, loc=None, ip=None):
    """``atom.relaxed.gpu.global.add.u32``; returns the previous value. Callers place
    ``fence.acq_rel.gpu`` around it (release before, acquire after)."""
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [cutlass.Int64(address).ir_value(loc=loc, ip=ip), cutlass.Int32(value).ir_value(loc=loc, ip=ip)],
            "atom.relaxed.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_global_v4_b32(address, v0, v1, v2, v3, *, loc=None, ip=None):
    """One 16-byte global store of four 32-bit words (16-byte aligned address)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(address).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_v2_b32(address, v0, v1, *, loc=None, ip=None):
    """One 8-byte global store of two 32-bit words (8-byte aligned address)."""
    llvm.inline_asm(
        None,
        [cutlass.Int64(address).ir_value(loc=loc, ip=ip), cutlass.Int32(v0).ir_value(loc=loc, ip=ip),
         cutlass.Int32(v1).ir_value(loc=loc, ip=ip)],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )


@dsl_user_op
def umin16x2(a, b, *, loc=None, ip=None):
    """Unsigned minimum of each 16-bit half (``min.u16x2``)."""
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [cutlass.Uint32(a).ir_value(loc=loc, ip=ip), cutlass.Uint32(b).ir_value(loc=loc, ip=ip)],
            "min.u16x2 $0, $1, $2;", "=r,r,r",
            has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )


@dsl_user_op
def umax16x2(a, b, *, loc=None, ip=None):
    """Unsigned maximum of each 16-bit half (``max.u16x2``)."""
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [cutlass.Uint32(a).ir_value(loc=loc, ip=ip), cutlass.Uint32(b).ir_value(loc=loc, ip=ip)],
            "max.u16x2 $0, $1, $2;", "=r,r,r",
            has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )


@dsl_user_op
def prmt_b32(a, b, sel, *, loc=None, ip=None):
    """``prmt.b32 d, a, b, sel`` with a register selector (bytes 0-3 of ``a``, 4-7 of ``b``)."""
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [cutlass.Uint32(a).ir_value(loc=loc, ip=ip), cutlass.Uint32(b).ir_value(loc=loc, ip=ip),
             cutlass.Uint32(sel).ir_value(loc=loc, ip=ip)],
            "prmt.b32 $0, $1, $2, $3;", "=r,r,r,r",
            has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )


@dsl_user_op
def ld_relaxed_gpu_v4_u32_if(address, flag, *, loc=None, ip=None):
    """Four consecutive 32-bit words by one strong ``ld.relaxed.gpu.global.v4.b32`` (16-byte aligned address) when
    ``flag != 0``, else four zeros (the empty key; no load issued)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [cutlass.Int64(address).ir_value(loc=loc, ip=ip), cutlass.Int32(flag).ir_value(loc=loc, ip=ip)],
        "{ .reg .pred p; setp.ne.s32 p, $5, 0; mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; mov.b32 $3, 0; "
        "@p ld.relaxed.gpu.global.v4.u32 {$0, $1, $2, $3}, [$4]; }",
        "=r,=r,=r,=r,l,r",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )
    return [cutlass.Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def keep_store_addr_u32(waddr, key, lower, lt, *, loc=None, ip=None):
    """Branch-free warp keep-and-store on a running shared write address: the lanes whose key is ``>= lower`` store it
    at ``waddr + 4 (passing lanes below)``; returns ``waddr + 4 (passing lanes)`` (warp-uniform)."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(waddr).ir_value(loc=loc, ip=ip), cutlass.Uint32(key).ir_value(loc=loc, ip=ip),
             cutlass.Uint32(lower).ir_value(loc=loc, ip=ip), cutlass.Uint32(lt).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; .reg .b32 b, m, a; "
            "setp.ge.u32 p, $2, $3; vote.sync.ballot.b32 b, p, 0xffffffff; "
            "and.b32 m, b, $4; popc.b32 m, m; mad.lo.s32 a, m, 4, $1; "
            "@p st.shared.b32 [a], $2; popc.b32 b, b; mad.lo.s32 $0, b, 4, $1; }",
            "=r,r,r,r,r",
            has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
        )
    )


# --------------------------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------------------------


class ExactTopkSelect:
    """Trace-time configuration plus the warp-level selection primitives of one fused selection.

    Keys are Uint32 (FP16 scores, see the module docstring). ``init_blocks`` / ``local_blocks``: the forced blocks
    of the indexer (``BatchIndexerWithPagedKVCacheWrapper``: 1 / 9 by default). ``capacity``: candidate-buffer
    slots of one (warp, row), a multiple of 32. ``keep_limit``: keys a non-final compaction may keep (``need <=
    keep_limit <= capacity - 32``; default ``max(need + 32, capacity / 2)``).
    """

    def __init__(
        self,
        *,
        init_blocks: int = 0,
        local_blocks: int = 1,
        topk: int = TOPK,
        capacity: int = 512,
        keep_limit: Optional[int] = None,
    ):
        if topk != TOPK:
            raise ValueError("the MSA indexer selects exactly 128 blocks")
        if not (init_blocks >= 0 and local_blocks >= 1 and init_blocks + local_blocks <= topk):
            raise ValueError("forced blocks need init_blocks >= 0, local_blocks >= 1, init + local <= 128")
        self.key_dtype = cutlass.Uint32
        self.key_bytes = 4
        self.topk = topk
        self.init_blocks = int(init_blocks)
        self.local_blocks = int(local_blocks)
        self.need = topk - self.init_blocks - self.local_blocks
        if capacity % WARP or capacity < 64:
            raise ValueError("capacity must be a multiple of 32, at least 64")
        if capacity >= 1024:
            raise ValueError("capacity must stay below 1024 keys (10-bit packed counts of the exact cut)")
        need_floor = max(self.need, 1)
        if keep_limit is None:
            # Non-final compactions keep up to half the buffer: the bisection stops after a few
            # probes, and each compaction still frees capacity / 2 slots.
            keep_limit = max(need_floor + 32, capacity // 2)
        keep_limit = max(int(keep_limit), need_floor)
        if keep_limit > capacity - WARP:
            raise ValueError("keep_limit must leave room for one more warp of keys")
        self.capacity = int(capacity)
        self.keep_limit = int(keep_limit)
        self.cand_regs = self.capacity // WARP

    # ---------------------------------------------------------------- keys

    def make_key(self, value):
        return self.key_dtype(value)

    @cute.jit
    def key_block(self, key) -> cutlass.Int32:
        """Block id of a (non-empty) key."""
        return cutlass.Int32(cutlass.Uint32(ID_MASK) - (key & cutlass.Uint32(ID_MASK)))

    # ---------------------------------------------------------------- row geometry

    @cute.jit
    def competing_end(self, visible: cutlass.Int32) -> cutlass.Int32:
        """End (exclusive) of the competing blocks ``[init, end)``: ``V - local`` for ranked rows
        (``V > 128``), else ``init`` (empty)."""
        end = cutlass.Int32(self.init_blocks)
        if visible > cutlass.Int32(self.topk):
            end = visible - cutlass.Int32(self.local_blocks)
        return end

    # ---------------------------------------------------------------- warp reductions of keys


    # ---------------------------------------------------------------- exact cut

    @cute.jit
    def compact(self, sCand: cute.Tensor, base: cutlass.Int32, count: cutlass.Int32, gate, lane: cutlass.Int32,
                limit: cutlass.Constexpr[int],
                accept: cutlass.Constexpr = None, full: cutlass.Constexpr[int] = 0,
                one_stage_publish: cutlass.Constexpr[bool] = False):
        """Cut the buffer to its ``kept`` largest keys (``need <= kept <= limit``) when it holds more than ``limit``;
        returns ``(kept, gate)`` with the gate raised to the smallest kept key. ``accept`` (a buffer's own compaction
        only): the cut may keep up to ``accept`` keys when its first pass already meets need. ``full``: the caller
        guarantees ``count >= 32 * full`` (the first ``full`` registers of the buffer are loaded without a bound
        test). ``one_stage_publish``: a publish cut (see PUBLISH_REGS) of a buffer of more than SMALL_REGS * 32 and
        at most PUBLISH_REGS * 32 keys runs as one stage over PUBLISH_REGS registers."""
        new_count = count
        new_gate = gate
        if cutlass.const_expr(self.need > 0):
            if count > cutlass.Int32(limit):
                # Entries were stored by other lanes of this warp (ballot-ranked offers): order them first.
                cute.arch.sync_warp()
                small = cutlass.const_expr(SMALL_REGS * WARP)
                window = cutlass.const_expr(min(self.keep_limit, FINAL_WINDOW))
                publish = cutlass.const_expr(
                    one_stage_publish and self.need < limit < FINAL_WINDOW and small < PUBLISH_REGS * WARP
                )
                one_stage = cutlass.Boolean(False)
                if cutlass.const_expr(publish):
                    if new_count > cutlass.Int32(small) and new_count <= cutlass.Int32(PUBLISH_REGS * WARP):
                        one_stage = cutlass.Boolean(True)
                if one_stage:
                    new_count, lower = self._compact_u32(
                        sCand, base, new_count, cutlass.Int32(limit), lane, PUBLISH_REGS, new_gate
                    )
                    if lower > new_gate:
                        new_gate = lower
                else:
                    if cutlass.const_expr(limit < window and window <= small < self.capacity):
                        # A cut below the keep limit (the final cut, a publish cut): first the window cut of the
                        # whole buffer to at most keep_limit keys (wide window: few passes), then the narrow cut
                        # over the at most SMALL_REGS * 32 remaining keys only (the narrow cut's passes touch
                        # SMALL_REGS registers instead of the whole buffer). Both cuts are exact, so the kept set
                        # is the same.
                        if new_count > cutlass.Int32(small):
                            # The window cut (to at most keep_limit keys) tries the middle-of-range threshold
                            # first, as the buffer's own compactions do.
                            new_count, lower = self._compact_u32(
                                sCand, base, new_count, cutlass.Int32(window), lane, None, new_gate,
                                window >= self.keep_limit,
                            )
                            if lower > new_gate:
                                new_gate = lower
                        if new_count > cutlass.Int32(limit):
                            new_count, lower = self._compact_u32(
                                sCand, base, new_count, cutlass.Int32(limit), lane, SMALL_REGS, new_gate
                            )
                            if lower > new_gate:
                                new_gate = lower
                    else:
                        assert accept is None or limit < accept <= self.capacity - 2 * WARP
                        new_count, lower = self._compact_u32(
                            sCand, base, count, cutlass.Int32(limit), lane, None, new_gate,
                            limit >= self.keep_limit, accept, full,
                        )
                        if lower > new_gate:
                            new_gate = lower
        return new_count, new_gate

    @cute.jit
    def _search_u32(self, rK: cute.Tensor, nregs: cutlass.Constexpr[int], mx, count: cutlass.Int32,
                    limit: cutlass.Int32, gate=None, median: cutlass.Constexpr = False,
                    accept: cutlass.Constexpr = None):
        """The exact cut of ``_compact_u32`` over the keys held in ``rK`` (``nregs`` registers per lane, empty entries
        0; ``mx``: this lane's largest key): returns ``(lower, kept)``, exactly ``kept`` keys ``>= lower`` with ``need
        <= kept <= limit`` (``kept == need`` when ``limit == need``), for ``count > limit >= need >= 1`` keys."""
        # Three counts share one register in 10-bit fields: a warp holds at most 32 * nregs < 1024 keys.
        assert 32 * nregs < 1024, "the packed pass counts need fewer than 1024 keys per warp"
        need = cutlass.Int32(self.need)
        hi = _redux_u32(mx, "max")
        # Lower bound: every key of the buffer is at or above the row's gate (appends pass it; a cut keeps the keys
        # at or above its threshold, which becomes the gate), so a gate past its initial value 1 bounds the keys
        # without a sweep; otherwise the smallest real key (empty slots, key 0, below every real key).
        lo = cutlass.Uint32(0)
        if cutlass.const_expr(gate is not None):
            lo = cutlass.Uint32(gate)
        if lo <= cutlass.Uint32(1):
            mn = cutlass.Uint32(0xFFFFFFFF)
            for j in cutlass.range_constexpr(nregs):
                k = rK[j]
                if k != cutlass.Uint32(0):
                    mn = umin32(mn, k)
            lo = _redux_u32(mn, "min")
        c_lo = count
        passes = cutlass.Int32(0)
        active = c_lo > limit
        if lo == hi:
            active = cutlass.Boolean(False)
        if cutlass.const_expr(median):
            # A wide window (keep_limit) cut first tries one threshold, the middle of [lo, hi]: one compare per key;
            # the 4-ary search below continues from the half it selects when the count misses the window.
            if active:
                mid = lo + ((hi - lo) >> cutlass.Uint32(1))
                nm = cutlass.Int32(0)
                for j in cutlass.range_constexpr(nregs):
                    nm = count_ge_u32(nm, rK[j], mid)
                tm = warp_sum_s32(nm)
                if tm >= need:
                    lo = mid
                    c_lo = tm
                else:
                    hi = mid - cutlass.Uint32(1)
                active = c_lo > limit
                if cutlass.const_expr(accept is not None):
                    # A buffer compaction takes the middle-of-range cut when it keeps at most ``accept`` keys (at
                    # least need: exact for any such count; the next cut comes sooner, the search ends here).
                    if c_lo <= cutlass.Int32(accept):
                        active = cutlass.Boolean(False)
                if lo >= hi:
                    active = cutlass.Boolean(False)
        while active:
            passes = passes + cutlass.Int32(1)
            sp = hi - lo - cutlass.Uint32(1)
            q1 = lo + cutlass.Uint32(1) + (sp >> cutlass.Uint32(2))
            q2 = lo + cutlass.Uint32(1) + (sp >> cutlass.Uint32(1))
            q3 = lo + cutlass.Uint32(1) + (sp - (sp >> cutlass.Uint32(2)))
            # The three counts packed in 10-bit fields of one register (a lane holds at most nregs <= 31 keys, the
            # warp at most 32 * nregs < 1024 per count): one warp sum per pass.
            n = cutlass.Int32(0)
            for j in cutlass.range_constexpr(nregs):
                n = count3_ge_u32(n, rK[j], q1, q2, q3)
            w = warp_sum_s32(n)
            t1 = w & cutlass.Int32(0x3FF)
            t2 = (w >> cutlass.Int32(10)) & cutlass.Int32(0x3FF)
            t3 = (w >> cutlass.Int32(20)) & cutlass.Int32(0x3FF)
            if t3 >= need:
                lo = q3
                c_lo = t3
            elif t2 >= need:
                lo = q2
                c_lo = t2
                hi = q3 - cutlass.Uint32(1)
            elif t1 >= need:
                lo = q1
                c_lo = t1
                hi = q2 - cutlass.Uint32(1)
            else:
                hi = q1 - cutlass.Uint32(1)
            active = c_lo > limit
            if cutlass.const_expr(accept is not None):
                # A buffer compaction stops at the first pass that keeps at most ``accept`` keys (at least need).
                if c_lo <= cutlass.Int32(accept):
                    active = cutlass.Boolean(False)
            # The pass that meets the limit needs no snap: exactly c_lo keys are >= lo (the cut and the kept set are
            # final; lo is at most the smallest kept key, a valid gate).
            if active:
                # Snap: smallest key >= lo and largest key <= hi (both exist inside [lo, hi]); wrapped distances
                # push the keys outside (and empty slots) beyond every real distance.
                dlo = cutlass.Uint32(0xFFFFFFFF)
                dhi = cutlass.Uint32(0xFFFFFFFF)
                for j in cutlass.range_constexpr(nregs):
                    k = rK[j]
                    dlo = umin32(dlo, k - lo)
                    dhi = umin32(dhi, hi - k)
                lo = lo + _redux_u32(dlo, "min")
                hi = hi - _redux_u32(dhi, "min")
                if lo == hi:
                    active = cutlass.Boolean(False)
            if passes >= cutlass.Int32(MAX_CUT_PASSES):
                active = cutlass.Boolean(False)
        return lo, c_lo

    @cute.jit
    def _compact_u32(self, sCand: cute.Tensor, base: cutlass.Int32, count: cutlass.Int32, limit: cutlass.Int32,
                     lane: cutlass.Int32, regs: cutlass.Constexpr = None, gate=None, median: cutlass.Constexpr = False,
                     accept: cutlass.Constexpr = None, full: cutlass.Constexpr[int] = 0):
        """Exact cut + stable compaction of one warp's buffer of 32-bit keys (``count > limit >=
        need >= 1`` keys at ``sCand[base:]``): returns ``(kept, lower)``, exactly ``kept`` keys ``>= lower``, ``need <=
        kept <= limit`` (``kept == need`` when ``limit == need``), kept keys moved to the front in buffer order.

        The keys stay in registers (entry ``32 j + lane`` in register ``j``) for the search and the store. The search
        is a 4-ary search with snapping (``_search_u32``) over the whole 32-bit keys: keys are unique, so a range that
        shrinks to one key always meets the limit and no separate tie phase over the id parts is needed (a tied score
        value is just a run of consecutive keys). Invariants: ``#(k >= lo) = c_lo >= need``, ``#(k > hi) < need``.
        Counts are exact integers, so the threshold does not depend on the order of the keys. ``regs``: registers
        per lane holding the buffer's entries (default the whole capacity; fewer when ``count <= 32 * regs``)."""
        nregs = cutlass.const_expr(self.cand_regs if regs is None else regs)
        need = cutlass.Int32(self.need)
        rK = cute.make_rmem_tensor((nregs,), cutlass.Uint32)
        mx = cutlass.Uint32(0)
        for j in cutlass.range_constexpr(nregs):
            e = cutlass.Int32(j * WARP) + lane
            k = cutlass.Uint32(0)
            if cutlass.const_expr(j < full):
                k = cutlass.Uint32(sCand[base + e])
            else:
                if e < count:
                    k = cutlass.Uint32(sCand[base + e])
            rK[j] = k
            mx = umax32(mx, k)
        lo, c_lo = self._search_u32(rK, nregs, mx, count, limit, gate, median, accept)
        # Stable in-place compaction of the keys >= lo (every key is in registers; empty keys are 0 < lo): one
        # branch-free keep-and-store per register (ballot rank, predicated store, running count).
        lt = lanemask_lt()
        row_addr = smem_address(sCand.iterator) + base * cutlass.Int32(4)
        cute.arch.sync_warp()
        waddr = row_addr
        for j in cutlass.range_constexpr(nregs):
            waddr = keep_store_addr_u32(waddr, rK[j], lo, lt)
        cute.arch.sync_warp()
        return (waddr - row_addr) >> cutlass.Int32(2), lo

    @cute.jit
    def finalize(self, sCand: cute.Tensor, base: cutlass.Int32, count: cutlass.Int32, gate, lane: cutlass.Int32):
        """Exact top-``need`` of the buffer (``count >= need`` afterwards iff before)."""
        return self.compact(sCand, base, count, gate, lane, self.need)

    # ---------------------------------------------------------------- global gates

    @cute.jit
    def gate_addr(self, mGate: cute.Tensor, index: cutlass.Int32) -> cutlass.Int64:
        return global_address(mGate.iterator) + cutlass.Int64(index) * cutlass.Int64(self.key_bytes)


    # ---------------------------------------------------------------- emit

    @cute.jit
    def bitonic128_multi(self, vs, lane: cutlass.Int32):
        """Ascending bitonic sort of every 128-key list in ``vs`` (four keys per lane: entry ``4 lane + i`` in
        ``v[i]``), the lists' networks interleaved so their independent shuffle chains overlap; each list gets exactly
        its own sorted order."""
        nv = cutlass.const_expr(len(vs))
        for kk in cutlass.range_constexpr(7):
            k = 2 << kk
            for jj in cutlass.range_constexpr(kk + 1):
                j = k >> (jj + 1)
                if cutlass.const_expr(j < 4):
                    asc = cutlass.Boolean(True)
                    if cutlass.const_expr(k >= 4):
                        asc = (lane & cutlass.Int32(k // 4)) == cutlass.Int32(0)
                    for r in cutlass.range_constexpr(4):
                        p = r ^ j
                        if cutlass.const_expr(p > r):
                            for vi in cutlass.range_constexpr(nv):
                                a = vs[vi][r]
                                b = vs[vi][p]
                                lo = umin32(a, b)
                                hi = umax32(a, b)
                                if cutlass.const_expr(k < 4):
                                    if cutlass.const_expr((r & k) == 0):
                                        vs[vi][r] = lo
                                        vs[vi][p] = hi
                                    else:
                                        vs[vi][r] = hi
                                        vs[vi][p] = lo
                                else:
                                    nr = hi
                                    np_ = lo
                                    if asc:
                                        nr = lo
                                        np_ = hi
                                    vs[vi][r] = nr
                                    vs[vi][p] = np_
                else:
                    lower_half = (lane & cutlass.Int32(j // 4)) == cutlass.Int32(0)
                    asc = cutlass.Boolean(True)
                    if cutlass.const_expr(k < 128):
                        asc = (lane & cutlass.Int32(k // 4)) == cutlass.Int32(0)
                    take_min = lower_half == asc
                    for r in cutlass.range_constexpr(4):
                        for vi in cutlass.range_constexpr(nv):
                            mine = vs[vi][r]
                            other = shfl_bfly_u32(mine, j // 4)
                            res = umax32(mine, other)
                            if take_min:
                                res = umin32(mine, other)
                            vs[vi][r] = res

    @cute.jit
    def merge_sorted128_multi(self, as_, bs, lane: cutlass.Int32, b_lane_reversed: cutlass.Constexpr[bool] = False):
        """``merge_sorted128`` of several (list, list) pairs, networks interleaved: ``as_[i]`` := the 128 largest values
        of ``as_[i]`` and ``bs[i]`` (an all-zero ``bs[i]`` leaves ``as_[i]`` unchanged). ``b_lane_reversed``: lane
        ``l`` holds elements ``4 (31 - l) + r`` of each ``bs[i]`` (an ascending list loaded with its lanes reversed),
        so the reversal that pairs element ``e`` with element ``127 - e`` is register ``3 - r`` of the same lane, no
        shuffle."""
        nv = cutlass.const_expr(len(as_))
        for vi in cutlass.range_constexpr(nv):
            for r in cutlass.range_constexpr(4):
                if cutlass.const_expr(b_lane_reversed):
                    as_[vi][r] = umax32(as_[vi][r], bs[vi][3 - r])
                else:
                    as_[vi][r] = umax32(as_[vi][r], shfl_bfly_u32(bs[vi][3 - r], 31))
        for jj in cutlass.range_constexpr(7):
            j = 64 >> jj
            if cutlass.const_expr(j < 4):
                for r in cutlass.range_constexpr(4):
                    p = r ^ j
                    if cutlass.const_expr(p > r):
                        for vi in cutlass.range_constexpr(nv):
                            a = as_[vi][r]
                            b = as_[vi][p]
                            as_[vi][r] = umin32(a, b)
                            as_[vi][p] = umax32(a, b)
            else:
                lower_half = (lane & cutlass.Int32(j // 4)) == cutlass.Int32(0)
                for r in cutlass.range_constexpr(4):
                    for vi in cutlass.range_constexpr(nv):
                        mine = as_[vi][r]
                        other = shfl_bfly_u32(mine, j // 4)
                        res = umax32(mine, other)
                        if lower_half:
                            res = umin32(mine, other)
                        as_[vi][r] = res

    @cute.jit
    def bitonic128_u16_multi(self, ws, lane: cutlass.Int32):
        """Ascending bitonic sort of 128 values below 65536 per list, packed two per 32-bit word: element
        ``e = 64 h + 2 lane + r`` is half ``h`` (low / high 16 bits) of word ``ws[i][r]``; the networks of the lists in
        ``ws`` are interleaved. The compare-exchange network of ``bitonic128_multi`` (element ``e`` sorts ascending in
        stage ``k`` iff ``e & k == 0``): partner ``e ^ 1`` is the lane's other word, ``e ^ 2 .. e ^ 32`` the same word
        of lane ``lane ^ (j / 2)``, ``e ^ 64`` the word's other half. A word pair's compare-exchange is one
        ``min.u16x2`` / ``max.u16x2`` (both halves at once); stage 64, whose direction differs between the halves,
        takes each half from the minimum or the maximum with one byte permute."""
        nv = cutlass.const_expr(len(ws))
        for kk in cutlass.range_constexpr(7):
            k = 2 << kk
            asc = cutlass.Boolean(True)
            if cutlass.const_expr(k <= 32):
                asc = (lane & cutlass.Int32(k >> 1)) == cutlass.Int32(0)
            for jj in cutlass.range_constexpr(kk + 1):
                j = k >> (jj + 1)
                if cutlass.const_expr(j == 64):
                    for vi in cutlass.range_constexpr(nv):
                        for r in cutlass.range_constexpr(2):
                            x = ws[vi][r]
                            t = prmt_b32(x, x, cutlass.Uint32(0x1032))
                            ws[vi][r] = prmt_b32(umin16x2(x, t), umax16x2(x, t), cutlass.Uint32(0x7610))
                elif cutlass.const_expr(j == 1):
                    for vi in cutlass.range_constexpr(nv):
                        a = ws[vi][0]
                        b = ws[vi][1]
                        mn = umin16x2(a, b)
                        mx = umax16x2(a, b)
                        if cutlass.const_expr(k == 64):
                            ws[vi][0] = prmt_b32(mn, mx, cutlass.Uint32(0x7610))
                            ws[vi][1] = prmt_b32(mn, mx, cutlass.Uint32(0x3254))
                        else:
                            lo = mx
                            hi = mn
                            if asc:
                                lo = mn
                                hi = mx
                            ws[vi][0] = lo
                            ws[vi][1] = hi
                else:
                    d = j >> 1
                    lower = (lane & cutlass.Int32(d)) == cutlass.Int32(0)
                    sel = cutlass.Uint32(0x3254)
                    if lower:
                        sel = cutlass.Uint32(0x7610)
                    take_min = lower == asc
                    for r in cutlass.range_constexpr(2):
                        for vi in cutlass.range_constexpr(nv):
                            mine = ws[vi][r]
                            other = shfl_bfly_u32(mine, d)
                            mn = umin16x2(mine, other)
                            mx = umax16x2(mine, other)
                            if cutlass.const_expr(k == 64):
                                ws[vi][r] = prmt_b32(mn, mx, sel)
                            else:
                                res = mx
                                if take_min:
                                    res = mn
                                ws[vi][r] = res

    @cute.jit
    def emit_ranked_list_multi(self, mTopkIdx: cute.Tensor, mTopkLength: cute.Tensor, rows, visibles, flags, vs,
                               lane: cutlass.Int32):
        """Write ranked rows (``V > 128``) from ascending 128-key lists: output row ``rows[i]`` from list ``vs[i]`` when
        ``flags[i]`` (warp-uniform). A list's ``need`` largest keys are the row's winners; the output is the forced init
        ids, the winners ascending, the local window and the frontier (one bitonic sort of the 128 ids per row on 16-bit
        values packed two per word, ``bitonic128_u16_multi``, the rows' sorts interleaved), ``topk_length = 128``."""
        nv = cutlass.const_expr(len(vs))
        need = cutlass.const_expr(self.need)
        init = cutlass.const_expr(self.init_blocks)
        local = cutlass.const_expr(self.local_blocks)
        ws = []
        for vi in cutlass.range_constexpr(nv):
            ws.append(cute.make_rmem_tensor((2,), cutlass.Uint32))
        for vi in cutlass.range_constexpr(nv):
            ids = []
            for r in cutlass.range_constexpr(4):
                e = lane * cutlass.Int32(4) + cutlass.Int32(r)
                val = cutlass.Uint32(visibles[vi] - cutlass.Int32(local) + (e - cutlass.Int32(init)))
                if e < cutlass.Int32(init):
                    val = cutlass.Uint32(e)
                if e >= cutlass.Int32(self.topk - need):
                    val = cutlass.Uint32(self.key_block(vs[vi][r]))
                ids.append(val)
            # The 128 output ids of a row are distinct block ids below 65536 (at most 65536 blocks per row): two per
            # word, sorted as 16-bit values (any placement before the sort gives the same ascending row).
            ws[vi][0] = (ids[1] << cutlass.Uint32(16)) | ids[0]
            ws[vi][1] = (ids[3] << cutlass.Uint32(16)) | ids[2]
        self.bitonic128_u16_multi(ws, lane)
        for vi in cutlass.range_constexpr(nv):
            if flags[vi]:
                # Lane l holds elements 2 l, 2 l + 1 (low halves) and 64 + 2 l, 65 + 2 l (high halves).
                base = global_address(mTopkIdx.iterator) + cutlass.Int64(rows[vi]) * cutlass.Int64(self.topk * 4)
                w0 = ws[vi][0]
                w1 = ws[vi][1]
                m16 = cutlass.Uint32(0xFFFF)
                st_global_v2_b32(base + cutlass.Int64(lane * cutlass.Int32(8)), cutlass.Int32(w0 & m16),
                                 cutlass.Int32(w1 & m16))
                st_global_v2_b32(base + cutlass.Int64(256 + lane * cutlass.Int32(8)),
                                 cutlass.Int32(w0 >> cutlass.Uint32(16)), cutlass.Int32(w1 >> cutlass.Uint32(16)))
                if lane == cutlass.Int32(0):
                    mTopkLength[rows[vi]] = cutlass.Int32(self.topk)

    @cute.jit
    def emit_ranked_sorted(self, mTopkIdx: cute.Tensor, mTopkLength: cute.Tensor, row: cutlass.Int32,
                           visible: cutlass.Int32, sCand: cute.Tensor, base: cutlass.Int32, lane: cutlass.Int32):
        """Emit a ranked row from a buffer whose ``need`` winners are in ascending block order (one warp appended the
        row's blocks in ascending order and every compaction is stable): output slot ``s`` of the winners reads
        buffer entry ``s - init``."""
        cute.arch.sync_warp()
        need = cutlass.const_expr(self.need)
        init = cutlass.const_expr(self.init_blocks)
        vals = []
        for r in cutlass.range_constexpr(4):
            s = lane * cutlass.Int32(4) + cutlass.Int32(r)
            b = visible - cutlass.Int32(self.topk) + s
            if s < cutlass.Int32(init):
                b = s
            elif s < cutlass.Int32(init + need):
                b = self.key_block(sCand[base + s - cutlass.Int32(init)])
            vals.append(b)
        out = global_address(mTopkIdx.iterator) + (
            cutlass.Int64(row) * cutlass.Int64(self.topk) + cutlass.Int64(lane * cutlass.Int32(4))
        ) * cutlass.Int64(4)
        st_global_v4_b32(out, vals[0], vals[1], vals[2], vals[3])
        if lane == cutlass.Int32(0):
            mTopkLength[row] = cutlass.Int32(self.topk)

    @cute.jit
    def emit_short(self, mTopkIdx: cute.Tensor, mTopkLength: cute.Tensor, row: cutlass.Int32, visible: cutlass.Int32,
                   lane: cutlass.Int32):
        """Write a row of at most 128 visible blocks (the TopK kernel's ``_store_short_row``): ids ``0 .. V - 1``
        then -1 padding, ``topk_length = V``."""
        vals = []
        for r in cutlass.range_constexpr(4):
            s = lane * cutlass.Int32(4) + cutlass.Int32(r)
            b = cutlass.Int32(-1)
            if s < visible:
                b = s
            vals.append(b)
        out = global_address(mTopkIdx.iterator) + (
            cutlass.Int64(row) * cutlass.Int64(self.topk) + cutlass.Int64(lane * cutlass.Int32(4))
        ) * cutlass.Int64(4)
        st_global_v4_b32(out, vals[0], vals[1], vals[2], vals[3])
        if lane == cutlass.Int32(0):
            mTopkLength[row] = visible
