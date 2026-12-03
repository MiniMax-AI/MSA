# ruff: noqa: PLR0402, PLR1730
# Keep the project CuTe imports and explicit DSL control flow.
"""Persistent paged NVFP4 index scores, with BF16 Q quantization inside the score GEMM.

One template serves five families keyed by the queries of a task. One-,
four- and eight-query tasks are single panels (384 threads: warp 8 quantizes
Q, warp 9 loads pages, warp 11 transposes scales, warp 10 issues block-scaled
MMA, two math groups drain alternate tiles). Sixteen- and thirty-two-query
tasks hold two or four eight-query panels (512 threads: warps 12-15 quantize,
warp 8 writes the sentinel tails). Every (tile, present panel) pair is one
accumulator job; the jobs alternate between the math groups. All rings
continue across request boundaries within a CTA's planned range.

A CTA's range is a run of positions of the (task, tile) sequence in the
schedule's chunk-first order; every role derives the same segment sequence
from it.

The 128-byte page view and within-block row permutation follow sglang's
compact Q4K4 index-cache layout; the CuTe descriptor, quantization and
persistent pipeline are implemented here.
"""

import enum
import struct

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
    TASK_SEQ_Q,
    TASK_TILE_PREFIX,
    TASK_WORDS,
    ScheduleMode,
)
from inference.msa_v2.indexer.common.nvfp4_mma import (
    SWIZZLE_64B,
    SWIZZLE_NONE,
    bulk_copy_g2s,
    bulk_copy_g2s_hint,
    ld_shared_u32,
    mma_mxf4nvf4,
    mxf4nvf4_idesc,
    shared_address,
    smem_desc,
    st_shared_v4_u32,
    tcgen05_fence_after,
    tcgen05_fence_before,
    tmem_alloc_warp,
    tmem_dealloc_warp,
    tmem_load_32x32b_x16,
    umma_commit,
    utccp_32x128b_warpx4,
)
from inference.msa_v2.indexer.common.nvfp4_quant import (
    load_q128_global,
    quantize_group16_words,
    quantize_group16_words_packed,
)
from inference.msa_v2.indexer._runtime import ScoreLaunch
from inference.msa_v2.indexer.q8kv4.score import _PersistentQ16Sm103

# Pointer tuple keeps CuTe 4.5.2 dynamic regions free of opaque struct objects.
K_LOADED, K_READY, K_FREE, Q_FULL, Q_FREE, ACC_FULL, ACC_FREE = range(7)
PAGE_LOOKAHEAD_TILES = 8  # four pages per tile, one page ID per warp lane
SMEM_CAPACITY = 227 * 1024
# The score sentinel as a 32-bit store word (vector tail stores): FP32 -1e30,
# or a pair of FP16 -inf -- the values Float32(-1e30).to(score dtype) gives.
_SENTINEL_F32_WORD = struct.unpack("<i", struct.pack("<f", -1.0e30))[0]
_SENTINEL_F16_PAIR_WORD = struct.unpack("<i", struct.pack("<HH", 0xFC00, 0xFC00))[0]


class Q4Variant(enum.IntEnum):
    NONE = 0
    P1 = 1
    P4 = 2
    P8 = 3
    P16 = 4
    P32 = 5


# Queries per task -> (panel queries, panels, accumulator stages, K stages,
# quantization warps; SM103 adjusts the last two). A panel is one MMA's B operand
# (N = 16 * panel queries); the TMEM budget holds three 128-column stages
# for eight-query panels and four stages for the narrower ones.
Q4_FAMILIES = {
    1: (1, 1, 4, 12, 1),
    4: (4, 1, 4, 12, 1),
    8: (8, 1, 3, 12, 1),
    16: (8, 2, 3, 12, 4),
    32: (8, 4, 3, 10, 4),
}


@dsl_user_op
def _streaming_cache_policy(*, loc=None, ip=None):
    """Keep the streamed K payload from displacing the score and plan tables."""
    result = llvm.inline_asm(
        T.i64(),
        [],
        "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;",
        "=l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int64(result)


@dsl_user_op
def _normal_cache_policy(*, loc=None, ip=None):
    """Default L2 priority for K tiles every later chunk of a multi-chunk
    request reads again (chunk-first order): they age out with the scores
    instead of being the first lines evicted."""
    result = llvm.inline_asm(
        T.i64(),
        [],
        "createpolicy.fractional.L2::evict_normal.b64 $0, 1.0;",
        "=l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int64(result)


@dsl_user_op
def _desc_from_lo(lo: cutlass.Int32, hi: cutlass.Constexpr[int], *, loc=None, ip=None):
    """UMMA shared-memory descriptor from its low word (``address >> 4``, already
    in range) and the constant high word of :func:`smem_desc`."""
    res = llvm.inline_asm(
        T.i64(),
        [cutlass.Int32(lo).ir_value(loc=loc, ip=ip)],
        f"mov.b64 $0, {{$1, {hi:#x}}};",
        "=l,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Int64(res)


def _desc_hi(layout_type: int, sbo_bytes: int) -> int:
    # The high word of ``smem_desc``: SBO, version 1, layout type.
    return (sbo_bytes >> 4) | (1 << 14) | (layout_type << 29)


@dsl_user_op
def _prefetch_l1(address: cutlass.Int64, *, loc=None, ip=None):
    """``prefetch.global.L1`` of the line holding global ``address``."""
    llvm.inline_asm(
        None,
        [cutlass.Int64(address).ir_value(loc=loc, ip=ip)],
        "prefetch.global.L1 [$0];",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _prefetch_l2(address: cutlass.Int64, *, loc=None, ip=None):
    """``prefetch.global.L2`` of the line holding global ``address`` (default
    priority)."""
    llvm.inline_asm(
        None,
        [cutlass.Int64(address).ir_value(loc=loc, ip=ip)],
        "prefetch.global.L2 [$0];",
        "l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _arrive_count(bar_addr: cutlass.Int32, count: cutlass.Int32, *, loc=None, ip=None):
    """``mbarrier.arrive`` (release, CTA scope) of ``count`` arrivals on the
    shared barrier at ``bar_addr`` by the calling thread."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(bar_addr).ir_value(loc=loc, ip=ip),
            cutlass.Int32(count).ir_value(loc=loc, ip=ip),
        ],
        "mbarrier.arrive.shared::cta.b64 _, [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _warp_sync(*, loc=None, ip=None):
    """``bar.warp.sync`` of the full warp (orders the lanes' shared-memory
    writes before what any lane does next)."""
    llvm.inline_asm(
        None,
        [],
        "bar.warp.sync 0xffffffff;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _prefetch_l2_bulk(address: cutlass.Int64, size: cutlass.Int32, *, loc=None, ip=None):
    """``cp.async.bulk.prefetch.L2`` of ``size`` bytes (16-byte multiple) at
    global ``address`` (16-byte aligned); nothing waits on it."""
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


@dsl_user_op
def _store_shared_pair(address: cutlass.Int32, lo, hi, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(address).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(lo).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(hi).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v2.b32 [$0], {$1, $2};",
        "r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_shared_u8(address: cutlass.Int32, value, *, loc=None, ip=None):
    """``st.shared.u8`` of the low byte of ``value``."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(address).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(value).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b16 v16; cvt.u16.u32 v16, $1; st.shared.u8 [$0], v16; }",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_global_v4_splat(address: cutlass.Int64, word: cutlass.Int32, *, loc=None, ip=None):
    """``st.global.v4.b32`` of ``word`` in all four lanes: 16 bytes at the
    16-byte aligned global ``address``."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(address).ir_value(loc=loc, ip=ip),
            cutlass.Int32(word).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.b32 [$0], {$1, $1, $1, $1};",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_q32_global_na(src: cutlass.Int64, present, *, loc=None, ip=None):
    """:func:`_load_q32_global` without an L1 allocation: the BF16 Q rows are
    read once, so they stream past L1 instead of evicting the task and page
    words every role reads per segment."""
    i32 = T.i32()
    lines = ["{", ".reg .pred p;", "setp.ne.u32 p, $9, 0;"]
    lines += [f"mov.b32 ${i}, 0;" for i in range(8)]
    lines.append(
        "@p ld.global.L1::no_allocate.v8.b32 {" + ", ".join(f"${i}" for i in range(8)) + "}, [$8];"
    )
    lines.append("}")
    res = llvm.inline_asm(
        llvm.StructType.get_literal([i32] * 8),
        [cutlass.Int64(src).ir_value(loc=loc, ip=ip), cutlass.Uint32(present).ir_value(loc=loc, ip=ip)],
        "\n\t".join(lines) + "\n",
        ",".join(["=r"] * 8) + ",l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Uint32(llvm.extractvalue(i32, res, [i], loc=loc, ip=ip)) for i in range(8)]


@dsl_user_op
def _load_q32_global_na_full(src: cutlass.Int64, *, loc=None, ip=None):
    """:func:`_load_q32_global_na` of a present group: no predicate, so no
    zero fill of the eight destination words."""
    i32 = T.i32()
    res = llvm.inline_asm(
        llvm.StructType.get_literal([i32] * 8),
        [cutlass.Int64(src).ir_value(loc=loc, ip=ip)],
        "ld.global.L1::no_allocate.v8.b32 {" + ", ".join(f"${i}" for i in range(8)) + "}, [$8];",
        ",".join(["=r"] * 8) + ",l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Uint32(llvm.extractvalue(i32, res, [i], loc=loc, ip=ip)) for i in range(8)]


@dsl_user_op
def _load_q32_global(src: cutlass.Int64, present, *, loc=None, ip=None):
    """One 16-value BF16 group (32 bytes at global ``src``, 32-byte aligned) as
    its eight pair words by a single 256-bit load (sm_100+, not allocated in
    L1); zeros and no load when ``present`` is false."""
    i32 = T.i32()
    lines = ["{", ".reg .pred p;", "setp.ne.u32 p, $9, 0;"]
    lines += [f"mov.b32 ${i}, 0;" for i in range(8)]
    # Each group is read once per segment, so it takes no L1 line.
    lines.append(
        "@p ld.global.L1::no_allocate.v8.b32 {" + ", ".join(f"${i}" for i in range(8)) + "}, [$8];"
    )
    lines.append("}")
    res = llvm.inline_asm(
        llvm.StructType.get_literal([i32] * 8),
        [cutlass.Int64(src).ir_value(loc=loc, ip=ip), cutlass.Uint32(present).ir_value(loc=loc, ip=ip)],
        "\n\t".join(lines) + "\n",
        ",".join(["=r"] * 8) + ",l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Uint32(llvm.extractvalue(i32, res, [i], loc=loc, ip=ip)) for i in range(8)]


@dsl_user_op
def _load_head_max_sm103(address: cutlass.Int32, *, loc=None, ip=None):
    """Exact FP32 maximum of sixteen TMEM columns; every lane owns one center."""
    registers = ", ".join(f"r{i}" for i in range(16))
    result = llvm.inline_asm(
        T.f32(),
        [cutlass.Int32(address).ir_value(loc=loc, ip=ip)],
        "{ .reg .f32 r<16>; tcgen05.ld.red.sync.aligned.32x32b.x16.max.f32 "
        f"{{{registers}}}, $0, [$1]; tcgen05.wait::ld.sync.aligned; }}",
        "=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return cutlass.Float32(result)


@dsl_user_op
def _load_head_max_sm103_x4(a0: cutlass.Int32, a1: cutlass.Int32, a2: cutlass.Int32, a3: cutlass.Int32,
                            *, loc=None, ip=None):
    """Exact FP32 maxima of four sixteen-column groups, all loads issued before one wait.

    The per-query reductions of a wide panel are independent, so waiting once
    for four of them costs one TMEM round trip instead of four."""
    decls = " ".join(f".reg .f32 r{k}_<16>;" for k in range(4))
    loads = " ".join(
        "tcgen05.ld.red.sync.aligned.32x32b.x16.max.f32 {"
        + ", ".join(f"r{k}_{i}" for i in range(16))
        + f"}}, ${k}, [${4 + k}];"
        for k in range(4)
    )
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [cutlass.Int32(a).ir_value(loc=loc, ip=ip) for a in (a0, a1, a2, a3)],
        f"{{ {decls} {loads} tcgen05.wait::ld.sync.aligned; }}",
        "=f,=f,=f,=f,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _issue_head_max_sm103_x4(a0: cutlass.Int32, a1: cutlass.Int32, a2: cutlass.Int32, a3: cutlass.Int32,
                             *, loc=None, ip=None):
    """The four loads of :func:`_load_head_max_sm103_x4` without the wait: the
    maxima are read only through :func:`_wait_head_max_x4`, so other work of
    the thread overlaps the TMEM round trip."""
    decls = " ".join(f".reg .f32 r{k}_<16>;" for k in range(4))
    loads = " ".join(
        "tcgen05.ld.red.sync.aligned.32x32b.x16.max.f32 {"
        + ", ".join(f"r{k}_{i}" for i in range(16))
        + f"}}, ${k}, [${4 + k}];"
        for k in range(4)
    )
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [cutlass.Int32(a).ir_value(loc=loc, ip=ip) for a in (a0, a1, a2, a3)],
        f"{{ {decls} {loads} }}",
        "=f,=f,=f,=f,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


@dsl_user_op
def _issue_head_max_sm103_x4_tied(a0: cutlass.Int32, a1: cutlass.Int32, a2: cutlass.Int32, a3: cutlass.Int32,
                                  t0, t1, t2, t3, *, loc=None, ip=None):
    """:func:`_issue_head_max_sm103_x4` that also passes four values through
    unchanged (tied operands): work on them cannot be scheduled ahead of the
    loads, so it fills the TMEM round trip instead of delaying its issue."""
    decls = " ".join(f".reg .f32 r{k}_<16>;" for k in range(4))
    loads = " ".join(
        "tcgen05.ld.red.sync.aligned.32x32b.x16.max.f32 {"
        + ", ".join(f"r{k}_{i}" for i in range(16))
        + f"}}, ${k}, [${8 + k}];"
        for k in range(4)
    )
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 8),
        [cutlass.Int32(a).ir_value(loc=loc, ip=ip) for a in (a0, a1, a2, a3)]
        + [cutlass.Float32(t).ir_value(loc=loc, ip=ip) for t in (t0, t1, t2, t3)],
        f"{{ {decls} {loads} }}",
        "=f,=f,=f,=f,=f,=f,=f,=f,r,r,r,r,4,5,6,7",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(8)]


@dsl_user_op
def _load_head_max_sm103_x8(base: cutlass.Int32, *, loc=None, ip=None):
    """Exact FP32 maxima of the eight sixteen-column groups at ``base`` (one
    eight-query panel), all eight loads issued before one wait: a panel's head
    maxima cost one TMEM round trip instead of two."""
    decls = " ".join(f".reg .f32 r{k}_<16>;" for k in range(8))
    loads = " ".join(
        f"add.u32 tad, $8, {16 * k}; "
        "tcgen05.ld.red.sync.aligned.32x32b.x16.max.f32 {"
        + ", ".join(f"r{k}_{i}" for i in range(16))
        + f"}}, ${k}, [tad];"
        for k in range(8)
    )
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 8),
        [cutlass.Int32(base).ir_value(loc=loc, ip=ip)],
        f"{{ .reg .b32 tad; {decls} {loads} tcgen05.wait::ld.sync.aligned; }}",
        "=f,=f,=f,=f,=f,=f,=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(8)]


@dsl_user_op
def _spin_wait(bar_ptr, phase: cutlass.Int32, *, loc=None, ip=None):
    """Waits for the phase of parity ``phase`` of the mbarrier at ``bar_ptr``
    with ``try_wait`` and no suspend-time hint (no sleep between polls): the
    accumulator handoffs of the multi-panel families are latency critical."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(llvm.ptrtoint(cutlass.Int32.mlir_type, bar_ptr.llvm_ptr, loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            cutlass.Int32(phase).ir_value(loc=loc, ip=ip),
        ],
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
def _issue_head_max_sm103_x4_tied8(base: cutlass.Int32, t0, t1, t2, t3, t4, t5, t6, t7, *, loc=None, ip=None):
    """The four head-max loads at ``base`` + 0 / 16 / 32 / 48 without the wait,
    passing eight values through unchanged (tied operands): work on them
    cannot be scheduled ahead of the loads, so it fills their round trip."""
    decls = " ".join(f".reg .f32 r{k}_<16>;" for k in range(4))
    loads = " ".join(
        f"add.u32 tad, $12, {16 * k}; "
        "tcgen05.ld.red.sync.aligned.32x32b.x16.max.f32 {"
        + ", ".join(f"r{k}_{i}" for i in range(16))
        + f"}}, ${k}, [tad];"
        for k in range(4)
    )
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 12),
        [cutlass.Int32(base).ir_value(loc=loc, ip=ip)]
        + [cutlass.Float32(t).ir_value(loc=loc, ip=ip) for t in (t0, t1, t2, t3, t4, t5, t6, t7)],
        f"{{ .reg .b32 tad; {decls} {loads} }}",
        ",".join(["=f"] * 12) + ",r," + ",".join(str(i) for i in range(4, 12)),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(12)]


@dsl_user_op
def _wait_head_max_x8(v0, v1, v2, v3, v4, v5, v6, v7, *, loc=None, ip=None):
    """``tcgen05.wait::ld``, then the eight maxima of two issued batches: the
    values are redefined after the wait, so no use can move ahead of it."""
    movs = " ".join(f"mov.b32 ${i}, ${i + 8};" for i in range(8))
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 8),
        [cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3, v4, v5, v6, v7)],
        "tcgen05.wait::ld.sync.aligned; " + movs,
        ",".join(["=f"] * 8) + "," + ",".join(["f"] * 8),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(8)]


@dsl_user_op
def _release_tied8(bar_addr: cutlass.Int32, v0, v1, v2, v3, v4, v5, v6, v7, *, loc=None, ip=None):
    """``mbarrier.arrive`` on the shared barrier at ``bar_addr`` with eight
    values passed through it (tied operands): their consumers are scheduled
    after the release, so the stage is freed as soon as its loads completed
    instead of after the epilogue that reads the maxima."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 8),
        [cutlass.Int32(bar_addr).ir_value(loc=loc, ip=ip)]
        + [cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3, v4, v5, v6, v7)],
        "mbarrier.arrive.shared::cta.b64 _, [$8];",
        ",".join(["=f"] * 8) + ",r," + ",".join(str(i) for i in range(8)),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(8)]


@dsl_user_op
def _wait_head_max_x4(v0, v1, v2, v3, *, loc=None, ip=None):
    """``tcgen05.wait::ld``, then the four maxima of an issued batch: the values
    are redefined after the wait, so no use can move ahead of it."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [cutlass.Float32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
        "tcgen05.wait::ld.sync.aligned; mov.b32 $0, $4; mov.b32 $1, $5; mov.b32 $2, $6; mov.b32 $3, $7;",
        "=f,=f,=f,=f,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4)]


class _Q4PersistentSm100(_PersistentQ16Sm103):
    """Persistent families of one to four query panels sharing Q8's ranges
    and score epilogue.

    ``task_queries`` selects the family (``Q4_FAMILIES``, with the SM103
    pipeline and quantization adjustments below); ``short_decode`` selects
    the single-range one-query pipeline.
    """

    def __init__(
        self,
        *,
        scale_split=True,
        score_dtype=cutlass.Float32,
        init_blocks=0,
        local_blocks=1,
        sm103=False,
        task_queries=1,
        short_decode=False,
        solo_p1=False,
        solo_stages=12,
    ):
        # Only the range, tail, and score helpers are inherited. The operand
        # and TMEM resources differ from the E4M3 persistent implementation.
        # ``sm103``: the kernel targets SM103. It selects the TMEM head
        # maximum (tcgen05.ld.red, SM103 only) and, separately, the SM103
        # pipeline, quantization and layout tuning of the families.
        tmem_headmax = sm103
        self.cta_group_size = 1
        self.cta_tile_centers = self.n_block_size = 128
        self.blocks_per_n = 32
        self.block_size = 4
        self.logical_block_size = 16
        self.q_heads = 16
        # A separate finite codegen family for short P1 work. Keep the
        # single-range launch and original page lookup to avoid paying the
        # wide long-KV pipeline's extra CTA and prefetch startup.
        self.short_decode = bool(short_decode) and task_queries == 1
        if task_queries not in Q4_FAMILIES:
            raise ValueError("Q4 tasks hold 1, 4, 8, 16 or 32 queries")
        panel_q, panels, acc_stages, family_k_stages, family_quant_warps = Q4_FAMILIES[
            task_queries
        ]
        if sm103 and task_queries == 1:
            # SM103 one-query tasks stream K only (their MMA and drain are
            # tiny). Ten stages let two CTAs share an SM (see co_resident):
            # twenty page-tile stages in flight per SM across two rings.
            family_k_stages = 10
            if self.short_decode:
                family_k_stages = 16
            elif solo_p1:
                # The solo instances (see solo_p1 below): one CTA per SM
                # streams its whole planned range through a ring of
                # solo_stages page tiles.
                family_k_stages = solo_stages
        if sm103 and task_queries == 32:
            # SM103 four-panel tasks: two more K stages, still inside the same
            # shared-memory carve-out (the L1 share is unchanged).
            family_k_stages = 12
        k_stages = family_k_stages
        # The solo instances transpose each stage's K scales in place: one
        # 1 KiB scale buffer per K stage instead of a raw and a transposed one,
        # so ten stages fit the shared-memory carve-out of nine.
        self.scale_inplace = bool(sm103) and task_queries == 1 and bool(solo_p1)
        if sm103 and task_queries in (4, 8):
            # SM103 four- and eight-query tasks: four quantization warps (one
            # query, or one (K step, four-query half) of the panel, each), so
            # a task's Q is ready in a quarter of the single-warp time on
            # short KV ranges.
            family_quant_warps = 4
        quant_warps = family_quant_warps
        self.panel_q = panel_q
        self.panels = panels
        self.task_queries = task_queries
        # The score epilogue reduces one panel at a time.
        self.q_per_drain = panel_q
        self.q_stages = 1
        self.q_barrier_stages = 2
        self.panel_bytes = panel_q * 1024
        self.q_slot_bytes = panels * self.panel_bytes
        self.qsf_slot_bytes = panels * 1024
        self.k_stages = k_stages
        self.acc_stages = acc_stages
        # One ACC_FULL barrier per (math group, accumulator stage) pair. The
        # groups take alternate jobs, so with an odd stage count every stage
        # is handed between the groups and a group's first wait on a stage it
        # never opened would pass vacuously (parity 1 on a fresh barrier). A
        # barrier per pair keeps every parity wait a real wait.
        self.full_slots = acc_stages if acc_stages % 2 == 0 else 2 * acc_stages
        # One K scale buffer per accumulator stage, keyed by the tile count.
        # The SM103 issue loop copies a tile's K scales one tile early (right
        # after the previous tile's MMAs), so it keeps one buffer more.
        early_sfa = bool(sm103)
        self.sfa_bufs = acc_stages + 1 if early_sfa else acc_stages
        self.acc_cols = 16 * panel_q
        self.sfa_col = self.acc_stages * self.acc_cols
        self.sfb_col = self.sfa_col + self.sfa_bufs * 8
        self.tmem_cols_used = self.sfb_col + 16 * panels
        self.tmem_alloc_cols = 128 if self.tmem_cols_used <= 128 else 512
        self.quant_warps = quant_warps
        self.threads_per_cta = 384 if quant_warps == 1 else 512
        # Chunk-first four-panel tasks (SM103): every chunk of a request reads
        # the request's K tiles, so they keep the default L2 priority.
        self.normal_k_policy = bool(sm103) and panels == 4
        # Four- and eight-query panels on SM103 reduce their head maxima four
        # queries per TMEM wait; the one-query panels keep one load per wait.
        self.headmax_batch = 4 if (panel_q in (4, 8) and tmem_headmax) else 1
        # SM103 multi-panel families (16 / 32 queries, four quantization warps,
        # 512 threads): a drain job issues its eight head-max loads in one TMEM
        # round trip and releases the stage right after it. The 128 load
        # destination registers come from a setmaxnreg split: the drain
        # warpgroups (warps 0-7) take 168, the control warpgroup (warps 8-11)
        # 48 and the quantization warpgroup (warps 12-15) 120
        # (2 * 168 + 48 + 120 <= 4 * 128). Single-panel P8 keeps its drain.
        self.wide_drain = (
            bool(tmem_headmax)
            and panel_q == 8
            and panels >= 2
            and self.headmax_batch == 4
            and quant_warps == 4
        )
        # SM103 four-panel tasks: a group drains its two jobs of a tile as a
        # pair (see _drain_pair_interior_wide).
        self.pair_drain = self.wide_drain and panels == 4
        self.regs_drain = 168
        self.regs_ctrl = 48
        self.regs_quant = 120
        # SM103: the single MMA-issue thread advances its ring positions
        # incrementally and reuses per-segment operand words, so the issue
        # loop stays far ahead of the drains. SM100 keeps the general issue
        # loop (_mma).
        self.lean_mma = bool(sm103)
        # SM103: each role waits for the preceding grid right before its first
        # access to data that grid may produce; the prologue (TMEM allocation,
        # work range, plan-owned task row and first page IDs) runs ahead of it.
        self.role_pdl = bool(sm103)
        # SM103 eight-query panels: the first quantization warp sends the next
        # segment's BF16 Q rows to L2 before it quantizes the current one, so a
        # run of short segments quantizes from L2 instead of HBM.
        # One-query tasks (SM103) do the same: their segments are short
        # relative to a cold Q row, so the next row waits in L2 instead.
        self.q_prefetch = bool(sm103) and panel_q in (1, 8) and not self.short_decode
        # SM103 multi-panel chunk-first tasks: the K producer sends the task
        # words two segments ahead and the next segment's first page IDs to L1,
        # and the multi-panel quantization reads its BF16 rows without an L1
        # allocation, so runs of short segments find their metadata in L1.
        self.meta_prefetch = bool(sm103) and panel_q == 8 and panels >= 2
        # SM103 one-query chunk-first tasks: wide batches cut every planned
        # range over several grid rows (see co_resident).
        self.tail_split = (
            bool(sm103) and task_queries == 1 and not self.short_decode and not solo_p1
        )
        # SM103 one-query tasks: the K producer sends the next segment's task
        # words and first page IDs to L1 right after the current segment's
        # first page-ID load is in flight (the two misses overlap), so a
        # request switch finds its page IDs in L1.
        self.meta_prefetch_p1 = bool(sm103) and task_queries == 1 and not self.short_decode
        # SM103 eight-query panels with four quantization warps (512 threads):
        # both math groups run one copy of the drain with the group index a
        # run-time value (warp // 4), so the kernel carries the drain code once
        # instead of once per group (half the drain instruction footprint).
        self.shared_drain = (
            self.headmax_batch == 4 and panel_q == 8 and quant_warps == 4
        )
        # SM103 multi-panel tasks (16 / 32 queries): the eight drain warps
        # have nothing to drain before a segment's first MMA, so they quantize
        # the range's first segment, and every even segment that follows a
        # short one (at most assist_tiles tiles, see _q_by_drain), into its Q
        # slot; the quantization warps take the other segments. On runs of
        # short tasks (causal prefill heads) the two teams fill the two Q
        # slots at once instead of four warps filling both in turn.
        self.q_assist = self.meta_prefetch and self.shared_drain
        self.assist_tiles = 4
        smem_bytes = (
            (3 * k_stages + 4 + acc_stages + self.full_slots) * 8
            + 12
            + 16
            + 1024
            + k_stages * (8192 + 1024 + (0 if self.scale_inplace else 1024))
            + 2 * self.q_slot_bytes
            + 2 * self.qsf_slot_bytes
        )
        # SM103 one-query chunk-first tasks whose ring fits twice in an SM
        # (ten K stages): the launch asks for two resident CTAs per SM and
        # cuts every planned range over its grid rows. Rows 0 and 1 hold the
        # halves of each range (of all but its last eighth when a remainder
        # row holds that) and start together; on wide batches row 2 holds the
        # last eighth and is dispatched as CTAs retire, so faster SMs take the
        # remainders while the CTA still resident on the SM hides the new
        # CTA's start-up. Each planned range is still computed exactly once.
        self.co_resident = self.tail_split and 2 * (smem_bytes + 2048) <= 228 * 1024
        # Grid rows of the co-resident remainder (rows 2 .. 1 + tail_pieces).
        # Every grid row costs each SM slot a CTA dispatch even where its
        # pieces are empty (short or skipped ranges), and those CTAs retire
        # one after another through the SM's two slots: one remainder row
        # keeps the long-range balance of several at the cost of one.
        self.tail_pieces = 1
        # The remainder rows share the last 1/2**tail_shift (1/8) of a range.
        self.tail_shift = 3
        # Work-sized split (per CTA, from its planned range length): a range
        # of at most two ring passes stays on grid row 0 (one CTA streams it
        # with every tile in flight while the empty rows retire through the
        # SM's second slot); a range whose remainder pieces would hold fewer
        # than eight tiles is split into the two co-resident halves only (a
        # piece that small costs more in its cold start than it balances).
        self.solo_max_tiles = 2 * k_stages
        # SM103: grid row 0 warms its slice of the plan tables at entry (see
        # _warm_tasks / _warm_pages).
        self.warm_plan = bool(sm103)
        # SM103: a grid row 0 CTA whose planned range is empty (every task of
        # the plan skipped, or fewer tiles than CTAs) writes its sentinel
        # tails with every warp instead of warp 8 alone (see _pad_split).
        self.pad_all_warps = bool(sm103)
        # Four-panel tasks launch one grid row: a CTA runs its planned range
        # whole. (Extra rows of cost-split pieces cost one CTA wave per row
        # and SM -- one four-panel CTA fits an SM -- even where every piece
        # is empty, more than the balance they bring.)
        if smem_bytes > SMEM_CAPACITY:
            raise ValueError(
                f"{task_queries}-query family with {k_stages} K stages needs {smem_bytes} B of shared memory"
            )
        self.acc_dtype = cutlass.Float32
        self.score_dtype = score_dtype
        self.finite_fp16_scores = score_dtype == cutlass.Float16
        self.tmem_headmax = tmem_headmax
        self.sm103_tuning = sm103
        self.cluster_select = False
        self.init_blocks = init_blocks
        self.local_window_centers = (
            local_blocks * self.block_size if local_blocks > 1 else 0
        )
        self.neg_inf = -1.0e30
        self.log2_e = 1.4426950408889634
        self.scale_split = scale_split
        # SM103 one-query launches of fewer tasks than CTAs (every planned
        # range lies within at most a few requests) run a solo instance of
        # this family instead: grid (grid_x, 1), one CTA per SM streaming its
        # planned range whole through a twelve-stage ring, with no co-resident
        # split and no remainder rows (see __call__). Same roles, numerics and
        # planned ranges; only the ring depth and the residency differ.
        # The solo ring holds ten tiles with the scales transposed in place
        # (about 96 KB of shared memory, inside the 100 KB carve-out class
        # that leaves the TopK CTAs placed beside it a large L1).
        self._solo = None
        if bool(sm103) and task_queries == 1 and not self.short_decode and not solo_p1:
            self._solo = _Q4PersistentSm100(
                scale_split=scale_split,
                score_dtype=score_dtype,
                init_blocks=init_blocks,
                local_blocks=local_blocks,
                sm103=sm103,
                task_queries=task_queries,
                short_decode=False,
                solo_p1=True,
                solo_stages=10,
            )

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mScale: cute.Tensor,
        mPages: cute.Tensor,
        mScore: cute.Tensor,
        mTasks: cute.Tensor,
        mPersist: cute.Tensor,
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
            q_full: cute.struct.MemRange[cutlass.Int64, 2]
            q_free: cute.struct.MemRange[cutlass.Int64, 2]
            acc_full: cute.struct.MemRange[cutlass.Int64, self.full_slots]
            acc_free: cute.struct.MemRange[cutlass.Int64, self.acc_stages]
            range_mbar: cutlass.Int64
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
        score_stride = cutlass.Int32(cute.size(mScore, mode=[1]))
        flat_score = cute.make_tensor(
            mScore.iterator, cute.make_layout(cute.size(mScore))
        )
        parts = cutlass.Int32(1)
        if cutlass.const_expr(self.co_resident):
            # Two co-resident halves per range; launches of at least one task
            # per two CTAs (wide batches) add the tail_pieces rows of
            # dispatched remainders. Each CTA sizes its part by its range's
            # length (_split_range): a short range stays on row 0 and the CTAs
            # of the other rows find empty pieces, a long one streams through
            # two rings per SM.
            parts = cutlass.Int32(2)
            if num_tasks * cutlass.Int32(2) >= grid_x:
                parts = cutlass.Int32(2 + self.tail_pieces)
        if cutlass.const_expr(self._solo is not None):
            if num_tasks < grid_x:
                # Fewer tasks than CTAs: the solo instance (one CTA per SM).
                self._solo(
                    mQ, mK, mScale, mPages, mScore, mTasks, mPersist, num_tasks,
                    grid_x, sm_scale, k_stride, scale_stride, stream,
                )
            else:
                self.kernel(
                    k_atom,
                    mQ,
                    k_tensor,
                    mScale,
                    mPages,
                    flat_score,
                    mTasks,
                    mPersist,
                    num_tasks,
                    score_stride,
                    sm_scale * cutlass.Float32(self.log2_e),
                    scale_stride,
                ).launch(
                    grid=(grid_x, parts, 1),
                    block=(self.threads_per_cta, 1, 1),
                    stream=stream,
                    min_blocks_per_mp=2 if self.co_resident else 1,
                    use_pdl=True,
                )
        else:
            self.kernel(
                k_atom,
                mQ,
                k_tensor,
                mScale,
                mPages,
                flat_score,
                mTasks,
                mPersist,
                num_tasks,
                score_stride,
                sm_scale * cutlass.Float32(self.log2_e),
                scale_stride,
            ).launch(
                grid=(grid_x, parts, 1),
                block=(self.threads_per_cta, 1, 1),
                stream=stream,
                min_blocks_per_mp=2 if self.co_resident else 1,
                use_pdl=True,
            )

    # ------------------------------------------------------------------
    # Task geometry and the work ranges shared by every role
    # ------------------------------------------------------------------

    @cute.jit
    def _live_queries(self, mTasks, row):
        """``(stored queries, present panels)`` of the task at word ``row``.

        ``TASK_Q_END`` is the request's end, so a chunk's count is cut to the
        task size; only the last chunk of a request can leave panels, or
        queries of its last panel, absent.
        """
        q_count = mTasks[row + TASK_Q_END] - mTasks[row + TASK_Q_BEGIN]
        if q_count > cutlass.Int32(self.task_queries):
            q_count = cutlass.Int32(self.task_queries)
        n_live = (q_count + cutlass.Int32(self.panel_q - 1)) // cutlass.Int32(
            self.panel_q
        )
        return q_count, n_live

    @cute.jit
    def _chunk_segment(self, mTasks, task, w_end):
        """Chunk-first order: ``(first position, end position)`` of ``task``
        inside the range."""
        task_base, task_tiles = self._task_span(mTasks, task)
        end = task_base + task_tiles
        if end > w_end:
            end = w_end
        return task_base, end

    @cute.jit
    def _range_piece(self, w_begin, w_end, part, parts):
        """``[lo, hi)``: grid row ``part``'s piece of a planned range
        ``[w_begin, w_end)`` (co-resident launch of ``parts`` rows). Rows 0
        and 1 take the halves of all but the last 1/2**tail_shift, rows 2 ..
        parts - 1 equal pieces of that remainder. The cut is sized by the
        range's own length: a range of at most two ring passes stays whole on
        row 0, and a range whose remainder pieces would hold fewer than eight
        tiles keeps no remainder (see ``solo_max_tiles``).
        The pieces of all rows tile the range exactly once."""
        n = w_end - w_begin
        rem = cutlass.Int32(0)
        if parts > cutlass.Int32(2):
            # At least eight tiles per remainder piece.
            if n >= ((parts - cutlass.Int32(2)) * cutlass.Int32(8)) << cutlass.Int32(self.tail_shift):
                rem = n >> cutlass.Int32(self.tail_shift)
        head = n - rem
        c1 = w_begin + (head >> cutlass.Int32(1))
        if n <= cutlass.Int32(self.solo_max_tiles):
            c1 = w_begin + head
        c2 = w_begin + head
        lo = w_begin
        hi = c1
        if part == cutlass.Int32(1):
            lo = c1
            hi = c2
        if part >= cutlass.Int32(2):
            pieces = parts - cutlass.Int32(2)
            piece = part - cutlass.Int32(2)
            lo = c2 + (rem * piece) // pieces
            hi = c2 + (rem * (piece + cutlass.Int32(1))) // pieces
        return lo, hi

    @cute.jit
    def _cta_has_work(self, mPersist, mTasks, num_tasks):
        """Whether this CTA's piece of its planned range holds a tile (grid
        rows above 0 of a co-resident launch; row 0 always runs, it writes the
        sentinel tails). Reads only plan-owned words (this CTA's range), so an
        empty CTA leaves before any barrier initialization or TMEM allocation
        and its SM slot turns over at once."""
        bidx, part, _ = cute.arch.block_idx()
        _, parts, _ = cute.arch.grid_dim()
        live = cutlass.Boolean(True)
        if part > cutlass.Int32(0):
            entry = cutlass.Int32(bidx) * cutlass.Int32(PERSIST_WORDS)
            w_begin = mPersist[entry]
            w_end = mPersist[entry + cutlass.Int32(1)]
            lo, hi = self._range_piece(w_begin, w_end, part, parts)
            if lo >= hi:
                live = cutlass.Boolean(False)
        return live

    @cute.jit
    def _split_range(self, w_begin, w_end, first, mTasks, num_tasks, lane, mPersist):
        """This CTA's part of its planned range (co-resident launch, see
        ``_range_piece``), with the first task of a piece that starts inside
        the range; a one-row launch keeps the planned range."""
        _, part, _ = cute.arch.block_idx()
        _, parts, _ = cute.arch.grid_dim()
        if cutlass.const_expr(self.co_resident):
            if parts > cutlass.Int32(1):
                lo, hi = self._range_piece(w_begin, w_end, part, parts)
                if part > cutlass.Int32(0):
                    if lo < hi:
                        first = self._tail_first(mTasks, num_tasks, first, lo, lane)
                w_begin = lo
                w_end = hi
        return w_begin, w_end, first

    @cute.jit
    def _pad_split(self, num_tasks, mTasks, mScore, score_stride, warp, lane):
        """The sentinel tails of this CTA's tasks (``bidx + j * gdim``, the
        assignment of ``_pad_persistent``) written by every warp, for a grid
        row 0 CTA whose planned range is empty. Each task's row slots
        ``[TASK_TILES * 32, E_b)`` -- ``E_b`` the schedule's row end,
        ``min(stride, round_up(ceil(seq_k / 16), 32))`` -- are cut into
        32-slot units; the units of the CTA's tasks, in task, row and slot
        order, are dealt round-robin over the warps, so every slot is written
        exactly once. A warp loads the words of up to 32 tasks at once (one
        task per thread), so the task rows arrive in one round trip."""
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        warps = self.threads_per_cta // 32
        sentinel = cutlass.Float32(self.neg_inf).to(self.score_dtype)
        dealt = cutlass.Int32(0)
        if cutlass.Int32(bidx) < num_tasks:
            dealt = (
                num_tasks - cutlass.Int32(bidx) + cutlass.Int32(gdim) - cutlass.Int32(1)
            ) // cutlass.Int32(gdim)
        # Units dealt before the current task (identical on every warp).
        dealt_units = cutlass.Int32(0)
        for batch in cutlass.range(cutlass.Int32(0), dealt, cutlass.Int32(32), unroll=1):
            tail = cutlass.Int32(0)
            row_end = cutlass.Int32(0)
            row0 = cutlass.Int32(0)
            rows = cutlass.Int32(0)
            if batch + lane < dealt:
                task = cutlass.Int32(bidx) + (batch + lane) * cutlass.Int32(gdim)
                row = task * cutlass.Int32(TASK_WORDS)
                _, tiles = self._task_span(mTasks, task)
                tail = tiles * cutlass.Int32(self.blocks_per_n)
                seq_k = mTasks[row + TASK_SEQ_K]
                row_end = (
                    (seq_k + cutlass.Int32(15)) // cutlass.Int32(16) + cutlass.Int32(31)
                ) // cutlass.Int32(32) * cutlass.Int32(32)
                if row_end > score_stride:
                    row_end = score_stride
                q_begin = mTasks[row + TASK_Q_BEGIN]
                rows = mTasks[row + TASK_Q_END] - q_begin
                if rows > cutlass.Int32(self.task_queries):
                    rows = cutlass.Int32(self.task_queries)
                row0 = mTasks[row + TASK_SCORE_START] + q_begin
            count = dealt - batch
            if count > cutlass.Int32(32):
                count = cutlass.Int32(32)
            for k in cutlass.range(count, unroll=1):
                k_tail = cute.arch.shuffle_sync(tail, k)
                k_end = cute.arch.shuffle_sync(row_end, k)
                k_row0 = cute.arch.shuffle_sync(row0, k)
                k_rows = cute.arch.shuffle_sync(rows, k)
                chunks = cutlass.Int32(0)
                if k_end > k_tail:
                    chunks = (k_end - k_tail + cutlass.Int32(31)) // cutlass.Int32(32)
                units = cutlass.Int32(0)
                if k_rows > cutlass.Int32(0):
                    units = k_rows * chunks
                # This warp's first unit of the task: global unit index
                # dealt_units + u with (dealt_units + u) % warps == warp.
                u0 = (
                    warp + cutlass.Int32(warps) - dealt_units % cutlass.Int32(warps)
                ) % cutlass.Int32(warps)
                for u in cutlass.range(u0, units, cutlass.Int32(warps), unroll=1):
                    r = u // chunks
                    block = k_tail + (u - r * chunks) * cutlass.Int32(32) + lane
                    if block < k_end:
                        mScore[
                            cutlass.Int64(k_row0 + r) * cutlass.Int64(score_stride)
                            + cutlass.Int64(block)
                        ] = sentinel
                dealt_units = dealt_units + units

    @cute.jit
    def _pad_empty_tasks(self, num_tasks, mTasks, mScore, score_stride, warp_slot,
                         warps: cutlass.Constexpr[int], lane):
        """Sentinel tails of a grid-row-0 CTA whose planned range is empty,
        one-query family (SM103, a score stride of whole 32-slot granules):
        the tasks ``_pad_persistent`` deals to this CTA (``bidx + j * gdim``)
        go whole to the warps (dealt task ``j`` to warp ``j % warps``), each
        warp reading its task's words itself and writing the stored row's
        slots ``[TASK_TILES * 32, E_b)`` -- ``E_b`` the schedule's row end
        ``min(stride, round_up(ceil(seq_k / 16), 32))`` -- as 16-byte groups
        of the sentinel's bits (both ends are 32-slot multiples and a row
        starts on a 32-slot boundary, so every store is aligned and inside
        the tail). Every tail is written exactly once."""
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        elem = 4 if self.score_dtype == cutlass.Float32 else 2
        group = 16 // elem
        word = cutlass.Int32(_SENTINEL_F16_PAIR_WORD)
        if cutlass.const_expr(self.score_dtype == cutlass.Float32):
            word = cutlass.Int32(_SENTINEL_F32_WORD)
        base = mScore.iterator.toint()
        # This warp's dealt tasks (warp_slot + k * warps) head for L1 together
        # first (task k per thread), so a warp holding several tasks does not
        # pay one memory round trip per task. Plan-owned words only.
        ahead = cutlass.Int32(bidx) + (
            warp_slot + lane * cutlass.Int32(warps)
        ) * cutlass.Int32(gdim)
        if ahead < num_tasks:
            _prefetch_l1(
                mTasks.iterator.toint()
                + cutlass.Int64(ahead) * cutlass.Int64(TASK_WORDS * 4)
            )
        for task in cutlass.range(
            cutlass.Int32(bidx) + warp_slot * cutlass.Int32(gdim),
            num_tasks,
            cutlass.Int32(warps) * cutlass.Int32(gdim),
            unroll=1,
        ):
            row = task * cutlass.Int32(TASK_WORDS)
            _, tiles = self._task_span(mTasks, task)
            seq_k = mTasks[row + TASK_SEQ_K]
            q_begin = mTasks[row + TASK_Q_BEGIN]
            q_end = mTasks[row + TASK_Q_END]
            score_start = mTasks[row + TASK_SCORE_START]
            row_end = (
                (seq_k + cutlass.Int32(15)) // cutlass.Int32(16) + cutlass.Int32(31)
            ) // cutlass.Int32(32) * cutlass.Int32(32)
            if row_end > score_stride:
                row_end = score_stride
            first_tail = tiles * cutlass.Int32(self.blocks_per_n)
            for q_in_task in cutlass.range(cutlass.Int32(self.task_queries), unroll=1):
                q_local = q_begin + q_in_task
                if q_local < q_end:
                    row_addr = base + (
                        cutlass.Int64(score_start + q_local) * cutlass.Int64(score_stride)
                    ) * cutlass.Int64(elem)
                    for block in cutlass.range(
                        first_tail + lane * cutlass.Int32(group),
                        row_end,
                        cutlass.Int32(32 * group),
                        unroll=1,
                    ):
                        _store_global_v4_splat(
                            row_addr + cutlass.Int64(block) * cutlass.Int64(elem), word
                        )

    @cute.jit
    def _pad_empty_rows(self, num_tasks, mTasks, mScore, score_stride, warp_slot,
                        warps: cutlass.Constexpr[int], lane):
        """Sentinel tails of a grid-row-0 CTA whose planned range is empty,
        multi-query families: the tasks ``_pad_persistent`` deals to this CTA
        (``bidx + j * gdim``) in turn, every warp reading the task's words,
        and the task's stored query rows dealt over the warps (row ``q`` to
        warp ``q % warps``), a row's slots ``[TASK_TILES * 32, E_b)`` over
        the lanes with scalar sentinel stores. Every tail is written exactly
        once."""
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        sentinel = cutlass.Float32(self.neg_inf).to(self.score_dtype)
        # Every warp walks the same dealt tasks, one task row per iteration:
        # their rows head for L1 together first (dealt task warp_slot * 32 + t
        # for thread t), so the walk does not pay one memory round trip per
        # task. Plan-owned words only.
        ahead = cutlass.Int32(bidx) + (warp_slot * cutlass.Int32(32) + lane) * cutlass.Int32(gdim)
        if ahead < num_tasks:
            _prefetch_l1(
                mTasks.iterator.toint()
                + cutlass.Int64(ahead) * cutlass.Int64(TASK_WORDS * 4)
            )
        for task in cutlass.range(cutlass.Int32(bidx), num_tasks, cutlass.Int32(gdim), unroll=1):
            row = task * cutlass.Int32(TASK_WORDS)
            _, tiles = self._task_span(mTasks, task)
            seq_k = mTasks[row + TASK_SEQ_K]
            q_begin = mTasks[row + TASK_Q_BEGIN]
            q_end = mTasks[row + TASK_Q_END]
            score_start = mTasks[row + TASK_SCORE_START]
            row_end = (
                (seq_k + cutlass.Int32(15)) // cutlass.Int32(16) + cutlass.Int32(31)
            ) // cutlass.Int32(32) * cutlass.Int32(32)
            if row_end > score_stride:
                row_end = score_stride
            first_tail = tiles * cutlass.Int32(self.blocks_per_n)
            for q_in_task in cutlass.range(
                warp_slot, cutlass.Int32(self.task_queries), cutlass.Int32(warps), unroll=1
            ):
                q_local = q_begin + q_in_task
                if q_local < q_end:
                    row_offset = cutlass.Int64(score_start + q_local) * cutlass.Int64(score_stride)
                    for block in cutlass.range(first_tail + lane, row_end, cutlass.Int32(32), unroll=1):
                        mScore[row_offset + cutlass.Int64(block)] = sentinel

    @cute.jit
    def _pad_tails_row0(self, num_tasks, mTasks, mScore, score_stride, lane):
        """The sentinel tails of a CTA with work (SM103, warp 8): written by
        grid row 0 only (rows above it hold pieces of the same ranges), as
        16-byte groups when the score stride is whole 32-slot granules, else
        by ``_pad_persistent``."""
        _, part, _ = cute.arch.block_idx()
        if part == cutlass.Int32(0):
            if score_stride % cutlass.Int32(32) == cutlass.Int32(0):
                self._pad_tails_v(
                    num_tasks, mTasks, mScore, score_stride, cutlass.Int32(0), 1, lane
                )
            else:
                self._pad_persistent(False, num_tasks, mTasks, None, mScore, score_stride)

    @cute.jit
    def _pad_tails_v(self, num_tasks, mTasks, mScore, score_stride, warp_slot,
                     warps: cutlass.Constexpr[int], lane):
        """Vector form of the sentinel tails (SM103, a score stride of whole
        32-slot granules): the tasks dealt to this CTA as by
        ``_pad_persistent`` (``bidx + j * gdim``), every stored query row of a
        task getting slots ``[TASK_TILES * 32, E_b)`` with ``E_b`` the
        schedule's row end ``min(stride, round_up(ceil(seq_k / 16), 32))``.
        Both ends are 32-slot multiples and a score row starts on a 32-slot
        boundary, so a tail is a run of 16-byte groups, stored as
        ``st.global.v4`` of the sentinel's bits; a warp step covers 32 groups
        (a segment). ``warps`` warps share the work, ``warp_slot`` in
        ``[0, warps)``: with several, the segments of the CTA's rows (task,
        row and segment order) are dealt round-robin over them. A warp reads
        the words of up to 32 tasks at once (one task per thread)."""
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        elem = 4 if self.score_dtype == cutlass.Float32 else 2
        group = 16 // elem
        segment = 32 * group
        word = cutlass.Int32(_SENTINEL_F16_PAIR_WORD)
        if cutlass.const_expr(self.score_dtype == cutlass.Float32):
            word = cutlass.Int32(_SENTINEL_F32_WORD)
        base = mScore.iterator.toint()
        dealt = cutlass.Int32(0)
        if cutlass.Int32(bidx) < num_tasks:
            dealt = (
                num_tasks - cutlass.Int32(bidx) + cutlass.Int32(gdim) - cutlass.Int32(1)
            ) // cutlass.Int32(gdim)
        # Segments dealt before the current task (identical on every warp).
        dealt_units = cutlass.Int32(0)
        for batch in cutlass.range(cutlass.Int32(0), dealt, cutlass.Int32(32), unroll=1):
            tail = cutlass.Int32(0)
            row_end = cutlass.Int32(0)
            row0 = cutlass.Int32(0)
            rows = cutlass.Int32(0)
            if batch + lane < dealt:
                task = cutlass.Int32(bidx) + (batch + lane) * cutlass.Int32(gdim)
                row = task * cutlass.Int32(TASK_WORDS)
                _, tiles = self._task_span(mTasks, task)
                tail = tiles * cutlass.Int32(self.blocks_per_n)
                seq_k = mTasks[row + TASK_SEQ_K]
                row_end = (
                    (seq_k + cutlass.Int32(15)) // cutlass.Int32(16) + cutlass.Int32(31)
                ) // cutlass.Int32(32) * cutlass.Int32(32)
                if row_end > score_stride:
                    row_end = score_stride
                q_begin = mTasks[row + TASK_Q_BEGIN]
                rows = mTasks[row + TASK_Q_END] - q_begin
                if rows > cutlass.Int32(self.task_queries):
                    rows = cutlass.Int32(self.task_queries)
                row0 = mTasks[row + TASK_SCORE_START] + q_begin
            count = dealt - batch
            if count > cutlass.Int32(32):
                count = cutlass.Int32(32)
            for k in cutlass.range(count, unroll=1):
                k_tail = cute.arch.shuffle_sync(tail, k)
                k_end = cute.arch.shuffle_sync(row_end, k)
                k_row0 = cute.arch.shuffle_sync(row0, k)
                k_rows = cute.arch.shuffle_sync(rows, k)
                length = k_end - k_tail
                if cutlass.const_expr(warps == 1):
                    for r in cutlass.range(k_rows, unroll=1):
                        row_addr = base + (
                            cutlass.Int64(k_row0 + r) * cutlass.Int64(score_stride)
                            + cutlass.Int64(k_tail)
                        ) * cutlass.Int64(elem)
                        for offset in cutlass.range(
                            lane * cutlass.Int32(group), length, cutlass.Int32(segment), unroll=1
                        ):
                            _store_global_v4_splat(
                                row_addr + cutlass.Int64(offset) * cutlass.Int64(elem), word
                            )
                else:
                    segments = cutlass.Int32(0)
                    if length > cutlass.Int32(0):
                        segments = (length + cutlass.Int32(segment - 1)) // cutlass.Int32(segment)
                    units = cutlass.Int32(0)
                    if k_rows > cutlass.Int32(0):
                        units = k_rows * segments
                    u0 = (
                        warp_slot + cutlass.Int32(warps) - dealt_units % cutlass.Int32(warps)
                    ) % cutlass.Int32(warps)
                    for u in cutlass.range(u0, units, cutlass.Int32(warps), unroll=1):
                        r = u // segments
                        offset = (u - r * segments) * cutlass.Int32(segment) + lane * cutlass.Int32(group)
                        if offset < length:
                            _store_global_v4_splat(
                                base
                                + (
                                    cutlass.Int64(k_row0 + r) * cutlass.Int64(score_stride)
                                    + cutlass.Int64(k_tail + offset)
                                )
                                * cutlass.Int64(elem),
                                word,
                            )
                    dealt_units = dealt_units + units

    @cute.jit
    def _tail_first(self, mTasks, num_tasks, first, w_start, lane):
        """The task holding position ``w_start`` (the last task whose first
        position is at most ``w_start``), searched from ``first`` 32 tasks per
        warp step; every lane returns it."""
        task = first
        count = cutlass.Int32(32)
        while count == cutlass.Int32(32):
            cand = task + cutlass.Int32(1) + lane
            ok = cutlass.Boolean(False)
            if cand < num_tasks:
                if mTasks[cand * cutlass.Int32(TASK_WORDS) + TASK_TILE_PREFIX] <= w_start:
                    ok = cutlass.Boolean(True)
            count = cutlass.Int32(
                cute.arch.popc(cutlass.Uint32(cute.arch.vote_ballot_sync(ok)))
            )
            task = task + count
        return task

    # ------------------------------------------------------------------
    # Q quantization
    # ------------------------------------------------------------------

    def _quantize_words(self, words):
        # SM103 takes the packed form (the same codes and scales); SM100 keeps
        # the unpacked instruction sequence.
        if cutlass.const_expr(self.sm103_tuning):
            return quantize_group16_words_packed(words)
        return quantize_group16_words(words)

    @cute.jit
    def _quantize_q(self, mQ, query_row, q_base, sf_base, lane):
        # A lane owns one half of a head: four independent block-16 groups,
        # loaded together (eight 16-byte loads in flight) before any is reduced.
        head = lane % cutlass.Int32(16)
        step = lane // cutlass.Int32(16)
        source = mQ.iterator.toint() + cutlass.Int64(
            query_row * 16 + head
        ) * cutlass.Int64(256)
        words = load_q128_global(source + cutlass.Int64(step * 128), cutlass.Boolean(True))
        sf_word = cutlass.Uint32(0)
        for g in cutlass.range_constexpr(4):
            lo, hi, sc = self._quantize_words(words[8 * g : 8 * g + 8])
            byte = step * cutlass.Int32(32) + cutlass.Int32(g * 8)
            swizzled = byte ^ (
                ((head >> cutlass.Int32(1)) & cutlass.Int32(3)) << cutlass.Int32(4)
            )
            _store_shared_pair(q_base + head * cutlass.Int32(64) + swizzled, lo, hi)
            sf_word = sf_word | (sc << cutlass.Uint32(8 * g))
        address = sf_base + step * cutlass.Int32(512) + head * cutlass.Int32(16)
        st_shared_v4_u32(address, sf_word, 0, 0, 0)
        st_shared_v4_u32(address + cutlass.Int32(256), 0, 0, 0, 0)

    @cute.jit
    def _quantize_four_q(self, mQ, query_row, query_count, q_base, sf_base, lane):
        head = lane % cutlass.Int32(16)
        step = lane // cutlass.Int32(16)
        scale_words = cute.make_rmem_tensor((4,), cutlass.Uint32)
        # Two queries per batch: their sixteen 16-byte loads are in flight
        # together; an absent query loads nothing and quantizes to zeros.
        for pair in cutlass.range_constexpr(2):
            batch = []
            for k in cutlass.range_constexpr(2):
                query = 2 * pair + k
                source = (
                    mQ.iterator.toint()
                    + (cutlass.Int64(query_row + query) * 16 + cutlass.Int64(head)) * 256
                )
                batch.append(
                    load_q128_global(
                        source + cutlass.Int64(step * 128),
                        cutlass.Int32(query) < query_count,
                    )
                )
            for k in cutlass.range_constexpr(2):
                query = 2 * pair + k
                words = batch[k]
                sf_word = cutlass.Uint32(0)
                for group in cutlass.range_constexpr(4):
                    lo, hi, sc = self._quantize_words(words[8 * group : 8 * group + 8])
                    byte = step * cutlass.Int32(32) + cutlass.Int32(group * 8)
                    swizzled = byte ^ (
                        ((head >> cutlass.Int32(1)) & cutlass.Int32(3)) << cutlass.Int32(4)
                    )
                    _store_shared_pair(
                        q_base + (query * 16 + head) * cutlass.Int32(64) + swizzled, lo, hi
                    )
                    sf_word = sf_word | (sc << cutlass.Uint32(8 * group))
                scale_words[query] = sf_word
        # UTCCP maps N rows as (row % 32, word = row // 32). The two
        # even queries share one row; the two odd queries share row + 16.
        address = sf_base + step * cutlass.Int32(512) + head * cutlass.Int32(16)
        st_shared_v4_u32(address, scale_words[0], scale_words[2], 0, 0)
        st_shared_v4_u32(
            address + cutlass.Int32(256), scale_words[1], scale_words[3], 0, 0
        )

    @cute.jit
    def _quantize_one_q_coalesced(self, mQ, query_row, query_count, q_base, sf_base, qw, lane):
        """:meth:`_quantize_four_q` with coalesced loads (SM103), one query
        per quantization warp: in round ``m`` of query ``qw``, lane ``l``
        quantizes the query's group ``32 * m + l`` (head ``4 * m + l // 8``,
        K step ``l % 8 // 4``, group ``l % 4``), so a warp load reads 1 KB of
        the row. Every code and scale byte lands where :meth:`_quantize_four_q`
        puts it; warp ``qw`` zeroes the unused words of scale lines
        ``16 * qw`` .. ``16 * qw + 15``, and an absent query stores zero codes
        and scales."""
        group = lane % cutlass.Int32(4)
        step = (lane % cutlass.Int32(8)) // cutlass.Int32(4)
        h4 = lane // cutlass.Int32(8)
        byte = step * cutlass.Int32(32) + group * cutlass.Int32(8)
        source = mQ.iterator.toint() + cutlass.Int64(query_row + qw) * cutlass.Int64(4096) + cutlass.Int64(
            lane * cutlass.Int32(32)
        )
        if lane < cutlass.Int32(16):
            line = qw * cutlass.Int32(16) + lane
            _store_shared_pair(
                sf_base
                + (line // cutlass.Int32(32)) * cutlass.Int32(512)
                + ((line // cutlass.Int32(16)) % cutlass.Int32(2)) * cutlass.Int32(256)
                + (line % cutlass.Int32(16)) * cutlass.Int32(16)
                + cutlass.Int32(8),
                cutlass.Uint32(0),
                cutlass.Uint32(0),
            )
        present = qw < query_count
        batch = []
        for m in cutlass.range_constexpr(4):
            batch.append(_load_q32_global(source + cutlass.Int64(m * 1024), present))
        for m in cutlass.range_constexpr(4):
            head = h4 + cutlass.Int32(4 * m)
            lo, hi, sc = self._quantize_words(batch[m])
            swizzled = byte ^ (
                ((head >> cutlass.Int32(1)) & cutlass.Int32(3)) << cutlass.Int32(4)
            )
            _store_shared_pair(
                q_base + (qw * cutlass.Int32(16) + head) * cutlass.Int32(64) + swizzled,
                lo,
                hi,
            )
            _store_shared_u8(
                sf_base
                + step * cutlass.Int32(512)
                + (qw % cutlass.Int32(2)) * cutlass.Int32(256)
                + (qw // cutlass.Int32(2)) * cutlass.Int32(4)
                + head * cutlass.Int32(16)
                + group,
                sc,
            )

    @cute.jit
    def _quantize_unit8(
        self, mQ, query_row, query_count, q_panel_base, sf_panel_base, step, lane
    ):
        """One K step of one eight-query panel by one warp.

        Lane ``(head, parity)`` quantizes queries ``parity, parity + 2, ...``
        of head ``head``: UTCCP maps operand row ``query * 16 + head`` to
        line ``16 * (query % 2) + head``, word ``query // 2``, so the lane's
        four scale words fill exactly one 16-byte line of the step's tile.
        Queries beyond ``query_count`` store zero codes and scales. The
        lane's queries are loaded two at a time (sixteen 16-byte loads in
        flight) ahead of their arithmetic.
        """
        head = lane % cutlass.Int32(16)
        parity = lane // cutlass.Int32(16)
        words_out = cute.make_rmem_tensor((4,), cutlass.Uint32)
        for pair in cutlass.range_constexpr(2):
            batch = []
            for k in cutlass.range_constexpr(2):
                query = parity + cutlass.Int32(2 * (2 * pair + k))
                source = (
                    mQ.iterator.toint()
                    + (cutlass.Int64(query_row + query) * 16 + cutlass.Int64(head)) * 256
                )
                batch.append(
                    load_q128_global(
                        source + cutlass.Int64(step * cutlass.Int32(128)),
                        query < query_count,
                    )
                )
            for k in cutlass.range_constexpr(2):
                i = 2 * pair + k
                query = parity + cutlass.Int32(2 * i)
                words = batch[k]
                sf_word = cutlass.Uint32(0)
                for group in cutlass.range_constexpr(4):
                    lo, hi, sc = self._quantize_words(words[8 * group : 8 * group + 8])
                    byte = step * cutlass.Int32(32) + cutlass.Int32(group * 8)
                    swizzled = byte ^ (
                        ((head >> cutlass.Int32(1)) & cutlass.Int32(3)) << cutlass.Int32(4)
                    )
                    _store_shared_pair(
                        q_panel_base + (query * 16 + head) * cutlass.Int32(64) + swizzled,
                        lo,
                        hi,
                    )
                    sf_word = sf_word | (sc << cutlass.Uint32(8 * group))
                words_out[i] = sf_word
        st_shared_v4_u32(
            sf_panel_base
            + step * cutlass.Int32(512)
            + (head + parity * cutlass.Int32(16)) * cutlass.Int32(16),
            words_out[0],
            words_out[1],
            words_out[2],
            words_out[3],
        )

    @cute.jit
    def _quantize_unit8_coalesced(
        self, mQ, query_row, query_count, q_panel_base, sf_panel_base, step, lane,
        full: cutlass.Constexpr[bool] = False,
    ):
        """:meth:`_quantize_unit8` with coalesced loads (SM103): in round ``r``
        lane ``(h8, group)`` quantizes group ``group`` of query ``r // 2``,
        head ``8 * (r % 2) + h8``, so the four lanes of a head read its
        128-byte line with one 256-bit load each (eight lines per warp load
        instead of thirty-two). The groups, their arithmetic and every code
        and scale byte's destination are those of :meth:`_quantize_unit8`;
        rounds of absent queries load nothing and store zeros."""
        group = lane % cutlass.Int32(4)
        h8 = lane // cutlass.Int32(4)
        byte = step * cutlass.Int32(32) + group * cutlass.Int32(8)
        source = (
            mQ.iterator.toint()
            + cutlass.Int64(query_row) * cutlass.Int64(4096)
            + cutlass.Int64(h8 * cutlass.Int32(256) + step * cutlass.Int32(128) + group * cutlass.Int32(32))
        )
        # Eight rounds (four queries) per batch: eight 256-bit loads in flight.
        for half in cutlass.range_constexpr(2):
            batch = []
            for k in cutlass.range_constexpr(8):
                r = 8 * half + k
                query = r // 2
                head_base = 8 * (r % 2)
                if cutlass.const_expr(full):
                    # Every query of the unit is present (``full``).
                    batch.append(
                        _load_q32_global_na_full(source + cutlass.Int64(query * 4096 + head_base * 256))
                    )
                else:
                    load = _load_q32_global_na if cutlass.const_expr(self.meta_prefetch) else _load_q32_global
                    batch.append(
                        load(
                            source + cutlass.Int64(query * 4096 + head_base * 256),
                            cutlass.Int32(query) < query_count,
                        )
                    )
            for k in cutlass.range_constexpr(8):
                r = 8 * half + k
                query = r // 2
                head = h8 + cutlass.Int32(8 * (r % 2))
                lo, hi, sc = self._quantize_words(batch[k])
                swizzled = byte ^ (
                    ((head >> cutlass.Int32(1)) & cutlass.Int32(3)) << cutlass.Int32(4)
                )
                _store_shared_pair(
                    q_panel_base + (cutlass.Int32(query * 16) + head) * cutlass.Int32(64) + swizzled,
                    lo,
                    hi,
                )
                _store_shared_u8(
                    sf_panel_base
                    + step * cutlass.Int32(512)
                    + (cutlass.Int32(16 * (query % 2)) + head) * cutlass.Int32(16)
                    + cutlass.Int32(4 * (query // 2))
                    + group,
                    sc,
                )

    @cute.jit
    def _quantize_half8_coalesced(
        self, mQ, query_row, query_count, q_panel_base, sf_panel_base, step, half, lane
    ):
        """One half (queries ``4 * half`` .. ``4 * half + 3``) of
        :meth:`_quantize_unit8_coalesced`: the same eight rounds, loads,
        arithmetic and code / scale byte destinations as that half's batch,
        for ``half`` known only at run time."""
        group = lane % cutlass.Int32(4)
        h8 = lane // cutlass.Int32(4)
        byte = step * cutlass.Int32(32) + group * cutlass.Int32(8)
        q0 = half * cutlass.Int32(4)
        source = (
            mQ.iterator.toint()
            + cutlass.Int64(query_row + q0) * cutlass.Int64(4096)
            + cutlass.Int64(h8 * cutlass.Int32(256) + step * cutlass.Int32(128) + group * cutlass.Int32(32))
        )
        batch = []
        for k in cutlass.range_constexpr(8):
            jq = k // 2
            head_base = 8 * (k % 2)
            batch.append(
                _load_q32_global(
                    source + cutlass.Int64(jq * 4096 + head_base * 256),
                    q0 + cutlass.Int32(jq) < query_count,
                )
            )
        for k in cutlass.range_constexpr(8):
            jq = k // 2
            head = h8 + cutlass.Int32(8 * (k % 2))
            lo, hi, sc = self._quantize_words(batch[k])
            swizzled = byte ^ (
                ((head >> cutlass.Int32(1)) & cutlass.Int32(3)) << cutlass.Int32(4)
            )
            _store_shared_pair(
                q_panel_base + ((q0 + cutlass.Int32(jq)) * cutlass.Int32(16) + head) * cutlass.Int32(64) + swizzled,
                lo,
                hi,
            )
            _store_shared_u8(
                sf_panel_base
                + step * cutlass.Int32(512)
                + (cutlass.Int32(16 * (jq % 2)) + head) * cutlass.Int32(16)
                + half * cutlass.Int32(8)
                + cutlass.Int32(4 * (jq // 2))
                + group,
                sc,
            )

    @cute.jit
    def _produce_q_segment(
        self, qw, task, segment, mTasks, mQ, q_base, qsf_base, bars, lane
    ):
        row = task * cutlass.Int32(TASK_WORDS)
        slot = segment % cutlass.Int32(2)
        phase = (segment // cutlass.Int32(2)) & cutlass.Int32(1)
        self._bar_wait(bars[Q_FREE] + slot, phase ^ cutlass.Int32(1))
        query = mTasks[row + TASK_Q_START] + mTasks[row + TASK_Q_BEGIN]
        if cutlass.const_expr(self.panel_q == 1):
            self._quantize_q(
                mQ,
                query,
                q_base + slot * self.q_slot_bytes,
                qsf_base + slot * self.qsf_slot_bytes,
                lane,
            )
        elif cutlass.const_expr(self.panel_q == 4):
            query_count = mTasks[row + TASK_Q_END] - mTasks[row + TASK_Q_BEGIN]
            if cutlass.const_expr(self.sm103_tuning and self.quant_warps == 4):
                self._quantize_one_q_coalesced(
                    mQ,
                    query,
                    query_count,
                    q_base + slot * self.q_slot_bytes,
                    qsf_base + slot * self.qsf_slot_bytes,
                    qw,
                    lane,
                )
            else:
                self._quantize_four_q(
                    mQ,
                    query,
                    query_count,
                    q_base + slot * self.q_slot_bytes,
                    qsf_base + slot * self.qsf_slot_bytes,
                    lane,
                )
        elif cutlass.const_expr(
            self.panels == 1 and self.quant_warps == 4 and self.sm103_tuning
        ):
            # One eight-query panel over four warps: warp ``qw`` quantizes K
            # step ``qw % 2`` of the queries ``4 * (qw // 2)`` .. ``+ 3``.
            q_count, n_live = self._live_queries(mTasks, row)
            self._quantize_half8_coalesced(
                mQ,
                query,
                q_count,
                q_base + slot * self.q_slot_bytes,
                qsf_base + slot * self.qsf_slot_bytes,
                qw % cutlass.Int32(2),
                qw // cutlass.Int32(2),
                lane,
            )
        elif cutlass.const_expr(self.meta_prefetch):
            q_count, n_live = self._live_queries(mTasks, row)
            # Units are (panel, K step) pairs of the present panels, dealt
            # round-robin over the quantization warps; a task with every query
            # present loads its groups without predicates.
            if q_count == cutlass.Int32(self.task_queries):
                for unit in cutlass.range(qw, 2 * self.panels, self.quant_warps, unroll=1):
                    panel = unit // cutlass.Int32(2)
                    step = unit % cutlass.Int32(2)
                    self._quantize_unit8_coalesced(
                        mQ,
                        query + panel * cutlass.Int32(8),
                        q_count - panel * cutlass.Int32(8),
                        q_base + slot * self.q_slot_bytes + panel * self.panel_bytes,
                        qsf_base + slot * self.qsf_slot_bytes + panel * cutlass.Int32(1024),
                        step,
                        lane,
                        True,
                    )
            else:
                for unit in cutlass.range(qw, 2 * n_live, self.quant_warps, unroll=1):
                    panel = unit // cutlass.Int32(2)
                    step = unit % cutlass.Int32(2)
                    self._quantize_unit8_coalesced(
                        mQ,
                        query + panel * cutlass.Int32(8),
                        q_count - panel * cutlass.Int32(8),
                        q_base + slot * self.q_slot_bytes + panel * self.panel_bytes,
                        qsf_base + slot * self.qsf_slot_bytes + panel * cutlass.Int32(1024),
                        step,
                        lane,
                    )
        else:
            q_count, n_live = self._live_queries(mTasks, row)
            # Units are (panel, K step) pairs of the present panels, dealt
            # round-robin over the quantization warps.
            for unit in cutlass.range(qw, 2 * n_live, self.quant_warps, unroll=1):
                panel = unit // cutlass.Int32(2)
                step = unit % cutlass.Int32(2)
                self._quantize_unit8(
                    mQ,
                    query + panel * cutlass.Int32(8),
                    q_count - panel * cutlass.Int32(8),
                    q_base + slot * self.q_slot_bytes + panel * self.panel_bytes,
                    qsf_base + slot * self.qsf_slot_bytes + panel * cutlass.Int32(1024),
                    step,
                    lane,
                )
        # Every quantization warp arrives once per segment, units or not.
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.mbarrier_arrive(bars[Q_FULL] + slot)

    @cute.jit
    def _q_owner(self, segment, prev_tiles):
        """``q_assist``: 1 when the drain warps quantize ``segment`` (an even
        segment whose predecessor, of ``prev_tiles`` tiles, is short; the
        first segment has none), 0 when the quantization warps do. The drain
        and quantization roles derive it from the same segment sequence."""
        owner = cutlass.Int32(0)
        if segment % cutlass.Int32(2) == cutlass.Int32(0):
            if prev_tiles <= cutlass.Int32(self.assist_tiles):
                owner = cutlass.Int32(1)
        return owner

    @cute.jit
    def _assist_q(self, dw, task, segment, mTasks, mQ, q_base, qsf_base, bars, lane):
        """Drain warp ``dw`` (0-7) quantizes its share of ``segment``'s Q
        (task ``task``) into the segment's Q slot, once the slot is free
        (the wait of :meth:`_produce_q_segment`): four-query half units
        ``dw``, ``dw + 8``, ... of the present panels (half unit ``h``: unit
        ``h // 2`` = (panel, K step), half ``h % 2``), with the code and scale
        bytes of :meth:`_quantize_unit8_coalesced`. Each warp then releases
        its share of the slot's fill: ``32 * quant_warps / 8`` arrivals on
        Q_FULL by lane 0 once every lane has written and fenced its bytes.

        The drain warps reach a segment only after draining every job of the
        segments before it, so every MMA of the segment that last used the
        slot has been issued and its Q_FREE commit lands without them."""
        row = task * cutlass.Int32(TASK_WORDS)
        slot = segment % cutlass.Int32(2)
        phase = (segment // cutlass.Int32(2)) & cutlass.Int32(1)
        self._bar_wait(bars[Q_FREE] + slot, phase ^ cutlass.Int32(1))
        query = mTasks[row + TASK_Q_START] + mTasks[row + TASK_Q_BEGIN]
        q_count, n_live = self._live_queries(mTasks, row)
        q_slot = q_base + slot * cutlass.Int32(self.q_slot_bytes)
        sf_slot = qsf_base + slot * cutlass.Int32(self.qsf_slot_bytes)
        # Half units dw, dw + 8, ... of the present panels, one at a time (the
        # four-panel family included: its two half units per warp go through
        # the same loop).
        for hu in cutlass.range(dw, n_live * cutlass.Int32(4), 8, unroll=1):
            unit = hu // cutlass.Int32(2)
            panel = unit // cutlass.Int32(2)
            self._quantize_half8_coalesced(
                mQ,
                query + panel * cutlass.Int32(8),
                q_count - panel * cutlass.Int32(8),
                q_slot + panel * cutlass.Int32(self.panel_bytes),
                sf_slot + panel * cutlass.Int32(1024),
                unit % cutlass.Int32(2),
                hu % cutlass.Int32(2),
                lane,
            )
        cute.arch.fence_proxy("async.shared", space="cta")
        _warp_sync()
        if lane == cutlass.Int32(0):
            _arrive_count(
                shared_address(bars[Q_FULL] + slot),
                cutlass.Int32(32 * self.quant_warps // 8),
            )

    @cute.jit
    def _prefetch_q(self, qw, task, mTasks, mQ, lane):
        """L2 prefetch of the BF16 rows ``task`` quantizes: one bulk prefetch
        by one lane of the first quantization warp."""
        if qw == 0:
            if lane == cutlass.Int32(0):
                row = task * cutlass.Int32(TASK_WORDS)
                q_count, n_live = self._live_queries(mTasks, row)
                if q_count > cutlass.Int32(0):
                    query = mTasks[row + TASK_Q_START] + mTasks[row + TASK_Q_BEGIN]
                    _prefetch_l2_bulk(
                        mQ.iterator.toint() + cutlass.Int64(query) * cutlass.Int64(4096),
                        q_count * cutlass.Int32(4096),
                    )

    @cute.jit
    def _produce_q(
        self, qw, w_begin, w_end, first_task, mTasks, mQ, q_base, qsf_base, bars, lane
    ):
        # Loop-carried segment values exist with their type before any dynamic
        # while below (the DSL tracer requires it on every branch).
        task = cutlass.Int32(0)
        task_base = cutlass.Int32(0)
        end = cutlass.Int32(0)
        task = first_task
        w = w_begin
        segment = cutlass.Int32(0)
        prev_tiles = cutlass.Int32(0)
        while w < w_end:
            task_base, end = self._chunk_segment(mTasks, task, w_end)
            if cutlass.const_expr(self.q_assist):
                # Segments the drain warps quantize (_q_owner) are skipped.
                # The next segment's rows head for L2 only once this
                # warpgroup has loaded its own segment: a prefetch issued
                # beside both teams' first demand loads (by every CTA at the
                # range start) would queue ahead of them on HBM, and one per
                # skipped segment would run ahead of the teams.
                if self._q_owner(segment, prev_tiles) == cutlass.Int32(0):
                    self._produce_q_segment(
                        qw, task, segment, mTasks, mQ, q_base, qsf_base, bars, lane
                    )
                    if end < w_end:
                        self._prefetch_q(qw, task + cutlass.Int32(1), mTasks, mQ, lane)
            else:
                if cutlass.const_expr(self.q_prefetch):
                    # One segment of lead: the next segment's rows head for L2
                    # before this one's slot is awaited and quantized. The
                    # range's first segment is quantized before the second's
                    # rows are requested: at the head of the range its loads
                    # share HBM only with the first K tiles.
                    if segment == cutlass.Int32(0):
                        self._prefetch_q(qw, task, mTasks, mQ, lane)
                    elif end < w_end:
                        self._prefetch_q(qw, task + cutlass.Int32(1), mTasks, mQ, lane)
                self._produce_q_segment(
                    qw, task, segment, mTasks, mQ, q_base, qsf_base, bars, lane
                )
                if cutlass.const_expr(self.q_prefetch):
                    if segment == cutlass.Int32(0):
                        if end < w_end:
                            self._prefetch_q(qw, task + cutlass.Int32(1), mTasks, mQ, lane)
            prev_tiles = end - w
            w = end
            task += cutlass.Int32(1)
            segment += cutlass.Int32(1)

    # ------------------------------------------------------------------
    # K pages and scales
    # ------------------------------------------------------------------

    @cute.jit
    def _produce_k_segment(
        self,
        w,
        end,
        w_begin,
        w_end,
        task,
        task_base,
        cache_policy,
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
    ):
        row = task * cutlass.Int32(TASK_WORDS)
        page_row = mTasks[row + TASK_PAGE_ROW]
        last_page = (mTasks[row + TASK_SEQ_K] - cutlass.Int32(1)) // cutlass.Int32(
            128
        )
        loaded_pages = cutlass.Int32(0)
        # The page IDs of the segment's first group: the loop below keeps the
        # next group's IDs in flight while it issues the current group.
        next_pages = cutlass.Int32(0)
        if cutlass.const_expr(not self.short_decode):
            first_logical = (w - task_base) * cutlass.Int32(4) + lane
            if first_logical > last_page:
                first_logical = last_page
            next_pages = mPages[cutlass.Int64(page_row) + cutlass.Int64(first_logical)]
        if cutlass.const_expr(self.meta_prefetch_p1):
            if end < w_end:
                self._prefetch_meta(task, mTasks, mPages, lane)
        # Ring position of the segment's first tile (one division per
        # segment); the tiles advance it incrementally.
        first_index = w - w_begin
        slot = first_index % cutlass.Int32(self.k_stages)
        phase = (first_index // cutlass.Int32(self.k_stages)) & cutlass.Int32(1)
        for work in cutlass.range(w, end, unroll=1):
            # Eight tiles' page IDs come from one coalesced warp load issued a
            # group early, so a cold page-table line does not stall the TMA
            # issue; the line two groups ahead is sent to L1 at the same time.
            # Releasing K remains per tile; the extra lookahead is only
            # immutable metadata, clamped within this request's pages.
            tile = work - task_base
            lookup_tile = (work - w) & cutlass.Int32(PAGE_LOOKAHEAD_TILES - 1)
            if lookup_tile == cutlass.Int32(0):
                logical = tile * cutlass.Int32(4) + lane
                if cutlass.const_expr(not self.short_decode):
                    loaded_pages = next_pages
                    logical = (tile + cutlass.Int32(PAGE_LOOKAHEAD_TILES)) * cutlass.Int32(4) + lane
                if logical > last_page:
                    logical = last_page
                pages = mPages[
                    cutlass.Int64(page_row) + cutlass.Int64(logical)
                ]
                if cutlass.const_expr(self.short_decode):
                    loaded_pages = pages
                else:
                    next_pages = pages
                if cutlass.const_expr(not self.short_decode):
                    if lane < cutlass.Int32(2):
                        ahead = (
                            tile + cutlass.Int32(2 * PAGE_LOOKAHEAD_TILES)
                        ) * cutlass.Int32(4) + lane * cutlass.Int32(31)
                        if ahead > last_page:
                            ahead = last_page
                        _prefetch_l1(
                            mPages.iterator.toint()
                            + (cutlass.Int64(page_row) + cutlass.Int64(ahead)) * cutlass.Int64(4)
                        )
            cute.arch.mbarrier_wait(bars[K_FREE] + slot, phase ^ cutlass.Int32(1))
            bar = bars[K_LOADED] + slot
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar, 8192 + 1024)
            for page in cutlass.range_constexpr(4):
                physical = cute.arch.shuffle_sync(
                    loaded_pages,
                    lookup_tile * cutlass.Int32(4) + cutlass.Int32(page),
                )
                # The copy atom elects its issuer; every lane must enter.
                cute.copy(
                    k_atom,
                    k_src[(None, 0, 0, physical)],
                    k_dst[(None, page, slot)],
                    tma_bar_ptr=bar,
                    cache_policy=cache_policy,
                )
                with cute.arch.elect_one():
                    if cutlass.const_expr(self.sm103_tuning):
                        # SM103: the page's scales take the page's K policy
                        # (streamed pages do not displace the score surface).
                        bulk_copy_g2s_hint(
                            raw_base + slot * 1024 + page * 256,
                            mScale.iterator.toint()
                            + cutlass.Int64(physical) * cutlass.Int64(scale_stride),
                            256,
                            shared_address(bar),
                            cache_policy,
                        )
                    else:
                        bulk_copy_g2s(
                            raw_base + slot * 1024 + page * 256,
                            mScale.iterator.toint()
                            + cutlass.Int64(physical) * cutlass.Int64(scale_stride),
                            256,
                            shared_address(bar),
                        )
            slot, phase = self._ring_next(slot, phase, self.k_stages)

    @cute.jit
    def _warm_tasks(self, mTasks, num_tasks, lane):
        """Kernel entry, grid row 0 (warp 11, idle until the first K tile
        lands): load a window of the task table, one task per thread -- the 32
        consecutive tasks around ``bx * num_tasks // grid_x`` (clamped to the
        table; every task when it holds at most 32) -- so the roles' first
        task-row reads, issued only once the work range lands, find the line
        in this SM's L1 instead of starting a memory round trip after the
        range's own. The planned ranges balance tiles, so over tasks of
        similar lengths the range's first task lies in the window; launches
        of fewer tasks than CTAs (several CTAs per task) always cover it.
        Plan-owned data only. Returns the thread's task page row and KV length
        (both 0 for a thread without a task), the window's task count and the
        window position of the guessed task (see :meth:`_warm_pages`)."""
        bidx, part, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        page_row = cutlass.Int32(0)
        seq_k = cutlass.Int32(0)
        count = cutlass.Int32(0)
        near = cutlass.Int32(0)
        if part == cutlass.Int32(0):
            guess = cutlass.Int32(bidx) * num_tasks // cutlass.Int32(gdim)
            lo = guess - cutlass.Int32(16)
            if lo > num_tasks - cutlass.Int32(32):
                lo = num_tasks - cutlass.Int32(32)
            if lo < cutlass.Int32(0):
                lo = cutlass.Int32(0)
            count = num_tasks - lo
            if count > cutlass.Int32(32):
                count = cutlass.Int32(32)
            if count < cutlass.Int32(0):
                count = cutlass.Int32(0)
            near = guess - lo
            if lane < count:
                row = (lo + lane) * cutlass.Int32(TASK_WORDS)
                page_row = mTasks[row + TASK_PAGE_ROW]
                seq_k = mTasks[row + TASK_SEQ_K]
        return page_row, seq_k, count, near

    @cute.jit
    def _warm_pages(self, page_row, seq_k, count, near, mPages, lane):
        """The page-ID lines of the guessed task of :meth:`_warm_tasks` and
        its successor (window positions ``near`` and ``near + 1``), sent to L2:
        one warp-wide prefetch per task, thread ``l`` taking the line of the
        task's page ``32 * l`` (clamped to its last page), so a range that
        starts anywhere in the first 1024 pages of a request finds its first
        page IDs in flight."""
        end = near + cutlass.Int32(2)
        if end > count:
            end = count
        for i in cutlass.range(near, end, unroll=1):
            row = cute.arch.shuffle_sync(page_row, i)
            length = cute.arch.shuffle_sync(seq_k, i)
            if length > cutlass.Int32(0):
                last = row + (length - cutlass.Int32(1)) // cutlass.Int32(128)
                element = row + lane * cutlass.Int32(32)
                if element > last:
                    element = last
                _prefetch_l2(
                    mPages.iterator.toint() + cutlass.Int64(element) * cutlass.Int64(4)
                )

    @cute.jit
    def _prefetch_meta(self, task, mTasks, mPages, lane):
        """L1 prefetches for the segments after ``task``'s (called when one
        follows): the task words of ``task + 2`` when the table holds that row,
        and the line of page IDs ``task + 1``'s first tiles look up (its row
        was sent to L1 one segment earlier)."""
        table_words = cute.size(mTasks)
        if lane == cutlass.Int32(0):
            ahead = (task + cutlass.Int32(2)) * cutlass.Int32(TASK_WORDS)
            if ahead + cutlass.Int32(TASK_WORDS) <= table_words:
                _prefetch_l1(mTasks.iterator.toint() + cutlass.Int64(ahead) * cutlass.Int64(4))
        if lane < cutlass.Int32(2):
            page_row = mTasks[(task + cutlass.Int32(1)) * cutlass.Int32(TASK_WORDS) + TASK_PAGE_ROW]
            first = page_row + lane * cutlass.Int32(32)
            if first < cute.size(mPages):
                _prefetch_l1(mPages.iterator.toint() + cutlass.Int64(first) * cutlass.Int64(4))

    @cute.jit
    def _produce_k(
        self,
        w_begin,
        w_end,
        first_task,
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
    ):
        cache_policy = _streaming_cache_policy()
        if cutlass.const_expr(self.normal_k_policy):
            cache_policy = _normal_cache_policy()
        # Loop-carried segment values exist with their type before any dynamic
        # while below (the DSL tracer requires it on every branch).
        task = cutlass.Int32(0)
        task_base = cutlass.Int32(0)
        end = cutlass.Int32(0)
        w = w_begin
        task = first_task
        while w < w_end:
            task_base, end = self._chunk_segment(mTasks, task, w_end)
            if cutlass.const_expr(self.meta_prefetch):
                if end < w_end:
                    self._prefetch_meta(task, mTasks, mPages, lane)
            self._produce_k_segment(
                w,
                end,
                w_begin,
                w_end,
                task,
                task_base,
                cache_policy,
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
            w = end
            task += cutlass.Int32(1)

    @cute.jit
    def _transpose_scales(self, count, raw_base, ksf_base, bars, lane):
        # SW128 on pairs of 64-byte rows differs from SW64 by swapping
        # adjacent rows 8..15 of each 16-row group. The block's four-center
        # maximum is invariant, but scales must follow the operand rows.
        source_row = lane ^ ((lane >> cutlass.Int32(3)) & cutlass.Int32(1))
        # Ring position advanced incrementally (no division per tile).
        slot = cutlass.Int32(0)
        phase = cutlass.Int32(0)
        for index in cutlass.range(count, unroll=1):
            self._bar_wait(bars[K_LOADED] + slot, phase)
            if cutlass.const_expr(self.scale_inplace):
                # In place (ksf_base == raw_base): every lane reads its eight
                # words of the slot before any lane overwrites the slot.
                words = cute.make_rmem_tensor((8,), cutlass.Uint32)
                for step in cutlass.range_constexpr(2):
                    for page in cutlass.range_constexpr(4):
                        offset = source_row * cutlass.Int32(8) + cutlass.Int32(step * 4)
                        if cutlass.const_expr(self.scale_split):
                            offset = source_row * cutlass.Int32(4) + cutlass.Int32(
                                step * 128
                            )
                        words[4 * step + page] = ld_shared_u32(
                            raw_base + slot * 1024 + page * 256 + offset
                        )
                _warp_sync()
                for step in cutlass.range_constexpr(2):
                    st_shared_v4_u32(
                        ksf_base + slot * 1024 + step * 512 + lane * 16,
                        words[4 * step],
                        words[4 * step + 1],
                        words[4 * step + 2],
                        words[4 * step + 3],
                    )
            else:
                for step in cutlass.range_constexpr(2):
                    words = cute.make_rmem_tensor((4,), cutlass.Uint32)
                    for page in cutlass.range_constexpr(4):
                        offset = source_row * cutlass.Int32(8) + cutlass.Int32(step * 4)
                        if cutlass.const_expr(self.scale_split):
                            offset = source_row * cutlass.Int32(4) + cutlass.Int32(
                                step * 128
                            )
                        words[page] = ld_shared_u32(
                            raw_base + slot * 1024 + page * 256 + offset
                        )
                    st_shared_v4_u32(
                        ksf_base + slot * 1024 + step * 512 + lane * 16,
                        words[0],
                        words[1],
                        words[2],
                        words[3],
                    )
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.mbarrier_arrive(bars[K_READY] + slot)
            slot, phase = self._ring_next(slot, phase, self.k_stages)

    # ------------------------------------------------------------------
    # MMA issue
    # ------------------------------------------------------------------

    @cute.jit
    def _mma_segment(
        self, w, end, w_begin, segment, k_base, q_base, ksf_base, qsf_base, tbase, bars
    ):
        """Single-panel segment: one job per tile, scale buffer keyed by the
        accumulator stage."""
        qslot = segment % cutlass.Int32(2)
        qphase = (segment // cutlass.Int32(2)) & cutlass.Int32(1)
        cute.arch.mbarrier_wait(bars[Q_FULL] + qslot, qphase)
        tcgen05_fence_after()
        for step in cutlass.range_constexpr(2):
            utccp_32x128b_warpx4(
                tbase + self.sfb_col + qslot * 8 + step * 4,
                smem_desc(
                    qsf_base + qslot * self.qsf_slot_bytes + step * 512, SWIZZLE_NONE, 128
                ),
            )
        for work in cutlass.range(w, end, unroll=1):
            index = work - w_begin
            kslot = index % cutlass.Int32(self.k_stages)
            kphase = (index // cutlass.Int32(self.k_stages)) & cutlass.Int32(1)
            acc = index % cutlass.Int32(self.acc_stages)
            phase = (index // cutlass.Int32(self.acc_stages)) & cutlass.Int32(1)
            cute.arch.mbarrier_wait(bars[ACC_FREE] + acc, phase ^ cutlass.Int32(1))
            cute.arch.mbarrier_wait(bars[K_READY] + kslot, kphase)
            tcgen05_fence_after()
            for step in cutlass.range_constexpr(2):
                utccp_32x128b_warpx4(
                    tbase + self.sfa_col + acc * 8 + step * 4,
                    smem_desc(
                        ksf_base + kslot * 1024 + step * 512, SWIZZLE_NONE, 128
                    ),
                )
            for step in cutlass.range_constexpr(2):
                mma_mxf4nvf4(
                    tbase + acc * self.acc_cols,
                    smem_desc(k_base + kslot * 8192 + step * 32, SWIZZLE_64B, 512),
                    smem_desc(
                        q_base + qslot * self.q_slot_bytes + step * 32,
                        SWIZZLE_64B,
                        512,
                    ),
                    tbase + self.sfa_col + acc * 8 + step * 4,
                    tbase + self.sfb_col + qslot * 8 + step * 4,
                    cutlass.Int32(step),
                    idesc=mxf4nvf4_idesc(self.acc_cols),
                )
            umma_commit(shared_address(bars[ACC_FULL] + index % cutlass.Int32(self.full_slots)))
            umma_commit(shared_address(bars[K_FREE] + kslot))
        umma_commit(shared_address(bars[Q_FREE] + qslot))

    @cute.jit
    def _stage_panel_scales(self, qslot, panel, qsf_base, tbase):
        """Both K steps of one panel's Q scales into its SFB columns."""
        for step in cutlass.range_constexpr(2):
            utccp_32x128b_warpx4(
                tbase + self.sfb_col + (qslot * self.panels + panel) * 8 + step * 4,
                smem_desc(
                    qsf_base + qslot * self.qsf_slot_bytes + panel * 1024 + step * 512,
                    SWIZZLE_NONE,
                    128,
                ),
            )

    @cute.jit
    def _mma_panel(
        self,
        panel: cutlass.Constexpr[int],
        wait: cutlass.Constexpr[bool],
        job,
        kslot,
        sfa,
        qslot,
        k_base,
        q_base,
        tbase,
        bars,
    ):
        """Both K steps of one (tile, panel) job into accumulator stage
        ``job % acc_stages``; ``wait`` acquires the stage first."""
        acc = job % cutlass.Int32(self.acc_stages)
        if cutlass.const_expr(wait):
            aphase = (job // cutlass.Int32(self.acc_stages)) & cutlass.Int32(1)
            cute.arch.mbarrier_wait(bars[ACC_FREE] + acc, aphase ^ cutlass.Int32(1))
            tcgen05_fence_after()
        for step in cutlass.range_constexpr(2):
            mma_mxf4nvf4(
                tbase + acc * self.acc_cols,
                smem_desc(k_base + kslot * 8192 + step * 32, SWIZZLE_64B, 512),
                smem_desc(
                    q_base + qslot * self.q_slot_bytes + panel * self.panel_bytes + step * 32,
                    SWIZZLE_64B,
                    512,
                ),
                tbase + self.sfa_col + sfa * 8 + step * 4,
                tbase + self.sfb_col + (qslot * self.panels + panel) * 8 + step * 4,
                cutlass.Int32(step),
                idesc=mxf4nvf4_idesc(self.acc_cols),
            )
        umma_commit(shared_address(bars[ACC_FULL] + job % cutlass.Int32(self.full_slots)))
        return job + cutlass.Int32(1)

    @cute.jit
    def _mma_tiles(
        self,
        full: cutlass.Constexpr[bool],
        w,
        end,
        w_begin,
        job,
        n_live,
        qslot,
        k_base,
        q_base,
        ksf_base,
        tbase,
        bars,
    ):
        """The tiles of one multi-panel segment. ``full`` issues every panel
        without predicates; otherwise panels at or beyond ``n_live`` are
        skipped. Panel 0 is always present."""
        for work in cutlass.range(w, end, unroll=1):
            index = work - w_begin
            kslot = index % cutlass.Int32(self.k_stages)
            kphase = (index // cutlass.Int32(self.k_stages)) & cutlass.Int32(1)
            # K scales live in the buffer of the tile count; the stage of
            # the tile's first job was released after every MMA of the
            # buffer's previous tile completed.
            sfa = index % cutlass.Int32(self.acc_stages)
            acc = job % cutlass.Int32(self.acc_stages)
            aphase = (job // cutlass.Int32(self.acc_stages)) & cutlass.Int32(1)
            cute.arch.mbarrier_wait(bars[ACC_FREE] + acc, aphase ^ cutlass.Int32(1))
            cute.arch.mbarrier_wait(bars[K_READY] + kslot, kphase)
            tcgen05_fence_after()
            for step in cutlass.range_constexpr(2):
                utccp_32x128b_warpx4(
                    tbase + self.sfa_col + sfa * 8 + step * 4,
                    smem_desc(
                        ksf_base + kslot * 1024 + step * 512, SWIZZLE_NONE, 128
                    ),
                )
            for panel in cutlass.range_constexpr(self.panels):
                if cutlass.const_expr(full or panel == 0):
                    job = self._mma_panel(
                        panel, panel > 0, job, kslot, sfa, qslot, k_base, q_base, tbase, bars
                    )
                else:
                    if cutlass.Int32(panel) < n_live:
                        job = self._mma_panel(
                            panel, True, job, kslot, sfa, qslot, k_base, q_base, tbase, bars
                        )
            umma_commit(shared_address(bars[K_FREE] + kslot))
        return job

    @cute.jit
    def _mma_panels_segment(
        self,
        w,
        end,
        w_begin,
        segment,
        job,
        task,
        mTasks,
        k_base,
        q_base,
        ksf_base,
        qsf_base,
        tbase,
        bars,
    ):
        """Multi-panel segment: the present panels' Q scales, then the tiles."""
        row = task * cutlass.Int32(TASK_WORDS)
        q_count, n_live = self._live_queries(mTasks, row)
        qslot = segment % cutlass.Int32(2)
        qphase = (segment // cutlass.Int32(2)) & cutlass.Int32(1)
        cute.arch.mbarrier_wait(bars[Q_FULL] + qslot, qphase)
        tcgen05_fence_after()
        for panel in cutlass.range_constexpr(self.panels):
            if cutlass.const_expr(panel == 0):
                self._stage_panel_scales(qslot, panel, qsf_base, tbase)
            else:
                if cutlass.Int32(panel) < n_live:
                    self._stage_panel_scales(qslot, panel, qsf_base, tbase)
        if n_live == cutlass.Int32(self.panels):
            job = self._mma_tiles(
                True, w, end, w_begin, job, n_live, qslot, k_base, q_base, ksf_base, tbase, bars
            )
        else:
            job = self._mma_tiles(
                False, w, end, w_begin, job, n_live, qslot, k_base, q_base, ksf_base, tbase, bars
            )
        umma_commit(shared_address(bars[Q_FREE] + qslot))
        return job

    @cute.jit
    def _mma(
        self,
        w_begin,
        w_end,
        first_task,
        mTasks,
        k_base,
        q_base,
        ksf_base,
        qsf_base,
        tbase,
        bars,
    ):
        # Loop-carried segment values exist with their type before any dynamic
        # while below (the DSL tracer requires it on every branch).
        task = cutlass.Int32(0)
        task_base = cutlass.Int32(0)
        end = cutlass.Int32(0)
        if cutlass.const_expr(self.panels == 1):
            task = first_task
            w = w_begin
            segment = cutlass.Int32(0)
            while w < w_end:
                task_base, end = self._chunk_segment(mTasks, task, w_end)
                self._mma_segment(
                    w, end, w_begin, segment, k_base, q_base, ksf_base, qsf_base, tbase, bars
                )
                w = end
                task += cutlass.Int32(1)
                segment += cutlass.Int32(1)
        else:
            job = cutlass.Int32(0)
            task = first_task
            w = w_begin
            segment = cutlass.Int32(0)
            while w < w_end:
                task_base, end = self._chunk_segment(mTasks, task, w_end)
                job = self._mma_panels_segment(
                    w,
                    end,
                    w_begin,
                    segment,
                    job,
                    task,
                    mTasks,
                    k_base,
                    q_base,
                    ksf_base,
                    qsf_base,
                    tbase,
                    bars,
                )
                w = end
                task += cutlass.Int32(1)
                segment += cutlass.Int32(1)

    @cute.jit
    def _bar_wait(self, bar, phase):
        """mbarrier wait; the SM103 four-panel family polls with ``try_wait``
        and no suspend hint (its handoffs are latency critical)."""
        if cutlass.const_expr(self.panels == 4 and self.sm103_tuning):
            _spin_wait(bar, phase)
        else:
            cute.arch.mbarrier_wait(bar, phase)

    @cute.jit
    def _ring_next(self, slot, phase, size: cutlass.Constexpr[int]):
        """The ring position after ``slot`` (and its pass parity)."""
        slot = slot + cutlass.Int32(1)
        if slot == cutlass.Int32(size):
            slot = cutlass.Int32(0)
            phase = phase ^ cutlass.Int32(1)
        return slot, phase

    @cute.jit
    def _lean_job(
        self,
        wait: cutlass.Constexpr[bool],
        acc,
        aphase,
        fslot,
        a_lo,
        b_lo,
        sfa_t,
        sfb_t,
        tbase,
        full_addr,
        bars,
    ):
        """Both K steps of one job into stage ``acc`` (acquired first when
        ``wait``), committed to ACC_FULL slot ``fslot``; returns the next job's
        ring positions."""
        # Operands first: after the stage wait only the fence, the MMAs and
        # the commit remain on the path to ACC_FULL.
        d_tmem = tbase + acc * cutlass.Int32(self.acc_cols)
        hi64 = _desc_hi(SWIZZLE_64B, 512)
        a_desc = [_desc_from_lo(a_lo + cutlass.Int32(2 * step), hi64) for step in range(2)]
        b_desc = [_desc_from_lo(b_lo + cutlass.Int32(2 * step), hi64) for step in range(2)]
        commit_addr = full_addr + fslot * cutlass.Int32(8)
        if cutlass.const_expr(wait):
            self._bar_wait(bars[ACC_FREE] + acc, aphase ^ cutlass.Int32(1))
            tcgen05_fence_after()
        # The whole warp runs the issue loop (warp-uniform operands); one
        # elected thread issues the MMAs and the commit.
        with cute.arch.elect_one():
            for step in cutlass.range_constexpr(2):
                mma_mxf4nvf4(
                    d_tmem,
                    a_desc[step],
                    b_desc[step],
                    sfa_t + cutlass.Int32(4 * step),
                    sfb_t + cutlass.Int32(4 * step),
                    cutlass.Int32(step),
                    idesc=mxf4nvf4_idesc(self.acc_cols),
                )
            umma_commit(commit_addr)
        acc, aphase = self._ring_next(acc, aphase, self.acc_stages)
        fslot = fslot + cutlass.Int32(1)
        if fslot == cutlass.Int32(self.full_slots):
            fslot = cutlass.Int32(0)
        return acc, aphase, fslot

    @cute.jit
    def _lean_tiles(
        self,
        full: cutlass.Constexpr[bool],
        count,
        n_live,
        kslot,
        kphase,
        sfa,
        acc,
        aphase,
        fslot,
        b_lo,
        sfb_t,
        k_lo0,
        ksf_lo0,
        tbase,
        full_addr,
        kfree_addr,
        bars,
    ):
        """``count`` tiles of one segment from the CTA-wide ring positions (K
        stage and parity, K scale buffer, accumulator stage and parity,
        ACC_FULL slot); ``b_lo`` / ``sfb_t`` are the present panels' Q
        descriptor words and scale columns. Panel 0 is always present.

        A tile's K scales are copied one tile early, before its first job
        waits for a stage: with ``acc_stages + 1`` scale buffers, the buffer's
        previous tile is at least ``acc_stages`` jobs behind the last issued
        job, whose stage wait already saw it drained (so every MMA reading
        the buffer completed)."""
        if count > cutlass.Int32(0):
            self._lean_sfa(kslot, kphase, sfa, ksf_lo0, tbase, bars)
        for i in cutlass.range(count, unroll=1):
            sfa_t = tbase + cutlass.Int32(self.sfa_col) + sfa * cutlass.Int32(8)
            a_lo = k_lo0 + kslot * cutlass.Int32(512)
            for panel in cutlass.range_constexpr(self.panels):
                if cutlass.const_expr(full or panel == 0):
                    acc, aphase, fslot = self._lean_job(
                        True, acc, aphase, fslot, a_lo, b_lo[panel], sfa_t, sfb_t[panel],
                        tbase, full_addr, bars,
                    )
                else:
                    if cutlass.Int32(panel) < n_live:
                        acc, aphase, fslot = self._lean_job(
                            True, acc, aphase, fslot, a_lo, b_lo[panel], sfa_t, sfb_t[panel],
                            tbase, full_addr, bars,
                        )
            with cute.arch.elect_one():
                umma_commit(kfree_addr + kslot * cutlass.Int32(8))
            kslot, kphase = self._ring_next(kslot, kphase, self.k_stages)
            sfa = sfa + cutlass.Int32(1)
            if sfa == cutlass.Int32(self.sfa_bufs):
                sfa = cutlass.Int32(0)
            if i + cutlass.Int32(1) < count:
                self._lean_sfa(kslot, kphase, sfa, ksf_lo0, tbase, bars)
        return kslot, kphase, sfa, acc, aphase, fslot

    @cute.jit
    def _lean_sfa(self, kslot, kphase, sfa, ksf_lo0, tbase, bars):
        """Copies the K scales of K stage ``kslot`` (once the stage is ready)
        into scale buffer ``sfa``."""
        hi_sf = _desc_hi(SWIZZLE_NONE, 128)
        sfa_t = tbase + cutlass.Int32(self.sfa_col) + sfa * cutlass.Int32(8)
        sf_lo = ksf_lo0 + kslot * cutlass.Int32(64)
        self._bar_wait(bars[K_READY] + kslot, kphase)
        tcgen05_fence_after()
        with cute.arch.elect_one():
            for step in cutlass.range_constexpr(2):
                utccp_32x128b_warpx4(
                    sfa_t + cutlass.Int32(4 * step),
                    _desc_from_lo(sf_lo + cutlass.Int32(32 * step), hi_sf),
                )

    @cute.jit
    def _lean_segment(
        self,
        count,
        segment,
        task,
        mTasks,
        kslot,
        kphase,
        sfa,
        acc,
        aphase,
        fslot,
        k_lo0,
        ksf_lo0,
        q_base,
        qsf_base,
        tbase,
        full_addr,
        kfree_addr,
        bars,
    ):
        """One segment of ``count`` tiles: the present panels' Q scales, then
        the tiles (branch-free when every panel is present)."""
        qslot = segment % cutlass.Int32(2)
        qphase = (segment // cutlass.Int32(2)) & cutlass.Int32(1)
        n_live = cutlass.Int32(1)
        if cutlass.const_expr(self.panels > 1):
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
        b_lo = [
            q_lo + cutlass.Int32((panel * self.panel_bytes) >> 4)
            for panel in range(self.panels)
        ]
        sfb0 = tbase + cutlass.Int32(self.sfb_col) + qslot * cutlass.Int32(8 * self.panels)
        sfb_t = [sfb0 + cutlass.Int32(8 * panel) for panel in range(self.panels)]
        if cutlass.const_expr(self.panels > 1):
            if n_live == cutlass.Int32(self.panels):
                kslot, kphase, sfa, acc, aphase, fslot = self._lean_tiles(
                    True, count, n_live, kslot, kphase, sfa, acc, aphase, fslot, b_lo, sfb_t,
                    k_lo0, ksf_lo0, tbase, full_addr, kfree_addr, bars,
                )
            else:
                kslot, kphase, sfa, acc, aphase, fslot = self._lean_tiles(
                    False, count, n_live, kslot, kphase, sfa, acc, aphase, fslot, b_lo, sfb_t,
                    k_lo0, ksf_lo0, tbase, full_addr, kfree_addr, bars,
                )
        else:
            kslot, kphase, sfa, acc, aphase, fslot = self._lean_tiles(
                self.panels == 1, count, n_live, kslot, kphase, sfa, acc, aphase, fslot, b_lo,
                sfb_t, k_lo0, ksf_lo0, tbase, full_addr, kfree_addr, bars,
            )
        with cute.arch.elect_one():
            umma_commit(shared_address(bars[Q_FREE] + qslot))
        return kslot, kphase, sfa, acc, aphase, fslot

    @cute.jit
    def _mma_lean(
        self,
        w_begin,
        w_end,
        first_task,
        mTasks,
        k_base,
        q_base,
        ksf_base,
        qsf_base,
        tbase,
        bars,
    ):
        """The MMA issue loop with CTA-wide ring positions carried across
        segments (the same barrier sequence as ``_mma``)."""
        task = cutlass.Int32(0)
        task_base = cutlass.Int32(0)
        end = cutlass.Int32(0)
        k_lo0 = k_base >> cutlass.Int32(4)
        ksf_lo0 = ksf_base >> cutlass.Int32(4)
        full_addr = shared_address(bars[ACC_FULL])
        kfree_addr = shared_address(bars[K_FREE])
        kslot = cutlass.Int32(0)
        kphase = cutlass.Int32(0)
        sfa = cutlass.Int32(0)
        acc = cutlass.Int32(0)
        aphase = cutlass.Int32(0)
        fslot = cutlass.Int32(0)
        segment = cutlass.Int32(0)
        w = w_begin
        task = first_task
        while w < w_end:
            task_base, end = self._chunk_segment(mTasks, task, w_end)
            kslot, kphase, sfa, acc, aphase, fslot = self._lean_segment(
                end - w, segment, task, mTasks, kslot, kphase, sfa, acc, aphase, fslot,
                k_lo0, ksf_lo0, q_base, qsf_base, tbase, full_addr, kfree_addr, bars,
            )
            w = end
            task += cutlass.Int32(1)
            segment += cutlass.Int32(1)

    # ------------------------------------------------------------------
    # Score epilogue
    # ------------------------------------------------------------------

    @cute.jit
    def _q4_scores(
        self,
        score_start,
        q_end,
        q_begin,
        seq_q,
        seq_k,
        tile,
        scale,
        headmax,
        row_m,
        mScore,
        score_stride,
    ):
        """Score epilogue of one (tile, panel) job from head maxima already in
        registers: the center maximum by two butterfly reduce-scatters, then one
        score (or the forced-block / invisible sentinel) per output query and
        block, as the base class's boundary epilogue with ``headmax_given``.
        The task words arrive in registers (loaded once per segment)."""
        center_rank = row_m % cutlass.Int32(self.block_size)
        padded_queries = ((self.q_per_drain + 3) // 4) * 4
        n_outputs = padded_queries // 4
        scores8 = cute.make_rmem_tensor((padded_queries,), self.acc_dtype)
        for query in cutlass.range_constexpr(padded_queries):
            if cutlass.const_expr(query < self.q_per_drain):
                scores8[query] = headmax[(0, query)]
            else:
                scores8[query] = -cutlass.Float32.inf
        scores4 = cute.make_rmem_tensor((padded_queries // 2,), self.acc_dtype)
        for i in cutlass.range_constexpr(padded_queries // 2):
            keep = scores8[2 * i]
            send = scores8[2 * i + 1]
            if (center_rank & cutlass.Int32(1)) != cutlass.Int32(0):
                keep = scores8[2 * i + 1]
                send = scores8[2 * i]
            other = cute.arch.shuffle_sync_bfly(send, 1, mask=cutlass.Uint32(0xFFFFFFFF))
            scores4[i] = cute.arch.fmax(keep, other)
        scores2 = cute.make_rmem_tensor((n_outputs,), self.acc_dtype)
        for i in cutlass.range_constexpr(n_outputs):
            keep = scores4[2 * i]
            send = scores4[2 * i + 1]
            if (center_rank & cutlass.Int32(2)) != cutlass.Int32(0):
                keep = scores4[2 * i + 1]
                send = scores4[2 * i]
            other = cute.arch.shuffle_sync_bfly(send, 2, mask=cutlass.Uint32(0xFFFFFFFF))
            scores2[i] = cute.arch.fmax(keep, other)
        block_id = tile * cutlass.Int32(self.blocks_per_n) + row_m // cutlass.Int32(
            self.block_size
        )
        score_base = cutlass.Int64(score_start + q_begin + center_rank) * cutlass.Int64(
            score_stride
        ) + cutlass.Int64(block_id)
        score_step = cutlass.Int64(4) * cutlass.Int64(score_stride)
        for output_idx in cutlass.range_constexpr(n_outputs):
            query_in_panel = center_rank + cutlass.Int32(4 * output_idx)
            q_local = q_begin + query_in_panel
            visible = seq_k - seq_q + q_local + cutlass.Int32(1)
            if visible < cutlass.Int32(0):
                visible = cutlass.Int32(0)
            if visible > seq_k:
                visible = seq_k
            row_visible_k = cute.ceil_div(visible, self.logical_block_size) * cutlass.Int32(
                self.block_size
            )
            if query_in_panel < cutlass.Int32(self.q_per_drain) and q_local < q_end:
                if block_id < score_stride:
                    selected_score = cutlass.Float32(self.neg_inf)
                    if block_id * cutlass.Int32(self.block_size) < row_visible_k:
                        score = scores2[output_idx] * scale
                        selected_score = score
                        if cutlass.const_expr(self.finite_fp16_scores):
                            selected_score = cute.arch.fmin(
                                cute.arch.fmax(score, cutlass.Float32(-65504.0)),
                                cutlass.Float32(65504.0),
                            )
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
                    mScore[score_base + cutlass.Int64(output_idx) * score_step] = (
                        selected_score.to(self.score_dtype)
                    )

    @cute.jit
    def _q4_out_ctx(
        self,
        output_idx: cutlass.Constexpr[int],
        score_start,
        q_end,
        q_begin,
        seq_q,
        seq_k,
        tile,
        row_m,
        score_stride,
    ):
        """Score slot of one output of an eight-query panel job (queries
        ``center_rank + 4 * output_idx``), independent of the TMEM values:
        ``(index, store, use_score)``; a stored slot that does not use the
        score holds the sentinel (invisible or forced block)."""
        center_rank = row_m % cutlass.Int32(self.block_size)
        block_id = tile * cutlass.Int32(self.blocks_per_n) + row_m // cutlass.Int32(
            self.block_size
        )
        q_local = q_begin + center_rank + cutlass.Int32(4 * output_idx)
        visible = seq_k - seq_q + q_local + cutlass.Int32(1)
        if visible < cutlass.Int32(0):
            visible = cutlass.Int32(0)
        if visible > seq_k:
            visible = seq_k
        row_visible_k = cute.ceil_div(visible, self.logical_block_size) * cutlass.Int32(
            self.block_size
        )
        store = cutlass.Boolean(False)
        if q_local < q_end:
            if block_id < score_stride:
                store = cutlass.Boolean(True)
        use_score = cutlass.Boolean(False)
        if block_id * cutlass.Int32(self.block_size) < row_visible_k:
            use_score = cutlass.Boolean(True)
            if cutlass.const_expr(self.init_blocks > 0):
                if block_id < cutlass.Int32(self.init_blocks):
                    use_score = cutlass.Boolean(False)
            if cutlass.const_expr(self.local_window_centers > 0):
                if (
                    block_id * cutlass.Int32(self.block_size)
                    + cutlass.Int32(self.local_window_centers)
                    >= row_visible_k
                ):
                    use_score = cutlass.Boolean(False)
        index = cutlass.Int64(score_start + q_local) * cutlass.Int64(
            score_stride
        ) + cutlass.Int64(block_id)
        return index, store, use_score

    @cute.jit
    def _q4_center_max4(self, v0, v1, v2, v3, row_m):
        """Four queries' head maxima of this lane's center -> the four-center
        maximum of query ``center_rank`` (the base epilogue's two butterfly
        reduce-scatter levels, same pairs and operand order)."""
        center_rank = row_m % cutlass.Int32(self.block_size)
        keep0 = v0
        send0 = v1
        keep1 = v2
        send1 = v3
        if (center_rank & cutlass.Int32(1)) != cutlass.Int32(0):
            keep0 = v1
            send0 = v0
            keep1 = v3
            send1 = v2
        other0 = cute.arch.shuffle_sync_bfly(send0, 1, mask=cutlass.Uint32(0xFFFFFFFF))
        other1 = cute.arch.shuffle_sync_bfly(send1, 1, mask=cutlass.Uint32(0xFFFFFFFF))
        pair0 = cute.arch.fmax(keep0, other0)
        pair1 = cute.arch.fmax(keep1, other1)
        keep = pair0
        send = pair1
        if (center_rank & cutlass.Int32(2)) != cutlass.Int32(0):
            keep = pair1
            send = pair0
        other = cute.arch.shuffle_sync_bfly(send, 2, mask=cutlass.Uint32(0xFFFFFFFF))
        return cute.arch.fmax(keep, other)

    @cute.jit
    def _q4_center_max4_flat(self, v0, v1, v2, v3, row_m):
        """:meth:`_q4_center_max4` with a single shuffle level: every lane
        sends each partner of its four-center group (xor 1, 2, 3) that
        partner's query directly, so the maximum waits for one shuffle
        latency instead of two. Same shuffle count, same operands and
        association, ``max(max(own, xor1), max(xor2, xor3))``: bitwise the
        same result."""
        center_rank = row_m % cutlass.Int32(self.block_size)
        # b[p] = v[p ^ center_rank]: lane ``r`` sends ``b[p]`` to lane ``r ^ p``.
        a0 = v0
        a1 = v1
        a2 = v2
        a3 = v3
        if (center_rank & cutlass.Int32(1)) != cutlass.Int32(0):
            a0 = v1
            a1 = v0
            a2 = v3
            a3 = v2
        b0 = a0
        b1 = a1
        b2 = a2
        b3 = a3
        if (center_rank & cutlass.Int32(2)) != cutlass.Int32(0):
            b0 = a2
            b1 = a3
            b2 = a0
            b3 = a1
        r1 = cute.arch.shuffle_sync_bfly(b1, 1, mask=cutlass.Uint32(0xFFFFFFFF))
        r2 = cute.arch.shuffle_sync_bfly(b2, 2, mask=cutlass.Uint32(0xFFFFFFFF))
        r3 = cute.arch.shuffle_sync_bfly(b3, 3, mask=cutlass.Uint32(0xFFFFFFFF))
        return cute.arch.fmax(cute.arch.fmax(b0, r1), cute.arch.fmax(r2, r3))

    @cute.jit
    def _q4_store(self, maximum, scale, index, store, use_score, mScore):
        if store:
            selected_score = cutlass.Float32(self.neg_inf)
            if use_score:
                score = maximum * scale
                selected_score = score
                if cutlass.const_expr(self.finite_fp16_scores):
                    selected_score = cute.arch.fmin(
                        cute.arch.fmax(score, cutlass.Float32(-65504.0)),
                        cutlass.Float32(65504.0),
                    )
            mScore[index] = selected_score.to(self.score_dtype)

    @cute.jit
    def _drain_job8(
        self,
        full_slot,
        acc,
        phase,
        tile,
        words,
        q_begin,
        scale,
        mScore,
        score_stride,
        tbase,
        bars,
        row_m,
        p_flag,
        p0,
        p1,
        p2,
        p3,
        p_index,
        p_store,
        p_use,
    ):
        """One eight-query panel job on SM103, software pipelined: the queries
        0-3 batch is in flight while the previous job's second output is
        stored, the queries 4-7 batch while this job's first output is stored;
        the second output is returned pending (stored by the group's next job
        or the drain's end). The stage is released after both batches."""
        score_start, q_end, unused_q_begin, seq_q, seq_k = words
        cute.arch.mbarrier_wait(bars[ACC_FULL] + full_slot, phase)
        tcgen05_fence_after()
        address = tbase + ((row_m // 32 * 32) << 16) + acc * self.acc_cols
        first = _issue_head_max_sm103_x4_tied(
            address,
            address + cutlass.Int32(16),
            address + cutlass.Int32(32),
            address + cutlass.Int32(48),
            p0,
            p1,
            p2,
            p3,
        )
        p0, p1, p2, p3 = first[4], first[5], first[6], first[7]
        # The group's pending output (``p_store`` is False before its first
        # job), in straight-line code: no branch splits it from this job's
        # first TMEM batch, so it fills the load latency.
        self._q4_store(
            self._q4_center_max4(p0, p1, p2, p3, row_m),
            scale,
            p_index,
            p_store,
            p_use,
            mScore,
        )
        index0, store0, use0 = self._q4_out_ctx(
            0, score_start, q_end, q_begin, seq_q, seq_k, tile, row_m, score_stride
        )
        index1, store1, use1 = self._q4_out_ctx(
            1, score_start, q_end, q_begin, seq_q, seq_k, tile, row_m, score_stride
        )
        h0, h1, h2, h3 = _wait_head_max_x4(first[0], first[1], first[2], first[3])
        second = _issue_head_max_sm103_x4_tied(
            address + cutlass.Int32(64),
            address + cutlass.Int32(80),
            address + cutlass.Int32(96),
            address + cutlass.Int32(112),
            h0,
            h1,
            h2,
            h3,
        )
        h0, h1, h2, h3 = second[4], second[5], second[6], second[7]
        self._q4_store(
            self._q4_center_max4(h0, h1, h2, h3, row_m), scale, index0, store0, use0, mScore
        )
        g0, g1, g2, g3 = _wait_head_max_x4(second[0], second[1], second[2], second[3])
        tcgen05_fence_before()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(bars[ACC_FREE] + acc)
        return cutlass.Boolean(True), g0, g1, g2, g3, index1, store1, use1

    @cute.jit
    def _interior_tiles(self, q_first, seq_q, seq_k, score_stride):
        """End (exclusive) of the tiles whose every block is visible to query
        ``q_first`` (the least visible query of its task: visibility grows
        with the query), precedes its forced local window and lies below the
        score stride. On such a tile, past the forced initial blocks, every
        present output of the task stores ``score * scale``."""
        visible = seq_k - seq_q + q_first + cutlass.Int32(1)
        if visible < cutlass.Int32(0):
            visible = cutlass.Int32(0)
        if visible > seq_k:
            visible = seq_k
        limit = cute.ceil_div(visible, self.logical_block_size)
        if cutlass.const_expr(self.local_window_centers > 0):
            limit = limit - cutlass.Int32(self.local_window_centers // self.block_size)
        if limit > score_stride:
            limit = score_stride
        if limit < cutlass.Int32(0):
            limit = cutlass.Int32(0)
        return limit // cutlass.Int32(self.blocks_per_n)

    @cute.jit
    def _is_interior(self, tile, interior_end):
        """Whether ``tile`` takes the interior epilogue: below ``interior_end``
        and past the tiles holding forced initial blocks."""
        interior = tile < interior_end
        if cutlass.const_expr(self.init_blocks > 0):
            first = (self.init_blocks + self.blocks_per_n - 1) // self.blocks_per_n
            if tile < cutlass.Int32(first):
                interior = cutlass.Boolean(False)
        return interior

    @cute.jit
    def _q4_store_score(self, maximum, scale, index, mScore):
        """The score of an interior output (stored, never the sentinel)."""
        score = maximum * scale
        if cutlass.const_expr(self.finite_fp16_scores):
            score = cute.arch.fmin(
                cute.arch.fmax(score, cutlass.Float32(-65504.0)),
                cutlass.Float32(65504.0),
            )
        mScore[index] = score.to(self.score_dtype)

    @cute.jit
    def _drain_job8_interior(
        self,
        full_slot,
        acc,
        phase,
        index0,
        index_step,
        scale,
        mScore,
        lane_tmem,
        bars,
        row_m,
        p0,
        p1,
        p2,
        p3,
        p_index,
        p_store,
        p_use,
    ):
        """:meth:`_drain_job8` on an interior tile of a task whose every query
        is present: the same pipeline (previous pending output stored under
        the first TMEM batch, this job's first output under the second, the
        second returned pending), with both outputs' slots ``index0`` and
        ``index0 + index_step`` and no visibility or sentinel predicates (on
        such a tile they select the score for every output)."""
        cute.arch.mbarrier_wait(bars[ACC_FULL] + full_slot, phase)
        tcgen05_fence_after()
        address = lane_tmem + acc * self.acc_cols
        first = _issue_head_max_sm103_x4_tied(
            address,
            address + cutlass.Int32(16),
            address + cutlass.Int32(32),
            address + cutlass.Int32(48),
            p0,
            p1,
            p2,
            p3,
        )
        p0, p1, p2, p3 = first[4], first[5], first[6], first[7]
        self._q4_store(
            self._q4_center_max4(p0, p1, p2, p3, row_m),
            scale,
            p_index,
            p_store,
            p_use,
            mScore,
        )
        h0, h1, h2, h3 = _wait_head_max_x4(first[0], first[1], first[2], first[3])
        second = _issue_head_max_sm103_x4_tied(
            address + cutlass.Int32(64),
            address + cutlass.Int32(80),
            address + cutlass.Int32(96),
            address + cutlass.Int32(112),
            h0,
            h1,
            h2,
            h3,
        )
        h0, h1, h2, h3 = second[4], second[5], second[6], second[7]
        self._q4_store_score(self._q4_center_max4(h0, h1, h2, h3, row_m), scale, index0, mScore)
        g0, g1, g2, g3 = _wait_head_max_x4(second[0], second[1], second[2], second[3])
        tcgen05_fence_before()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(bars[ACC_FREE] + acc)
        return (
            cutlass.Boolean(True),
            g0,
            g1,
            g2,
            g3,
            index0 + index_step,
            cutlass.Boolean(True),
            cutlass.Boolean(True),
        )

    @cute.jit
    def _drain_job8_wide(
        self,
        full_slot,
        acc,
        phase,
        tile,
        words,
        q_begin,
        scale,
        mScore,
        score_stride,
        tbase,
        bars,
        row_m,
        p_flag,
        p0,
        p1,
        p2,
        p3,
        p_index,
        p_store,
        p_use,
    ):
        """:meth:`_drain_job8` with one TMEM round trip (``wide_drain``): the
        eight head maxima in one batch, the stage released right after it,
        then both outputs stored. Nothing is left pending: the pending values
        pass through unchanged (``p_flag`` stays False)."""
        score_start, q_end, unused_q_begin, seq_q, seq_k = words
        address = cute.arch.make_warp_uniform(
            tbase + ((row_m // 32 * 32) << 16) + acc * self.acc_cols
        )
        self._bar_wait(bars[ACC_FULL] + full_slot, phase)
        tcgen05_fence_after()
        h = _load_head_max_sm103_x8(address)
        tcgen05_fence_before()
        # Every thread of the group arrives (ACC_FREE counts 128): no elect
        # between the TMEM wait and the release, and the maxima pass through
        # the arrive so the epilogue cannot delay it.
        h = _release_tied8(shared_address(bars[ACC_FREE] + acc), *h)
        index0, store0, use0 = self._q4_out_ctx(
            0, score_start, q_end, q_begin, seq_q, seq_k, tile, row_m, score_stride
        )
        index1, store1, use1 = self._q4_out_ctx(
            1, score_start, q_end, q_begin, seq_q, seq_k, tile, row_m, score_stride
        )
        self._q4_store(
            self._q4_center_max4_flat(h[0], h[1], h[2], h[3], row_m), scale, index0, store0, use0, mScore
        )
        self._q4_store(
            self._q4_center_max4_flat(h[4], h[5], h[6], h[7], row_m), scale, index1, store1, use1, mScore
        )
        return p_flag, p0, p1, p2, p3, p_index, p_store, p_use

    @cute.jit
    def _drain_job8_interior_wide(
        self,
        full_slot,
        acc,
        phase,
        index0,
        index_step,
        scale,
        mScore,
        lane_tmem,
        bars,
        row_m,
        p_flag,
        p0,
        p1,
        p2,
        p3,
        p_index,
        p_store,
        p_use,
    ):
        """:meth:`_drain_job8_interior` with one TMEM round trip (see
        :meth:`_drain_job8_wide`)."""
        # The stage's TMEM address as a warp-uniform value ahead of the wait:
        # after it, one uniform register feeds all eight loads.
        address = cute.arch.make_warp_uniform(lane_tmem + acc * self.acc_cols)
        self._bar_wait(bars[ACC_FULL] + full_slot, phase)
        tcgen05_fence_after()
        h = _load_head_max_sm103_x8(address)
        tcgen05_fence_before()
        # Every thread of the group arrives (ACC_FREE counts 128): no elect
        # between the TMEM wait and the release, and the maxima pass through
        # the arrive so the epilogue cannot delay it.
        h = _release_tied8(shared_address(bars[ACC_FREE] + acc), *h)
        self._q4_store_score(
            self._q4_center_max4_flat(h[0], h[1], h[2], h[3], row_m), scale, index0, mScore
        )
        self._q4_store_score(
            self._q4_center_max4_flat(h[4], h[5], h[6], h[7], row_m), scale, index0 + index_step, mScore
        )
        return p_flag, p0, p1, p2, p3, p_index, p_store, p_use

    @cute.jit
    def _drain_pair_interior_wide(
        self,
        fslot0,
        acc0,
        phase0,
        fslot1,
        acc1,
        phase1,
        index0,
        panel_step,
        index_step,
        scale,
        mScore,
        lane_tmem,
        bars,
        row_m,
    ):
        """This group's two jobs of an interior four-panel tile: the first job
        as :meth:`_drain_job8_interior_wide`, then the second job's first
        four-query batch is issued before the first job's outputs are reduced
        and stored, so that work fills the batch's TMEM round trip (only 64
        load registers in flight); the second batch follows, one wait covers
        both, and the stage is released before its outputs are stored."""
        address0 = cute.arch.make_warp_uniform(lane_tmem + acc0 * self.acc_cols)
        address1 = cute.arch.make_warp_uniform(lane_tmem + acc1 * self.acc_cols)
        self._bar_wait(bars[ACC_FULL] + fslot0, phase0)
        tcgen05_fence_after()
        h = _load_head_max_sm103_x8(address0)
        tcgen05_fence_before()
        h = _release_tied8(shared_address(bars[ACC_FREE] + acc0), *h)
        self._bar_wait(bars[ACC_FULL] + fslot1, phase1)
        tcgen05_fence_after()
        first = _issue_head_max_sm103_x4_tied8(
            address1, h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]
        )
        self._q4_store_score(
            self._q4_center_max4_flat(first[4], first[5], first[6], first[7], row_m),
            scale,
            index0,
            mScore,
        )
        self._q4_store_score(
            self._q4_center_max4_flat(first[8], first[9], first[10], first[11], row_m),
            scale,
            index0 + index_step,
            mScore,
        )
        second = _issue_head_max_sm103_x4(
            address1 + cutlass.Int32(64),
            address1 + cutlass.Int32(80),
            address1 + cutlass.Int32(96),
            address1 + cutlass.Int32(112),
        )
        g = _wait_head_max_x8(
            first[0], first[1], first[2], first[3], second[0], second[1], second[2], second[3]
        )
        tcgen05_fence_before()
        g = _release_tied8(shared_address(bars[ACC_FREE] + acc1), *g)
        index1 = index0 + panel_step
        self._q4_store_score(
            self._q4_center_max4_flat(g[0], g[1], g[2], g[3], row_m), scale, index1, mScore
        )
        self._q4_store_score(
            self._q4_center_max4_flat(g[4], g[5], g[6], g[7], row_m),
            scale,
            index1 + index_step,
            mScore,
        )

    @cute.jit
    def _drain_pair_interior_defer(
        self,
        fslot0,
        acc0,
        phase0,
        fslot1,
        acc1,
        phase1,
        index0,
        panel_step,
        index_step,
        scale,
        mScore,
        lane_tmem,
        bars,
        row_m,
        pend,
        q0,
        q1,
        q2,
        q3,
        q4,
        q5,
        q6,
        q7,
        pend_index,
    ):
        """:meth:`_drain_pair_interior_wide` with the second job's epilogue
        deferred to the group's next pair, where it runs right after that
        pair's first release (under the wait for its second job). The center
        ranks of the deferred reduce-scatter are made to depend on the first
        job's TMEM maxima (an always-false compare), so ptxas cannot schedule
        it ahead of that job's TMEM loads; the second job's release then
        directly follows its TMEM wait. Returns this pair's second job as the
        next pending outputs (same operands and association: bitwise the
        same scores)."""
        address0 = cute.arch.make_warp_uniform(lane_tmem + acc0 * self.acc_cols)
        address1 = cute.arch.make_warp_uniform(lane_tmem + acc1 * self.acc_cols)
        self._bar_wait(bars[ACC_FULL] + fslot0, phase0)
        tcgen05_fence_after()
        h = _load_head_max_sm103_x8(address0)
        tcgen05_fence_before()
        h = _release_tied8(shared_address(bars[ACC_FREE] + acc0), *h)
        # No float exceeds scale * scale * inf (+inf, or NaN when the product
        # underflows; NaN compares false): ``dep`` is 0, but only known once
        # this job's maxima arrived.
        dep = cutlass.Int32(0)
        if h[0] > scale * scale * cutlass.Float32(float("inf")):
            dep = cutlass.Int32(1)
        rank_m = row_m + dep
        m0 = self._q4_center_max4_flat(q0, q1, q2, q3, rank_m)
        m1 = self._q4_center_max4_flat(q4, q5, q6, q7, rank_m)
        if pend:
            self._q4_store_score(m0, scale, pend_index, mScore)
            self._q4_store_score(m1, scale, pend_index + index_step, mScore)
        self._bar_wait(bars[ACC_FULL] + fslot1, phase1)
        tcgen05_fence_after()
        first = _issue_head_max_sm103_x4_tied8(
            address1, h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]
        )
        self._q4_store_score(
            self._q4_center_max4_flat(first[4], first[5], first[6], first[7], row_m),
            scale,
            index0,
            mScore,
        )
        self._q4_store_score(
            self._q4_center_max4_flat(first[8], first[9], first[10], first[11], row_m),
            scale,
            index0 + index_step,
            mScore,
        )
        second = _issue_head_max_sm103_x4(
            address1 + cutlass.Int32(64),
            address1 + cutlass.Int32(80),
            address1 + cutlass.Int32(96),
            address1 + cutlass.Int32(112),
        )
        g = _wait_head_max_x8(
            first[0], first[1], first[2], first[3], second[0], second[1], second[2], second[3]
        )
        tcgen05_fence_before()
        g = _release_tied8(shared_address(bars[ACC_FREE] + acc1), *g)
        return (
            cutlass.Boolean(True),
            g[0],
            g[1],
            g[2],
            g[3],
            g[4],
            g[5],
            g[6],
            g[7],
            index0 + panel_step,
        )

    @cute.jit
    def _flush_pending8(self, pend, q0, q1, q2, q3, q4, q5, q6, q7, pend_index, index_step, scale,
                        mScore, row_m):
        """Stores the deferred outputs of :meth:`_drain_pair_interior_defer`.
        ``pend`` is uniform over the group, so a boundary tile with nothing
        pending (every tile of a chunk without interior tiles, the first
        tile of a chunk) skips the reduce-scatter; the shuffles stay
        warp-converged inside the uniform branch."""
        if pend:
            m0 = self._q4_center_max4_flat(q0, q1, q2, q3, row_m)
            m1 = self._q4_center_max4_flat(q4, q5, q6, q7, row_m)
            self._q4_store_score(m0, scale, pend_index, mScore)
            self._q4_store_score(m1, scale, pend_index + index_step, mScore)

    def _job8(self, full_slot, acc, phase, tile, words, q_begin, scale, mScore, score_stride, tbase,
              bars, row_m, p_flag, p0, p1, p2, p3, p_index, p_store, p_use):
        # Trace-time choice of the eight-query job drain.
        if cutlass.const_expr(self.wide_drain):
            return self._drain_job8_wide(
                full_slot, acc, phase, tile, words, q_begin, scale, mScore, score_stride, tbase,
                bars, row_m, p_flag, p0, p1, p2, p3, p_index, p_store, p_use,
            )
        return self._drain_job8(
            full_slot, acc, phase, tile, words, q_begin, scale, mScore, score_stride, tbase,
            bars, row_m, p_flag, p0, p1, p2, p3, p_index, p_store, p_use,
        )

    def _job8_interior(self, full_slot, acc, phase, index0, index_step, scale, mScore, lane_tmem,
                       bars, row_m, p_flag, p0, p1, p2, p3, p_index, p_store, p_use):
        # Trace-time choice of the interior-tile job drain.
        if cutlass.const_expr(self.wide_drain):
            return self._drain_job8_interior_wide(
                full_slot, acc, phase, index0, index_step, scale, mScore, lane_tmem, bars, row_m,
                p_flag, p0, p1, p2, p3, p_index, p_store, p_use,
            )
        return self._drain_job8_interior(
            full_slot, acc, phase, index0, index_step, scale, mScore, lane_tmem, bars, row_m,
            p0, p1, p2, p3, p_index, p_store, p_use,
        )

    @cute.jit
    def _drain_segment(
        self,
        group: cutlass.Constexpr[int],
        w,
        end,
        w_begin,
        task,
        task_base,
        mTasks,
        mScore,
        score_stride,
        scale,
        tbase,
        bars,
        row_m,
    ):
        """Single-panel segment: this group drains the tiles of its parity."""
        row = task * cutlass.Int32(TASK_WORDS)
        # The task's words are segment invariants: read once, not per job.
        score_start = mTasks[row + TASK_SCORE_START]
        q_end = mTasks[row + TASK_Q_END]
        q_begin = mTasks[row + TASK_Q_BEGIN]
        seq_q = mTasks[row + TASK_SEQ_Q]
        seq_k = mTasks[row + TASK_SEQ_K]
        offset = (
            cutlass.Int32(group) - ((w - w_begin) % cutlass.Int32(2)) + 2
        ) % cutlass.Int32(2)
        for work in cutlass.range(w + offset, end, 2, unroll=1):
            index = work - w_begin
            acc = index % cutlass.Int32(self.acc_stages)
            phase = (index // cutlass.Int32(self.full_slots)) & cutlass.Int32(1)
            cute.arch.mbarrier_wait(
                bars[ACC_FULL] + index % cutlass.Int32(self.full_slots), phase
            )
            tcgen05_fence_after()
            address = tbase + ((row_m // 32 * 32) << 16) + acc * self.acc_cols
            headmax = cute.make_rmem_tensor((1, self.q_per_drain), cutlass.Float32)
            if cutlass.const_expr(self.headmax_batch == 4):
                for base in cutlass.range_constexpr(0, self.q_per_drain, 4):
                    maxima = _load_head_max_sm103_x4(
                        address + cutlass.Int32(base * 16),
                        address + cutlass.Int32(base * 16 + 16),
                        address + cutlass.Int32(base * 16 + 32),
                        address + cutlass.Int32(base * 16 + 48),
                    )
                    for i in cutlass.range_constexpr(4):
                        headmax[(0, base + i)] = maxima[i]
            else:
                for query in cutlass.range_constexpr(self.q_per_drain):
                    query_address = address + cutlass.Int32(query * 16)
                    if cutlass.const_expr(self.tmem_headmax):
                        maximum = _load_head_max_sm103(query_address)
                    else:
                        values = tmem_load_32x32b_x16(query_address)
                        maximum = values[0]
                        for head in cutlass.range_constexpr(1, 16):
                            maximum = cute.arch.fmax(maximum, values[head])
                    headmax[(0, query)] = maximum
            tcgen05_fence_before()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(bars[ACC_FREE] + acc)
            self._q4_scores(
                score_start,
                q_end,
                q_begin,
                seq_q,
                seq_k,
                work - task_base,
                scale,
                headmax,
                row_m,
                mScore,
                score_stride,
            )

    @cute.jit
    def _drain_panel(
        self,
        group: cutlass.Constexpr[int],
        panel: cutlass.Constexpr[int],
        job,
        q_count,
        words,
        tile,
        mScore,
        score_stride,
        scale,
        tbase,
        bars,
        row_m,
    ):
        """One (tile, panel) job: drained by the group of its parity. Queries
        beyond the task's count read no TMEM and reduce as -inf; the epilogue
        stores only rows below the request's end."""
        if (job & cutlass.Int32(1)) == cutlass.Int32(group):
            acc = job % cutlass.Int32(self.acc_stages)
            aphase = (job // cutlass.Int32(self.full_slots)) & cutlass.Int32(1)
            cute.arch.mbarrier_wait(bars[ACC_FULL] + job % cutlass.Int32(self.full_slots), aphase)
            tcgen05_fence_after()
            address = tbase + ((row_m // 32 * 32) << 16) + acc * self.acc_cols
            present = q_count - cutlass.Int32(8 * panel)
            headmax = cute.make_rmem_tensor((1, self.q_per_drain), cutlass.Float32)
            for query in cutlass.range_constexpr(self.q_per_drain):
                maximum = cutlass.Float32(-cutlass.Float32.inf)
                if cutlass.Int32(query) < present:
                    query_address = address + cutlass.Int32(query * 16)
                    values = tmem_load_32x32b_x16(query_address)
                    maximum = values[0]
                    for head in cutlass.range_constexpr(1, 16):
                        maximum = cute.arch.fmax(maximum, values[head])
                headmax[(0, query)] = maximum
            tcgen05_fence_before()
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive(bars[ACC_FREE] + acc)
            score_start, q_end, q_begin, seq_q, seq_k = words
            self._q4_scores(
                score_start,
                q_end,
                q_begin + cutlass.Int32(8 * panel),
                seq_q,
                seq_k,
                tile,
                scale,
                headmax,
                row_m,
                mScore,
                score_stride,
            )
        return job + cutlass.Int32(1)

    @cute.jit
    def _drain_panels_segment(
        self,
        group: cutlass.Constexpr[int],
        w,
        end,
        w_begin,
        job,
        task,
        task_base,
        mTasks,
        mScore,
        score_stride,
        scale,
        tbase,
        bars,
        row_m,
    ):
        """Multi-panel segment: jobs run panel-inner per tile, as issued."""
        row = task * cutlass.Int32(TASK_WORDS)
        q_count, n_live = self._live_queries(mTasks, row)
        # The task's words are segment invariants: read once, not per job.
        words = (
            mTasks[row + TASK_SCORE_START],
            mTasks[row + TASK_Q_END],
            mTasks[row + TASK_Q_BEGIN],
            mTasks[row + TASK_SEQ_Q],
            mTasks[row + TASK_SEQ_K],
        )
        for work in cutlass.range(w, end, unroll=1):
            tile = work - task_base
            for panel in cutlass.range_constexpr(self.panels):
                if cutlass.const_expr(panel == 0):
                    job = self._drain_panel(
                        group, panel, job, q_count, words, tile, mScore,
                        score_stride, scale, tbase, bars, row_m,
                    )
                else:
                    if cutlass.Int32(panel) < n_live:
                        job = self._drain_panel(
                            group, panel, job, q_count, words, tile, mScore,
                            score_stride, scale, tbase, bars, row_m,
                        )
        return job

    @cute.jit
    def _group_ring_next(self, fslot, fphase, acc):
        """This group's ring positions two jobs on (the groups take alternate
        jobs): ACC_FULL slot and its pass parity, accumulator stage."""
        fslot = fslot + cutlass.Int32(2)
        if fslot >= cutlass.Int32(self.full_slots):
            fslot = fslot - cutlass.Int32(self.full_slots)
            fphase = fphase ^ cutlass.Int32(1)
        acc = acc + cutlass.Int32(2)
        if acc >= cutlass.Int32(self.acc_stages):
            acc = acc - cutlass.Int32(self.acc_stages)
        return fslot, fphase, acc

    @cute.jit
    def _drain8_segment(
        self,
        group,
        w,
        end,
        w_begin,
        job,
        task,
        task_base,
        mTasks,
        mScore,
        score_stride,
        scale,
        tbase,
        bars,
        row_m,
        fslot,
        fphase,
        acc,
        p_flag,
        p0,
        p1,
        p2,
        p3,
        p_index,
        p_store,
        p_use,
    ):
        """Pipelined SM103 drain of one segment of an eight-query-panel family:
        jobs as issued (one per tile, or panel-inner per tile), this group's by
        parity; the pending output travels from job to job. ``fslot`` /
        ``fphase`` / ``acc`` are the ring positions of this group's next job
        (CTA-wide job ``j`` uses ACC_FULL slot ``j % full_slots`` with parity
        ``(j // full_slots) & 1`` and stage ``j % acc_stages``), advanced
        incrementally instead of divided per job."""
        row = task * cutlass.Int32(TASK_WORDS)
        # The task's words are segment invariants: read once, not per job.
        words = (
            mTasks[row + TASK_SCORE_START],
            mTasks[row + TASK_Q_END],
            mTasks[row + TASK_Q_BEGIN],
            mTasks[row + TASK_SEQ_Q],
            mTasks[row + TASK_SEQ_K],
        )
        q_begin = words[2]
        if cutlass.const_expr(self.panels == 1):
            offset = (
                cutlass.Int32(group) - ((w - w_begin) % cutlass.Int32(2)) + 2
            ) % cutlass.Int32(2)
            # Interior tiles of a task with all eight queries present take the
            # predicate-free store (see the multi-panel loop below).
            q_count, n_live = self._live_queries(mTasks, row)
            interior_end = cutlass.Int32(0)
            if q_count == cutlass.Int32(self.task_queries):
                interior_end = self._interior_tiles(q_begin, words[3], words[4], score_stride)
            lane_tmem = tbase + ((row_m // 32 * 32) << 16)
            out_base = cutlass.Int64(
                words[0] + q_begin + row_m % cutlass.Int32(self.block_size)
            ) * cutlass.Int64(score_stride) + cutlass.Int64(row_m // cutlass.Int32(self.block_size))
            out_step = cutlass.Int64(4) * cutlass.Int64(score_stride)
            for work in cutlass.range(w + offset, end, 2, unroll=1):
                tile = work - task_base
                if self._is_interior(tile, interior_end):
                    p_flag, p0, p1, p2, p3, p_index, p_store, p_use = self._job8_interior(
                        fslot,
                        acc,
                        fphase,
                        out_base + cutlass.Int64(tile * cutlass.Int32(self.blocks_per_n)),
                        out_step,
                        scale,
                        mScore,
                        lane_tmem,
                        bars,
                        row_m,
                        p_flag,
                        p0,
                        p1,
                        p2,
                        p3,
                        p_index,
                        p_store,
                        p_use,
                    )
                else:
                    p_flag, p0, p1, p2, p3, p_index, p_store, p_use = self._job8(
                        fslot,
                        acc,
                        fphase,
                        tile,
                        words,
                        q_begin,
                        scale,
                        mScore,
                        score_stride,
                        tbase,
                        bars,
                        row_m,
                        p_flag,
                        p0,
                        p1,
                        p2,
                        p3,
                        p_index,
                        p_store,
                        p_use,
                    )
                fslot, fphase, acc = self._group_ring_next(fslot, fphase, acc)
        else:
            q_count, n_live = self._live_queries(mTasks, row)
            if n_live == cutlass.Int32(self.panels):
                job, fslot, fphase, acc, p_flag, p0, p1, p2, p3, p_index, p_store, p_use = (
                    self._drain8_full(
                        group, w, end, job, task_base, words, q_begin, q_count, scale, mScore,
                        score_stride, tbase, bars, row_m, fslot, fphase, acc, p_flag, p0, p1, p2,
                        p3, p_index, p_store, p_use,
                    )
                )
            else:
                job, fslot, fphase, acc, p_flag, p0, p1, p2, p3, p_index, p_store, p_use = (
                    self._drain8_partial(
                        group, w, end, job, task_base, words, q_begin, n_live, scale, mScore,
                        score_stride, tbase, bars, row_m, fslot, fphase, acc, p_flag, p0, p1, p2,
                        p3, p_index, p_store, p_use,
                    )
                )
        return job, fslot, fphase, acc, p_flag, p0, p1, p2, p3, p_index, p_store, p_use

    @cute.jit
    def _drain8_full(
        self,
        group,
        w,
        end,
        job,
        task_base,
        words,
        q_begin,
        q_count,
        scale,
        mScore,
        score_stride,
        tbase,
        bars,
        row_m,
        fslot,
        fphase,
        acc,
        p_flag,
        p0,
        p1,
        p2,
        p3,
        p_index,
        p_store,
        p_use,
    ):
        """A segment of a multi-panel task with every panel present. Its own
        function, so the per-segment values its loop reads are defined at
        the top of a scope rather than inside the caller's dynamic present-
        panel branch (CuTe DSL 4.5.2), while the trace still evaluates them
        inside that branch."""
        # Every panel present: a tile holds an even number of jobs, so
        # this group drains the same panels of every tile (no parity
        # test per job).
        first_panel = (cutlass.Int32(group) + job) & cutlass.Int32(1)
        q_first = q_begin + cutlass.Int32(8) * first_panel
        # Interior tiles (every query of the task present): the slots
        # follow from the tile, and the predicates select the score.
        interior_end = cutlass.Int32(0)
        if q_count == cutlass.Int32(self.task_queries):
            interior_end = self._interior_tiles(q_begin, words[3], words[4], score_stride)
        lane_tmem = tbase + ((row_m // 32 * 32) << 16)
        out_base = cutlass.Int64(
            words[0] + q_first + row_m % cutlass.Int32(self.block_size)
        ) * cutlass.Int64(score_stride) + cutlass.Int64(
            row_m // cutlass.Int32(self.block_size)
        )
        out_step = cutlass.Int64(4) * cutlass.Int64(score_stride)
        panel_step = cutlass.Int64(16) * cutlass.Int64(score_stride)
        # Pair drain: the deferred outputs of the previous interior pair's
        # second job (stored under the next pair's first TMEM round trip, or
        # flushed before a boundary tile and at the end of the segment).
        pend = cutlass.Boolean(False)
        d0 = cutlass.Float32(0.0)
        d1 = cutlass.Float32(0.0)
        d2 = cutlass.Float32(0.0)
        d3 = cutlass.Float32(0.0)
        d4 = cutlass.Float32(0.0)
        d5 = cutlass.Float32(0.0)
        d6 = cutlass.Float32(0.0)
        d7 = cutlass.Float32(0.0)
        d_index = cutlass.Int64(0)
        for work in cutlass.range(w, end, unroll=1):
            tile = work - task_base
            interior = self._is_interior(tile, interior_end)
            tile_index = out_base + cutlass.Int64(tile * cutlass.Int32(self.blocks_per_n))
            if cutlass.const_expr(self.pair_drain):
                # The group's two jobs of the tile; interior tiles overlap
                # each job's TMEM loads with the previous job's stores.
                fslot1, fphase1, acc1 = self._group_ring_next(fslot, fphase, acc)
                if interior:
                    pend, d0, d1, d2, d3, d4, d5, d6, d7, d_index = (
                        self._drain_pair_interior_defer(
                            fslot,
                            acc,
                            fphase,
                            fslot1,
                            acc1,
                            fphase1,
                            tile_index,
                            panel_step,
                            out_step,
                            scale,
                            mScore,
                            lane_tmem,
                            bars,
                            row_m,
                            pend,
                            d0,
                            d1,
                            d2,
                            d3,
                            d4,
                            d5,
                            d6,
                            d7,
                            d_index,
                        )
                    )
                else:
                    self._flush_pending8(
                        pend, d0, d1, d2, d3, d4, d5, d6, d7, d_index, out_step, scale, mScore,
                        row_m,
                    )
                    pend = cutlass.Boolean(False)
                    d0 = cutlass.Float32(0.0)
                    d1 = cutlass.Float32(0.0)
                    d2 = cutlass.Float32(0.0)
                    d3 = cutlass.Float32(0.0)
                    d4 = cutlass.Float32(0.0)
                    d5 = cutlass.Float32(0.0)
                    d6 = cutlass.Float32(0.0)
                    d7 = cutlass.Float32(0.0)
                    d_index = cutlass.Int64(0)
                    self._drain_job8_wide(
                        fslot, acc, fphase, tile, words, q_first, scale, mScore, score_stride,
                        tbase, bars, row_m, p_flag, p0, p1, p2, p3, p_index, p_store, p_use,
                    )
                    self._drain_job8_wide(
                        fslot1, acc1, fphase1, tile, words, q_first + cutlass.Int32(16), scale,
                        mScore, score_stride, tbase, bars, row_m, p_flag, p0, p1, p2, p3,
                        p_index, p_store, p_use,
                    )
                fslot, fphase, acc = self._group_ring_next(fslot1, fphase1, acc1)
            for k in cutlass.range_constexpr(0 if self.pair_drain else self.panels // 2):
                if interior:
                    p_flag, p0, p1, p2, p3, p_index, p_store, p_use = (
                        self._job8_interior(
                            fslot,
                            acc,
                            fphase,
                            tile_index + cutlass.Int64(k) * panel_step,
                            out_step,
                            scale,
                            mScore,
                            lane_tmem,
                            bars,
                            row_m,
                            p_flag,
                            p0,
                            p1,
                            p2,
                            p3,
                            p_index,
                            p_store,
                            p_use,
                        )
                    )
                else:
                    p_flag, p0, p1, p2, p3, p_index, p_store, p_use = self._job8(
                        fslot,
                        acc,
                        fphase,
                        tile,
                        words,
                        q_first + cutlass.Int32(16 * k),
                        scale,
                        mScore,
                        score_stride,
                        tbase,
                        bars,
                        row_m,
                        p_flag,
                        p0,
                        p1,
                        p2,
                        p3,
                        p_index,
                        p_store,
                        p_use,
                    )
                fslot, fphase, acc = self._group_ring_next(fslot, fphase, acc)
        if cutlass.const_expr(self.pair_drain):
            self._flush_pending8(
                pend, d0, d1, d2, d3, d4, d5, d6, d7, d_index, out_step, scale, mScore, row_m
            )
        job = job + (end - w) * cutlass.Int32(self.panels)
        return job, fslot, fphase, acc, p_flag, p0, p1, p2, p3, p_index, p_store, p_use

    @cute.jit
    def _drain8_partial(
        self,
        group,
        w,
        end,
        job,
        task_base,
        words,
        q_begin,
        n_live,
        scale,
        mScore,
        score_stride,
        tbase,
        bars,
        row_m,
        fslot,
        fphase,
        acc,
        p_flag,
        p0,
        p1,
        p2,
        p3,
        p_index,
        p_store,
        p_use,
    ):
        """A segment of a multi-panel task with absent panels: the jobs as
        issued (panel-inner per tile, present panels only), this group's by
        parity."""
        for work in cutlass.range(w, end, unroll=1):
            tile = work - task_base
            for panel in cutlass.range_constexpr(self.panels):
                if cutlass.const_expr(panel == 0):
                    if (job & cutlass.Int32(1)) == cutlass.Int32(group):
                        p_flag, p0, p1, p2, p3, p_index, p_store, p_use = self._job8(
                            fslot,
                            acc,
                            fphase,
                            tile,
                            words,
                            q_begin,
                            scale,
                            mScore,
                            score_stride,
                            tbase,
                            bars,
                            row_m,
                            p_flag,
                            p0,
                            p1,
                            p2,
                            p3,
                            p_index,
                            p_store,
                            p_use,
                        )
                        fslot, fphase, acc = self._group_ring_next(fslot, fphase, acc)
                    job = job + cutlass.Int32(1)
                else:
                    if cutlass.Int32(panel) < n_live:
                        if (job & cutlass.Int32(1)) == cutlass.Int32(group):
                            p_flag, p0, p1, p2, p3, p_index, p_store, p_use = self._job8(
                                fslot,
                                acc,
                                fphase,
                                tile,
                                words,
                                q_begin + cutlass.Int32(8 * panel),
                                scale,
                                mScore,
                                score_stride,
                                tbase,
                                bars,
                                row_m,
                                p_flag,
                                p0,
                                p1,
                                p2,
                                p3,
                                p_index,
                                p_store,
                                p_use,
                            )
                            fslot, fphase, acc = self._group_ring_next(fslot, fphase, acc)
                        job = job + cutlass.Int32(1)
        return job, fslot, fphase, acc, p_flag, p0, p1, p2, p3, p_index, p_store, p_use

    @cute.jit
    def _drain8(
        self,
        group,
        w_begin,
        w_end,
        first_task,
        mTasks,
        mScore,
        score_stride,
        scale,
        tbase,
        bars,
        row_m,
        mQ=None,
        q_base=None,
        qsf_base=None,
    ):
        """The eight-query-panel drain (SM103): every role's segment sequence,
        the pending output carried across segments and stored at the end.
        With ``q_assist`` the drain warps also quantize the segments
        :meth:`_q_owner` gives them, right before draining them."""
        # Loop-carried values exist with their type before any dynamic while
        # below (the DSL tracer requires it on every branch).
        task = cutlass.Int32(0)
        task_base = cutlass.Int32(0)
        end = cutlass.Int32(0)
        job = cutlass.Int32(0)
        segment = cutlass.Int32(0)
        prev_tiles = cutlass.Int32(0)
        # Ring positions of this group's first job (CTA-wide job ``group``).
        fslot = cutlass.Int32(group)
        fphase = cutlass.Int32(0)
        acc = cutlass.Int32(group)
        p_flag = cutlass.Boolean(False)
        p0 = cutlass.Float32(0.0)
        p1 = cutlass.Float32(0.0)
        p2 = cutlass.Float32(0.0)
        p3 = cutlass.Float32(0.0)
        p_index = cutlass.Int64(0)
        p_store = cutlass.Boolean(False)
        p_use = cutlass.Boolean(False)
        task = first_task
        w = w_begin
        while w < w_end:
            task_base, end = self._chunk_segment(mTasks, task, w_end)
            if cutlass.const_expr(self.q_assist):
                if self._q_owner(segment, prev_tiles) == cutlass.Int32(1):
                    self._assist_q(
                        group * cutlass.Int32(4) + row_m // cutlass.Int32(32),
                        task,
                        segment,
                        mTasks,
                        mQ,
                        q_base,
                        qsf_base,
                        bars,
                        row_m % cutlass.Int32(32),
                    )
            (
                job, fslot, fphase, acc, p_flag, p0, p1, p2, p3, p_index, p_store, p_use
            ) = self._drain8_segment(
                group,
                w,
                end,
                w_begin,
                job,
                task,
                task_base,
                mTasks,
                mScore,
                score_stride,
                scale,
                tbase,
                bars,
                row_m,
                fslot,
                fphase,
                acc,
                p_flag,
                p0,
                p1,
                p2,
                p3,
                p_index,
                p_store,
                p_use,
            )
            prev_tiles = end - w
            w = end
            task += cutlass.Int32(1)
            segment += cutlass.Int32(1)
        if p_flag:
            self._q4_store(
                self._q4_center_max4(p0, p1, p2, p3, row_m),
                scale,
                p_index,
                p_store,
                p_use,
                mScore,
            )

    @cute.jit
    def _drain(
        self,
        group: cutlass.Constexpr[int],
        w_begin,
        w_end,
        first_task,
        mTasks,
        mScore,
        score_stride,
        scale,
        tbase,
        bars,
        row_m,
    ):
        # Loop-carried segment values exist with their type before any dynamic
        # while below (the DSL tracer requires it on every branch).
        task = cutlass.Int32(0)
        task_base = cutlass.Int32(0)
        end = cutlass.Int32(0)
        if cutlass.const_expr(self.panels == 1):
            task = first_task
            w = w_begin
            while w < w_end:
                task_base, end = self._chunk_segment(mTasks, task, w_end)
                self._drain_segment(
                    group,
                    w,
                    end,
                    w_begin,
                    task,
                    task_base,
                    mTasks,
                    mScore,
                    score_stride,
                    scale,
                    tbase,
                    bars,
                    row_m,
                )
                w = end
                task += cutlass.Int32(1)
        else:
            job = cutlass.Int32(0)
            task = first_task
            w = w_begin
            while w < w_end:
                task_base, end = self._chunk_segment(mTasks, task, w_end)
                job = self._drain_panels_segment(
                    group,
                    w,
                    end,
                    w_begin,
                    job,
                    task,
                    task_base,
                    mTasks,
                    mScore,
                    score_stride,
                    scale,
                    tbase,
                    bars,
                    row_m,
                )
                w = end
                task += cutlass.Int32(1)

    # ------------------------------------------------------------------
    # Kernel
    # ------------------------------------------------------------------

    @cute.kernel
    def kernel(
        self, k_atom: cute.CopyAtom, mQ: cute.Tensor, mK: cute.Tensor,
        mScale: cute.Tensor, mPages: cute.Tensor, mScore: cute.Tensor,
        mTasks: cute.Tensor, mPersist: cute.Tensor, num_tasks: cutlass.Int32,
        score_stride: cutlass.Int32, scale: cutlass.Float32, scale_stride: cutlass.Int32,
    ):
        if cutlass.const_expr(self.co_resident):
            # Grid rows above 0 whose piece of the range is empty exit here.
            if self._cta_has_work(mPersist, mTasks, num_tasks):
                self._kernel_body(k_atom, mQ, mK, mScale, mPages, mScore, mTasks,
                                  mPersist, num_tasks, score_stride, scale, scale_stride)
        else:
            self._kernel_body(k_atom, mQ, mK, mScale, mPages, mScore, mTasks,
                              mPersist, num_tasks, score_stride, scale, scale_stride)

    @cute.jit
    def _kernel_body(
        self,
        k_atom: cute.CopyAtom,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mScale: cute.Tensor,
        mPages: cute.Tensor,
        mScore: cute.Tensor,
        mTasks: cute.Tensor,
        mPersist: cute.Tensor,
        num_tasks: cutlass.Int32,
        score_stride: cutlass.Int32,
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
        range_mbar = st.range_mbar.ptr
        holder = shared_address(st.tmem_holder.ptr)
        sRange = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout((PERSIST_WORDS,)), byte_alignment=16
        )
        self._stage_persist_range(mPersist, sRange, range_mbar, tid)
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
        sKSf = sRaw
        if cutlass.const_expr(not self.scale_inplace):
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
        warm_row = cutlass.Int32(0)
        warm_seq = cutlass.Int32(0)
        warm_count = cutlass.Int32(0)
        warm_near = cutlass.Int32(0)
        if cutlass.const_expr(self.warm_plan):
            # Issued at entry, consumed after the prologue barriers.
            if warp == cutlass.Int32(11):
                warm_row, warm_seq, warm_count, warm_near = self._warm_tasks(
                    mTasks, num_tasks, lane
                )
        if tid == cutlass.Int32(0):
            for i in cutlass.range_constexpr(self.k_stages):
                cute.arch.mbarrier_init(bars[K_LOADED] + i, 1)
                cute.arch.mbarrier_init(bars[K_READY] + i, 32)
                cute.arch.mbarrier_init(bars[K_FREE] + i, 1)
            for i in cutlass.range_constexpr(2):
                # Every lane of every quantization warp arrives.
                cute.arch.mbarrier_init(bars[Q_FULL] + i, 32 * self.quant_warps)
                cute.arch.mbarrier_init(bars[Q_FREE] + i, 1)
            for i in cutlass.range_constexpr(self.acc_stages):
                cute.arch.mbarrier_init(bars[ACC_FULL] + i, 1)
                cute.arch.mbarrier_init(bars[ACC_FREE] + i, 128 if self.wide_drain else 4)
            for i in cutlass.range_constexpr(self.acc_stages, self.full_slots):
                cute.arch.mbarrier_init(bars[ACC_FULL] + i, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if cutlass.const_expr(not self.role_pdl):
            cute.arch.griddepcontrol_wait()
        if warp == cutlass.Int32(10):
            tmem_alloc_warp(holder, self.tmem_alloc_cols)
            if cutlass.const_expr(not self.role_pdl):
                cute.arch.griddepcontrol_launch_dependents()
        tcgen05_fence_before()
        cute.arch.barrier()
        tcgen05_fence_after()
        tbase = cutlass.Int32(ld_shared_u32(holder))
        if cutlass.const_expr(self.warm_plan):
            if warp == cutlass.Int32(11):
                self._warm_pages(warm_row, warm_seq, warm_count, warm_near, mPages, lane)
        w_begin, w_end, first = self._persist_fields(sRange, range_mbar)
        # Grid row 0 with an empty planned range: no role has work, every warp
        # writes the sentinel tails (see _pad_split).
        pad_all = cutlass.Boolean(False)
        if cutlass.const_expr(self.pad_all_warps):
            _, grid_row, _ = cute.arch.block_idx()
            if grid_row == cutlass.Int32(0):
                if w_begin >= w_end:
                    pad_all = cutlass.Boolean(True)
        if cutlass.const_expr(self.tail_split):
            w_begin, w_end, first = self._split_range(
                w_begin, w_end, first, mTasks, num_tasks, lane, mPersist
            )
        k_base = shared_address(sK.iterator)
        raw_base = shared_address(sRaw.iterator)
        ksf_base = shared_address(sKSf.iterator)
        q_base = shared_address(sQ.iterator)
        qsf_base = shared_address(sQSf.iterator)
        if cutlass.const_expr(self.role_pdl):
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
                # The score surface, index Q and index cache follow the wait;
                # the scale transposition touches shared memory only.
                cute.arch.griddepcontrol_wait()
                if warp == cutlass.Int32(10):
                    cute.arch.griddepcontrol_launch_dependents()
        if pad_all:
            if cutlass.const_expr(self.role_pdl):
                if warp == cutlass.Int32(11):
                    # Warp 11 has not waited yet (its role touches shared
                    # memory only); the tails follow the wait.
                    cute.arch.griddepcontrol_wait()
            # One-query tasks go whole to the warps; multi-query tasks deal
            # their query rows over the warps.
            if cutlass.const_expr(self.task_queries == 1):
                if score_stride % cutlass.Int32(32) == cutlass.Int32(0):
                    self._pad_empty_tasks(
                        num_tasks, mTasks, mScore, score_stride, warp,
                        self.threads_per_cta // 32, lane,
                    )
                else:
                    self._pad_split(num_tasks, mTasks, mScore, score_stride, warp, lane)
            else:
                self._pad_empty_rows(
                    num_tasks, mTasks, mScore, score_stride, warp,
                    self.threads_per_cta // 32, lane,
                )
        else:
            if cutlass.const_expr(self.wide_drain):
                # setmaxnreg must be one instruction that every warp of the
                # warpgroup executes together: the control warpgroup (warps
                # 8-11) lowers its budget here, before its roles diverge.
                if warp // cutlass.Int32(4) == cutlass.Int32(2):
                    cute.arch.setmaxregister_decrease(self.regs_ctrl)
            if warp == cutlass.Int32(8):
                if cutlass.const_expr(self.quant_warps == 1):
                    self._produce_q(
                        0, w_begin, w_end, first, mTasks, mQ, q_base, qsf_base, bars, lane
                    )
                if cutlass.const_expr(self.sm103_tuning):
                    self._pad_tails_row0(num_tasks, mTasks, mScore, score_stride, lane)
                else:
                    self._pad_persistent(False, num_tasks, mTasks, None, mScore, score_stride)
            elif warp == cutlass.Int32(9):
                self._produce_k(
                    w_begin,
                    w_end,
                    first,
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
                self._transpose_scales(w_end - w_begin, raw_base, ksf_base, bars, lane)
            elif warp == cutlass.Int32(10):
                if cutlass.const_expr(self.lean_mma):
                    # Warp-wide issue loop: the barrier waits and ring positions
                    # run on all lanes, the tcgen05 issues on one elected lane.
                    self._mma_lean(
                        w_begin,
                        w_end,
                        first,
                        mTasks,
                        k_base,
                        q_base,
                        ksf_base,
                        qsf_base,
                        tbase,
                        bars,
                    )
                else:
                    with cute.arch.elect_one():
                        self._mma(
                            w_begin,
                            w_end,
                            first,
                            mTasks,
                            k_base,
                            q_base,
                            ksf_base,
                            qsf_base,
                            tbase,
                            bars,
                        )
            elif warp < cutlass.Int32(8 if self.shared_drain else 4):
                if cutlass.const_expr(self.wide_drain):
                    cute.arch.setmaxregister_increase(self.regs_drain)
                if cutlass.const_expr(self.shared_drain):
                    # Warps 0-3 drain group 0, warps 4-7 group 1, one code copy.
                    self._drain8(
                        warp // cutlass.Int32(4),
                        w_begin,
                        w_end,
                        first,
                        mTasks,
                        mScore,
                        score_stride,
                        scale,
                        tbase,
                        bars,
                        tid % 128,
                        mQ,
                        q_base,
                        qsf_base,
                    )
                else:
                    self._drain(
                        0,
                        w_begin,
                        w_end,
                        first,
                        mTasks,
                        mScore,
                        score_stride,
                        scale,
                        tbase,
                        bars,
                        tid % 128,
                    )
            elif cutlass.const_expr(self.quant_warps == 1):
                self._drain(
                    1,
                    w_begin,
                    w_end,
                    first,
                    mTasks,
                    mScore,
                    score_stride,
                    scale,
                    tbase,
                    bars,
                    tid % 128,
                )
            elif warp < cutlass.Int32(8):
                if cutlass.const_expr(not self.shared_drain):
                    if cutlass.const_expr(self.wide_drain):
                        cute.arch.setmaxregister_increase(self.regs_drain)
                    self._drain(
                        1,
                        w_begin,
                        w_end,
                        first,
                        mTasks,
                        mScore,
                        score_stride,
                        scale,
                        tbase,
                        bars,
                        tid % 128,
                    )
            else:
                # Warps 12-15 quantize; TMEM loads stay on warps 0-7.
                if cutlass.const_expr(self.wide_drain):
                    cute.arch.setmaxregister_decrease(self.regs_quant)
                self._produce_q(
                    warp - cutlass.Int32(12),
                    w_begin,
                    w_end,
                    first,
                    mTasks,
                    mQ,
                    q_base,
                    qsf_base,
                    bars,
                    lane,
                )
        tcgen05_fence_before()
        cute.arch.barrier()
        if warp == cutlass.Int32(10):
            tmem_dealloc_warp(tbase, self.tmem_alloc_cols)


class Q4IndexerGemmSm100:
    """Host planner for the persistent Q4 families; launch size is runtime."""

    _FAMILY_VARIANTS = (
        (Q4Variant.P1, 1),
        (Q4Variant.P4, 4),
        (Q4Variant.P8, 8),
        (Q4Variant.P16, 16),
        (Q4Variant.P32, 32),
    )

    def __init__(self, **kwargs):
        self._variants = {
            variant: _Q4PersistentSm100(task_queries=task_queries, **kwargs)
            for variant, task_queries in self._FAMILY_VARIANTS
        }

    def plan(self, q_lens, sm_count):
        # The family follows the largest request of the window; requests
        # longer than the task size are chunked by the schedule.
        largest = max(q_lens, default=0)
        if largest <= 1:
            variant = Q4Variant.P1
        elif largest <= 4:
            variant = Q4Variant.P4
        elif largest <= 8:
            variant = Q4Variant.P8
        elif largest <= 16:
            variant = Q4Variant.P16
        else:
            variant = Q4Variant.P32
        task_queries = self._variants[variant].task_queries
        return ScoreLaunch(
            variant,
            task_queries,
            128,
            ScheduleMode.PERSISTENT,
            sm_count,
            1,
            sm_count,
            False,
        )
