"""Bounded per-call workspace for deterministic compact two-stage KL.

All tensor workspace is owned by this invocation and reused in stream order.
CSR owner bands and query tiles are logical partitions, independent of launch
arrival and of the SM count: every grid and buffer is sized from queries,
CSR rows or entries. Original inputs and final outputs are never used as
temporary storage.
"""

import torch
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32

_COMPACT_COMPILE_CACHE = {}
WORKSPACE_LIMIT_BYTES = 1_000_000_000
# The caching allocator can reuse blocks larger than the requested tensor,
# especially when a query tile nearly fills the budget. Reserve headroom for
# those allocation sizes, not only the tensor element counts.
ALLOCATION_MARGIN_BYTES = 32 * 1024 * 1024
CSR_BAND_ROWS = 1_048_576


from msa_v2._common.aot_cache import compile_or_load


# Per query of a tile: metadata (8 int32), six int32 CSR entry arrays of 128,
# BF16 delta (1024 x 16), and the reduce partial slots / flags of its share
# of reduce tasks (RED_CTA_ENTRIES entries per task, two slots per task).
_QUERY_BYTES = 32 + 6 * 128 * 4 + 1024 * 16 * 2


def _part_slot_bytes():
    return 2 * (8 * 128 * 4 + 4)


def workspace_plan(query_count, center_count, sm_count=None, token_count=0, *, deterministic=True):
    """Plan from work dimensions; accept legacy hardware arguments unchanged.

    ``sm_count`` and ``token_count`` remain accepted for existing callers. They
    do not determine task partitioning, grids, or workspace in this scheduler.
    """
    from .compact_csr_combine import (
        RED_CTA_ENTRIES,
        SCAN_MAX_CHUNKS,
        SCAN_ROWS,
        scan_chunks,
    )

    rows = min(center_count, CSR_BAND_ROWS)
    assert CSR_BAND_ROWS <= SCAN_ROWS * SCAN_MAX_CHUNKS
    # scratch (4 * rows counts + chunk totals), offsets, cursors
    fixed = 4 * (4 * rows + scan_chunks(rows)) + 4 * (rows + 1) + 4 * (4 * rows + 1)
    # reduce_blocks(tile) <= tile * 128 / RED_CTA_ENTRIES + 1
    per_query = _QUERY_BYTES + -(-_part_slot_bytes() * 128 // RED_CTA_ENTRIES)
    fixed += _part_slot_bytes()
    if not deterministic:
        # unordered: pair codes, ranks and one 16-byte packed record per
        # entry (in place of the list / row / slot arrays and sorted slots)
        per_query = _QUERY_BYTES
        fixed += 12 - _part_slot_bytes()
    tile = min(
        query_count,
        (WORKSPACE_LIMIT_BYTES - ALLOCATION_MARGIN_BYTES - fixed) // per_query,
    )
    if tile < 1:
        raise RuntimeError("center count cannot fit deterministic minimum workspace")
    return tile, rows, fixed + per_query * tile


def _compile_compact(
    device,
    has_fragments: bool,
    ignore_local_block: bool,
    dedicated_dqi: bool,
):
    from .sparse_kl_compact_prepare_sm100 import SparseKlCompactPrepareSm100

    capability = torch.cuda.get_device_capability(device)
    key = (
        "sparse_kl_compact_clc_sm100",
        capability,
        has_fragments,
        ignore_local_block,
        dedicated_dqi,
    )
    if key in _COMPACT_COMPILE_CACHE:
        return _COMPACT_COMPILE_CACHE[key]
    if capability not in ((10, 0), (10, 3)):
        raise RuntimeError("Compact sparse KL requires SM100 or SM103")
    (
        query_count,
        token_count,
        center_count,
        token_offsets,
        fragment_count,
        fragment_offsets,
        query_heads,
        index_heads,
        delta_rows,
        selection_count,
        scratch_count,
    ) = (cute.sym_int() for _ in range(11))

    def fake(dtype, shape, alignment=16):
        return cute.runtime.make_fake_compact_tensor(
            dtype,
            shape,
            stride_order=tuple(reversed(range(len(shape)))),
            assumed_align=alignment,
        )

    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    bf16 = cutlass.BFloat16
    main_args = (
        fake(bf16, (query_heads, 256)),
        fake(bf16, (token_count, 256)),
        fake(Float32, (query_count, 128)),
        fake(bf16, (index_heads, 128)),
        fake(bf16, (center_count, 128)),
        fake(Float32, (query_count, 16)),
        fake(Int32, (query_count, 128), 4),
        fake(Int32, (query_count,), 4),
        fake(Int32, (fragment_offsets,), 4),
        fake(Int32, (fragment_offsets,), 4),
        fake(Int32, (fragment_count,), 4) if has_fragments else None,
        fake(Int32, (fragment_offsets,), 4),
        fake(Int32, (query_count, 8), 16),
        fake(Float32, (index_heads, 128)),
        fake(bf16, (delta_rows, 16)),
        fake(bf16, (index_heads, 128)),
        fake(Int32, (scratch_count,), 4),
        fake(Int32, (token_offsets,), 4),
        fake(Int32, (selection_count,), 4),
        fake(Int32, (selection_count,), 4),
        fake(Float32, (center_count, 128)),
        Float32(1.0),
        Float32(1.0),
        Float32(1.0),
        Int32(0),
        Int32(1),
        Int32(0),
        stream,
    )
    with torch.cuda.device(device):
        main = compile_or_load(
            key,
            lambda: cute.compile(
                SparseKlCompactPrepareSm100(
                    ignore_local_block=ignore_local_block,
                    dedicated_dqi=dedicated_dqi,
                ),
                *main_args,
                options="--enable-tvm-ffi",
            ),
            log_prefix="sparse_kl_compact_clc",
        )
    _COMPACT_COMPILE_CACHE[key] = main
    return main


def run_bounded(
    q,
    k,
    lse,
    qi,
    ki,
    lsei,
    topk,
    lengths,
    cu_q,
    cu_k,
    fragments,
    cu_ki,
    dqi,
    dki,
    *,
    deterministic=True,
    ignore_local_block=True,
    sm_scale=None,
    sm_scale_i=None,
    loss_coeff=1.0,
):
    from .compact_csr_combine import (
        PART_FLOATS,
        SORT_ROWS,
        compile_det_kernels,
        reduce_blocks,
        scan_chunks,
    )

    query_count, token_count, center_count = q.shape[0], k.shape[0], ki.shape[0]
    dedicated_dqi = query_count >= 1024 * (cu_q.shape[0] - 1)
    tile_queries, band_rows, _ = workspace_plan(
        query_count, center_count, deterministic=deterministic
    )
    main = _compile_compact(
        q.device,
        fragments is not None,
        ignore_local_block,
        dedicated_dqi,
    )
    (
        scan_sums,
        scan_offsets,
        fill_rows,
        sort_rows,
        reduce_rows,
        combine_rows,
    ) = compile_det_kernels(q.device, deterministic)

    # Allocate once. No chunk creates a new backing allocation, including
    # during capture. All temporary tensors remain live until this call ends.
    scratch = torch.empty(
        4 * band_rows + scan_chunks(band_rows), dtype=torch.int32, device=q.device
    )
    metadata = torch.empty((tile_queries, 8), dtype=torch.int32, device=q.device)
    offsets = torch.empty(band_rows + 1, dtype=torch.int32, device=q.device)
    cursors = torch.empty(4 * band_rows + 1, dtype=torch.int32, device=q.device)
    pair_codes = torch.empty(tile_queries * 128, dtype=torch.int32, device=q.device)
    if deterministic:
        selections = torch.empty_like(pair_codes)
        center_rows = torch.empty_like(pair_codes)
        entry_slots = torch.empty_like(pair_codes)
    else:
        # one packed (query * 128, code, row, 0) record per CSR entry
        records = torch.empty(tile_queries * 128 * 4, dtype=torch.int32, device=q.device)
    delta = torch.empty(
        (tile_queries * 1024, 16), dtype=torch.bfloat16, device=q.device
    )
    sorted_selections = torch.empty_like(pair_codes)
    sorted_slots = torch.empty_like(pair_codes) if deterministic else torch.empty(
        1, dtype=torch.int32, device=q.device
    )
    # Reduce partials are per reduce task (tile entries / RED_CTA_ENTRIES).
    part_slots = 2 * reduce_blocks(tile_queries) if deterministic else 0
    partials = torch.empty(
        max(1, part_slots * PART_FLOATS), dtype=torch.float32, device=q.device
    )
    partial_flags = torch.empty(max(1, part_slots), dtype=torch.int32, device=q.device)

    teacher_scale = 256**-0.5 if sm_scale is None else float(sm_scale)
    student_scale = 128**-0.5 if sm_scale_i is None else float(sm_scale_i)
    gradient_scale = student_scale * float(loss_coeff) / query_count
    with torch.cuda.device(q.device):
        for center_begin in range(0, center_count, band_rows):
            rows = min(band_rows, center_count - center_begin)
            off = offsets[: rows + 1]
            cur = cursors[: 4 * rows + 1]
            sc = scratch[: 4 * rows + scan_chunks(rows)]
            # Output view extends to physical tail: an owner row can write up
            # to seven centers beyond the last owner key of its CSR band.
            out_keys = dki.view(center_count, 128)[center_begin:]
            for query_begin in range(0, query_count, tile_queries):
                query_end = min(query_count, query_begin + tile_queries)
                nq = query_end - query_begin
                qs = q[query_begin:query_end].view(nq * 128, 256)
                qis = qi[query_begin:query_end].view(nq * 16, 128)
                topk_tile = topk.view(query_count, 128)[query_begin:query_end]
                meta = metadata[:nq]
                pair = pair_codes[: nq * 128]
                if deterministic:
                    sel = selections[: nq * 128]
                    row_keys = center_rows[: nq * 128]
                    slots = entry_slots[: nq * 128]
                else:
                    sel = row_keys = slots = records[: nq * 128 * 4]
                sel_sorted = sorted_selections[: nq * 128]
                slots_sorted = sorted_slots[: nq * 128]
                dl = delta[: nq * 1024]
                red_blocks = reduce_blocks(nq)
                # the main launch's metadata kernel zeroes the row counts
                main(
                    qs,
                    k.view(token_count, 256),
                    lse[query_begin:query_end].view(nq, 128),
                    qis,
                    ki.view(center_count, 128),
                    lsei[query_begin:query_end].view(nq, 16),
                    topk_tile,
                    lengths.view(query_count)[query_begin:query_end],
                    cu_q,
                    cu_k,
                    fragments,
                    cu_ki,
                    meta,
                    dqi[query_begin:query_end].view(nq * 16, 128),
                    dl,
                    qis,
                    sc,
                    off,
                    pair,
                    # entry ranks live in the sorted-selection buffer until
                    # the sort (after the fill) overwrites it, in stream order
                    sel_sorted,
                    dki.view(center_count, 128),
                    teacher_scale,
                    student_scale,
                    gradient_scale,
                    query_begin,
                    int(center_begin == 0 and query_begin == 0),
                    center_begin,
                )
                scan_sums(sc, off)
                scan_offsets(sc, off, cur)
                fill_rows(
                    pair,
                    topk_tile,
                    meta,
                    off,
                    sel_sorted,
                    sel,
                    slots,
                    row_keys if not deterministic else None,
                    center_begin,
                )
                if deterministic:
                    sort_rows(
                        off,
                        sel,
                        row_keys,
                        slots,
                        sel_sorted,
                        slots_sorted,
                        nq,
                        (rows + SORT_ROWS - 1) // SORT_ROWS,
                    )
                reduce_rows(
                    off,
                    sel_sorted if deterministic else sel,
                    row_keys,
                    slots_sorted if deterministic else slots,
                    dl,
                    qis,
                    out_keys,
                    partials,
                    partial_flags,
                    red_blocks,
                    gradient_scale,
                )
                if deterministic:
                    combine_rows(
                        off,
                        row_keys,
                        partials,
                        partial_flags,
                        out_keys,
                        red_blocks,
                        int(query_begin != 0),
                    )
