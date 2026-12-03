import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32
import torch
from msa_v2._common.aot_cache import compile_or_load

_COMPACT_COMPILE_CACHE = {}


def _compile_compact(
    device, has_fragments: bool, ignore_local_block: bool, deterministic: bool = False
):
    from .sparse_kl_compact_fused_sm100 import SparseKlCompactFusedSm100

    capability = torch.cuda.get_device_capability(device)
    key = (
        "sparse_kl_compact_fused",
        capability,
        has_fragments,
        ignore_local_block,
        deterministic,
    )
    if key in _COMPACT_COMPILE_CACHE:
        return _COMPACT_COMPILE_CACHE[key]
    if capability not in ((10, 0), (10, 3)):
        raise RuntimeError("Compact sparse KL requires SM100 or SM103")
    (
        query_count,
        token_count,
        center_count,
        fragment_count,
        fragment_offsets,
        query_heads,
        index_heads,
        metadata_rows,
        gradient_rows,
    ) = (cute.sym_int() for _ in range(9))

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
        fake(Int32, (metadata_rows, 8), 16),
        fake(Float32, (index_heads, 128)),
        fake(Float32, (gradient_rows, 128)),
        Int32(0),
        Int32(1),
        Float32(1.0),
        Float32(1.0),
        Float32(1.0),
        stream,
    )
    with torch.cuda.device(device):
        main = compile_or_load(
            key,
            lambda: cute.compile(
                SparseKlCompactFusedSm100(
                    ignore_local_block=ignore_local_block, deterministic=deterministic
                ),
                *main_args,
                options="--enable-tvm-ffi",
            ),
            log_prefix="sparse_kl_compact",
        )
        reduce_keys = None
    _COMPACT_COMPILE_CACHE[key] = (main, reduce_keys)
    return main, reduce_keys


def _compile_reduce(device, ignore_local_block, warps=16):
    from .compact_dki_combine import compile_helpers

    return compile_helpers(device, ignore_local_block, warps=warps)


def workspace_layout(query_count, center_count):
    """All live storage is owned by one invocation; no input-dependent cache.

    P=262144*C; M=32*C; T=4096*C; B=4*G*ceil(C/32), C=balanced slab,
    G=min(ceil(NC/4),32768). Peak=P+M+T+B <= 1110000000 bytes.
    All four allocations coexist; chunks and center tiles reuse them.
    """
    groups = min((center_count + 3) // 4, 32768)
    # A larger bounded slab amortizes the per-quartet combine prefix. Size
    # from the actual hash/bitmap storage and cap at 128 bitmap words.
    unit_bytes = (262176 + 4096) * 32 + 4 * groups
    capacity = min(4096, (1110000000 // unit_bytes) * 32)
    chunk_count = (query_count + capacity - 1) // capacity
    chunk = min(
        query_count, ((query_count + chunk_count - 1) // chunk_count + 31) // 32 * 32
    )
    words = (chunk + 31) // 32
    return chunk, groups, words


def sparse_kl_backward(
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
    deterministic: bool = False,
    ignore_local_block=False,
    sm_scale=None,
    sm_scale_i=None,
    loss_coeff=1.0,
):
    """Direct compact-KI fused KL backward; deterministic defaults to False.

    True preserves probability/delta/dQI/dKI in the primary fused kernel,
    stores exclusive per-selection gradients, then combines in (query,slot)
    order. Both modes overwrite every logical output, including empty rows.
    """
    if type(deterministic) is not bool:
        raise TypeError("deterministic must be a Python bool")
    main, _ = _compile_compact(
        q.device, fragments is not None, ignore_local_block, deterministic
    )
    query_count, token_count, center_count = q.shape[0], k.shape[0], ki.shape[0]
    if not deterministic:
        metadata = torch.empty((query_count, 8), dtype=torch.int32, device=q.device)
        # dKI is zeroed by the main launch's metadata kernel
        teacher_scale = 256**-0.5 if sm_scale is None else float(sm_scale)
        student_scale = 128**-0.5 if sm_scale_i is None else float(sm_scale_i)
        with torch.cuda.device(q.device):
            main(
                q.view(query_count * 128, 256),
                k.view(token_count, 256),
                lse.view(query_count, 128),
                qi.view(query_count * 16, 128),
                ki.view(center_count, 128),
                lsei.view(query_count, 16),
                topk.view(query_count, 128),
                lengths.view(query_count),
                cu_q,
                cu_k,
                fragments,
                cu_ki,
                metadata,
                dqi.view(query_count * 16, 128),
                dki.view(center_count, 128),
                0,
                query_count,
                teacher_scale,
                student_scale,
                student_scale * float(loss_coeff) / query_count,
            )
        return
    chunk, group_tile, words = workspace_layout(query_count, center_count)
    # Sixteen warps expose four record loads each. Sparse inverse rows
    # use fewer warps so additional output-row CTAs can run concurrently.
    groups = (center_count + 3) // 4
    combine_warps = 4 if chunk * 128 <= groups * 48 else (
        8 if chunk * 128 <= groups * 64 else 16
    )
    build, combine = _compile_reduce(q.device, ignore_local_block, combine_warps)
    assert chunk <= 4096, chunk  # CompactDkiCombine member-list capacity
    teacher_scale = 256**-0.5 if sm_scale is None else float(sm_scale)
    student_scale = 128**-0.5 if sm_scale_i is None else float(sm_scale_i)
    gradient_scale = student_scale * float(loss_coeff) / query_count
    with torch.cuda.device(q.device):
        metadata = torch.empty((chunk, 8), dtype=torch.int32, device=q.device)
        partial = torch.empty(
            (chunk * 128 * 4, 128), dtype=torch.float32, device=q.device
        )
        bits = torch.empty(
            (group_tile, words), dtype=torch.int32, device=q.device
        )
        table = torch.empty((chunk, 1024), dtype=torch.int32, device=q.device)
        dki.zero_()
        # CompactDkiCombine re-zeros the words it consumed, so one clear suffices.
        bits.zero_()
        for query_begin in range(0, query_count, chunk):
            query_end = min(query_begin + chunk, query_count)
            main(
                q.view(query_count * 128, 256),
                k.view(token_count, 256),
                lse.view(query_count, 128),
                qi.view(query_count * 16, 128),
                ki.view(center_count, 128),
                lsei.view(query_count, 16),
                topk.view(query_count, 128),
                lengths.view(query_count),
                cu_q,
                cu_k,
                fragments,
                cu_ki,
                metadata,
                dqi.view(query_count * 16, 128),
                partial,
                query_begin,
                query_end,
                teacher_scale,
                student_scale,
                gradient_scale,
            )
            for group_begin in range(0, (center_count + 3) // 4, group_tile):
                build(
                    topk.view(query_count, 128),
                    metadata,
                    bits,
                    table,
                    query_begin,
                    query_end,
                    group_begin,
                )
                combine(
                    topk.view(query_count, 128),
                    metadata,
                    partial,
                    bits,
                    table,
                    dki.view(center_count, 128),
                    query_begin,
                    query_end,
                    group_begin,
                )
