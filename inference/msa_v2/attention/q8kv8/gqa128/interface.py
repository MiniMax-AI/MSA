"""Private Q8KV8 TP1 backend of the public MSA v2 attention wrappers.

Compiles, plans and launches the TP1 (128 query heads) E4M3 kernels: the
per-row KV-split decode family (``decode``), which also
serves small-Q flat prefill, and the persistent-row prefill
(``prefill``) on flat or paged KV.
"""

from __future__ import annotations

import enum
from typing import Callable, Optional

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Uint8
from packaging.version import Version
import torch

from inference.msa_v2.common.aot_cache import compile_or_load
from inference.msa_v2.common.device_limits import DeviceLimits, traced_sm_count
from inference.msa_v2.attention._runtime import (
    HEAD_DIM,
    HEAD_DIM_V,
    SPARSE_BLOCK_SIZE,
    TOPK_CAPACITY,
    _check_cuda_contiguous,
    _make_fake_tensor,
    _normalize_cuda_device,
    _require,
)

from .decode_policy import (
    TP1_DECODE_MAX_ROWS,
    TP1_DECODE_SPLIT8_GROUPS4,
    TP1_DECODE_VARIANTS,
    select_tp1_decode_variant,
    tp1_decode_variant_multi_row,
    tp1_decode_variant_shape,
)
from .prefill import (
    SparseAttentionForwardSm100Fp8 as _SparseAttentionPrefillTp1Q8Kv8Sm100,
)
from .decode import (
    Mxfp8DecodeTp1Q8Kv8Entry as _Mxfp8DecodeTp1Q8Kv8Entry,
    SmallQPrefillTp1Q8Kv8Entry as _SmallQPrefillTp1Q8Kv8Entry,
    SparseAttentionDecodeTp1Q8Kv8Sm100 as _SparseAttentionDecodeTp1Q8Kv8Sm100,
)

PREFILL_QHEAD_PER_KV = 128
PREFILL_N_BLOCK_SIZE = 128
PAGED_PREFILL_PAGE_SIZE = 128

TP1_DECODE_Q_HEADS = 128
TP1_DECODE_KV_HEADS = 1
TP1_DECODE_PAGE_SIZE = 128
TP1_DECODE_BLOCKS_PER_PAGE = TP1_DECODE_PAGE_SIZE // SPARSE_BLOCK_SIZE
TP1_DECODE_METADATA_ALIGNMENT = 16
TP1_DECODE_QKV_ALIGNMENT = 128
# The page pool is read in place through TMA: its base and page stride only
# need the 16-byte TMA granule (a K component view inside wider page rows).
TP1_DECODE_KV_ALIGNMENT = 16
# Rows each MXFP8 scale layout pads the scale storage to.
_MXFP8_SCALE_ROW_ALIGNMENT = {"col_major": 4, "swizzled_128x4": 128}

_PREFILL_COMPILE_CACHE: dict[tuple, object] = {}
_SMALLQ_PREFILL_COMPILE_CACHE: dict[tuple, Callable] = {}
_TP1_DECODE_COMPILE_CACHE: dict[tuple, Callable] = {}


class _Mxfp8DecodeArtifact:
    """An ``emit_mxfp8`` decode artifact and the scale layout its epilogue writes."""

    __slots__ = ("launch", "scale_layout")

    def __init__(self, launch: Callable, scale_layout: str):
        self.launch = launch
        self.scale_layout = scale_layout


def _tp1_decode_variant_name(variant: int) -> str:
    """Enum name of a variant code by what it launches:
    ``SPLIT<KV split ranks>_GROUPS<head groups>`` (``_GROUPS1`` omitted),
    ``UNSPLIT`` or ``MULTI_ROW_<SM count>_ROWS<row order>``."""

    multi_row_sms, multi_row_rows = tp1_decode_variant_multi_row(variant)
    if multi_row_sms:
        return f"MULTI_ROW_{multi_row_sms}_ROWS{multi_row_rows}"
    kv_splits, head_groups = tp1_decode_variant_shape(variant)
    if kv_splits == 1:
        return "UNSPLIT"
    groups = f"_GROUPS{head_groups}" if head_groups > 1 else ""
    return f"SPLIT{kv_splits}{groups}"


_Tp1DecodeVariant = enum.IntEnum(
    "_Tp1DecodeVariant",
    {_tp1_decode_variant_name(variant): variant for variant in TP1_DECODE_VARIANTS},
)


def _select_tp1_decode_variant(
    total_rows: int, limits: DeviceLimits
) -> _Tp1DecodeVariant:
    """Select the decode variant of ``total_rows`` query rows during planning
    from the occupancy ``limits`` of the plan's device."""

    return _Tp1DecodeVariant(select_tp1_decode_variant(total_rows, limits))


def _tp1_decode_contiguous_pages(paged_kv: torch.Tensor) -> bool:
    """Static page-pool layout of a ``[pages, 128, 256]`` E4M3 pool: whether
    its pages are back to back (the flat-gather decode artifact)."""

    return int(paged_kv.stride(0)) == TP1_DECODE_PAGE_SIZE * HEAD_DIM


def _tp1_decode_compile_key(
    device_capability: tuple[int, int],
    variant: _Tp1DecodeVariant,
    contiguous_pages: bool = True,
    *,
    single_query: bool = False,
    emit_mxfp8: bool = False,
    mxfp8_scale_layout: str = "col_major",
) -> tuple:
    """Return the static code-generation key for one TP1 decode variant."""

    code = int(variant)
    name = _tp1_decode_variant_name(code).lower()
    layout = "" if contiguous_pages else "_strided"
    if emit_mxfp8:
        out_sfx = (
            "_mxfp8_swizzled_128x4"
            if mxfp8_scale_layout == "swizzled_128x4"
            else "_mxfp8"
        )
    else:
        out_sfx = ""
    key = (
        f"inference_msa_v2_decode_q8kv8_tp1_sm100_{name}{layout}{out_sfx}",
        device_capability,
        code,
        Float8E4M3FN,
        Float8E4M3FN if emit_mxfp8 else BFloat16,
        TP1_DECODE_Q_HEADS,
        TP1_DECODE_KV_HEADS,
        HEAD_DIM,
        HEAD_DIM_V,
        TP1_DECODE_PAGE_SIZE,
        SPARSE_BLOCK_SIZE,
        TOPK_CAPACITY,
        contiguous_pages,
    )
    if single_query:
        key = key + ("single_query",)
    if emit_mxfp8:
        key = key + ("emit_mxfp8",)
        if mxfp8_scale_layout != "col_major":
            key = key + (mxfp8_scale_layout,)
    return key


def _tp1_single_query_decode(variant, device_capability) -> bool:
    """Whether a decode plan of ``variant`` runs the single-query
    implementation of that variant: every (8, 4) plan on SM103, whatever its
    query layout.
    """
    return device_capability == (10, 3) and int(variant) == TP1_DECODE_SPLIT8_GROUPS4


def _compile_tp1_decode(
    device: torch.device,
    variant: _Tp1DecodeVariant,
    contiguous_pages: bool = True,
    *,
    single_query: bool = False,
    emit_mxfp8: bool = False,
    mxfp8_scale_layout: str = "col_major",
) -> Callable:
    """Compile or load one runtime-shape-generic Blackwell decode variant.

    ``contiguous_pages`` selects the page-pool layout the artifact accepts
    (``_tp1_decode_contiguous_pages``): a pool of back-to-back pages, or any
    page stride (a multiple of 16 bytes); the strided artifact also accepts a
    contiguous pool.
    """

    if Version(cutlass.__version__) < Version("4.8.1"):
        raise RuntimeError("MSA v2 TP1 decode requires nvidia-cutlass-dsl>=4.8.1")
    device = _normalize_cuda_device(device)
    device_capability = torch.cuda.get_device_capability(device)
    if device_capability not in ((10, 0), (10, 3), (10, 7)):
        raise RuntimeError(
            "MSA v2 TP1 decode requires SM100, SM103, or SM107, got "
            f"SM{device_capability[0]}{device_capability[1]}"
        )
    try:
        variant = _Tp1DecodeVariant(variant)
    except ValueError as error:
        raise ValueError(f"variant must be one of {TP1_DECODE_VARIANTS}") from error

    contiguous_pages = bool(contiguous_pages)
    single_query = bool(single_query)
    emit_mxfp8 = bool(emit_mxfp8)
    _require(
        not single_query
        or (
            device_capability == (10, 3)
            and int(variant) == TP1_DECODE_SPLIT8_GROUPS4
        ),
        "single-query decode requires the (8, 4) variant on SM103",
    )
    _require(
        not emit_mxfp8
        or (tp1_decode_variant_shape(int(variant)) == (1, 1) and not single_query),
        "emit_mxfp8 requires an unsplit decode variant",
    )
    _require(
        mxfp8_scale_layout in ("col_major", "swizzled_128x4"),
        f"mxfp8_scale_layout must be 'col_major' or 'swizzled_128x4', got {mxfp8_scale_layout!r}",
    )
    codegen_key = _tp1_decode_compile_key(
        device_capability,
        variant,
        contiguous_pages,
        single_query=single_query,
        emit_mxfp8=emit_mxfp8,
        mxfp8_scale_layout=mxfp8_scale_layout,
    )
    runtime_key = (device.index, codegen_key)
    if runtime_key in _TP1_DECODE_COMPILE_CACHE:
        return _TP1_DECODE_COMPILE_CACHE[runtime_key]

    def _do_compile():
        total_q = cute.sym_int64(divisibility=1)
        physical_pages = cute.sym_int64(divisibility=1)
        page_stride = (
            TP1_DECODE_PAGE_SIZE * HEAD_DIM
            if contiguous_pages
            else cute.sym_int64(divisibility=TP1_DECODE_KV_ALIGNMENT)
        )
        batch = cute.sym_int64()
        max_pages = cute.sym_int64()
        fake_q = _make_fake_tensor(
            Float8E4M3FN,
            (total_q, TP1_DECODE_Q_HEADS, HEAD_DIM),
            stride_order=(2, 1, 0),
            assumed_align=TP1_DECODE_QKV_ALIGNMENT,
        )
        fake_paged_kv = cute.runtime.make_fake_tensor(
            Float8E4M3FN,
            (physical_pages, TP1_DECODE_PAGE_SIZE, HEAD_DIM),
            stride=(page_stride, HEAD_DIM, 1),
            assumed_align=TP1_DECODE_KV_ALIGNMENT,
        )
        fake_topk = _make_fake_tensor(
            Int32,
            (TP1_DECODE_KV_HEADS, total_q, TOPK_CAPACITY),
            stride_order=(2, 1, 0),
            assumed_align=TP1_DECODE_METADATA_ALIGNMENT,
        )
        fake_page_table = _make_fake_tensor(
            Int32,
            (batch, max_pages),
            stride_order=(1, 0),
            assumed_align=4,
        )
        fake_topk_length = _make_fake_tensor(
            Int32,
            (TP1_DECODE_KV_HEADS, total_q),
            stride_order=(1, 0),
            assumed_align=4,
        )
        fake_local_valid_tokens = _make_fake_tensor(
            Int32,
            (total_q,),
            stride_order=(0,),
            assumed_align=4,
        )
        fake_row_request = _make_fake_tensor(
            Int32,
            (total_q,),
            stride_order=(0,),
            assumed_align=4,
        )
        fake_out = _make_fake_tensor(
            Float8E4M3FN if emit_mxfp8 else BFloat16,
            (total_q, TP1_DECODE_Q_HEADS, HEAD_DIM_V),
            stride_order=(2, 1, 0),
            assumed_align=TP1_DECODE_QKV_ALIGNMENT,
        )
        kernel = _SparseAttentionDecodeTp1Q8Kv8Sm100(
            head_dim=HEAD_DIM,
            head_dim_v=HEAD_DIM_V,
            qhead_per_kvhead=TP1_DECODE_Q_HEADS,
            n_block_size=TP1_DECODE_PAGE_SIZE,
            sparse_block_size=SPARSE_BLOCK_SIZE,
            variant=int(variant),
            use_tmem_load_reduce=device_capability in ((10, 3), (10, 7)),
            paged_kv=True,
            contiguous_pages=contiguous_pages,
            single_query=single_query,
            emit_mxfp8=emit_mxfp8,
            mxfp8_scale_layout=mxfp8_scale_layout,
        )
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        if emit_mxfp8:
            aligned_mn = cute.sym_int64(divisibility=4)
            fake_scale = _make_fake_tensor(
                Int32,
                ((TP1_DECODE_Q_HEADS * HEAD_DIM_V) // 128, aligned_mn),
                stride_order=(1, 0),
                assumed_align=16,
            )
            return cute.compile(
                _Mxfp8DecodeTp1Q8Kv8Entry(kernel),
                fake_q,
                fake_paged_kv,
                fake_topk,
                fake_topk_length,
                fake_local_valid_tokens,
                fake_row_request,
                fake_page_table,
                fake_out,
                Float32(1.0),
                fake_scale,
                stream,
                options="--enable-tvm-ffi --opt-level 3",
            )
        return cute.compile(
            kernel,
            fake_q,
            fake_paged_kv,
            fake_topk,
            fake_topk_length,
            fake_local_valid_tokens,
            fake_row_request,
            fake_page_table,
            fake_out,
            Float32(1.0),
            stream,
            options="--enable-tvm-ffi --opt-level 3",
        )

    compiled = compile_or_load(
        codegen_key,
        _do_compile,
        log_prefix=f"inference_decode_q8kv8_tp1_{variant.name.lower()}"
        + ("" if contiguous_pages else "_strided")
        + ("_single_query" if single_query else "")
        + (
            "_mxfp8_swizzled_128x4"
            if emit_mxfp8 and mxfp8_scale_layout == "swizzled_128x4"
            else ("_mxfp8" if emit_mxfp8 else "")
        ),
    )
    if emit_mxfp8:
        compiled = _Mxfp8DecodeArtifact(compiled, mxfp8_scale_layout)
    _TP1_DECODE_COMPILE_CACHE[runtime_key] = compiled
    return compiled


def _launch_tp1_decode(
    compiled: Callable,
    q: torch.Tensor,
    paged_kv: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_length: torch.Tensor,
    row_local_valid: torch.Tensor,
    row_request: torch.Tensor,
    page_table: torch.Tensor,
    out: torch.Tensor,
    sm_scale: float,
    out_scale: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Check one decode-family launch of ``R`` query rows and submit it.

    ``compiled`` is a ``_compile_tp1_decode`` artifact for the variant of
    ``R`` rows and the pool's layout (``_tp1_decode_contiguous_pages``). Q ``[R, 128, 256]`` E4M3, logical TopK ``[1, R, 128]`` /
    ``topk_length [1, R]`` int32, the plan's per-row ``row_local_valid`` and
    ``row_request`` ``[R]`` int32, ``page_table [batch, max_pages]`` int32 and
    out ``[R, 128, 192]`` BF16. ``paged_kv`` is the E4M3 ``[pages, 128, 256]``
    page pool with strides ``(page_stride, 256, 1)``, ``page_stride`` any
    multiple of 16 bytes of at least one page; it is read in place. Checks
    dtype, device, shape, stride and alignment only (no host synchronization).
    """

    _check_cuda_contiguous(q, name="q", alignment=TP1_DECODE_QKV_ALIGNMENT)
    total_rows = int(q.shape[0]) if q.ndim == 3 else 0
    _require(
        q.dtype == torch.float8_e4m3fn
        and q.ndim == 3
        and tuple(q.shape[1:]) == (TP1_DECODE_Q_HEADS, HEAD_DIM)
        and 0 < total_rows <= TP1_DECODE_MAX_ROWS,
        f"q must be float8_e4m3fn [1..{TP1_DECODE_MAX_ROWS}, "
        f"{TP1_DECODE_Q_HEADS}, {HEAD_DIM}]",
    )
    for name, tensor, shape, alignment in (
        (
            "topk_indices",
            topk_indices,
            (TP1_DECODE_KV_HEADS, total_rows, TOPK_CAPACITY),
            TP1_DECODE_METADATA_ALIGNMENT,
        ),
        ("topk_length", topk_length, (TP1_DECODE_KV_HEADS, total_rows), 4),
        ("row_local_valid", row_local_valid, (total_rows,), 4),
        ("row_request", row_request, (total_rows,), 4),
    ):
        _check_cuda_contiguous(
            tensor,
            name=name,
            reference=q,
            alignment=alignment,
            canonical_stride=True,
        )
        _require(
            tensor.dtype == torch.int32 and tuple(tensor.shape) == shape,
            f"{name} must be int32 with shape {shape}",
        )
    _check_cuda_contiguous(page_table, name="page_table", reference=q, alignment=4)
    _require(
        page_table.dtype == torch.int32
        and page_table.ndim == 2
        and page_table.shape[0] > 0
        and page_table.shape[1] > 0,
        "page_table must be int32 [batch, max_pages] with nonzero dimensions",
    )
    _require(
        isinstance(paged_kv, torch.Tensor)
        and paged_kv.is_cuda
        and paged_kv.device == q.device,
        f"paged_kv must be a CUDA tensor on {q.device}",
    )
    page_stride = int(paged_kv.stride(0)) if paged_kv.ndim == 3 else 0
    _require(
        paged_kv.dtype == torch.float8_e4m3fn
        and paged_kv.ndim == 3
        and paged_kv.shape[0] > 0
        and tuple(paged_kv.shape[1:]) == (TP1_DECODE_PAGE_SIZE, HEAD_DIM)
        and tuple(paged_kv.stride()[1:]) == (HEAD_DIM, 1),
        "paged_kv must be float8_e4m3fn [pages, "
        f"{TP1_DECODE_PAGE_SIZE}, {HEAD_DIM}] with strides (page_stride, {HEAD_DIM}, 1)",
    )
    _require(
        page_stride >= TP1_DECODE_PAGE_SIZE * HEAD_DIM
        and page_stride % TP1_DECODE_KV_ALIGNMENT == 0
        and paged_kv.data_ptr() % TP1_DECODE_KV_ALIGNMENT == 0,
        "paged_kv pages must not overlap and its base and page stride must be "
        f"{TP1_DECODE_KV_ALIGNMENT}-byte aligned",
    )
    _require(
        int(paged_kv.shape[0]) * TP1_DECODE_PAGE_SIZE < 2**31,
        "paged_kv token offsets exceed the backend int32 range",
    )
    _require(
        (out_scale is not None) == isinstance(compiled, _Mxfp8DecodeArtifact),
        "out_scale is required by, and only by, an emit_mxfp8 decode artifact",
    )
    _check_cuda_contiguous(
        out, name="out", reference=q, alignment=TP1_DECODE_QKV_ALIGNMENT
    )
    expected_out_shape = (total_rows, TP1_DECODE_Q_HEADS, HEAD_DIM_V)
    expected_out_dtype = (
        torch.float8_e4m3fn if out_scale is not None else torch.bfloat16
    )
    _require(
        out.dtype == expected_out_dtype and tuple(out.shape) == expected_out_shape,
        f"out must be {expected_out_dtype} with shape {expected_out_shape}",
    )
    if out_scale is not None:
        _check_cuda_contiguous(
            out_scale,
            name="out_scale",
            reference=q,
            alignment=16,
            canonical_stride=True,
        )
        # The compiled epilogue writes the scale bytes at offsets computed for
        # its layout, so the storage must be padded exactly as that layout expects.
        scale_layout = compiled.scale_layout
        row_alignment = _MXFP8_SCALE_ROW_ALIGNMENT[scale_layout]
        expected_scale_shape = (
            (TP1_DECODE_Q_HEADS * HEAD_DIM_V) // 128,
            -(-total_rows // row_alignment) * row_alignment,
        )
        _require(
            out_scale.dtype == torch.int32
            and tuple(out_scale.shape) == expected_scale_shape,
            f"out_scale must be int32 with shape {expected_scale_shape} "
            f"for the {scale_layout} scale layout",
        )
        compiled.launch(
            q,
            paged_kv,
            topk_indices,
            topk_length,
            row_local_valid,
            row_request,
            page_table,
            out,
            sm_scale,
            out_scale,
        )
    else:
        compiled(
            q,
            paged_kv,
            topk_indices,
            topk_length,
            row_local_valid,
            row_request,
            page_table,
            out,
            sm_scale,
        )
    return out


def _flat_prefill_dynamic_rows(q: torch.Tensor) -> bool:
    """Row schedule of a flat prefill launch of ``q.shape[0]`` rows.

    SM103/SM107 launches with more rows than SMs claim rows dynamically. A
    one-wave launch gives every CTA a single row, so row claims have nothing
    to balance and only add their handshakes to the row's latency: it keeps
    the static walk. SM100 always takes the static walk (the flag is not part
    of its compile key).
    """
    return q.shape[0] > traced_sm_count()


def _compile_prefill(
    device: torch.device,
    *,
    return_lse: bool,
    single_sequence_direct_map: bool,
    paged_kv: bool = False,
    dynamic_rows: bool = True,
    emit_mxfp8: bool = False,
    mxfp8_scale_layout: str = "col_major",
):
    if Version(cutlass.__version__) < Version("4.8.1"):
        raise RuntimeError("MSA v2 prefill requires nvidia-cutlass-dsl>=4.8.1")
    q_dtype = Float8E4M3FN
    o_dtype = Float8E4M3FN if emit_mxfp8 else BFloat16
    device_capability = torch.cuda.get_device_capability(device)
    if device_capability not in ((10, 0), (10, 3), (10, 7)):
        raise RuntimeError("MSA v2 prefill requires SM100, SM103, or SM107")
    _require(
        not emit_mxfp8 or (paged_kv and device_capability == (10, 3)),
        "MXFP8 prefill O needs paged KV on SM103",
    )
    _require(
        mxfp8_scale_layout in ("col_major", "swizzled_128x4"),
        f"mxfp8_scale_layout must be 'col_major' or 'swizzled_128x4', got {mxfp8_scale_layout!r}",
    )
    # The schedulers size the persistent launch grid and its placement from
    # the SM count they read while the launch is traced, which bakes it into
    # the artifact. The same reading is part of the key: parts that share a
    # compute capability but not an SM count never share a prefill artifact.
    key = (
        "inference_sparse_prefill_sm100_fp8_varlen",
        q_dtype,
        o_dtype,
        return_lse,
        SPARSE_BLOCK_SIZE,
        HEAD_DIM_V,
        TOPK_CAPACITY,
        PREFILL_QHEAD_PER_KV,
        single_sequence_direct_map,
        device_capability,
        paged_kv,
        ("o_scale_strided_abi", emit_mxfp8, mxfp8_scale_layout if emit_mxfp8 else None),
    )
    if not paged_kv and device_capability in ((10, 3), (10, 7)):
        # SM103/SM107 flat launches build a dynamic-row (CLC) and a static
        # artifact; the caller picks one by the row count
        # (_flat_prefill_dynamic_rows).
        key = key + (("dynamic_rows", bool(dynamic_rows)),)
    key = key + (("sm_count", traced_sm_count()),)
    if key not in _PREFILL_COMPILE_CACHE:

        def _do_compile():
            total_q = cute.sym_int64()
            total_k = cute.sym_int64()
            batch_plus_one = cute.sym_int64()
            # One sequence takes the scheduler's direct tile->row map; every
            # other launch runs the same kernel with the per-tile batch search.
            kernel = _SparseAttentionPrefillTp1Q8Kv8Sm100(
                head_dim=HEAD_DIM,
                head_dim_v=HEAD_DIM_V,
                qhead_per_kvhead=PREFILL_QHEAD_PER_KV,
                n_block_size=PREFILL_N_BLOCK_SIZE,
                sparse_block_size=SPARSE_BLOCK_SIZE,
                single_sequence_direct_map=single_sequence_direct_map,
                use_tmem_load_reduce=device_capability in ((10, 3), (10, 7)),
                paged_kv=paged_kv,
                dynamic_rows=dynamic_rows,
                emit_mxfp8=emit_mxfp8,
                mxfp8_scale_layout=mxfp8_scale_layout,
            )
            fake_q = _make_fake_tensor(
                q_dtype,
                (total_q, PREFILL_QHEAD_PER_KV, HEAD_DIM),
                stride_order=(2, 1, 0),
            )
            if paged_kv:
                # [pages, 128, 256] view with any 16-byte multiple page stride
                # (for example K inside wider per-page cache rows).
                fake_kv = cute.runtime.make_fake_tensor(
                    q_dtype,
                    (cute.sym_int64(), PAGED_PREFILL_PAGE_SIZE, HEAD_DIM),
                    stride=(cute.sym_int64(divisibility=16), HEAD_DIM, 1),
                    assumed_align=16,
                )
            else:
                fake_kv = _make_fake_tensor(
                    q_dtype, (total_k, 1, HEAD_DIM), stride_order=(2, 1, 0)
                )
            # The kernel loads each top-k row with 128-bit vectors, so the
            # compiled artifact assumes 16-byte alignment.
            fake_topk_indices = _make_fake_tensor(
                Int32,
                (1, total_q, TOPK_CAPACITY),
                stride_order=(2, 1, 0),
                assumed_align=16,
            )
            fake_topk_length = _make_fake_tensor(
                Int32, (1, total_q), stride_order=(1, 0), assumed_align=4
            )
            fake_o = _make_fake_tensor(
                o_dtype,
                (total_q, PREFILL_QHEAD_PER_KV, HEAD_DIM_V),
                stride_order=(2, 1, 0),
            )
            fake_lse = (
                _make_fake_tensor(
                    Float32,
                    (total_q, PREFILL_QHEAD_PER_KV),
                    stride_order=(1, 0),
                    assumed_align=4,
                )
                if return_lse
                else None
            )
            # Flat plans take cu_seqlens; paged plans take per-row metadata
            # (request, local-block live tokens, visible blocks) and the
            # page table instead.
            fake_cu_q = fake_cu_k = None
            fake_row_request = fake_row_local_valid = fake_row_visible_blocks = None
            fake_page_table = None
            if paged_kv:
                fake_row_request, fake_row_local_valid, fake_row_visible_blocks = (
                    _make_fake_tensor(
                        Int32, (total_q,), stride_order=(0,), assumed_align=4
                    )
                    for _ in range(3)
                )
                fake_page_table = _make_fake_tensor(
                    Int32,
                    (cute.sym_int64(), cute.sym_int64()),
                    stride_order=(1, 0),
                    assumed_align=4,
                )
            else:
                fake_cu_q, fake_cu_k = (
                    _make_fake_tensor(
                        Int32, (batch_plus_one,), stride_order=(0,), assumed_align=4
                    )
                    for _ in range(2)
                )
            if not emit_mxfp8:
                fake_out_scale = None
            elif mxfp8_scale_layout == "swizzled_128x4":
                fake_out_scale = cute.runtime.make_fake_tensor(
                    Uint8, (cute.sym_int64(),), stride=(1,), assumed_align=16
                )
            else:
                fake_out_scale = cute.runtime.make_fake_tensor(
                    Int32,
                    (cute.sym_int64(), (PREFILL_QHEAD_PER_KV * HEAD_DIM_V) // 128),
                    stride=(1, cute.sym_int64(divisibility=4)),
                    assumed_align=16,
                )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                kernel,
                fake_q,
                fake_kv,
                fake_topk_indices,
                fake_topk_length,
                fake_o,
                fake_lse,
                Float32(1.0),
                fake_cu_q,
                fake_cu_k,
                fake_row_request,
                fake_row_local_valid,
                fake_row_visible_blocks,
                fake_page_table,
                fake_out_scale,
                stream,
                options="--enable-tvm-ffi --opt-level 3",
            )

        _PREFILL_COMPILE_CACHE[key] = compile_or_load(
            key,
            _do_compile,
            log_prefix="inference_prefill_sm100_fp8"
            + (f"_mxfp8_{mxfp8_scale_layout}" if emit_mxfp8 else ""),
        )
    return _PREFILL_COMPILE_CACHE[key]


def _compile_smallq_prefill(device, *, splits: int, single_sequence_direct_map: bool):
    if Version(cutlass.__version__) < Version("4.8.1"):
        raise RuntimeError("MSA v2 prefill requires nvidia-cutlass-dsl>=4.8.1")
    device = _normalize_cuda_device(device)
    capability = torch.cuda.get_device_capability(device)
    # These schedules use SM103 TMEM load-and-reduce instructions. SM100 keeps
    # the general prefill implementation, which has its own compatible loads.
    _require(capability == (10, 3), "small-Q split prefill requires SM103")
    _require(splits in (1, 4), "small-Q prefill splits must be 1 or 4")
    key = (
        "inference_smallq_prefill_q8kv8_tp1",
        capability,
        splits,
        bool(single_sequence_direct_map),
    )
    runtime_key = (device.index, key)
    if runtime_key not in _SMALLQ_PREFILL_COMPILE_CACHE:

        def _do_compile():
            total_q = cute.sym_int64(divisibility=1)
            total_k = cute.sym_int64(divisibility=1)
            batch_plus_one = cute.sym_int64(divisibility=1)
            kernel = _SparseAttentionDecodeTp1Q8Kv8Sm100(
                head_dim=HEAD_DIM,
                head_dim_v=HEAD_DIM_V,
                qhead_per_kvhead=PREFILL_QHEAD_PER_KV,
                n_block_size=PREFILL_N_BLOCK_SIZE,
                sparse_block_size=SPARSE_BLOCK_SIZE,
                variant=splits,
                use_tmem_load_reduce=True,
                paged_kv=False,
                single_sequence_direct_map=single_sequence_direct_map,
            )
            return cute.compile(
                _SmallQPrefillTp1Q8Kv8Entry(kernel),
                _make_fake_tensor(
                    Float8E4M3FN,
                    (total_q, 128, 256),
                    stride_order=(2, 1, 0),
                    assumed_align=128,
                ),
                _make_fake_tensor(
                    Float8E4M3FN,
                    (total_k, 1, 256),
                    stride_order=(2, 1, 0),
                    assumed_align=128,
                ),
                _make_fake_tensor(
                    Int32, (1, total_q, 128), stride_order=(2, 1, 0), assumed_align=16
                ),
                _make_fake_tensor(
                    Int32, (1, total_q), stride_order=(1, 0), assumed_align=4
                ),
                _make_fake_tensor(
                    Int32, (batch_plus_one,), stride_order=(0,), assumed_align=4
                ),
                _make_fake_tensor(
                    Int32, (batch_plus_one,), stride_order=(0,), assumed_align=4
                ),
                _make_fake_tensor(
                    BFloat16,
                    (total_q, 128, 192),
                    stride_order=(2, 1, 0),
                    assumed_align=128,
                ),
                Float32(1.0),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi --opt-level 3",
            )

        _SMALLQ_PREFILL_COMPILE_CACHE[runtime_key] = compile_or_load(
            key, _do_compile, log_prefix=f"inference_smallq_prefill_split{splits}"
        )
    return _SMALLQ_PREFILL_COMPILE_CACHE[runtime_key]


def _launch_prefill(
    compiled, splits, q, kv, indices, lengths, cu_q, cu_k, out, scale, lse=None
):
    if splits:
        compiled(q, kv, indices, lengths, cu_q, cu_k, out, scale)
    else:
        compiled(
            q, kv, indices, lengths, out, lse, scale, cu_q, cu_k, None, None, None, None, None
        )


def _launch_paged_prefill(
    compiled,
    q: torch.Tensor,
    kv_pages: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_length: torch.Tensor,
    out: torch.Tensor,
    sm_scale: float,
    row_request: torch.Tensor,
    row_local_valid: torch.Tensor,
    row_visible_blocks: torch.Tensor,
    page_table: torch.Tensor,
    out_scale: Optional[torch.Tensor] = None,
) -> None:
    """Run ``_compile_prefill(paged_kv=True)`` on rows of any request mix.

    ``kv_pages`` is the E4M3 ``[pages, 128, 256]`` cache view (page stride a
    multiple of 16 bytes, read in place). Row ``r`` of ``q``/``topk_*``/``out``
    belongs to request ``row_request[r]`` (a row of ``page_table``), its local
    16-token block holds ``row_local_valid[r]`` live tokens and it sees
    ``row_visible_blocks[r]`` logical blocks. Every row array is contiguous
    int32 ``[total_q]``; ``total_q`` must be nonzero. With an
    ``emit_mxfp8`` build, ``out`` is E4M3 and ``out_scale`` is either
    column-major int32 ``[M >= total_q, 192]`` (``col_major``) or flat uint8 of
    ``>= ceil(total_q / 128) * 128 * 768`` bytes (``swizzled_128x4``).
    """

    compiled(
        q,
        kv_pages,
        topk_indices,
        topk_length,
        out,
        None,
        sm_scale,
        None,
        None,
        row_request,
        row_local_valid,
        row_visible_blocks,
        page_table,
        out_scale,
    )
