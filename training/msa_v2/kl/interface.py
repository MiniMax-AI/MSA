"""PyTorch interface for the fused SM100 Pro CuTe KL backward kernel."""

from __future__ import annotations

from typing import Optional

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32

from msa_v2._common.aot_cache import compile_or_load
from msa_v2.kl.sparse_kl import SparseKlLossBackwardSm100
from msa_v2.kl.postprocess import (
    SparseKlLossDkiPostprocessSm100,
)
from msa_v2.kl.write_order import (
    WRITER_RANK_NUM_WARPS,
    SparseKlBackwardWriterRankSm100,
)


TEACHER_HEADS = 128
INDEX_HEADS = 16
TEACHER_DIM = 256
INDEX_DIM = 128
BLOCK_SIZE = 16
TOPK_CAPACITY = 128
DKI_SEMAPHORE_COLUMNS = WRITER_RANK_NUM_WARPS + 1
# Per-device L2 capacity (a hardware property; sizes the KI prefetch choice).
_L2_BYTES: dict = {}


def _l2_bytes(device) -> int:
    index = torch.device(device).index
    if index not in _L2_BYTES:
        _L2_BYTES[index] = torch.cuda.get_device_properties(device).L2_cache_size
    return _L2_BYTES[index]


# Source fingerprints invalidate AOT artifacts when implementation code changes.
# Kernel names therefore remain stable and keys contain specialization only.
_KL_BWD_KERNEL_NAME = "sparse_kl_bwd_sm100"
_WRITER_RANK_KERNEL_NAME = "sparse_kl_bwd_writer_rank_sm100"

_COMPILE_CACHE: dict[tuple, object] = {}
_POSTPROCESS_COMPILE_CACHE: dict[tuple, object] = {}
_WRITER_RANK_COMPILE_CACHE: dict[tuple, object] = {}
_TWO_STAGE_COMPILE_CACHE: dict[tuple, object] = {}


def _compile_two_stage(device, has_fragments: bool, ignore_local_block: bool):
    from msa_v2.kl.sparse_kl_two_stage_sm100 import (
        SparseKlTwoStageSm100,
        SparseKlCsrScanSm100,
        SparseKlCsrFillSm100,
        SparseKlDkiReduceSm100,
    )

    capability = torch.cuda.get_device_capability(device)
    if capability not in ((10, 0), (10, 3)):
        raise RuntimeError("two-stage KL requires SM100 or SM103")
    key = ("sparse_kl_two_stage_sm100", capability, has_fragments, ignore_local_block)
    if key in _TWO_STAGE_COMPILE_CACHE:
        return _TWO_STAGE_COMPILE_CACHE[key]
    nq, nk, nk1, nf, nf1, nq128, nq16, nd, nl, nscr, nqif, npair = (
        cute.sym_int() for _ in range(12)
    )

    def fake(dtype, shape, align=16):
        return _make_fake_tensor(
            dtype, shape, tuple(reversed(range(len(shape)))), align
        )

    bf16 = cutlass.BFloat16
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    main_args = (
        fake(bf16, (nq128, TEACHER_DIM)),
        fake(bf16, (nk, TEACHER_DIM)),
        fake(Float32, (nq, TEACHER_HEADS)),
        fake(bf16, (nq16, INDEX_DIM)),
        fake(bf16, (nk, INDEX_DIM)),
        fake(Float32, (nq, INDEX_HEADS)),
        fake(Int32, (nq, TOPK_CAPACITY)),
        fake(Int32, (nq,), 4),
        fake(Int32, (nf1,), 4),
        fake(Int32, (nf1,), 4),
        fake(Int32, (nf,), 4) if has_fragments else None,
        fake(Int32, (nq, 4), 4),
        fake(Float32, (nq16, INDEX_DIM)),
        fake(bf16, (nd, INDEX_HEADS)),
        fake(Int32, (nqif,)),
        fake(Int32, (nscr,), 4),
        fake(Int32, (nl,), 4),
        fake(Float32, (nk, INDEX_DIM)),
        Float32(1.0),
        Float32(1.0),
        Float32(1.0),
        Int32(0),
        stream,
    )
    scan_args = (
        fake(Int32, (nscr,), 4),
        fake(Int32, (nk1,), 4),
        fake(Int32, (nk1,), 4),
        stream,
    )
    fill_args = (
        fake(Int32, (nq, TOPK_CAPACITY)),
        fake(Int32, (nq, 4), 4),
        fake(Int32, (nk1,), 4),
        fake(Int32, (nl,), 4),
        fake(Int32, (npair,), 16),
        stream,
    )
    reduce_args = (
        fake(Int32, (nk1,), 4),
        fake(Int32, (npair,), 16),
        fake(bf16, (nd, INDEX_HEADS)),
        fake(Int32, (nqif,)),
        fake(Float32, (nk, INDEX_DIM)),
        Float32(1.0),
        stream,
    )
    with torch.cuda.device(device):
        main = compile_or_load(
            key,
            lambda: cute.compile(
                SparseKlTwoStageSm100(ignore_local_block=ignore_local_block),
                *main_args,
                options="--enable-tvm-ffi",
            ),
            log_prefix="sparse_kl_two_stage",
        )
        scan_key = ("sparse_kl_csr_scan_sm100", capability)
        if scan_key not in _TWO_STAGE_COMPILE_CACHE:
            _TWO_STAGE_COMPILE_CACHE[scan_key] = compile_or_load(
                scan_key,
                lambda: cute.compile(
                    SparseKlCsrScanSm100(), *scan_args, options="--enable-tvm-ffi"
                ),
                log_prefix="sparse_kl_csr_scan",
            )
        fill_key = ("sparse_kl_csr_fill_sm100", capability, ignore_local_block)
        if fill_key not in _TWO_STAGE_COMPILE_CACHE:
            _TWO_STAGE_COMPILE_CACHE[fill_key] = compile_or_load(
                fill_key,
                lambda: cute.compile(
                    SparseKlCsrFillSm100(ignore_local_block=ignore_local_block),
                    *fill_args,
                    options="--enable-tvm-ffi",
                ),
                log_prefix="sparse_kl_csr_fill",
            )
        reduce_key = ("sparse_kl_dki_reduce_sm100", capability)
        if reduce_key not in _TWO_STAGE_COMPILE_CACHE:
            _TWO_STAGE_COMPILE_CACHE[reduce_key] = compile_or_load(
                reduce_key,
                lambda: cute.compile(
                    SparseKlDkiReduceSm100(), *reduce_args, options="--enable-tvm-ffi"
                ),
                log_prefix="sparse_kl_dki_reduce",
            )
    result = (
        main,
        _TWO_STAGE_COMPILE_CACHE[scan_key],
        _TWO_STAGE_COMPILE_CACHE[fill_key],
        _TWO_STAGE_COMPILE_CACHE[reduce_key],
    )
    _TWO_STAGE_COMPILE_CACHE[key] = result
    return result


def _run_two_stage(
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
    dqi,
    dki,
    sm_scale,
    sm_scale_i,
    grad_scale,
    ignore_local_block,
):
    from msa_v2.kl.sparse_kl_two_stage_sm100 import SCAN_CHUNK, SCAN_SUB, scan_sub_stride

    main, scan_csr, fill_csr, reduce_dki = _compile_two_stage(
        q.device, fragments is not None, ignore_local_block
    )
    nq, nk = q.shape[0], k.shape[0]
    # Invocation-owned storage sized from the work only: CSR and gradients are
    # rebuilt on every call, including Graph replay. No mutable device state
    # enters a process cache. scratch = row counts | SCAN_SUB partial counts
    # per SCAN_CHUNK rows.
    # (zeroed by the metadata launch)
    scratch = torch.empty(
        nk + SCAN_SUB * scan_sub_stride((nk + SCAN_CHUNK - 1) // SCAN_CHUNK),
        dtype=torch.int32,
        device=q.device,
    )
    meta = torch.empty((nq, 4), dtype=torch.int32, device=q.device)
    offsets = torch.empty(nk + 1, dtype=torch.int32, device=q.device)
    cursors = torch.empty_like(offsets)
    # CSR entries as (query * 128 + slot, key-block row) pairs
    entries = torch.empty(nq * TOPK_CAPACITY * 2, dtype=torch.int32, device=q.device)
    # rank of every nonlocal selection within its CSR row (from the count)
    ranks = torch.empty(nq * TOPK_CAPACITY, dtype=torch.int32, device=q.device)
    qi_fragments = torch.empty(nq * 1024, dtype=torch.int32, device=q.device)
    delta = torch.empty(
        (nq * TOPK_CAPACITY * BLOCK_SIZE, INDEX_HEADS),
        dtype=torch.bfloat16,
        device=q.device,
    )
    with torch.cuda.device(q.device):
        # 1) metadata kernel (one thread per query), then the per-query main
        #    kernel (grid = nq, CLC): dQI, delta, QI fragments, CSR row/chunk
        #    counts, dKI zeroing
        main(
            q.view(nq * TEACHER_HEADS, TEACHER_DIM),
            k.view(nk, TEACHER_DIM),
            lse.view(nq, TEACHER_HEADS),
            qi.view(nq * INDEX_HEADS, INDEX_DIM),
            ki.view(nk, INDEX_DIM),
            lsei.view(nq, INDEX_HEADS),
            topk.view(nq, TOPK_CAPACITY),
            lengths.view(nq),
            cu_q,
            cu_k,
            fragments,
            meta,
            dqi.view(nq * INDEX_HEADS, INDEX_DIM),
            delta,
            qi_fragments,
            scratch,
            ranks,
            dki.view(nk, INDEX_DIM),
            sm_scale,
            sm_scale_i,
            grad_scale,
            # warm L2 with the next tile's KI gather only once the gathered
            # K + KI rows exceed three quarters of L2 (the streamed Q tiles and
            # delta stores hold the rest); resident rows gain nothing from it
            int(4 * nk * (TEACHER_DIM + INDEX_DIM) * 2 > 3 * _l2_bytes(q.device)),
        )
        # 2) CSR offsets / cursors (one CTA per SCAN_CHUNK rows)
        scan_csr(scratch, offsets, cursors)
        # 3) CSR fill (one CTA per 32 queries)
        fill_csr(topk.view(nq, TOPK_CAPACITY), meta, offsets, ranks, entries)
        # 4) grouped dKI reduction (one CTA per 256 entries of the nq*128 bound)
        reduce_dki(
            offsets,
            entries,
            delta,
            qi_fragments,
            dki.view(nk, INDEX_DIM),
            grad_scale,
        )


def _make_fake_tensor(dtype, shape, stride_order, assumed_align: int = 16):
    return cute.runtime.make_fake_compact_tensor(
        dtype,
        shape,
        stride_order=stride_order,
        assumed_align=assumed_align,
    )


def _kernel_compile_key(
    capability: tuple[int, int],
    has_fragment_indices: bool = False,
    deterministic: bool = False,
    ignore_local_block: bool = False,
) -> tuple:
    """Return the stable identity and specialization of the fused kernel."""
    return (
        _KL_BWD_KERNEL_NAME,
        capability,
        cutlass.BFloat16,
        Float32,
        TEACHER_HEADS,
        INDEX_HEADS,
        TEACHER_DIM,
        INDEX_DIM,
        BLOCK_SIZE,
        TOPK_CAPACITY,
        has_fragment_indices,
        deterministic,
        ignore_local_block,
    )


def _postprocess_compile_key(capability: tuple[int, int]) -> tuple:
    """Return the static specialization key for the dKI postprocess."""
    return (
        "sparse_kl_dki_postprocess_sm100",
        capability,
        Float32,
        INDEX_DIM,
    )


def _writer_rank_compile_key(
    capability: tuple[int, int],
    has_fragment_indices: bool,
    ignore_local_block: bool = False,
) -> tuple:
    """Return the stable identity and specialization of the rank builder."""
    return (
        _WRITER_RANK_KERNEL_NAME,
        capability,
        BLOCK_SIZE,
        TOPK_CAPACITY,
        WRITER_RANK_NUM_WARPS,
        has_fragment_indices,
        ignore_local_block,
    )


def _compile_kernel(
    device: torch.device,
    has_fragment_indices: bool = False,
    deterministic: bool = False,
    ignore_local_block: bool = False,
):
    capability = torch.cuda.get_device_capability(device)
    key = _kernel_compile_key(
        capability, has_fragment_indices, deterministic, ignore_local_block
    )
    if key in _COMPILE_CACHE:
        return _COMPILE_CACHE[key]

    total_q = cute.sym_int64()
    total_k = cute.sym_int64()
    batch = cute.sym_int64()
    batch_plus_one = cute.sym_int64()
    bf16 = cutlass.BFloat16
    op = SparseKlLossBackwardSm100(
        bf16,
        Float32,
        deterministic=deterministic,
        ignore_local_block=ignore_local_block,
    )
    fake_q = _make_fake_tensor(
        bf16,
        (total_q, 1, TEACHER_HEADS, TEACHER_DIM),
        (3, 2, 1, 0),
    )
    fake_k = _make_fake_tensor(bf16, (total_k, 1, TEACHER_DIM), (2, 1, 0))
    fake_lse = _make_fake_tensor(
        Float32,
        (total_q, 1, TEACHER_HEADS),
        (2, 1, 0),
    )
    fake_qi = _make_fake_tensor(
        bf16,
        (total_q, 1, INDEX_HEADS, INDEX_DIM),
        (3, 2, 1, 0),
    )
    fake_ki = _make_fake_tensor(bf16, (total_k, 1, INDEX_DIM), (2, 1, 0))
    fake_lsei = _make_fake_tensor(
        Float32,
        (total_q, 1, INDEX_HEADS),
        (2, 1, 0),
    )
    fake_topk = _make_fake_tensor(
        Int32,
        (1, total_q, TOPK_CAPACITY),
        (2, 1, 0),
        assumed_align=4,
    )
    fake_topk_length = _make_fake_tensor(
        Int32,
        (1, total_q),
        (1, 0),
        assumed_align=4,
    )
    fake_cu_q = _make_fake_tensor(Int32, (batch_plus_one,), (0,), assumed_align=4)
    fake_cu_k = _make_fake_tensor(Int32, (batch_plus_one,), (0,), assumed_align=4)
    fake_fragment_indices = (
        _make_fake_tensor(
            Int32,
            (batch,),
            (0,),
            assumed_align=4,
        )
        if has_fragment_indices
        else None
    )
    fake_dqi = _make_fake_tensor(
        Float32,
        (total_q, 1, INDEX_HEADS, INDEX_DIM),
        (3, 2, 1, 0),
    )
    fake_dki = _make_fake_tensor(
        Float32,
        (total_k, 1, INDEX_DIM),
        (2, 1, 0),
    )
    if deterministic:
        fake_writer_rank = _make_fake_tensor(
            Int32,
            (1, total_q, TOPK_CAPACITY),
            (2, 1, 0),
            assumed_align=4,
        )
        fake_dki_semaphore = _make_fake_tensor(
            Int32,
            (total_k, DKI_SEMAPHORE_COLUMNS),
            (1, 0),
            assumed_align=4,
        )
    else:
        fake_writer_rank = None
        fake_dki_semaphore = None
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)

    compiled = compile_or_load(
        key,
        lambda: cute.compile(
            op,
            fake_q,
            fake_k,
            fake_lse,
            fake_qi,
            fake_ki,
            fake_lsei,
            fake_topk,
            fake_topk_length,
            fake_cu_q,
            fake_cu_k,
            fake_fragment_indices,
            fake_dqi,
            fake_dki,
            fake_writer_rank,
            fake_dki_semaphore,
            Float32(1.0),
            Float32(1.0),
            Float32(1.0),
            stream,
            options="--enable-tvm-ffi",
        ),
        log_prefix="sparse_kl_bwd_sm100",
    )
    _COMPILE_CACHE[key] = compiled
    return compiled


def _compile_writer_rank(
    device: torch.device,
    has_fragment_indices: bool = False,
    ignore_local_block: bool = False,
):
    capability = torch.cuda.get_device_capability(device)
    key = _writer_rank_compile_key(capability, has_fragment_indices, ignore_local_block)
    if key in _WRITER_RANK_COMPILE_CACHE:
        return _WRITER_RANK_COMPILE_CACHE[key]

    total_q = cute.sym_int64()
    total_k = cute.sym_int64()
    batch = cute.sym_int64()
    batch_plus_one = cute.sym_int64()
    op = SparseKlBackwardWriterRankSm100(
        block_size=BLOCK_SIZE,
        topk_capacity=TOPK_CAPACITY,
        ignore_local_block=ignore_local_block,
    )
    fake_topk = _make_fake_tensor(
        Int32,
        (1, total_q, TOPK_CAPACITY),
        (2, 1, 0),
        assumed_align=4,
    )
    fake_topk_length = _make_fake_tensor(
        Int32,
        (1, total_q),
        (1, 0),
        assumed_align=4,
    )
    fake_cu_q = _make_fake_tensor(Int32, (batch_plus_one,), (0,), assumed_align=4)
    fake_cu_k = _make_fake_tensor(Int32, (batch_plus_one,), (0,), assumed_align=4)
    fake_fragment_indices = (
        _make_fake_tensor(Int32, (batch,), (0,), assumed_align=4)
        if has_fragment_indices
        else None
    )
    fake_writer_rank = _make_fake_tensor(
        Int32,
        (1, total_q, TOPK_CAPACITY),
        (2, 1, 0),
        assumed_align=4,
    )
    fake_dki_semaphore = _make_fake_tensor(
        Int32,
        (total_k, DKI_SEMAPHORE_COLUMNS),
        (1, 0),
        assumed_align=4,
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    compiled = compile_or_load(
        key,
        lambda: cute.compile(
            op,
            fake_topk,
            fake_topk_length,
            fake_cu_q,
            fake_cu_k,
            fake_fragment_indices,
            fake_writer_rank,
            fake_dki_semaphore,
            stream,
            options="--enable-tvm-ffi",
        ),
        log_prefix="sparse_kl_bwd_writer_rank_sm100",
    )
    _WRITER_RANK_COMPILE_CACHE[key] = compiled
    return compiled


def _compile_dki_postprocess(device: torch.device):
    capability = torch.cuda.get_device_capability(device)
    key = _postprocess_compile_key(capability)
    if key in _POSTPROCESS_COMPILE_CACHE:
        return _POSTPROCESS_COMPILE_CACHE[key]

    total_k = cute.sym_int64()
    fake_dki = _make_fake_tensor(
        Float32,
        (total_k, 1, INDEX_DIM),
        (2, 1, 0),
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    op = SparseKlLossDkiPostprocessSm100(Float32, INDEX_DIM)
    compiled = compile_or_load(
        key,
        lambda: cute.compile(
            op,
            fake_dki,
            Float32(1.0),
            stream,
            options="--enable-tvm-ffi",
        ),
        log_prefix="sparse_kl_dki_postprocess_sm100",
    )
    _POSTPROCESS_COMPILE_CACHE[key] = compiled
    return compiled


def _validate_fragment_indices(
    fragment_indices: Optional[torch.Tensor],
    cu_seqlens_q: torch.Tensor,
    reference: torch.Tensor,
) -> None:
    """Validate optional shared-K fragment metadata without a device sync."""
    if fragment_indices is None:
        return
    if fragment_indices.dtype != torch.int32:
        raise TypeError("fragment_indices must be INT32")
    if (
        fragment_indices.ndim != 1
        or fragment_indices.shape[0] != cu_seqlens_q.shape[0] - 1
    ):
        raise ValueError("fragment_indices must have shape [B]")
    if fragment_indices.device != reference.device:
        raise ValueError("fragment_indices must be on the same device as q")
    if not fragment_indices.is_contiguous():
        raise ValueError("fragment_indices must be contiguous")


def _normalize_and_validate(
    q: torch.Tensor,
    k: torch.Tensor,
    lse: torch.Tensor,
    qi: torch.Tensor,
    ki: torch.Tensor,
    lsei: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_length: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    dqi: torch.Tensor,
    dki: torch.Tensor,
    fragment_indices: Optional[torch.Tensor],
    cu_seqlens_ki: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not torch.cuda.is_available() or q.device.type != "cuda":
        raise RuntimeError("SM100 CuTe KL backward requires a CUDA tensor")
    tensors = (
        k,
        lse,
        qi,
        ki,
        lsei,
        topk_idx,
        topk_length,
        cu_seqlens_q,
        cu_seqlens_k,
        dqi,
        dki,
    )
    if any(t.device != q.device for t in tensors):
        raise ValueError("all KL backward tensors must be on the same device")
    if any(
        not t.is_contiguous()
        for t in (q, k, lse, qi, ki, lsei, topk_idx, topk_length, dqi, dki)
    ):
        raise ValueError("all dense and sparse KL tensors must be contiguous")
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16:
        raise TypeError("q and k must be BF16")
    if qi.dtype != torch.bfloat16 or ki.dtype != torch.bfloat16:
        raise TypeError("qi and ki must be BF16")
    if any(t.dtype != torch.float32 for t in (lse, lsei, dqi, dki)):
        raise TypeError("lse, lsei, dqi, and dki must be FP32")
    if any(
        t.dtype != torch.int32
        for t in (topk_idx, topk_length, cu_seqlens_q, cu_seqlens_k)
    ):
        raise TypeError("topk metadata and cu_seqlens must be INT32")

    if q.ndim == 3:
        if tuple(q.shape[1:]) != (TEACHER_HEADS, TEACHER_DIM):
            raise ValueError("3D q must have shape [total_q, 128, 256]")
        q = q.view(q.shape[0], 1, TEACHER_HEADS, TEACHER_DIM)
    elif q.ndim != 4 or tuple(q.shape[1:]) != (1, TEACHER_HEADS, TEACHER_DIM):
        raise ValueError("q must have shape [total_q, 1, 128, 256]")
    total_q = q.shape[0]
    total_k = k.shape[0]
    if tuple(k.shape[1:]) != (1, TEACHER_DIM):
        raise ValueError("k must have shape [total_k, 1, 256]")
    if qi.ndim == 3:
        if tuple(qi.shape[1:]) != (INDEX_HEADS, INDEX_DIM):
            raise ValueError("3D qi must have shape [total_q, 16, 128]")
        qi = qi.view(total_q, 1, INDEX_HEADS, INDEX_DIM)
    elif qi.ndim != 4 or tuple(qi.shape[1:]) != (1, INDEX_HEADS, INDEX_DIM):
        raise ValueError("qi must have shape [total_q, 1, 16, 128]")
    ki_rows = total_k if cu_seqlens_ki is None else ki.shape[0]
    if tuple(ki.shape) != (ki_rows, 1, INDEX_DIM):
        raise ValueError(
            "ki must have shape [KI rows, 1, 128]; compact rows follow cu_seqlens_ki"
        )
    if lse.ndim == 2:
        if tuple(lse.shape) != (total_q, TEACHER_HEADS):
            raise ValueError("lse must have shape [total_q, 128]")
        lse = lse.view(total_q, 1, TEACHER_HEADS)
    elif tuple(lse.shape) != (total_q, 1, TEACHER_HEADS):
        raise ValueError("lse must have shape [total_q, 1, 128]")
    if lsei.ndim == 2:
        if tuple(lsei.shape) != (total_q, INDEX_HEADS):
            raise ValueError("lsei must have shape [total_q, 16]")
        lsei = lsei.view(total_q, 1, INDEX_HEADS)
    elif tuple(lsei.shape) != (total_q, 1, INDEX_HEADS):
        raise ValueError("lsei must have shape [total_q, 1, 16]")
    if tuple(topk_idx.shape) != (1, total_q, TOPK_CAPACITY):
        raise ValueError("topk_idx must have shape [1, total_q, 128]")
    if tuple(topk_length.shape) != (1, total_q):
        raise ValueError("topk_length must have shape [1, total_q]")
    if tuple(dqi.shape) == (total_q, INDEX_HEADS, INDEX_DIM):
        dqi = dqi.view(total_q, 1, INDEX_HEADS, INDEX_DIM)
    elif tuple(dqi.shape) != (total_q, 1, INDEX_HEADS, INDEX_DIM):
        raise ValueError("dqi must have shape [total_q, 16, 128]")
    if tuple(dki.shape) != (ki_rows, 1, INDEX_DIM):
        raise ValueError("dki must have the same shape as ki")
    if cu_seqlens_q.ndim != 1 or cu_seqlens_k.ndim != 1:
        raise ValueError("cu_seqlens_q and cu_seqlens_k must be one-dimensional")
    if cu_seqlens_q.numel() != cu_seqlens_k.numel():
        raise ValueError("cu_seqlens_q and cu_seqlens_k must describe the same batch")
    if cu_seqlens_q.numel() < 2:
        raise ValueError("the varlen path requires at least one batch")
    _validate_fragment_indices(fragment_indices, cu_seqlens_q, q)
    if cu_seqlens_ki is not None:
        if cu_seqlens_ki.dtype != torch.int32:
            raise TypeError("cu_seqlens_ki must be INT32")
        if cu_seqlens_ki.device != q.device:
            raise ValueError("cu_seqlens_ki must be on the same device as q")
        if (
            cu_seqlens_ki.shape != cu_seqlens_q.shape
            or not cu_seqlens_ki.is_contiguous()
        ):
            raise ValueError("cu_seqlens_ki must be contiguous with shape [B + 1]")
        if total_q <= 0:
            raise ValueError("compact KL requires at least one query")
        if not cu_seqlens_q.is_contiguous() or not cu_seqlens_k.is_contiguous():
            raise ValueError("compact KL sequence offsets must be contiguous")
        if any(t.data_ptr() % 16 for t in (q, k, qi, ki, lse, lsei, dqi, dki)):
            raise ValueError("compact KL operands must have 16-byte aligned storage")
    return q, lse, qi, lsei, dqi


def sparse_kl_bwd_cute_out(
    q: torch.Tensor,
    k: torch.Tensor,
    lse: torch.Tensor,
    qi: torch.Tensor,
    ki: torch.Tensor,
    lsei: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_length: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    dqi: torch.Tensor,
    dki: torch.Tensor,
    *,
    sm_scale: Optional[float] = None,
    sm_scale_i: Optional[float] = None,
    loss_coeff: float = 1.0,
    method: str = "2-k",
    deterministic: bool = False,
    fragment_indices: Optional[torch.Tensor] = None,
    ignore_local_block: bool = False,
    cu_seqlens_ki: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch the true-varlen CuTe KL backward kernel.

    ``fragment_indices[b]`` optionally redirects fragment ``b`` to the shared
    physical K start ``cu_seqlens_k[fragment_indices[b]]``. Its K endpoint
    remains ``cu_seqlens_k[b + 1]``. Deterministic mode orders every dKI
    contribution by global query index across all fragments sharing that K.
    ``ignore_local_block=True`` drops each query's current block, the last
    valid top-k entry when selected, from the KL set; ``lse`` and ``lsei``
    must then be the matching nonlocal LSEs. Optional ``cu_seqlens_ki``
    selects compact KI: four logical KV tokens share one center, and dKI
    has the same physical center layout as KI.
    """
    if method not in ("1-k", "2-k"):
        raise ValueError('method must be "1-k" or "2-k"')
    if cu_seqlens_ki is None and method == "2-k" and deterministic:
        raise ValueError('deterministic=True requires method="1-k"')
    if type(ignore_local_block) is not bool:
        raise TypeError("ignore_local_block must be a Python bool")
    if type(deterministic) is not bool:
        raise TypeError("deterministic must be a Python bool")
    q, lse, qi, lsei, dqi_view = _normalize_and_validate(
        q,
        k,
        lse,
        qi,
        ki,
        lsei,
        topk_idx,
        topk_length,
        cu_seqlens_q,
        cu_seqlens_k,
        dqi,
        dki,
        fragment_indices,
        cu_seqlens_ki,
    )
    sm_scale = TEACHER_DIM**-0.5 if sm_scale is None else float(sm_scale)
    sm_scale_i = INDEX_DIM**-0.5 if sm_scale_i is None else float(sm_scale_i)
    grad_scale = sm_scale_i * float(loss_coeff) / q.shape[0]
    if cu_seqlens_ki is not None:
        if method == "1-k":
            from msa_v2.kl.compact_fused import sparse_kl_backward
            runner = sparse_kl_backward
            options = {"deterministic": deterministic}
        else:
            from msa_v2.kl.compact_two_stage import run_bounded
            runner = run_bounded
            options = {"deterministic": deterministic}
        runner(
            q,
            k,
            lse,
            qi,
            ki,
            lsei,
            topk_idx,
            topk_length,
            cu_seqlens_q,
            cu_seqlens_k,
            fragment_indices,
            cu_seqlens_ki,
            dqi_view,
            dki,
            ignore_local_block=ignore_local_block,
            sm_scale=sm_scale,
            sm_scale_i=sm_scale_i,
            loss_coeff=loss_coeff,
            **options,
        )
        return dqi, dki
    if method == "2-k":
        _run_two_stage(
            q,
            k,
            lse,
            qi,
            ki,
            lsei,
            topk_idx,
            topk_length,
            cu_seqlens_q,
            cu_seqlens_k,
            fragment_indices,
            dqi_view,
            dki,
            sm_scale,
            sm_scale_i,
            grad_scale,
            ignore_local_block,
        )
        return dqi, dki
    writer_rank = None
    dki_semaphore = None
    compiled_writer_rank = None
    if deterministic:
        writer_rank = torch.empty_like(topk_idx, dtype=torch.int32)
        dki_semaphore = torch.zeros(
            (k.shape[0], DKI_SEMAPHORE_COLUMNS),
            dtype=torch.int32,
            device=q.device,
        )
        compiled_writer_rank = _compile_writer_rank(
            q.device,
            fragment_indices is not None,
            ignore_local_block,
        )
    compiled = _compile_kernel(
        q.device,
        fragment_indices is not None,
        deterministic,
        ignore_local_block,
    )
    compiled_postprocess = _compile_dki_postprocess(q.device)
    if deterministic:
        compiled_writer_rank(
            topk_idx,
            topk_length,
            cu_seqlens_q,
            cu_seqlens_k,
            fragment_indices,
            writer_rank,
            dki_semaphore,
        )
    compiled(
        q,
        k,
        lse,
        qi,
        ki,
        lsei,
        topk_idx,
        topk_length,
        cu_seqlens_q,
        cu_seqlens_k,
        fragment_indices,
        dqi_view,
        dki,
        writer_rank,
        dki_semaphore,
        sm_scale,
        sm_scale_i,
        grad_scale,
    )
    compiled_postprocess(dki, grad_scale)
    return dqi, dki


def sparse_kl_bwd_cute(
    q: torch.Tensor,
    k: torch.Tensor,
    lse: torch.Tensor,
    qi: torch.Tensor,
    ki: torch.Tensor,
    lsei: torch.Tensor,
    topk_idx: torch.Tensor,
    topk_length: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    sm_scale: Optional[float] = None,
    sm_scale_i: Optional[float] = None,
    loss_coeff: float = 1.0,
    method: str = "2-k",
    deterministic: bool = False,
    fragment_indices: Optional[torch.Tensor] = None,
    ignore_local_block: bool = False,
    cu_seqlens_ki: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate outputs and run the selected CuTe KL backward implementation.

    See :func:`sparse_kl_bwd_cute_out` for the shared-K fragment contract.
    """
    total_q = q.shape[0]
    total_k = k.shape[0] if cu_seqlens_ki is None else ki.shape[0]
    dqi = torch.empty(
        (total_q, INDEX_HEADS, INDEX_DIM),
        dtype=torch.float32,
        device=q.device,
    )
    allocate_dki = torch.zeros if method == "1-k" and cu_seqlens_ki is None else torch.empty
    dki = allocate_dki(
        (total_k, 1, INDEX_DIM),
        dtype=torch.float32,
        device=q.device,
    )
    return sparse_kl_bwd_cute_out(
        q,
        k,
        lse,
        qi,
        ki,
        lsei,
        topk_idx,
        topk_length,
        cu_seqlens_q,
        cu_seqlens_k,
        dqi,
        dki,
        sm_scale=sm_scale,
        sm_scale_i=sm_scale_i,
        loss_coeff=loss_coeff,
        method=method,
        deterministic=deterministic,
        fragment_indices=fragment_indices,
        ignore_local_block=ignore_local_block,
        cu_seqlens_ki=cu_seqlens_ki,
    )


__all__ = [
    "sparse_kl_bwd_cute",
    "sparse_kl_bwd_cute_out",
]
