"""SM100 Pro BF16 and FP8 sparse attention interface for the MSA v2 configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64

from msa_v2._common.aot_cache import compile_or_load
from msa_v2._common.cute_dsl_utils import torch2cute_dtype_map
from msa_v2.attention.bwd import fp8_probability
from msa_v2.attention.bwd.atten_bwd_sm100 import SparseAttentionBackwardSm100
from msa_v2.attention.bwd.postprocess import SparseAttentionBackwardDkvPostprocessSm100
from msa_v2.attention.bwd.preprocess import SparseAttentionBackwardPreprocessSm100
from msa_v2.attention.bwd.write_order import SparseAttentionBackwardWriteOrderSm100
from msa_v2.attention.fwd.atten_fwd_sm100 import SparseAttentionForwardSm100
from msa_v2.attention.fwd.atten_fwd_fp8_sm100 import SparseAttentionForwardSm100Fp8


HEAD_DIM = 256
HEAD_DIM_V = 192
SUPPORTED_HEAD_DIM_V = (HEAD_DIM_V,)
QHEAD_PER_KV = 128
N_BLOCK_SIZE = 128
SPARSE_BLOCK_SIZE = 16
TOPK_CAPACITY = 128
SUPPORTED_SPARSE_BLOCK_SIZES = (SPARSE_BLOCK_SIZE,)
M_BLOCK_SIZE_BWD = 128
N_BLOCK_SIZE_BWD = 64

_FWD_COMPILE_CACHE: dict[tuple, object] = {}
_FP8_FWD_COMPILE_CACHE: dict[tuple, object] = {}
_BWD_ATTENTION_COMPILE_CACHE: dict[tuple, object] = {}
_BWD_DKV_POST_COMPILE_CACHE: dict[tuple, object] = {}
_BWD_PRE_COMPILE_CACHE: dict[tuple, object] = {}
_BWD_WRITE_ORDER_COMPILE_CACHE: dict[tuple, object] = {}
_SUPPORTED_FWD_DTYPES = (torch.bfloat16,)
_SUPPORTED_FP8_FWD_DTYPES = (torch.float8_e4m3fn,)
_DTYPE_SHORT_NAMES = {torch.bfloat16: "bf16", torch.float8_e4m3fn: "fp8 (e4m3)"}


def _normalize_head_dim_v(head_dim_v: Optional[int]) -> int:
    value = HEAD_DIM_V if head_dim_v is None else int(head_dim_v)
    if value not in SUPPORTED_HEAD_DIM_V:
        supported = ", ".join(str(dim) for dim in SUPPORTED_HEAD_DIM_V)
        raise ValueError(f"head_dim_v must be one of {{{supported}}}, got {value}")
    return value


def _normalize_sparse_attn_p_mode(sparse_attn_p_mode: str) -> str:
    if not isinstance(sparse_attn_p_mode, str):
        raise TypeError(
            "sparse_attn_p_mode must be a string, "
            f"got {type(sparse_attn_p_mode).__name__}"
        )
    mode = sparse_attn_p_mode.strip().lower()
    if mode not in ("", "fp8"):
        raise ValueError(
            "sparse_attn_p_mode must be '' or 'fp8', "
            f"got {sparse_attn_p_mode!r}"
        )
    return mode


@dataclass(frozen=True)
class _BwdBackend:
    name: str
    qhead_per_kv: int
    tile_m: int
    tile_n: int
    attention_cls: type
    postprocess_cls: type
    nvtx_name: str


_BWD_BACKENDS: dict[int, _BwdBackend] = {
    QHEAD_PER_KV: _BwdBackend(
        name="gqa128_m128n64",
        qhead_per_kv=128,
        tile_m=M_BLOCK_SIZE_BWD,
        tile_n=N_BLOCK_SIZE_BWD,
        attention_cls=SparseAttentionBackwardSm100,
        postprocess_cls=SparseAttentionBackwardDkvPostprocessSm100,
        nvtx_name="Bwd_SparseAttn_Pro",
    ),
}


def _make_fake_tensor(dtype, shape, *, stride_order, assumed_align: int = 16):
    return cute.runtime.make_fake_compact_tensor(
        dtype,
        shape,
        stride_order=stride_order,
        assumed_align=assumed_align,
    )


def _validate_ignore_local_block(ignore_local_block: bool, return_lse: bool) -> None:
    """Public flag contract: a Python bool that requires the full LSE."""
    if type(ignore_local_block) is not bool:
        raise TypeError("ignore_local_block must be a Python bool")
    if ignore_local_block and not return_lse:
        raise ValueError("ignore_local_block=True requires return_lse=True")


def _pack_fwd_outputs(
    out: torch.Tensor,
    lse: Optional[torch.Tensor],
    nonlocal_lse: Optional[torch.Tensor],
    *,
    return_lse: bool,
    ignore_local_block: bool,
) -> (
    torch.Tensor
    | tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Pack forward outputs to the public arity contract.

    The caller's flags decide the arity; the allocated outputs must agree.
    """
    if not return_lse:
        return out
    if lse is None:
        raise RuntimeError(
            "internal error: return_lse requested but LSE was not allocated"
        )
    if (nonlocal_lse is not None) != ignore_local_block:
        raise RuntimeError(
            "internal error: nonlocal LSE allocation does not match "
            f"ignore_local_block={ignore_local_block}"
        )
    if ignore_local_block:
        return out, lse, nonlocal_lse
    return out, lse


def _fake_lse_tensor(total_q: int, h_q: int):
    return _make_fake_tensor(
        Float32,
        (total_q, h_q),
        stride_order=(1, 0),
        assumed_align=4,
    )


def _compile_sparse_attn_fwd(
    *,
    q: torch.Tensor,
    kv: torch.Tensor,
    topK_indices: torch.Tensor,
    topK_length: torch.Tensor,
    sparse_block_size: int,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    fragment_indices: Optional[torch.Tensor],
    page_table: Optional[torch.Tensor],
    out: torch.Tensor,
    lse: Optional[torch.Tensor],
    nonlocal_lse: Optional[torch.Tensor] = None,
    use_clc_scheduler: bool = True,
    use_causal_lpt: bool = True,
):
    q_dtype = torch2cute_dtype_map[q.dtype]
    kv_dtype = torch2cute_dtype_map[kv.dtype]
    o_dtype = torch2cute_dtype_map[out.dtype]
    head_dim_v = _normalize_head_dim_v(int(out.shape[-1]))
    h_q_value = int(q.shape[1])
    h_kv_value = int(kv.shape[1])
    topk_capacity = int(topK_indices.shape[-1])
    enable_causal_topk_reorder = False
    target_scheduler_config = (
        sparse_block_size == 16
        and topk_capacity == 128
        and head_dim_v == 192
        and h_q_value == h_kv_value * QHEAD_PER_KV
    )
    use_clc_scheduler = use_clc_scheduler and target_scheduler_config
    use_causal_lpt = use_causal_lpt and target_scheduler_config
    device_capability = torch.cuda.get_device_capability(q.device)
    use_tmem_load_reduce = device_capability == (10, 3)
    if page_table is not None:
        raise ValueError("SM100 pro forward currently supports only flat KV")
    has_lse = lse is not None
    has_nonlocal_lse = nonlocal_lse is not None
    key = (
        "sparse_forward_sm100_pro_varlen",
        q_dtype,
        kv_dtype,
        o_dtype,
        bool(has_lse),
        has_nonlocal_lse,
        sparse_block_size,
        head_dim_v,
        enable_causal_topk_reorder,
        topk_capacity,
        h_q_value,
        h_kv_value,
        fragment_indices is not None,
        use_clc_scheduler,
        use_causal_lpt,
        use_tmem_load_reduce,
        device_capability,
    )
    if key not in _FWD_COMPILE_CACHE:

        def _do_compile():
            total_q = cute.sym_int64()
            total_k = cute.sym_int64()
            batch = cute.sym_int64()
            batch_plus_one = cute.sym_int64()
            kernel = SparseAttentionForwardSm100(
                head_dim=HEAD_DIM,
                head_dim_v=head_dim_v,
                qhead_per_kvhead=QHEAD_PER_KV,
                n_block_size=N_BLOCK_SIZE,
                sparse_block_size=sparse_block_size,
                use_clc_scheduler=use_clc_scheduler,
                use_causal_lpt=use_causal_lpt,
                use_tmem_load_reduce=use_tmem_load_reduce,
            )
            fake_q = _make_fake_tensor(
                q_dtype,
                (total_q, h_q_value, HEAD_DIM),
                stride_order=(2, 1, 0),
            )
            fake_kv = _make_fake_tensor(
                kv_dtype,
                (total_k, h_kv_value, HEAD_DIM),
                stride_order=(2, 1, 0),
            )
            fake_topK_indices = _make_fake_tensor(
                Int32,
                (h_kv_value, total_q, topk_capacity),
                stride_order=(2, 1, 0),
                assumed_align=4,
            )
            fake_topK_length = _make_fake_tensor(
                Int32,
                (h_kv_value, total_q),
                stride_order=(1, 0),
                assumed_align=4,
            )
            fake_o = _make_fake_tensor(
                o_dtype,
                (total_q, h_q_value, head_dim_v),
                stride_order=(2, 1, 0),
            )
            fake_lse = _fake_lse_tensor(total_q, h_q_value) if has_lse else None
            fake_nonlocal_lse = (
                _fake_lse_tensor(total_q, h_q_value) if has_nonlocal_lse else None
            )
            fake_cu_q = _make_fake_tensor(
                Int32, (batch_plus_one,), stride_order=(0,), assumed_align=4
            )
            fake_cu_k = _make_fake_tensor(
                Int32, (batch_plus_one,), stride_order=(0,), assumed_align=4
            )
            fake_fragment_indices = (
                _make_fake_tensor(
                    Int32,
                    (batch,),
                    stride_order=(0,),
                    assumed_align=4,
                )
                if fragment_indices is not None
                else None
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                kernel,
                fake_q,
                fake_kv,
                fake_topK_indices,
                fake_topK_length,
                fake_o,
                fake_lse,
                fake_nonlocal_lse,
                Float32(1.0),
                fake_cu_q,
                fake_cu_k,
                fake_fragment_indices,
                stream,
                options="--enable-tvm-ffi",
            )

        _FWD_COMPILE_CACHE[key] = compile_or_load(
            key, _do_compile, log_prefix="sparse_fwd_sm100_pro"
        )
    return _FWD_COMPILE_CACHE[key]


def _compile_sparse_attn_fp8_fwd(
    *,
    q: torch.Tensor,
    kv: torch.Tensor,
    topK_indices: torch.Tensor,
    topK_length: torch.Tensor,
    sparse_block_size: int,
    fragment_indices: Optional[torch.Tensor],
    out: torch.Tensor,
    lse: Optional[torch.Tensor],
    single_sequence_direct_map: bool,
    nonlocal_lse: Optional[torch.Tensor] = None,
):
    q_dtype = torch2cute_dtype_map[q.dtype]
    kv_dtype = torch2cute_dtype_map[kv.dtype]
    o_dtype = torch2cute_dtype_map[out.dtype]
    head_dim_v = _normalize_head_dim_v(int(out.shape[-1]))
    h_q_value = int(q.shape[1])
    h_kv_value = int(kv.shape[1])
    topk_capacity = int(topK_indices.shape[-1])
    device_capability = torch.cuda.get_device_capability(q.device)
    has_lse = lse is not None
    has_nonlocal_lse = nonlocal_lse is not None
    key = (
        "sparse_forward_sm100_fp8_varlen",
        q_dtype,
        kv_dtype,
        o_dtype,
        bool(has_lse),
        has_nonlocal_lse,
        sparse_block_size,
        head_dim_v,
        topk_capacity,
        h_q_value,
        h_kv_value,
        fragment_indices is not None,
        single_sequence_direct_map,
        device_capability,
    )
    if key not in _FP8_FWD_COMPILE_CACHE:

        def _do_compile():
            total_q = cute.sym_int64()
            total_k = cute.sym_int64()
            batch = cute.sym_int64()
            batch_plus_one = cute.sym_int64()
            # One sequence without a fragment map takes the scheduler's direct
            # tile->row map; every other launch runs the same kernel with the
            # per-tile batch search.
            kernel = SparseAttentionForwardSm100Fp8(
                head_dim=HEAD_DIM,
                head_dim_v=head_dim_v,
                qhead_per_kvhead=QHEAD_PER_KV,
                n_block_size=N_BLOCK_SIZE,
                sparse_block_size=sparse_block_size,
                single_sequence_direct_map=single_sequence_direct_map,
                use_tmem_load_reduce=device_capability == (10, 3),
            )
            fake_q = _make_fake_tensor(
                q_dtype,
                (total_q, h_q_value, HEAD_DIM),
                stride_order=(2, 1, 0),
            )
            fake_kv = _make_fake_tensor(
                kv_dtype,
                (total_k, h_kv_value, HEAD_DIM),
                stride_order=(2, 1, 0),
            )
            # The kernel loads each top-k row with 128-bit vectors, so the
            # compiled artifact assumes 16-byte alignment.
            fake_topK_indices = _make_fake_tensor(
                Int32,
                (h_kv_value, total_q, topk_capacity),
                stride_order=(2, 1, 0),
                assumed_align=16,
            )
            fake_topK_length = _make_fake_tensor(
                Int32,
                (h_kv_value, total_q),
                stride_order=(1, 0),
                assumed_align=4,
            )
            fake_o = _make_fake_tensor(
                o_dtype,
                (total_q, h_q_value, head_dim_v),
                stride_order=(2, 1, 0),
            )
            fake_lse = _fake_lse_tensor(total_q, h_q_value) if has_lse else None
            fake_nonlocal_lse = (
                _fake_lse_tensor(total_q, h_q_value) if has_nonlocal_lse else None
            )
            fake_cu_q = _make_fake_tensor(
                Int32, (batch_plus_one,), stride_order=(0,), assumed_align=4
            )
            fake_cu_k = _make_fake_tensor(
                Int32, (batch_plus_one,), stride_order=(0,), assumed_align=4
            )
            fake_fragment_indices = (
                _make_fake_tensor(
                    Int32,
                    (batch,),
                    stride_order=(0,),
                    assumed_align=4,
                )
                if fragment_indices is not None
                else None
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                kernel,
                fake_q,
                fake_kv,
                fake_topK_indices,
                fake_topK_length,
                fake_o,
                fake_lse,
                fake_nonlocal_lse,
                Float32(1.0),
                fake_cu_q,
                fake_cu_k,
                fake_fragment_indices,
                stream,
                options="--enable-tvm-ffi --opt-level 3",
            )

        _FP8_FWD_COMPILE_CACHE[key] = compile_or_load(
            key, _do_compile, log_prefix="sparse_fwd_sm100_fp8"
        )
    return _FP8_FWD_COMPILE_CACHE[key]


def _compile_bwd_dkv_postprocess(
    *,
    dkv: torch.Tensor,
    backend: _BwdBackend,
    fragment_indices: Optional[torch.Tensor],
):
    dkv_dtype = torch2cute_dtype_map[dkv.dtype]
    device_capability = torch.cuda.get_device_capability(dkv.device)
    key = (
        "sm100_bwd_hd256_sparse_dkv_postprocess",
        backend.name,
        dkv_dtype,
        fragment_indices is not None,
        device_capability,
    )
    if key not in _BWD_DKV_POST_COMPILE_CACHE:

        def _do_compile():
            h_kv = cute.sym_int64()
            accum_elems = cute.sym_int64()
            total_k = cute.sym_int64()
            batch = cute.sym_int64()
            batch_plus_one = cute.sym_int64()
            kernel = backend.postprocess_cls(
                dtype=dkv_dtype,
                head_dim=HEAD_DIM,
                tile_n=backend.tile_n,
                num_threads=256,
            )
            fake_dkv_accum = _make_fake_tensor(
                Float32,
                (h_kv, accum_elems),
                stride_order=(1, 0),
                assumed_align=16,
            )
            fake_dkv = _make_fake_tensor(
                dkv_dtype,
                (total_k, h_kv, HEAD_DIM),
                stride_order=(2, 1, 0),
            )
            fake_cu_k = _make_fake_tensor(
                Int32,
                (batch_plus_one,),
                stride_order=(0,),
                assumed_align=4,
            )
            fake_fragment_indices = (
                _make_fake_tensor(
                    Int32,
                    (batch,),
                    stride_order=(0,),
                    assumed_align=4,
                )
                if fragment_indices is not None
                else None
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                kernel,
                fake_dkv_accum,
                fake_dkv,
                Float32(1.0),
                fake_cu_k,
                fake_fragment_indices,
                Int32(1),
                stream,
                options="--enable-tvm-ffi",
            )

        _BWD_DKV_POST_COMPILE_CACHE[key] = compile_or_load(
            key, _do_compile, log_prefix=f"bwd_dkv_post_{backend.name}"
        )
    return _BWD_DKV_POST_COMPILE_CACHE[key]


def _compile_bwd_preprocess(
    *,
    out: torch.Tensor,
    backend: _BwdBackend,
):
    out_dtype = torch2cute_dtype_map[out.dtype]
    head_dim_v = _normalize_head_dim_v(int(out.shape[-1]))
    device_capability = torch.cuda.get_device_capability(out.device)
    key = (
        "sm100_bwd_hd256_pro_preprocess",
        backend.name,
        out_dtype,
        head_dim_v,
        device_capability,
    )
    if key not in _BWD_PRE_COMPILE_CACHE:

        def _do_compile():
            total_q = cute.sym_int64()
            packed_total_q = cute.sym_int64()
            h_q = cute.sym_int64()
            h_kv = cute.sym_int64()
            batch_plus_one = cute.sym_int64()
            kernel = SparseAttentionBackwardPreprocessSm100(
                dtype=out_dtype,
                head_dim=head_dim_v,
                tile_m=backend.tile_m,
                qhead_per_kvhead=backend.qhead_per_kv,
                num_threads=256,
            )
            fake_o = _make_fake_tensor(
                out_dtype, (total_q, h_q, head_dim_v), stride_order=(2, 1, 0)
            )
            fake_do = _make_fake_tensor(
                out_dtype, (total_q, h_q, head_dim_v), stride_order=(2, 1, 0)
            )
            fake_dpsum = _make_fake_tensor(
                Float32, (h_kv, packed_total_q), stride_order=(1, 0), assumed_align=4
            )
            fake_lse = _make_fake_tensor(
                Float32, (total_q, h_q), stride_order=(1, 0), assumed_align=4
            )
            fake_lse_log2 = _make_fake_tensor(
                Float32, (h_kv, packed_total_q), stride_order=(1, 0), assumed_align=4
            )
            fake_topk_length = _make_fake_tensor(
                Int32, (h_kv, total_q), stride_order=(1, 0), assumed_align=4
            )
            fake_cu_q = _make_fake_tensor(
                Int32, (batch_plus_one,), stride_order=(0,), assumed_align=4
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                kernel,
                fake_o,
                fake_do,
                fake_dpsum,
                fake_lse,
                fake_lse_log2,
                fake_topk_length,
                fake_cu_q,
                stream,
                options="--enable-tvm-ffi",
            )

        _BWD_PRE_COMPILE_CACHE[key] = compile_or_load(
            key, _do_compile, log_prefix=f"bwd_preprocess_{backend.name}"
        )
    return _BWD_PRE_COMPILE_CACHE[key]


def _compile_bwd_write_order(
    *,
    sparse_block_size: int,
    device: torch.device,
    has_fragment_indices: bool,
):
    device_capability = torch.cuda.get_device_capability(device)
    key = (
        "sm100_pro_bwd_write_order",
        sparse_block_size,
        has_fragment_indices,
        device_capability,
    )
    if key not in _BWD_WRITE_ORDER_COMPILE_CACHE:

        def _do_compile():
            h_kv = cute.sym_int64()
            total_q = cute.sym_int64()
            topK_capacity = cute.sym_int64()
            batch = cute.sym_int64()
            batch_plus_one = cute.sym_int64()
            num_sync_units = cute.sym_int64()
            q_word_capacity = cute.sym_int64()
            kernel = SparseAttentionBackwardWriteOrderSm100(
                sparse_block_size=sparse_block_size,
                is_causal=True,
            )
            fake_topK_indices = _make_fake_tensor(
                Int32,
                (h_kv, total_q, topK_capacity),
                stride_order=(2, 1, 0),
                assumed_align=4,
            )
            fake_topK_length = _make_fake_tensor(
                Int32, (h_kv, total_q), stride_order=(1, 0), assumed_align=4
            )
            fake_cu = _make_fake_tensor(
                Int32, (batch_plus_one,), stride_order=(0,), assumed_align=4
            )
            fake_fragment_indices = (
                _make_fake_tensor(
                    Int32,
                    (batch,),
                    stride_order=(0,),
                    assumed_align=4,
                )
                if has_fragment_indices
                else None
            )
            fake_write_order = _make_fake_tensor(
                Int64,
                (h_kv, num_sync_units, q_word_capacity),
                stride_order=(2, 1, 0),
                assumed_align=8,
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            return cute.compile(
                kernel,
                fake_topK_indices,
                fake_topK_length,
                fake_cu,
                fake_cu,
                fake_fragment_indices,
                fake_write_order,
                Int32(1),
                stream,
                options="--enable-tvm-ffi",
            )

        _BWD_WRITE_ORDER_COMPILE_CACHE[key] = compile_or_load(
            key, _do_compile, log_prefix=f"bwd_write_order_bs{sparse_block_size}"
        )
    return _BWD_WRITE_ORDER_COMPILE_CACHE[key]


def _compile_sparse_attn_bwd(
    *,
    q: torch.Tensor,
    kv: torch.Tensor,
    dout: torch.Tensor,
    topK_indices: torch.Tensor,
    topK_length: torch.Tensor,
    sparse_block_size: int,
    dq: torch.Tensor,
    dkv_accum: torch.Tensor,
    backend: _BwdBackend,
    deterministic: bool,
    fragment_indices: Optional[torch.Tensor],
    sparse_attn_p_mode: str,
    fuse_preprocess: bool = False,
    persistent: bool = False,
):
    q_dtype = torch2cute_dtype_map[q.dtype]
    head_dim_v = _normalize_head_dim_v(int(dout.shape[-1]))
    device_capability = torch.cuda.get_device_capability(q.device)
    key = (
        "sm100_bwd_hd256_sparse_zero_dq_tma",
        backend.name,
        q_dtype,
        sparse_block_size,
        head_dim_v,
        deterministic,
        fragment_indices is not None,
        device_capability,
    )
    if sparse_attn_p_mode:
        topk_capacity_value = int(topK_indices.shape[-1])
        p_stats_regions = fp8_probability.get_workspace_regions(
            topk_capacity_value
        )
        key += (
            "sparse_attn_p_mode",
            sparse_attn_p_mode,
            "lazy_rebase_4p6_bias4_v1",
            topk_capacity_value,
            p_stats_regions,
        )
    else:
        p_stats_regions = 1
    if fuse_preprocess:
        key += ("fused_preprocess",)
    if persistent:
        key += ("persistent",)
    if key not in _BWD_ATTENTION_COMPILE_CACHE:

        def _do_compile():
            total_q = cute.sym_int64()
            packed_total_q = cute.sym_int64()
            total_k = cute.sym_int64()
            h_q = cute.sym_int64()
            h_kv = cute.sym_int64()
            topK_capacity = cute.sym_int64()
            batch = cute.sym_int64()
            batch_plus_one = cute.sym_int64()
            accum_elems = cute.sym_int64()
            kernel_kwargs = dict(
                head_dim=HEAD_DIM,
                head_dim_v=head_dim_v,
                qhead_per_kvhead=backend.qhead_per_kv,
                tile_m=backend.tile_m,
                tile_n=backend.tile_n,
                sparse_block_size=sparse_block_size,
                is_causal=True,
            )
            if backend.qhead_per_kv == 128:
                kernel_kwargs["deterministic"] = deterministic
            if sparse_attn_p_mode:
                kernel_kwargs["sparse_attn_p_mode"] = True
            if fuse_preprocess:
                kernel_kwargs["fuse_preprocess"] = True
            if persistent:
                kernel_kwargs["persistent"] = True
            kernel = backend.attention_cls(**kernel_kwargs)
            fake_q = _make_fake_tensor(
                q_dtype, (total_q, h_q, HEAD_DIM), stride_order=(2, 1, 0)
            )
            fake_kv = _make_fake_tensor(
                q_dtype, (total_k, h_kv, HEAD_DIM), stride_order=(2, 1, 0)
            )
            fake_dout = _make_fake_tensor(
                q_dtype, (total_q, h_q, head_dim_v), stride_order=(2, 1, 0)
            )
            fake_lse = _make_fake_tensor(
                Float32,
                (h_kv, packed_total_q),
                stride_order=(1, 0),
                assumed_align=4,
            )
            fake_dpsum = (
                None
                if fuse_preprocess
                else _make_fake_tensor(
                    Float32,
                    (h_kv, packed_total_q * p_stats_regions),
                    stride_order=(1, 0),
                    assumed_align=4,
                )
            )
            fake_o = (
                _make_fake_tensor(
                    q_dtype, (total_q, h_q, head_dim_v), stride_order=(2, 1, 0)
                )
                if fuse_preprocess
                else None
            )
            fake_topK_indices = _make_fake_tensor(
                Int32,
                (h_kv, total_q, topK_capacity),
                stride_order=(2, 1, 0),
                assumed_align=4,
            )
            fake_topK_length = _make_fake_tensor(
                Int32, (h_kv, total_q), stride_order=(1, 0), assumed_align=4
            )
            fake_dq = _make_fake_tensor(
                q_dtype, (total_q, h_q, HEAD_DIM), stride_order=(2, 1, 0)
            )
            fake_dkv_accum = _make_fake_tensor(
                Float32,
                (h_kv, accum_elems),
                stride_order=(1, 0),
                assumed_align=16,
            )
            if deterministic:
                num_sync_units = cute.sym_int64()
                num_dkv_lock_units = cute.sym_int64()
                q_word_capacity = cute.sym_int64()
                fake_write_order = _make_fake_tensor(
                    Int64,
                    (h_kv, num_sync_units, q_word_capacity),
                    stride_order=(2, 1, 0),
                    assumed_align=8,
                )
                fake_dkv_semaphore = _make_fake_tensor(
                    Int32,
                    (h_kv, num_dkv_lock_units, 2),
                    stride_order=(2, 1, 0),
                    assumed_align=4,
                )
            else:
                fake_write_order = None
                fake_dkv_semaphore = None
            fake_cu = _make_fake_tensor(
                Int32,
                (batch_plus_one,),
                stride_order=(0,),
                assumed_align=4,
            )
            fake_fragment_indices = (
                _make_fake_tensor(
                    Int32,
                    (batch,),
                    stride_order=(0,),
                    assumed_align=4,
                )
                if fragment_indices is not None
                else None
            )
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            compile_args = [
                fake_q,
                fake_kv,
                fake_dout,
                fake_lse,
                fake_dpsum,
                fake_topK_indices,
                fake_topK_length,
                fake_dq,
                fake_dkv_accum,
            ]
            if backend.qhead_per_kv == 128:
                compile_args.extend((fake_write_order, fake_dkv_semaphore))
            compile_args.extend(
                (
                    Float32(1.0),
                    fake_cu,
                    fake_cu,
                    fake_fragment_indices,
                    fake_o,
                )
            )
            return cute.compile(
                kernel,
                *compile_args,
                stream,
                options="--enable-tvm-ffi",
            )

        _BWD_ATTENTION_COMPILE_CACHE[key] = compile_or_load(
            key, _do_compile, log_prefix=f"bwd_attention_{backend.name}"
        )
    return _BWD_ATTENTION_COMPILE_CACHE[key]


def _validate_fwd_inputs(
    q: torch.Tensor,
    kv: torch.Tensor,
    topK_indices: torch.Tensor,
    topK_length: torch.Tensor,
    sparse_block_size: int,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    fragment_indices: Optional[torch.Tensor],
    page_table: Optional[torch.Tensor],
    supported_dtypes: tuple[torch.dtype, ...] = _SUPPORTED_FWD_DTYPES,
) -> tuple[int, int]:
    if q.ndim != 3:
        raise ValueError("q must have shape [total_q, Hq, 256]")
    if q.dtype not in supported_dtypes or kv.dtype not in supported_dtypes:
        supported = ", ".join(
            _DTYPE_SHORT_NAMES.get(dtype, str(dtype)) for dtype in supported_dtypes
        )
        raise TypeError(f"MSA v2 forward supports only {supported} Q/KV")
    if q.dtype != kv.dtype:
        raise TypeError("q and kv must have the same dtype")
    if q.shape[-1] != HEAD_DIM or kv.shape[-1] != HEAD_DIM:
        raise ValueError("q and kv must have head_dim=256")
    if q.device != kv.device or q.device != topK_indices.device:
        raise ValueError("q, kv, and topK_indices must be on the same device")
    if cu_seqlens_q.device != q.device or cu_seqlens_k.device != q.device:
        raise ValueError("cu_seqlens_q/cu_seqlens_k must be on the same device as q")
    for name, tensor in (
        ("q", q),
        ("kv", kv),
        ("topK_indices", topK_indices),
        ("cu_seqlens_q", cu_seqlens_q),
        ("cu_seqlens_k", cu_seqlens_k),
    ):
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if topK_indices.dtype != torch.int32:
        raise TypeError("topK_indices must be int32")
    if topK_indices.ndim != 3 or topK_indices.shape[-1] != TOPK_CAPACITY:
        raise ValueError(
            f"topK_indices must have shape [Hkv, total_q, {TOPK_CAPACITY}]"
        )
    if sparse_block_size not in SUPPORTED_SPARSE_BLOCK_SIZES:
        raise ValueError(f"sparse_block_size must be {SPARSE_BLOCK_SIZE}")
    if cu_seqlens_q.dtype != torch.int32 or cu_seqlens_k.dtype != torch.int32:
        raise TypeError("cu_seqlens_q/cu_seqlens_k must be int32")
    if (
        cu_seqlens_q.ndim != 1
        or cu_seqlens_k.ndim != 1
        or cu_seqlens_q.shape != cu_seqlens_k.shape
    ):
        raise ValueError("cu_seqlens_q/cu_seqlens_k must both have shape [B + 1]")
    _validate_fragment_indices(fragment_indices, cu_seqlens_q, q)
    if topK_length is None:
        raise ValueError("topK_length is required")
    if topK_length is not None:
        if topK_length.dtype != torch.int32:
            raise TypeError("topK_length must be int32")
        if topK_length.shape != topK_indices.shape[:2]:
            raise ValueError("topK_length must have shape [Hkv, total_q]")
        if topK_length.device != q.device:
            raise ValueError("topK_length must be on the same device as q")
        if not topK_length.is_contiguous():
            raise ValueError("topK_length must be contiguous")

    total_q, head_q, _ = q.shape
    head_kv = int(topK_indices.shape[0])
    if int(topK_indices.shape[1]) != total_q:
        raise ValueError("topK_indices.shape[1] must equal total_q")
    if head_q != QHEAD_PER_KV or head_kv != 1:
        raise ValueError("MSA v2 attention requires Hq/Hkv=128/1")

    if page_table is not None:
        raise ValueError("SM100 pro forward currently supports only flat KV")
    if kv.ndim != 3:
        raise ValueError("flat KV must have shape [total_k, Hkv, 256]")
    if int(kv.shape[1]) != head_kv:
        raise ValueError("flat KV Hkv must match topK_indices")

    return int(cu_seqlens_q.shape[0] - 1), head_kv


def _validate_fragment_indices(
    fragment_indices: Optional[torch.Tensor],
    cu_seqlens_q: torch.Tensor,
    reference: torch.Tensor,
) -> None:
    if fragment_indices is None:
        return
    if fragment_indices.dtype != torch.int32:
        raise TypeError("fragment_indices must be int32")
    if (
        fragment_indices.ndim != 1
        or fragment_indices.shape[0] != cu_seqlens_q.shape[0] - 1
    ):
        raise ValueError("fragment_indices must have shape [B]")
    if fragment_indices.device != reference.device:
        raise ValueError("fragment_indices must be on the same device as q")
    if not fragment_indices.is_contiguous():
        raise ValueError("fragment_indices must be contiguous")


def _validate_dkv_postprocess_inputs(
    dkv_accum: torch.Tensor,
    dkv: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
) -> None:
    if dkv_accum.ndim != 2:
        raise ValueError("dKV accum must have shape [Hkv, padded_total_k * 256]")
    if dkv.ndim != 3 or dkv.shape[-1] != HEAD_DIM:
        raise ValueError("dKV must have shape [total_k, Hkv, 256]")
    if dkv_accum.dtype != torch.float32:
        raise TypeError("dKV accum must be fp32")
    if dkv.dtype != torch.bfloat16:
        raise TypeError("dKV output must be bf16")
    if cu_seqlens_k.dtype != torch.int32:
        raise TypeError("cu_seqlens_k must be int32")
    if dkv_accum.device != dkv.device or cu_seqlens_k.device != dkv.device:
        raise ValueError("dKV accum, dKV, and cu_seqlens_k must be on the same device")
    for name, tensor in (
        ("dKV accum", dkv_accum),
        ("dKV", dkv),
        ("cu_seqlens_k", cu_seqlens_k),
    ):
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if dkv_accum.shape[0] != dkv.shape[1]:
        raise ValueError("dKV accum Hkv must match dKV Hkv")


def _bwd_dkv_postprocess_convert(
    dkv_accum: torch.Tensor,
    dkv: torch.Tensor,
    *,
    cu_seqlens_k: torch.Tensor,
    fragment_indices: Optional[torch.Tensor],
    max_seqlen_k: int,
    backend: _BwdBackend,
    scale: float = 1.0,
) -> torch.Tensor:
    _validate_dkv_postprocess_inputs(dkv_accum, dkv, cu_seqlens_k)
    if max_seqlen_k <= 0:
        raise ValueError("max_seqlen_k must be positive")
    compiled = _compile_bwd_dkv_postprocess(
        dkv=dkv,
        backend=backend,
        fragment_indices=fragment_indices,
    )
    compiled(
        dkv_accum,
        dkv,
        float(scale),
        cu_seqlens_k,
        fragment_indices,
        int(max_seqlen_k),
    )
    return dkv


def _get_padded_total_k(
    kv: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    backend: _BwdBackend,
) -> int:
    batch = int(cu_seqlens_k.shape[0] - 1)
    total_k = int(kv.shape[0])
    return total_k + batch * backend.tile_n


def _select_bwd_backend(head_q: int, head_kv: int) -> _BwdBackend:
    if head_kv <= 0 or head_q % head_kv != 0:
        raise ValueError("Hq must be divisible by Hkv")
    qhead_per_kv = head_q // head_kv
    if qhead_per_kv not in _BWD_BACKENDS:
        supported = ", ".join(str(value) for value in sorted(_BWD_BACKENDS))
        raise ValueError(
            f"backward supports qhead_per_kv in {{{supported}}}, got {qhead_per_kv}"
        )
    return _BWD_BACKENDS[qhead_per_kv]


def _validate_backward_inputs(
    q: torch.Tensor,
    kv: torch.Tensor,
    dout: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    topK_indices: torch.Tensor,
    topK_length: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    fragment_indices: Optional[torch.Tensor],
    sparse_block_size: int,
    dkv_accum: Optional[torch.Tensor],
) -> tuple[_BwdBackend, int]:
    if q.ndim != 3:
        raise ValueError("q must have shape [total_q, Hq, 256]")
    if kv.ndim != 3:
        raise ValueError("backward currently supports only flat varlen KV")
    if q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16:
        raise TypeError("SM100 backward currently supports only bf16 Q/KV")
    if q.shape[-1] != HEAD_DIM or kv.shape[-1] != HEAD_DIM:
        raise ValueError("q and kv must have head_dim=256")
    if out.ndim != 3 or dout.ndim != 3:
        raise ValueError("out and dout must have shape [total_q, Hq, head_dim_v]")
    if out.shape[:2] != q.shape[:2] or dout.shape[:2] != q.shape[:2]:
        raise ValueError("out and dout must have the same [total_q, Hq] shape as q")
    if dout.shape != out.shape:
        raise ValueError("dout and out must have the same shape")
    head_dim_v = _normalize_head_dim_v(int(out.shape[-1]))
    if dout.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
        raise TypeError("dout and out must be bf16")
    if lse.shape != q.shape[:2] or lse.dtype != torch.float32:
        raise ValueError("lse must have shape [total_q, Hq] and dtype fp32")
    if topK_indices.dtype != torch.int32:
        raise TypeError("topK_indices must be int32")
    if topK_indices.ndim != 3 or topK_indices.shape[-1] != TOPK_CAPACITY:
        raise ValueError(
            f"topK_indices must have shape [Hkv, total_q, {TOPK_CAPACITY}]"
        )
    if topK_length is None:
        raise ValueError("topK_length is required")
    if topK_length.dtype != torch.int32 or topK_length.shape != topK_indices.shape[:2]:
        raise ValueError("topK_length must be int32 with shape [Hkv, total_q]")
    if sparse_block_size not in SUPPORTED_SPARSE_BLOCK_SIZES:
        raise ValueError(f"sparse_block_size must be {SPARSE_BLOCK_SIZE}")
    if cu_seqlens_q.dtype != torch.int32 or cu_seqlens_k.dtype != torch.int32:
        raise TypeError("cu_seqlens_q/cu_seqlens_k must be int32")
    if (
        cu_seqlens_q.ndim != 1
        or cu_seqlens_k.ndim != 1
        or cu_seqlens_q.shape != cu_seqlens_k.shape
    ):
        raise ValueError("cu_seqlens_q/cu_seqlens_k must both have shape [B + 1]")
    _validate_fragment_indices(fragment_indices, cu_seqlens_q, q)

    total_q, head_q, _ = q.shape
    head_kv = int(kv.shape[1])
    if int(topK_indices.shape[0]) != head_kv:
        raise ValueError("topK_indices Hkv must match kv")
    if int(topK_indices.shape[1]) != int(total_q):
        raise ValueError("topK_indices.shape[1] must equal total_q")
    backend = _select_bwd_backend(int(head_q), head_kv)
    if int(head_q) != QHEAD_PER_KV or head_kv != 1:
        raise ValueError("MSA v2 attention requires Hq/Hkv=128/1")

    for name, tensor in (
        ("q", q),
        ("kv", kv),
        ("dout", dout),
        ("out", out),
        ("lse", lse),
        ("topK_indices", topK_indices),
        ("topK_length", topK_length),
        ("cu_seqlens_q", cu_seqlens_q),
        ("cu_seqlens_k", cu_seqlens_k),
    ):
        if tensor.device != q.device:
            raise ValueError(f"{name} must be on the same device as q")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if dkv_accum is not None:
        if dkv_accum.dtype != torch.float32:
            raise TypeError("dKV accum must be fp32")
        if dkv_accum.device != q.device:
            raise ValueError("dKV accum must be on the same device as q")
        if not dkv_accum.is_contiguous():
            raise ValueError("dKV accum must be contiguous")
        if dkv_accum.ndim != 2 or dkv_accum.shape[0] != kv.shape[1]:
            raise ValueError("dKV accum must have shape [Hkv, padded_total_k * 256]")
    return backend, head_dim_v


def _sparse_attn_varlen_bwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    dout: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    topK_indices: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    fragment_indices: Optional[torch.Tensor],
    topK_length: torch.Tensor,
    sparse_block_size: int = SPARSE_BLOCK_SIZE,
    softmax_scale: Optional[float] = None,
    dkv_accum: Optional[torch.Tensor] = None,
    max_seqlen_k: Optional[int] = None,
    deterministic: bool = False,
    sparse_attn_p_mode: str = "",
    q_fp8: Optional[torch.Tensor] = None,
    kv_fp8: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch the SM100 BF16 D=256 sparse backward path for flat varlen KV."""

    sparse_attn_p_mode = _normalize_sparse_attn_p_mode(sparse_attn_p_mode)
    backend, head_dim_v = _validate_backward_inputs(
        q,
        kv,
        dout,
        out,
        lse,
        topK_indices,
        topK_length,
        cu_seqlens_q,
        cu_seqlens_k,
        fragment_indices,
        sparse_block_size,
        dkv_accum,
    )
    if sparse_attn_p_mode:
        if q_fp8 is None or kv_fp8 is None:
            raise ValueError(
                "q_fp8 and kv_fp8 are required when sparse_attn_p_mode='fp8'"
            )
        if (
            q_fp8.dtype != torch.float8_e4m3fn
            or kv_fp8.dtype != torch.float8_e4m3fn
        ):
            raise TypeError("q_fp8 and kv_fp8 must use E4M3")
        if q_fp8.shape != q.shape or kv_fp8.shape != kv.shape:
            raise ValueError("q_fp8 and kv_fp8 must match the BF16 Q/KV shapes")
        for name, payload in (("q_fp8", q_fp8), ("kv_fp8", kv_fp8)):
            if payload.device != q.device:
                raise ValueError(f"{name} must be on the same device as q")
            if not payload.is_contiguous():
                raise ValueError(f"{name} must be contiguous")
    if not q.is_cuda:
        raise ValueError("SM100 backward requires CUDA tensors")

    softmax_scale_value = float(
        HEAD_DIM**-0.5 if softmax_scale is None else softmax_scale
    )
    if sparse_attn_p_mode and (
        not math.isfinite(softmax_scale_value) or softmax_scale_value <= 0.0
    ):
        raise ValueError(
            "FP8 probability backward requires a finite positive softmax_scale"
        )
    max_seqlen_k = int(kv.shape[0]) if max_seqlen_k is None else int(max_seqlen_k)
    if max_seqlen_k < 0:
        raise ValueError("max_seqlen_k must be non-negative")

    if dkv_accum is None:
        padded_total_k = _get_padded_total_k(kv, cu_seqlens_k, backend)
        required_accum_elems = padded_total_k * HEAD_DIM
        dkv_accum = torch.zeros(
            (kv.shape[1], required_accum_elems),
            dtype=torch.float32,
            device=kv.device,
        )
    else:
        if dkv_accum.shape[1] % HEAD_DIM != 0:
            raise ValueError("dKV accum second dimension must be a multiple of 256")
        padded_total_k = int(dkv_accum.shape[1] // HEAD_DIM)
        min_padded_total_k = int(
            kv.shape[0] + (cu_seqlens_k.shape[0] - 1) * backend.tile_n
        )
        if padded_total_k < min_padded_total_k:
            raise ValueError("dKV accum storage is too small for padded varlen layout")

    dq = torch.empty_like(q)
    # The postprocess kernel overwrites every valid KV row and all 256
    # dimensions, so an eager BF16 zero fill is redundant.
    dkv = torch.empty_like(kv)

    total_q = int(q.shape[0])
    head_kv = int(kv.shape[1])
    packed_total_q = total_q * backend.qhead_per_kv
    # The nondeterministic BF16 path computes dPsum and LSE*log2(e) inside the
    # attention kernel, so it reads LSE directly and skips the preprocess pass.
    fuse_preprocess = not deterministic and not sparse_attn_p_mode
    fp8_probability_plan = None
    if sparse_attn_p_mode:
        fp8_probability_plan = fp8_probability.prepare(
            q_fp8=q_fp8,
            kv_fp8=kv_fp8,
            kv=kv,
            dout=dout,
            topk_indices=topK_indices,
            sparse_block_size=sparse_block_size,
            fragment_indices=fragment_indices,
        )
        lse_log2 = fp8_probability_plan.lse_log2
        dpsum = fp8_probability_plan.dpsum
    elif fuse_preprocess:
        # Natural-log LSE in the packed [Hkv=1, total_q * Hq] layout (same bytes as
        # [total_q, Hq]); the kernel converts it to the log2 domain in SMEM.
        lse_log2 = lse.view(head_kv, packed_total_q)
        dpsum = None
    else:
        lse_log2 = torch.empty(
            (head_kv, packed_total_q),
            dtype=torch.float32,
            device=q.device,
        )
        dpsum = torch.empty(
            (head_kv, packed_total_q),
            dtype=torch.float32,
            device=q.device,
        )
    write_order = None
    dkv_semaphore = None
    write_order_compiled = None
    if deterministic:
        batch = int(cu_seqlens_q.shape[0] - 1)
        num_sync_units = ((max_seqlen_k + 63) // 64) * 4
        dkv_lock_rows = min(sparse_block_size, N_BLOCK_SIZE_BWD)
        num_dkv_lock_units = (
            padded_total_k + dkv_lock_rows - 1
        ) // dkv_lock_rows
        q_word_capacity = (total_q + 31 * batch) // 32
        write_order = torch.empty(
            (head_kv, num_sync_units, q_word_capacity),
            dtype=torch.int64,
            device=q.device,
        )
        dkv_semaphore = torch.zeros(
            (head_kv, num_dkv_lock_units, 2),
            dtype=torch.int32,
            device=q.device,
        )
        write_order_compiled = _compile_bwd_write_order(
            sparse_block_size=sparse_block_size,
            device=q.device,
            has_fragment_indices=fragment_indices is not None,
        )
    pre_compiled = (
        None
        if sparse_attn_p_mode or fuse_preprocess
        else _compile_bwd_preprocess(out=out, backend=backend)
    )
    compiled = _compile_sparse_attn_bwd(
        q=q,
        kv=kv,
        dout=dout,
        topK_indices=topK_indices,
        topK_length=topK_length,
        sparse_block_size=sparse_block_size,
        dq=dq,
        dkv_accum=dkv_accum,
        backend=backend,
        deterministic=deterministic,
        fragment_indices=fragment_indices,
        sparse_attn_p_mode=sparse_attn_p_mode,
        fuse_preprocess=fuse_preprocess,
        persistent=fuse_preprocess,
    )
    with torch.cuda.nvtx.range(backend.nvtx_name):
        if deterministic:
            with torch.cuda.nvtx.range(f"{backend.nvtx_name}_WriteOrder"):
                write_order_compiled(
                    topK_indices,
                    topK_length,
                    cu_seqlens_q,
                    cu_seqlens_k,
                    fragment_indices,
                    write_order,
                    max_seqlen_k,
                )
        if sparse_attn_p_mode:
            fp8_probability_plan.run(
                q_fp8=q_fp8,
                kv_fp8=kv_fp8,
                kv=kv,
                dout=dout,
                lse=lse,
                topk_indices=topK_indices,
                topk_length=topK_length,
                softmax_scale=softmax_scale_value,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                fragment_indices=fragment_indices,
                nvtx_prefix=backend.nvtx_name,
            )
        elif not fuse_preprocess:
            with torch.cuda.nvtx.range(f"{backend.nvtx_name}_Preprocess"):
                pre_compiled(
                    out, dout, dpsum, lse, lse_log2, topK_length, cu_seqlens_q
                )
        with torch.cuda.nvtx.range(f"{backend.nvtx_name}_Attention"):
            attention_args = [
                q,
                kv,
                dout,
                lse_log2,
                dpsum,
                topK_indices,
                topK_length,
                dq,
                dkv_accum,
            ]
            attention_args.extend((write_order, dkv_semaphore))
            attention_args.extend(
                (
                    softmax_scale_value,
                    cu_seqlens_q,
                    cu_seqlens_k,
                    fragment_indices,
                    out if fuse_preprocess else None,
                )
            )
            compiled(
                *attention_args,
            )
        with torch.cuda.nvtx.range(f"{backend.nvtx_name}_DKV_Postprocess"):
            _bwd_dkv_postprocess_convert(
                dkv_accum,
                dkv,
                cu_seqlens_k=cu_seqlens_k,
                fragment_indices=fragment_indices,
                max_seqlen_k=max_seqlen_k,
                backend=backend,
                scale=1.0,
            )
    return dq, dkv


def _sparse_attn_varlen_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    topK_indices: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    fragment_indices: Optional[torch.Tensor],
    topK_length: torch.Tensor,
    sparse_block_size: int = SPARSE_BLOCK_SIZE,
    page_table: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    need_lse: bool = False,
    need_nonlocal_lse: bool = False,
    head_dim_v: Optional[int] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Launch the fixed SM100 Pro BF16 sparse forward attention kernel."""

    head_dim_v_value = _normalize_head_dim_v(head_dim_v)
    _validate_fwd_inputs(
        q,
        kv,
        topK_indices,
        topK_length,
        sparse_block_size,
        cu_seqlens_q,
        cu_seqlens_k,
        fragment_indices,
        page_table,
    )
    if not q.is_cuda:
        raise ValueError("SM100 CuTe forward requires CUDA tensors")

    softmax_scale_value = float(
        HEAD_DIM**-0.5 if softmax_scale is None else softmax_scale
    )
    out = torch.empty(
        (q.shape[0], q.shape[1], head_dim_v_value),
        dtype=q.dtype,
        device=q.device,
    )
    lse = (
        torch.empty((q.shape[0], q.shape[1]), dtype=torch.float32, device=q.device)
        if need_lse
        else None
    )
    nonlocal_lse = (
        torch.empty((q.shape[0], q.shape[1]), dtype=torch.float32, device=q.device)
        if need_nonlocal_lse
        else None
    )
    compiled = _compile_sparse_attn_fwd(
        q=q,
        kv=kv,
        topK_indices=topK_indices,
        topK_length=topK_length,
        sparse_block_size=sparse_block_size,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        fragment_indices=fragment_indices,
        page_table=page_table,
        out=out,
        lse=lse,
        nonlocal_lse=nonlocal_lse,
    )
    compiled(
        q,
        kv,
        topK_indices,
        topK_length,
        out,
        lse,
        nonlocal_lse,
        softmax_scale_value,
        cu_seqlens_q,
        cu_seqlens_k,
        fragment_indices,
    )
    return out, lse, nonlocal_lse


def _sparse_attn_fp8_varlen_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    topK_indices: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    fragment_indices: Optional[torch.Tensor],
    topK_length: torch.Tensor,
    sparse_block_size: int = SPARSE_BLOCK_SIZE,
    softmax_scale: Optional[float] = None,
    need_lse: bool = False,
    need_nonlocal_lse: bool = False,
    head_dim_v: Optional[int] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Launch the fixed SM100/SM103 FP8 sparse forward attention kernel."""

    head_dim_v_value = _normalize_head_dim_v(head_dim_v)
    _validate_fwd_inputs(
        q,
        kv,
        topK_indices,
        topK_length,
        sparse_block_size,
        cu_seqlens_q,
        cu_seqlens_k,
        fragment_indices,
        None,
        supported_dtypes=_SUPPORTED_FP8_FWD_DTYPES,
    )
    if not q.is_cuda:
        raise ValueError("SM100 CuTe forward requires CUDA tensors")

    softmax_scale_value = float(
        HEAD_DIM**-0.5 if softmax_scale is None else softmax_scale
    )
    batch = int(cu_seqlens_q.shape[0] - 1)
    single_sequence_direct_map = batch == 1 and fragment_indices is None
    if topK_indices.data_ptr() % 16 != 0:
        raise ValueError(
            "topK_indices must be 16-byte aligned (top-k rows are loaded with "
            "128-bit vectors)"
        )
    out = torch.empty(
        (q.shape[0], q.shape[1], head_dim_v_value),
        dtype=torch.bfloat16,
        device=q.device,
    )
    lse = (
        torch.empty((q.shape[0], q.shape[1]), dtype=torch.float32, device=q.device)
        if need_lse
        else None
    )
    nonlocal_lse = torch.empty_like(lse) if need_nonlocal_lse else None
    compiled = _compile_sparse_attn_fp8_fwd(
        q=q,
        kv=kv,
        topK_indices=topK_indices,
        topK_length=topK_length,
        sparse_block_size=sparse_block_size,
        fragment_indices=fragment_indices,
        out=out,
        lse=lse,
        single_sequence_direct_map=single_sequence_direct_map,
        nonlocal_lse=nonlocal_lse,
    )
    compiled(
        q,
        kv,
        topK_indices,
        topK_length,
        out,
        lse,
        nonlocal_lse,
        softmax_scale_value,
        cu_seqlens_q,
        cu_seqlens_k,
        fragment_indices,
    )
    return out, lse, nonlocal_lse


class SparseAttnVarlenFunc(torch.autograd.Function):
    """Autograd entry for SM100 pro sparse varlen attention."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        kv: torch.Tensor,
        topK_indices: torch.Tensor,
        topK_length: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        fragment_indices: Optional[torch.Tensor],
        sparse_block_size: int,
        softmax_scale: Optional[float],
        max_seqlen_k: Optional[int],
        deterministic: bool,
        return_lse: bool,
        head_dim_v: int,
        ignore_local_block: bool,
    ):
        out, lse, nonlocal_lse = _sparse_attn_varlen_fwd(
            q,
            kv,
            topK_indices,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            fragment_indices=fragment_indices,
            topK_length=topK_length,
            sparse_block_size=sparse_block_size,
            page_table=None,
            softmax_scale=softmax_scale,
            need_lse=True,
            need_nonlocal_lse=ignore_local_block,
            head_dim_v=head_dim_v,
        )
        if lse is None:
            raise RuntimeError(
                "internal error: LSE is required for sparse attention backward"
            )
        tensors_to_save = [
            q,
            kv,
            topK_indices,
            topK_length,
            cu_seqlens_q,
            cu_seqlens_k,
        ]
        if fragment_indices is not None:
            tensors_to_save.append(fragment_indices)
        tensors_to_save.extend((out, lse))
        ctx.save_for_backward(*tensors_to_save)
        ctx.has_fragment_indices = fragment_indices is not None
        ctx.sparse_block_size = sparse_block_size
        ctx.softmax_scale = softmax_scale
        ctx.max_seqlen_k = max_seqlen_k
        ctx.deterministic = deterministic
        ctx.head_dim_v = head_dim_v
        ctx.set_materialize_grads(False)

        if return_lse:
            lse_out = lse.detach()
            nonlocal_lse_out = (
                nonlocal_lse.detach() if nonlocal_lse is not None else None
            )
            ctx.mark_non_differentiable(
                *[t for t in (lse_out, nonlocal_lse_out) if t is not None]
            )
            return _pack_fwd_outputs(
                out,
                lse_out,
                nonlocal_lse_out,
                return_lse=True,
                ignore_local_block=ignore_local_block,
            )
        return out

    @staticmethod
    def backward(
        ctx,
        dout: Optional[torch.Tensor],
        dlse: Optional[torch.Tensor] = None,
        dnonlocal_lse: Optional[torch.Tensor] = None,
    ):
        if dout is None:
            return (None,) * 14
        if ctx.has_fragment_indices:
            (
                q,
                kv,
                topK_indices,
                topK_length,
                cu_seqlens_q,
                cu_seqlens_k,
                fragment_indices,
                out,
                lse,
            ) = ctx.saved_tensors
        else:
            (
                q,
                kv,
                topK_indices,
                topK_length,
                cu_seqlens_q,
                cu_seqlens_k,
                out,
                lse,
            ) = ctx.saved_tensors
            fragment_indices = None
        dq, dkv = _sparse_attn_varlen_bwd(
            q,
            kv,
            dout,
            out,
            lse,
            topK_indices,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            fragment_indices=fragment_indices,
            topK_length=topK_length,
            sparse_block_size=ctx.sparse_block_size,
            softmax_scale=ctx.softmax_scale,
            max_seqlen_k=ctx.max_seqlen_k,
            deterministic=ctx.deterministic,
        )
        return (
            dq,
            dkv,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def sparse_attn_varlen_bwd_func(
    q: torch.Tensor,
    kv: torch.Tensor,
    dout: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    topK_indices: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    fragment_indices: Optional[torch.Tensor] = None,
    topK_length: torch.Tensor,
    sparse_block_size: int = SPARSE_BLOCK_SIZE,
    softmax_scale: Optional[float] = None,
    dkv_accum: Optional[torch.Tensor] = None,
    max_seqlen_k: Optional[int] = None,
    deterministic: bool = False,
    sparse_attn_p_mode: str = "",
    q_fp8: Optional[torch.Tensor] = None,
    kv_fp8: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _sparse_attn_varlen_bwd(
        q,
        kv,
        dout,
        out,
        lse,
        topK_indices,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        fragment_indices=fragment_indices,
        topK_length=topK_length,
        sparse_block_size=sparse_block_size,
        softmax_scale=softmax_scale,
        dkv_accum=dkv_accum,
        max_seqlen_k=max_seqlen_k,
        deterministic=deterministic,
        sparse_attn_p_mode=sparse_attn_p_mode,
        q_fp8=q_fp8,
        kv_fp8=kv_fp8,
    )


def sparse_attn_varlen_func(
    q: torch.Tensor,
    kv: torch.Tensor,
    topK_indices: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    fragment_indices: Optional[torch.Tensor] = None,
    topK_length: torch.Tensor,
    sparse_block_size: int = SPARSE_BLOCK_SIZE,
    page_table: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    return_lse: bool = False,
    max_seqlen_k: Optional[int] = None,
    head_dim_v: Optional[int] = None,
    deterministic: bool = False,
    ignore_local_block: bool = False,
) -> (
    torch.Tensor
    | tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Launch SM100 Pro sparse attention.

    ``fragment_indices[b]`` optionally redirects fragment ``b`` to the shared
    K start ``cu_seqlens_k[fragment_indices[b]]``. Its visible K endpoint
    remains ``cu_seqlens_k[b + 1]``. ``None`` keeps the standard disjoint
    varlen interpretation. Deterministic backward orders dKV contributions by
    global query index across all contiguous fragments sharing that K start.

    ``ignore_local_block=True`` requires ``return_lse=True`` and additionally
    returns ``nonlocal_lse``: the per-head FP32 LSE over the selected top-k
    blocks without the query's current causal block. Both LSE outputs have
    shape ``[total_q, Hq]`` and use natural logarithms. An empty nonlocal set
    yields ``-inf``. Both LSE outputs are non-differentiable; the option does
    not change ``out``, the full ``lse`` or attention backward.
    """

    head_dim_v_value = _normalize_head_dim_v(head_dim_v)
    if page_table is not None:
        raise ValueError("SM100 pro forward currently supports only flat KV")
    _validate_ignore_local_block(ignore_local_block, return_lse)
    requires_grad = torch.is_grad_enabled() and (q.requires_grad or kv.requires_grad)
    if requires_grad:
        return SparseAttnVarlenFunc.apply(
            q,
            kv,
            topK_indices,
            topK_length,
            cu_seqlens_q,
            cu_seqlens_k,
            fragment_indices,
            sparse_block_size,
            softmax_scale,
            max_seqlen_k,
            deterministic,
            return_lse,
            head_dim_v_value,
            ignore_local_block,
        )

    out, lse, nonlocal_lse = _sparse_attn_varlen_fwd(
        q,
        kv,
        topK_indices,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        fragment_indices=fragment_indices,
        topK_length=topK_length,
        sparse_block_size=sparse_block_size,
        page_table=page_table,
        softmax_scale=softmax_scale,
        need_lse=return_lse,
        need_nonlocal_lse=ignore_local_block,
        head_dim_v=head_dim_v_value,
    )
    return _pack_fwd_outputs(
        out,
        lse,
        nonlocal_lse,
        return_lse=return_lse,
        ignore_local_block=ignore_local_block,
    )


def sparse_attn_fp8_varlen_func(
    q: torch.Tensor,
    kv: torch.Tensor,
    topK_indices: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    fragment_indices: Optional[torch.Tensor] = None,
    topK_length: torch.Tensor,
    sparse_block_size: int = SPARSE_BLOCK_SIZE,
    softmax_scale: Optional[float] = None,
    return_lse: bool = False,
    head_dim_v: Optional[int] = None,
    ignore_local_block: bool = False,
) -> (
    torch.Tensor
    | tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Launch SM100/SM103 FP8 sparse prefill attention (forward only).

    Q/KV are E4M3 with V = ``kv[..., 64:256]`` (native Dv=192); QK/PV
    accumulate in FP32 and the online-softmax state stays FP32; the output is
    BF16. One kernel serves every batch size; a single sequence without
    ``fragment_indices`` uses the scheduler's direct tile map. ``topK_indices``
    must be a 16-byte-aligned contiguous int32 tensor and Hkv must be 1.
    ``fragment_indices`` follows the same shared-K-start contract as
    ``sparse_attn_varlen_func``. ``return_lse=True`` additionally returns the
    FP32 LSE under the same normalization contract as the BF16 path; with
    ``return_lse=False`` the LSE store is compiled away entirely.

    ``ignore_local_block=True`` requires ``return_lse=True`` and additionally
    returns ``nonlocal_lse`` with the same contract as
    ``sparse_attn_varlen_func``. The same launch accumulates it separately
    from the full LSE, so its accuracy does not depend on the current block's
    share of the softmax mass. ``out`` and ``lse`` stay bitwise unchanged
    except on rows whose other selected keys trail the running maximum by
    more than about 44 nats, where they agree up to FP32 rounding.
    """

    _validate_ignore_local_block(ignore_local_block, return_lse)
    out, lse, nonlocal_lse = _sparse_attn_fp8_varlen_fwd(
        q,
        kv,
        topK_indices,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        fragment_indices=fragment_indices,
        topK_length=topK_length,
        sparse_block_size=sparse_block_size,
        softmax_scale=softmax_scale,
        need_lse=return_lse,
        need_nonlocal_lse=ignore_local_block,
        head_dim_v=head_dim_v,
    )
    return _pack_fwd_outputs(
        out,
        lse,
        nonlocal_lse,
        return_lse=return_lse,
        ignore_local_block=ignore_local_block,
    )


__all__ = [
    "SPARSE_BLOCK_SIZE",
    "TOPK_CAPACITY",
    "SUPPORTED_HEAD_DIM_V",
    "SUPPORTED_SPARSE_BLOCK_SIZES",
    "SparseAttentionBackwardSm100",
    "SparseAttentionBackwardDkvPostprocessSm100",
    "SparseAttentionForwardSm100",
    "SparseAttentionForwardSm100Fp8",
    "SparseAttnVarlenFunc",
    "sparse_attn_varlen_bwd_func",
    "sparse_attn_varlen_func",
    "sparse_attn_fp8_varlen_func",
]
