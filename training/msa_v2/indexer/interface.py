"""Public PyTorch interface for the SM100/SM103 MSA Indexer kernels."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import cache

from cutlass import Float32, Int32, Int64
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
import torch

try:
    import tvm_ffi
except ImportError:
    tvm_ffi = None

from msa_v2._common.aot_cache import compile_or_load
from msa_v2.indexer.indexer_forward import MsaIndexerForwardSm100
from msa_v2.indexer.indexer_gemm_sm100 import (
    MsaIndexerC4LseMergeSm100,
    MsaIndexerGemmSm100,
)
from msa_v2.indexer.indexer_schedule import MsaIndexerScheduleSm100
from msa_v2.indexer.compact_schedule import (
    CompactSchedule,
    CompactScheduleCheck,
    MAX_PARTIALS,
    SPLIT_WORK_UNITS,
    TASK_WORDS,
)
from msa_v2.indexer.indexer_topk import MsaIndexerTopkSm100, select_topk_config


_compile_cache: dict[tuple[object, ...], object] = {}


def _current_stream_context():
    """Expose PyTorch's current CUDA stream to TVM-FFI generated launchers."""

    if tvm_ffi is None:
        return nullcontext()
    return tvm_ffi.use_torch_stream()


def _call_compiled(compiled, *args):
    """Call an EnvStream launcher on the caller's current PyTorch stream."""

    with _current_stream_context():
        return compiled(*args)


def _make_env_stream():
    """Compile a launcher whose stream is supplied by the TVM-FFI environment."""

    return cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)


@cache
def _get_kernel(
    causal: bool,
    use_tmem_load_reduce: bool = False,
    use_fp16_score: bool = False,
    compression_centers: int = 0,
    c4_split: bool = False,
    c4_ring: bool = True,
) -> MsaIndexerGemmSm100:
    """Reuse immutable host configuration across interface calls."""

    return MsaIndexerGemmSm100(
        causal=causal,
        use_tmem_load_reduce=use_tmem_load_reduce,
        use_fp16_score=use_fp16_score,
        compression_centers=compression_centers,
        c4_split=c4_split,
        c4_ring=c4_ring,
    )


@cache
def _get_schedule_kernel(q_per_topk_cta: int = 2) -> MsaIndexerScheduleSm100:
    """Reuse the immutable device-side schedule builder configuration."""

    return MsaIndexerScheduleSm100(
        q_per_cluster=_get_kernel(True).q_per_cluster,
        q_per_topk_cta=q_per_topk_cta,
    )


def _k1_compile_signature(kernel: MsaIndexerGemmSm100) -> tuple[object, ...]:
    """Return the shared host compile signature for K1 launchers."""

    return (
        kernel.head_dim,
        kernel.q_heads,
        kernel.kv_heads,
        kernel.block_size,
        kernel.cta_group_size,
        kernel.cluster_shape_mnk,
        kernel.q_per_cta,
        kernel.q_per_cluster,
        kernel.n_block_size,
        kernel.q_stages,
        kernel.k_stages,
        kernel.acc_stages,
        kernel.num_math_wgs,
        kernel.math_threads,
        kernel.threads_per_cta,
        kernel.num_regs_math,
        kernel.num_regs_other,
        kernel.causal,
        kernel.use_pdl,
        kernel.use_tmem_load_reduce,
        kernel.use_fp16_score,
        kernel.compression_centers,
        kernel.c4_split,
        kernel.c4_ring,
    )


@cache
def _get_topk_kernel(
    causal: bool,
    init_blocks: int,
    local_blocks: int,
    deterministic: bool,
    use_fp16_score: bool = False,
    topk_config: tuple = (),
) -> MsaIndexerTopkSm100:
    """Reuse immutable K2 host configuration across interface calls."""

    return MsaIndexerTopkSm100(
        causal=causal,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        deterministic=deterministic,
        use_fp16_score=use_fp16_score,
        **dict(topk_config),
    )


@cache
def _get_forward_kernel(
    causal: bool,
    init_blocks: int,
    local_blocks: int,
    deterministic: bool,
    use_tmem_load_reduce: bool = False,
    use_fp16_score: bool = False,
    ignore_local_block: bool = False,
    compression_centers: int = 0,
    c4_ring: bool = True,
    topk_config: tuple = (),
    compact_topk_configs: tuple = (),
) -> MsaIndexerForwardSm100:
    """Reuse the immutable full forward PDL launcher configuration."""

    return MsaIndexerForwardSm100(
        causal=causal,
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        deterministic=deterministic,
        use_tmem_load_reduce=use_tmem_load_reduce,
        use_fp16_score=use_fp16_score,
        ignore_local_block=ignore_local_block,
        compression_centers=compression_centers,
        c4_ring=c4_ring,
        topk_config=topk_config,
        compact_topk_configs=compact_topk_configs,
    )


def _k2_compile_signature(kernel: MsaIndexerTopkSm100) -> tuple[object, ...]:
    """Only semantic properties and active family resources enter codegen keys."""
    return (
        kernel.q_heads,
        kernel.block_size,
        kernel.topk,
        kernel.init_blocks,
        kernel.local_blocks,
        kernel.q_per_cta,
        kernel.num_bins,
        kernel.final_capacity,
        kernel.causal,
        kernel.deterministic,
        kernel.use_pdl,
        kernel.fuse_lse,
        kernel.use_fp16_score,
        kernel.ignore_local_block,
        kernel.plan.compile_key,
    )


@dataclass(eq=False)
class IndexerSchedule:
    """Reusable device-side K1 task table for one micro-batch."""

    task_batch_idx: torch.Tensor
    task_q_cluster_begin: torch.Tensor
    topk_task_batch_idx: torch.Tensor | None = None
    topk_task_q_local_begin: torch.Tensor | None = None
    num_task_slots: int = 0
    num_topk_task_slots: int = 0
    total_q: int = 0
    batch: int = 0
    q_per_topk_cta: int = 2
    # compression_centers=4 tile assignment chosen from length metadata.
    c4_split: bool = False
    compression_centers: int = 0
    generation: int = 0
    # compression_centers=4 work items (length metadata only), one K1
    # cluster launch each, handed out dynamically by CLC in table order.
    # Per item: (q_start, k_start, seq_q, seq_k, q_cluster_begin,
    # num_k_tiles, tile_begin, partial_slot).
    c4_task_info: torch.Tensor | None = None
    # Per split task: (q_global_begin, num_q, partial_slot_begin, num_chunks).
    c4_merge_table: torch.Tensor | None = None
    # Host-known storage capacities; live counts remain in the device header.
    c4_partial_capacity: int = 0
    c4_split_capacity: int = 0
    _compact_buffers: tuple = field(default=(), repr=False)
    _scan_buffers: tuple = field(default=(), repr=False)
    _cu_seqlens_q: torch.Tensor | None = field(default=None, repr=False)
    _cu_seqlens_k: torch.Tensor | None = field(default=None, repr=False)
    _cu_seqlens_ki: torch.Tensor | None = field(default=None, repr=False)
    score_row_offsets: torch.Tensor | None = None
    score_row_lengths: torch.Tensor | None = None
    score_capacity: int | None = None
    score_topk_buckets: tuple = ()
    _fragment_indices: torch.Tensor | None = field(default=None, repr=False)


@dataclass(frozen=True, eq=False)
class _IndexerForwardBinding:
    qi: torch.Tensor
    ki: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int
    sm_scale: float
    init_blocks: int
    local_blocks: int
    causal: bool
    deterministic: bool
    use_fp16_score: bool
    ignore_local_block: bool
    compression_centers: int
    schedule_generation: int
    fragment_indices: torch.Tensor | None
    schedule: IndexerSchedule
    idx_lse: torch.Tensor
    topk_score: torch.Tensor
    block_lse_log2: torch.Tensor
    topk_idx: torch.Tensor
    topk_length: torch.Tensor
    topk_lse: torch.Tensor


@dataclass
class IndexerForwardWorkspace:
    """Preallocated internal workspace and final indexer outputs."""

    idx_lse: torch.Tensor
    topk_score: torch.Tensor
    block_lse_log2: torch.Tensor
    topk_idx: torch.Tensor
    topk_length: torch.Tensor
    topk_lse: torch.Tensor
    schedule: IndexerSchedule | None = None
    c4_partials: torch.Tensor | None = None
    _binding: _IndexerForwardBinding | None = field(default=None, repr=False)
    _cute_tensors: tuple[cute.Tensor, ...] | None = field(default=None, repr=False)
    _compiled: object | None = field(default=None, repr=False)
    _runtime_args: tuple[object, ...] | None = field(default=None, repr=False)


@dataclass
class TopkSelectWorkspace:
    """Preallocated outputs for the public TopK select operation."""

    topk_idx: torch.Tensor
    topk_length: torch.Tensor
    schedule: IndexerSchedule | None = None


def _workspace_matches(
    workspace: IndexerForwardWorkspace,
    qi: torch.Tensor,
    ki: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    sm_scale: float,
    init_blocks: int,
    local_blocks: int,
    causal: bool,
    deterministic: bool,
    use_fp16_score: bool,
    ignore_local_block: bool,
    compression_centers: int,
    fragment_indices: torch.Tensor | None,
    schedule: IndexerSchedule,
) -> bool:
    binding = workspace._binding
    return (
        binding is not None
        and binding.qi is qi
        and binding.ki is ki
        and binding.cu_seqlens_q is cu_seqlens_q
        and binding.cu_seqlens_k is cu_seqlens_k
        and binding.max_seqlen_q == max_seqlen_q
        and binding.max_seqlen_k == max_seqlen_k
        and binding.sm_scale == float(sm_scale)
        and binding.init_blocks == init_blocks
        and binding.local_blocks == local_blocks
        and binding.causal == causal
        and binding.deterministic == deterministic
        and binding.use_fp16_score == use_fp16_score
        and binding.compression_centers == compression_centers
        and binding.schedule_generation == schedule.generation
        and binding.ignore_local_block == ignore_local_block
        and binding.fragment_indices is fragment_indices
        and binding.schedule is schedule
        and binding.idx_lse is workspace.idx_lse
        and binding.topk_score is workspace.topk_score
        and binding.block_lse_log2 is workspace.block_lse_log2
        and binding.topk_idx is workspace.topk_idx
        and binding.topk_length is workspace.topk_length
        and binding.topk_lse is workspace.topk_lse
    )


def _forward_outputs(
    workspace: IndexerForwardWorkspace,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        workspace.topk_idx.unsqueeze(0),
        workspace.topk_length.unsqueeze(0),
        workspace.topk_lse,
        workspace.idx_lse,
    )


def _as_dynamic_tensor(tensor: torch.Tensor) -> cute.Tensor:
    """Create a dynamic-layout CuTe tensor without copying storage."""

    return from_dlpack(
        tensor, assumed_align=16, enable_tvm_ffi=True
    ).mark_layout_dynamic(leading_dim=tensor.ndim - 1)


def _validate_fragment_indices(
    fragment_indices: torch.Tensor | None,
    cu_seqlens_q: torch.Tensor,
    reference: torch.Tensor,
) -> None:
    """Validate optional shared-K fragment metadata without a device sync."""

    if fragment_indices is None:
        return
    if fragment_indices.dtype != torch.int32:
        raise TypeError("fragment_indices must be int32")
    if (
        fragment_indices.ndim != 1
        or fragment_indices.shape[0] != cu_seqlens_q.shape[0] - 1
    ):
        raise ValueError("fragment_indices must have shape [B]")
    if not fragment_indices.is_cuda or fragment_indices.device != reference.device:
        raise ValueError("fragment_indices must be a CUDA tensor on the qi device")
    if not fragment_indices.is_contiguous():
        raise ValueError("fragment_indices must be contiguous")


def _num_indexer_task_slots(total_q: int, batch: int) -> int:
    """Return the host-known upper bound used by the persistent K1 grid."""

    q_per_cluster = _get_schedule_kernel().q_per_cluster
    return (total_q + batch * (q_per_cluster - 1)) // q_per_cluster


def _num_indexer_topk_task_slots(
    total_q: int,
    batch: int,
    q_per_topk_cta: int = 2,
) -> int:
    """Return the K2 query-pair task-table capacity."""

    return (total_q + batch * (q_per_topk_cta - 1)) // q_per_topk_cta


def allocate_indexer_schedule(
    *,
    total_q: int,
    batch: int,
    device: torch.device,
    use_fp16_score: bool = False,
) -> IndexerSchedule:
    """Allocate a reusable task table outside the preprocess timed region."""

    if total_q <= 0:
        raise ValueError("total_q must be positive")
    if batch <= 0:
        raise ValueError("batch must be positive")
    if type(use_fp16_score) is not bool:
        raise TypeError("use_fp16_score must be a Python bool")
    num_task_slots = _num_indexer_task_slots(total_q, batch)
    q_per_topk_cta = 4 if use_fp16_score else 2
    num_topk_task_slots = _num_indexer_topk_task_slots(
        total_q,
        batch,
        q_per_topk_cta,
    )
    return IndexerSchedule(
        task_batch_idx=torch.empty(
            (num_task_slots,),
            dtype=torch.int32,
            device=device,
        ),
        task_q_cluster_begin=torch.empty(
            (num_task_slots,),
            dtype=torch.int32,
            device=device,
        ),
        topk_task_batch_idx=torch.empty(
            (num_topk_task_slots,),
            dtype=torch.int32,
            device=device,
        ),
        topk_task_q_local_begin=torch.empty(
            (num_topk_task_slots,),
            dtype=torch.int32,
            device=device,
        ),
        q_per_topk_cta=q_per_topk_cta,
    )


def _validate_schedule_storage(
    schedule: IndexerSchedule,
    *,
    num_task_slots: int,
    num_topk_task_slots: int,
    device: torch.device,
) -> None:
    expected = (
        (schedule.task_batch_idx, "task_batch_idx", num_task_slots),
        (schedule.task_q_cluster_begin, "task_q_cluster_begin", num_task_slots),
        (
            schedule.topk_task_batch_idx,
            "topk_task_batch_idx",
            num_topk_task_slots,
        ),
        (
            schedule.topk_task_q_local_begin,
            "topk_task_q_local_begin",
            num_topk_task_slots,
        ),
    )
    for tensor, name, capacity in expected:
        if tensor is None:
            raise ValueError(f"schedule {name} storage is missing")
        if not tensor.is_cuda or tensor.device != device:
            raise ValueError(f"schedule {name} must be on {device}")
        if tensor.dtype != torch.int32 or tensor.ndim != 1:
            raise ValueError(f"schedule {name} must be a one-dimensional int32 tensor")
        if tensor.numel() < capacity:
            raise ValueError(f"schedule {name} capacity must be at least {capacity}")
        if not tensor.is_contiguous():
            raise ValueError(f"schedule {name} must be contiguous")


def _validate_prepared_schedule(
    schedule: IndexerSchedule,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    fragment_indices: torch.Tensor | None,
    *,
    total_q: int,
    device: torch.device,
    q_per_topk_cta: int = 2,
) -> None:
    batch = cu_seqlens_q.numel() - 1
    num_task_slots = _num_indexer_task_slots(total_q, batch)
    num_topk_task_slots = _num_indexer_topk_task_slots(
        total_q,
        batch,
        q_per_topk_cta,
    )
    _validate_schedule_storage(
        schedule,
        num_task_slots=num_task_slots,
        num_topk_task_slots=num_topk_task_slots,
        device=device,
    )
    if not _schedule_binding_matches(
        schedule,
        cu_seqlens_q,
        cu_seqlens_k,
        fragment_indices,
        total_q=total_q,
        q_per_topk_cta=q_per_topk_cta,
    ):
        raise ValueError(
            "schedule does not match this micro-batch; rebuild it with "
            "prepare_indexer_schedule"
        )


def _schedule_binding_matches(
    schedule: IndexerSchedule,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    fragment_indices: torch.Tensor | None,
    *,
    total_q: int,
    q_per_topk_cta: int = 2,
) -> bool:
    batch = cu_seqlens_q.numel() - 1
    return (
        schedule._cu_seqlens_q is cu_seqlens_q
        and schedule._cu_seqlens_k is cu_seqlens_k
        and schedule._fragment_indices is fragment_indices
        and schedule.total_q == total_q
        and schedule.batch == batch
        and schedule.q_per_topk_cta == q_per_topk_cta
        and schedule.num_task_slots == _num_indexer_task_slots(total_q, batch)
        and schedule.num_topk_task_slots
        == _num_indexer_topk_task_slots(total_q, batch, q_per_topk_cta)
    )


@cache
def _get_compact_schedule_kernel(q_per_topk_cta: int):
    return CompactSchedule(q_per_topk_cta)


@cache
def _get_compact_check_kernel():
    return CompactScheduleCheck()


def _compact_launch(name, kernel, args, capability):
    key = (name, capability, *(arg is None for arg in args))
    if key not in _compile_cache:

        def compile_kernel():
            return cute.compile(
                kernel, *args, _make_env_stream(), options="--enable-tvm-ffi"
            )

        _compile_cache[key] = compile_or_load(key, compile_kernel, log_prefix=name)
    _call_compiled(_compile_cache[key], *args)


def _validate_score_capacity(capacity):
    if capacity is not None and (
        type(capacity) is not int or capacity < 0 or capacity > (1 << 63) - 1
    ):
        raise ValueError(
            "score_capacity must be a nonnegative int64 element count or None"
        )


def _allocate_compact_tables(schedule, device):
    base = schedule.task_batch_idx.numel()
    work = base + SPLIT_WORK_UNITS
    topk = schedule.topk_task_batch_idx.numel()
    histogram = ((work + 255) // 256) * 256
    sizes = (
        base * TASK_WORDS,
        schedule.batch,
        schedule.batch,
        base,
        base,
        base,
        base,
        base,
        base,
        base,
        base,
        work * TASK_WORDS,
        work,
        histogram,
        histogram,
        schedule.total_q,
    )
    int32_buffers = (0, 11, 12)
    if (
        not schedule._compact_buffers
        or tuple(t.numel() for t in schedule._compact_buffers) != sizes
    ):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prepare compact schedule storage before Graph capture")
        schedule._compact_buffers = tuple(
            torch.empty(
                n,
                dtype=torch.int32 if i in int32_buffers else torch.int64,
                device=device,
            )
            for i, n in enumerate(sizes)
        )
        # cap >= total_tiles / 256 implies at most base + 256 chunks.
        # Split tasks number < 256; their total partial slots number < 512.
        schedule.c4_task_info = torch.empty(
            (work + 1) * TASK_WORDS, dtype=torch.int32, device=device
        )
        schedule.c4_merge_table = torch.empty(
            SPLIT_WORK_UNITS * 4, dtype=torch.int32, device=device
        )
        schedule.score_row_offsets = torch.empty(
            schedule.total_q + 1, dtype=torch.int64, device=device
        )
        schedule.score_row_lengths = torch.empty(
            schedule.total_q, dtype=torch.int32, device=device
        )
        schedule.score_topk_buckets = tuple(
            (
                capacity,
                torch.empty(topk, dtype=torch.int32, device=device),
                torch.empty(topk, dtype=torch.int32, device=device),
            )
            for capacity in (512, 65536)
        )
        n = max(schedule.total_q, base, schedule.batch, histogram)
        scan_sizes = []
        for _ in range(3):
            n = (n + 255) // 256
            scan_sizes.extend((n, n))
        scan_sizes.append(1)
        schedule._scan_buffers = tuple(
            torch.empty(n, dtype=torch.int64, device=device) for n in scan_sizes
        )
    schedule.c4_partial_capacity = MAX_PARTIALS
    schedule.c4_split_capacity = SPLIT_WORK_UNITS


def _check_compact_bounds(
    schedule, ki, max_seqlen_q, max_seqlen_k, capacity, capability
):
    args = tuple(
        _as_dynamic_tensor(t) if t is not None else None
        for t in (
            schedule._cu_seqlens_q,
            schedule._cu_seqlens_k,
            schedule._cu_seqlens_ki,
            schedule._fragment_indices,
            schedule.score_row_offsets,
        )
    ) + (Int32(ki.shape[0]), Int32(max_seqlen_q), Int32(max_seqlen_k), Int64(capacity))
    _compact_launch(
        "indexer_compact_bounds", _get_compact_check_kernel(), args, capability
    )


def prepare_indexer_schedule(
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    cu_seqlens_ki: torch.Tensor | None = None,
    total_q: int,
    score_capacity: int | None = None,
    fragment_indices: torch.Tensor | None = None,
    schedule: IndexerSchedule | None = None,
    use_fp16_score: bool = False,
) -> IndexerSchedule:
    """Prepare reusable task tables for the current length metadata.

    With ``cu_seqlens_ki``, prepare a compact Indexer schedule; without it,
    prepare token-space tasks for uncompressed KI and standalone TopK. Compact
    preparation builds metadata on device and must run outside CUDA Graph capture.
    Repeat preparation after any length or fragment mapping change, even with
    unchanged tensor addresses.
    """

    _validate_score_capacity(score_capacity)
    if total_q > (1 << 31) - 1:
        raise ValueError("total_q must fit int32 metadata")
    compression_centers = 4 if cu_seqlens_ki is not None else 0
    if score_capacity is not None and compression_centers == 0:
        raise ValueError("score_capacity requires cu_seqlens_ki")
    if score_capacity is None and schedule is not None and compression_centers == 4:
        score_capacity = schedule.score_capacity
    if compression_centers == 4:
        if (
            cu_seqlens_ki.dtype != torch.int32
            or cu_seqlens_ki.device != cu_seqlens_k.device
            or cu_seqlens_ki.shape != cu_seqlens_k.shape
            or not cu_seqlens_ki.is_contiguous()
        ):
            raise ValueError(
                "cu_seqlens_ki must be contiguous int32 with the same device/shape as cu_seqlens_k"
            )
    if compression_centers == 4 and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("prepare compressed indexer schedule before Graph capture")

    if cu_seqlens_q.dtype != torch.int32 or cu_seqlens_k.dtype != torch.int32:
        raise TypeError("cu_seqlens_q and cu_seqlens_k must be int32")
    if not cu_seqlens_q.is_cuda or not cu_seqlens_k.is_cuda:
        raise ValueError("cu_seqlens tensors must be CUDA tensors")
    if cu_seqlens_q.device != cu_seqlens_k.device:
        raise ValueError("cu_seqlens tensors must be on the same CUDA device")
    if not cu_seqlens_q.is_contiguous() or not cu_seqlens_k.is_contiguous():
        raise ValueError("cu_seqlens tensors must be contiguous")
    if cu_seqlens_q.ndim != 1 or cu_seqlens_k.ndim != 1:
        raise ValueError("cu_seqlens tensors must be one-dimensional")
    if cu_seqlens_q.numel() != cu_seqlens_k.numel():
        raise ValueError("Q and K cu_seqlens must have the same batch size")
    if cu_seqlens_q.numel() < 2:
        raise ValueError("batch must be positive")
    if total_q <= 0:
        raise ValueError("total_q must be positive")
    _validate_fragment_indices(fragment_indices, cu_seqlens_q, cu_seqlens_q)

    batch = cu_seqlens_q.numel() - 1
    num_task_slots = _num_indexer_task_slots(total_q, batch)
    if type(use_fp16_score) is not bool:
        raise TypeError("use_fp16_score must be a Python bool")
    q_per_topk_cta = 4 if use_fp16_score else 2
    num_topk_task_slots = _num_indexer_topk_task_slots(
        total_q,
        batch,
        q_per_topk_cta,
    )
    if (
        schedule is None
        or schedule.task_batch_idx.numel() < num_task_slots
        or schedule.topk_task_batch_idx is None
        or schedule.topk_task_q_local_begin is None
        or schedule.q_per_topk_cta != q_per_topk_cta
        or schedule.topk_task_batch_idx.numel() < num_topk_task_slots
        or schedule.topk_task_q_local_begin.numel() < num_topk_task_slots
    ):
        schedule = allocate_indexer_schedule(
            total_q=total_q,
            batch=batch,
            device=cu_seqlens_q.device,
            use_fp16_score=use_fp16_score,
        )
    _validate_schedule_storage(
        schedule,
        num_task_slots=num_task_slots,
        num_topk_task_slots=num_topk_task_slots,
        device=cu_seqlens_q.device,
    )

    kernel = _get_schedule_kernel(q_per_topk_cta)
    cu_q_cute = _as_dynamic_tensor(cu_seqlens_q)
    cu_k_cute = _as_dynamic_tensor(cu_seqlens_k)
    task_batch_cute = _as_dynamic_tensor(schedule.task_batch_idx)
    task_q_cluster_cute = _as_dynamic_tensor(schedule.task_q_cluster_begin)
    topk_task_batch_cute = _as_dynamic_tensor(schedule.topk_task_batch_idx)
    topk_task_q_local_cute = _as_dynamic_tensor(schedule.topk_task_q_local_begin)
    fragment_cute = (
        _as_dynamic_tensor(fragment_indices) if fragment_indices is not None else None
    )
    device_index = cu_seqlens_q.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device_index)
    if compression_centers == 4:
        schedule.total_q = total_q
        schedule.batch = batch
        _allocate_compact_tables(schedule, cu_seqlens_q.device)
        compact_kernel = _get_compact_schedule_kernel(q_per_topk_cta)
        compact_validate_args = (
            cu_q_cute,
            cu_k_cute,
            _as_dynamic_tensor(cu_seqlens_ki),
            fragment_cute,
            _as_dynamic_tensor(schedule._compact_buffers[1]),
            _as_dynamic_tensor(schedule.score_row_offsets),
        )
        _compact_launch(
            "indexer_compact_validate",
            compact_kernel.validate_only,
            compact_validate_args,
            capability,
        )
    compile_key = (
        "sm100_pro_indexer_schedule",
        capability,
        kernel.q_per_cluster,
        kernel.q_per_topk_cta,
        kernel.threads_per_cta,
        fragment_indices is not None,
    )
    if compile_key not in _compile_cache:

        def _do_compile():
            stream = _make_env_stream()
            return cute.compile(
                kernel,
                cu_q_cute,
                cu_k_cute,
                task_batch_cute,
                task_q_cluster_cute,
                topk_task_batch_cute,
                topk_task_q_local_cute,
                Int32(batch),
                Int32(num_task_slots),
                Int32(num_topk_task_slots),
                fragment_cute,
                stream,
                options="--enable-tvm-ffi",
            )

        _compile_cache[compile_key] = compile_or_load(
            compile_key,
            _do_compile,
            log_prefix="sm100_pro_indexer_schedule",
        )

    _call_compiled(
        _compile_cache[compile_key],
        cu_q_cute,
        cu_k_cute,
        task_batch_cute,
        task_q_cluster_cute,
        topk_task_batch_cute,
        topk_task_q_local_cute,
        Int32(batch),
        Int32(num_task_slots),
        Int32(num_topk_task_slots),
        fragment_cute,
    )
    schedule.num_task_slots = num_task_slots
    schedule.num_topk_task_slots = num_topk_task_slots
    schedule.total_q = total_q
    schedule.batch = batch
    schedule.q_per_topk_cta = q_per_topk_cta
    schedule._cu_seqlens_q = cu_seqlens_q
    schedule._cu_seqlens_k = cu_seqlens_k
    schedule._fragment_indices = fragment_indices
    schedule.generation += 1
    schedule.compression_centers = compression_centers
    schedule._cu_seqlens_ki = cu_seqlens_ki
    if score_capacity is not None or compression_centers == 0:
        schedule.score_capacity = score_capacity
    if compression_centers == 4:
        compact_args = (
            cu_q_cute,
            cu_k_cute,
            _as_dynamic_tensor(cu_seqlens_ki),
            fragment_cute,
            _as_dynamic_tensor(schedule.c4_task_info),
            _as_dynamic_tensor(schedule.c4_merge_table),
            _as_dynamic_tensor(schedule.score_row_lengths),
            _as_dynamic_tensor(schedule.score_row_offsets),
            topk_task_batch_cute,
            topk_task_q_local_cute,
            tuple(
                _as_dynamic_tensor(t)
                for _, b, q in schedule.score_topk_buckets
                for t in (b, q)
            ),
            tuple(_as_dynamic_tensor(t) for t in schedule._compact_buffers),
            tuple(_as_dynamic_tensor(t) for t in schedule._scan_buffers),
        )
        _compact_launch(
            "indexer_compact_schedule_" + str(q_per_topk_cta),
            compact_kernel,
            compact_args,
            capability,
        )
    else:
        schedule.c4_task_info = None
        schedule.c4_merge_table = None
        schedule.c4_partial_capacity = 0
        schedule.c4_split_capacity = 0
        schedule._compact_buffers = ()
        schedule._scan_buffers = ()
        schedule.score_row_offsets = None
        schedule.score_row_lengths = None
        schedule.score_topk_buckets = ()
    return schedule


def indexer_gemm(
    qi: torch.Tensor,
    ki: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    cu_seqlens_ki: torch.Tensor | None = None,
    fragment_indices: torch.Tensor | None = None,
    schedule: IndexerSchedule | None = None,
    max_seqlen_k: int,
    sm_scale: float,
    causal: bool = True,
    use_fp16_score: bool = False,
    c4_split: bool | None = None,
    topk_score_out: torch.Tensor | None = None,
    block_lse_log2_out: torch.Tensor | None = None,
    idx_lse_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run K1 and return ``(topk_score, block_lse_log2, idx_lse)``.

    ``idx_lse`` is contiguous ``[total_q, 16]`` in the natural-log domain.
    ``block_lse_log2`` holds one log2 partition function per KBlock, summed
    over all index heads. The other outputs use Q-packed, KBlock-dense capacity. Only causal-visible
    block entries are written; aligned KBlock tails remain uninitialized.
    When supplied, ``fragment_indices[b]`` redirects fragment ``b`` to
    ``cu_seqlens_k[fragment_indices[b]]`` as its physical K-prefix start.
    K1 consumes a reusable device-side LPT task table and distributes its
    entries with the CLC persistent scheduler.
    With ``cu_seqlens_ki``, KI contains four adjacent centers per block16;
    the metadata gives physical center offsets and LSE weights each center
    by its causally visible token count. Without it, KI has one row per
    original token. ``cu_seqlens_k`` retains original token offsets.
    ``c4_split`` selects a math-warp tile assignment; the default uses
    whole tiles per warpgroup.
    """

    if type(use_fp16_score) is not bool:
        raise TypeError("use_fp16_score must be a Python bool")
    compression_centers = 4 if cu_seqlens_ki is not None else 0
    if compression_centers == 4:
        if (
            cu_seqlens_ki.dtype != torch.int32
            or cu_seqlens_ki.device != cu_seqlens_k.device
            or cu_seqlens_ki.shape != cu_seqlens_k.shape
            or not cu_seqlens_ki.is_contiguous()
        ):
            raise ValueError(
                "cu_seqlens_ki must be contiguous int32 with the same device/shape as cu_seqlens_k"
            )
    kernel = _get_kernel(causal, use_fp16_score=use_fp16_score)
    if qi.dtype != torch.bfloat16 or ki.dtype != torch.bfloat16:
        raise TypeError("qi and ki must be BF16")
    if qi.ndim != 3 or tuple(qi.shape[1:]) != (
        kernel.q_heads,
        kernel.head_dim,
    ):
        raise ValueError(
            f"qi must have shape [total_q, {kernel.q_heads}, {kernel.head_dim}]"
        )
    if ki.ndim != 3 or tuple(ki.shape[1:]) != (
        kernel.kv_heads,
        kernel.head_dim,
    ):
        raise ValueError(
            f"ki must have shape [total_k, {kernel.kv_heads}, {kernel.head_dim}]"
        )
    if not qi.is_cuda or not ki.is_cuda:
        raise ValueError("qi and ki must be CUDA tensors")
    if qi.device != ki.device:
        raise ValueError("qi and ki must be on the same CUDA device")
    if not qi.is_contiguous() or not ki.is_contiguous():
        raise ValueError("qi and ki must be contiguous")
    if cu_seqlens_q.dtype != torch.int32 or cu_seqlens_k.dtype != torch.int32:
        raise TypeError("cu_seqlens_q and cu_seqlens_k must be int32")
    if not cu_seqlens_q.is_cuda or not cu_seqlens_k.is_cuda:
        raise ValueError("cu_seqlens_q and cu_seqlens_k must be CUDA tensors")
    if cu_seqlens_q.device != qi.device or cu_seqlens_k.device != qi.device:
        raise ValueError("cu_seqlens tensors must be on the same device as qi")
    if not cu_seqlens_q.is_contiguous() or not cu_seqlens_k.is_contiguous():
        raise ValueError("cu_seqlens tensors must be contiguous")
    if cu_seqlens_q.ndim != 1 or cu_seqlens_k.ndim != 1:
        raise ValueError("cu_seqlens tensors must be one-dimensional")
    if cu_seqlens_q.numel() != cu_seqlens_k.numel():
        raise ValueError("Q and K cu_seqlens must have the same batch size")
    if cu_seqlens_q.numel() < 2:
        raise ValueError("batch must be positive")
    _validate_fragment_indices(fragment_indices, cu_seqlens_q, qi)
    if max_seqlen_k <= 0:
        raise ValueError("max_seqlen_k must be positive")
    if not math_is_finite_positive(sm_scale):
        raise ValueError("sm_scale must be finite and positive")

    total_q = qi.shape[0]
    batch = cu_seqlens_q.numel() - 1
    if schedule is None:
        schedule = prepare_indexer_schedule(
            cu_seqlens_q,
            cu_seqlens_k,
            total_q=total_q,
            fragment_indices=fragment_indices,
            cu_seqlens_ki=cu_seqlens_ki,
            use_fp16_score=use_fp16_score,
        )
    else:
        _validate_prepared_schedule(
            schedule,
            cu_seqlens_q,
            cu_seqlens_k,
            fragment_indices,
            total_q=total_q,
            device=qi.device,
            q_per_topk_cta=4 if use_fp16_score else 2,
        )
    if schedule.compression_centers != compression_centers:
        raise ValueError("prepare schedule for the same KI layout as forward")
    if compression_centers == 4:
        if (
            schedule._cu_seqlens_ki is not cu_seqlens_ki
            or schedule.compression_centers != 4
        ):
            raise ValueError("prepare schedule with the same compact KI metadata")
    if compression_centers == 4:
        _check_compact_bounds(
            schedule,
            ki,
            total_q,
            max_seqlen_k,
            (1 << 63) - 1,
            torch.cuda.get_device_capability(qi.device),
        )
    num_kv_blocks = (max_seqlen_k + kernel.block_size - 1) // kernel.block_size
    kv_block_stride = (num_kv_blocks + 31) // 32 * 32

    expected_score_dtype = torch.float16 if use_fp16_score else torch.float32
    idx_lse = idx_lse_out
    if idx_lse is None:
        idx_lse = torch.empty(
            (total_q, kernel.q_heads), dtype=torch.float32, device=qi.device
        )
    topk_score = topk_score_out
    if topk_score is None:
        topk_score = torch.empty(
            (total_q, kv_block_stride),
            dtype=expected_score_dtype,
            device=qi.device,
        )
    block_lse_log2 = block_lse_log2_out
    if block_lse_log2 is None:
        block_lse_log2 = torch.empty(
            (total_q, kv_block_stride),
            dtype=torch.float32,
            device=qi.device,
        )
    expected_outputs = (
        (topk_score, (total_q, kv_block_stride), expected_score_dtype, "topk_score"),
        (
            block_lse_log2,
            (total_q, kv_block_stride),
            torch.float32,
            "block_lse_log2",
        ),
        (idx_lse, (total_q, kernel.q_heads), torch.float32, "idx_lse"),
    )
    for tensor, shape, dtype, name in expected_outputs:
        if (
            tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device != qi.device
            or not tensor.is_cuda
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"{name} must be contiguous {dtype} on {qi.device} with shape {shape}"
            )

    q_flat = qi.view(total_q * kernel.q_heads, kernel.head_dim)
    k_flat = ki.view(ki.shape[0], kernel.head_dim)
    q_cute = _as_dynamic_tensor(q_flat)
    k_cute = _as_dynamic_tensor(k_flat)
    topk_score_cute = _as_dynamic_tensor(topk_score)
    block_lse_log2_cute = _as_dynamic_tensor(block_lse_log2)
    idx_lse_cute = _as_dynamic_tensor(idx_lse)
    cu_q_cute = _as_dynamic_tensor(cu_seqlens_q)
    cu_k_cute = _as_dynamic_tensor(cu_seqlens_k)
    task_batch_cute = _as_dynamic_tensor(schedule.task_batch_idx)
    task_q_cluster_cute = _as_dynamic_tensor(schedule.task_q_cluster_begin)
    compact_tasks = compression_centers == 4
    partials = None
    chunk_info_cute = None
    task_info_cute = None
    partials_cute = None
    if compact_tasks:
        task_info_cute = _as_dynamic_tensor(schedule.c4_task_info)
        # Split-K row partials (l, m); every slot is written before it is read.
        partials = torch.empty(
            (max(schedule.c4_partial_capacity, 1) * 256 * 2,),
            dtype=torch.float32,
            device=qi.device,
        )
        partials_cute = _as_dynamic_tensor(partials)
    fragment_cute = (
        _as_dynamic_tensor(fragment_indices) if fragment_indices is not None else None
    )

    device_index = qi.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device_index)
    if c4_split is None:
        c4_split = bool(schedule.c4_split)
    kernel = _get_kernel(
        causal,
        capability == (10, 3),
        use_fp16_score,
        int(compression_centers),
        bool(c4_split) and compression_centers == 4,
        True,
    )
    compile_key = (
        "sm100_pro_indexer_k1",
        capability,
        qi.dtype,
        ki.dtype,
        *_k1_compile_signature(kernel),
        fragment_indices is not None,
        task_info_cute is not None,
    )
    if compile_key not in _compile_cache:

        def _do_compile():
            stream = _make_env_stream()
            return cute.compile(
                kernel,
                q_cute,
                k_cute,
                topk_score_cute,
                block_lse_log2_cute,
                idx_lse_cute,
                cu_q_cute,
                cu_k_cute,
                Float32(sm_scale),
                Int32(batch),
                Int32(total_q),
                task_batch_cute,
                task_q_cluster_cute,
                fragment_cute,
                chunk_info_cute,
                partials_cute,
                task_info_cute,
                stream,
                options="--enable-tvm-ffi",
            )

        _compile_cache[compile_key] = compile_or_load(
            compile_key,
            _do_compile,
            log_prefix="sm100_pro_indexer_k1",
        )

    compiled = _compile_cache[compile_key]
    _call_compiled(
        compiled,
        q_cute,
        k_cute,
        topk_score_cute,
        block_lse_log2_cute,
        idx_lse_cute,
        cu_q_cute,
        cu_k_cute,
        Float32(sm_scale),
        Int32(batch),
        Int32(total_q),
        task_batch_cute,
        task_q_cluster_cute,
        fragment_cute,
        chunk_info_cute,
        partials_cute,
        task_info_cute,
        None,  # tree
        None,  # dense score layout; AOT functions require explicit defaults
    )
    if compact_tasks and schedule.c4_split_capacity > 0:
        _c4_merge_split_lse(partials, schedule, idx_lse, capability)
    return topk_score, block_lse_log2, idx_lse


@cache
def _get_c4_merge_kernel() -> MsaIndexerC4LseMergeSm100:
    return MsaIndexerC4LseMergeSm100()


def _c4_merge_split_lse(partials, schedule, idx_lse, capability) -> None:
    """Combine split-K row partials of compressed K1 tasks into idx_lse."""

    kernel = _get_c4_merge_kernel()
    partials_cute = _as_dynamic_tensor(partials)
    table_cute = _as_dynamic_tensor(schedule.c4_merge_table)
    idx_lse_cute = _as_dynamic_tensor(idx_lse)
    compile_key = ("sm100_c4_lse_merge", capability)
    if compile_key not in _compile_cache:

        def _do_compile():
            stream = _make_env_stream()
            return cute.compile(
                kernel,
                partials_cute,
                table_cute,
                idx_lse_cute,
                Int32(schedule.c4_split_capacity),
                stream,
                options="--enable-tvm-ffi",
            )

        _compile_cache[compile_key] = compile_or_load(
            compile_key,
            _do_compile,
            log_prefix="sm100_c4_lse_merge",
        )
    _call_compiled(
        _compile_cache[compile_key],
        partials_cute,
        table_cute,
        idx_lse_cute,
        Int32(schedule.c4_split_capacity),
    )


def math_is_finite_positive(value: float) -> bool:
    """Avoid importing a tensor operation for scalar validation."""

    value = float(value)
    return value > 0.0 and value != float("inf")


def indexer_topk(
    topk_score: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    fragment_indices: torch.Tensor | None = None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    init_blocks: int,
    local_blocks: int,
    causal: bool = True,
    deterministic: bool = False,
    schedule: IndexerSchedule | None = None,
    workspace: TopkSelectWorkspace | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run K2 and return public ``[1, total_q, K]`` ids and lengths.

    Deterministic mode resolves exact score ties by smaller block id and
    stores the valid output prefix in ascending block-id order.
    """

    if type(deterministic) is not bool:
        raise TypeError("deterministic must be a Python bool")
    use_fp16_score = topk_score.dtype == torch.float16
    kernel = _get_topk_kernel(
        causal,
        init_blocks,
        local_blocks,
        deterministic,
        use_fp16_score,
    )
    if topk_score.dtype not in (torch.float16, torch.float32):
        raise TypeError("topk_score must be FP16 or FP32")
    if not topk_score.is_cuda or not topk_score.is_contiguous():
        raise ValueError("topk_score must be a contiguous CUDA tensor")
    if topk_score.data_ptr() % 16 != 0:
        raise ValueError("topk_score must be 16-byte aligned")
    if topk_score.ndim != 2:
        raise ValueError("topk_score must have shape [total_q, kv_block_stride]")
    if cu_seqlens_q.dtype != torch.int32 or cu_seqlens_k.dtype != torch.int32:
        raise TypeError("cu_seqlens_q and cu_seqlens_k must be int32")
    if not cu_seqlens_q.is_cuda or not cu_seqlens_k.is_cuda:
        raise ValueError("cu_seqlens tensors must be CUDA tensors")
    if (
        cu_seqlens_q.device != topk_score.device
        or cu_seqlens_k.device != topk_score.device
    ):
        raise ValueError("cu_seqlens tensors must be on the same CUDA device")
    if not cu_seqlens_q.is_contiguous() or not cu_seqlens_k.is_contiguous():
        raise ValueError("cu_seqlens tensors must be contiguous")
    if cu_seqlens_q.ndim != 1 or cu_seqlens_k.ndim != 1:
        raise ValueError("cu_seqlens tensors must be one-dimensional")
    if cu_seqlens_q.numel() != cu_seqlens_k.numel():
        raise ValueError("Q and K cu_seqlens must have the same batch size")
    _validate_fragment_indices(fragment_indices, cu_seqlens_q, topk_score)
    if max_seqlen_q <= 0 or max_seqlen_k <= 0:
        raise ValueError("max_seqlen_q and max_seqlen_k must be positive")
    if max_seqlen_k > kernel.max_kv_blocks * kernel.block_size:
        raise ValueError("K2 supports at most 1M KV tokens")
    num_kv_blocks = (max_seqlen_k + kernel.block_size - 1) // kernel.block_size
    kv_block_stride = (num_kv_blocks + 31) // 32 * 32
    if topk_score.shape[1] != kv_block_stride:
        raise ValueError(
            f"topk_score stride must be {kv_block_stride} for max_seqlen_k"
        )

    batch = cu_seqlens_q.numel() - 1
    total_q = topk_score.shape[0]
    if (
        schedule is None
        and workspace is not None
        and workspace.schedule is not None
        and _schedule_binding_matches(
            workspace.schedule,
            cu_seqlens_q,
            cu_seqlens_k,
            fragment_indices,
            total_q=total_q,
            q_per_topk_cta=kernel.q_per_cta,
        )
    ):
        schedule = workspace.schedule
    if schedule is not None:
        _validate_prepared_schedule(
            schedule,
            cu_seqlens_q,
            cu_seqlens_k,
            fragment_indices,
            total_q=total_q,
            device=topk_score.device,
            q_per_topk_cta=kernel.q_per_cta,
        )
    if workspace is None:
        workspace = allocate_topk_select_workspace(
            total_q=total_q,
            device=topk_score.device,
        )
    _validate_topk_select_workspace(
        workspace,
        total_q=total_q,
        device=topk_score.device,
        topk=kernel.topk,
    )
    workspace.schedule = schedule
    topk_idx = workspace.topk_idx
    topk_length = workspace.topk_length
    topk_score_cute = _as_dynamic_tensor(topk_score)
    cu_q_cute = _as_dynamic_tensor(cu_seqlens_q)
    cu_k_cute = _as_dynamic_tensor(cu_seqlens_k)
    fragment_cute = (
        _as_dynamic_tensor(fragment_indices) if fragment_indices is not None else None
    )
    topk_idx_cute = _as_dynamic_tensor(topk_idx)
    topk_length_cute = _as_dynamic_tensor(topk_length)
    task_batch_cute = (
        _as_dynamic_tensor(schedule.topk_task_batch_idx)
        if schedule is not None
        else None
    )
    task_q_local_cute = (
        _as_dynamic_tensor(schedule.topk_task_q_local_begin)
        if schedule is not None
        else None
    )
    num_task_slots = schedule.num_topk_task_slots if schedule is not None else 0

    device_index = topk_score.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device_index)
    task_capacity = (
        num_task_slots
        if schedule is not None
        else batch * ((max_seqlen_q + kernel.q_per_cta - 1) // kernel.q_per_cta)
    )
    topk_config = select_topk_config(
        topk_score.shape[1],
        task_capacity,
        torch.cuda.get_device_properties(device_index).multi_processor_count,
        use_fp16_score,
    )
    kernel = _get_topk_kernel(
        causal, init_blocks, local_blocks, deterministic, use_fp16_score, topk_config
    )
    compile_key = (
        "sm100_pro_indexer_k2_v2",
        capability,
        topk_score.dtype,
        *_k2_compile_signature(kernel),
        fragment_indices is not None,
        schedule is not None,
    )
    if compile_key not in _compile_cache:

        def _do_compile():
            stream = _make_env_stream()
            return cute.compile(
                kernel,
                topk_score_cute,
                cu_q_cute,
                cu_k_cute,
                topk_idx_cute,
                topk_length_cute,
                Int32(batch),
                Int32(max_seqlen_q),
                fragment_cute,
                None,
                None,
                task_batch_cute,
                task_q_local_cute,
                Int32(num_task_slots),
                stream,
                options="--enable-tvm-ffi",
            )

        _compile_cache[compile_key] = compile_or_load(
            compile_key,
            _do_compile,
            log_prefix="sm100_pro_indexer_k2",
        )

    compiled = _compile_cache[compile_key]
    _call_compiled(
        compiled,
        topk_score_cute,
        cu_q_cute,
        cu_k_cute,
        topk_idx_cute,
        topk_length_cute,
        Int32(batch),
        Int32(max_seqlen_q),
        fragment_cute,
        None,
        None,
        task_batch_cute,
        task_q_local_cute,
        Int32(num_task_slots),
        None,  # tree
        None,  # dense score layout; AOT functions require explicit defaults
    )
    return topk_idx.unsqueeze(0), topk_length.unsqueeze(0)


def allocate_topk_select_workspace(
    *,
    total_q: int,
    device: torch.device,
) -> TopkSelectWorkspace:
    """Allocate output storage for repeated ``topk_select`` calls."""

    if total_q <= 0:
        raise ValueError("total_q must be positive")
    topk = _get_topk_kernel(True, 0, 1, False).topk
    return TopkSelectWorkspace(
        topk_idx=torch.empty(
            (total_q, topk),
            dtype=torch.int32,
            device=device,
        ),
        topk_length=torch.empty(
            (total_q,),
            dtype=torch.int32,
            device=device,
        ),
    )


def _validate_topk_select_workspace(
    workspace: TopkSelectWorkspace,
    *,
    total_q: int,
    device: torch.device,
    topk: int,
) -> None:
    expected = (
        (workspace.topk_idx, (total_q, topk), "topk_idx"),
        (workspace.topk_length, (total_q,), "topk_length"),
    )
    for tensor, shape, name in expected:
        if tensor.dtype != torch.int32:
            raise TypeError(f"workspace {name} must be int32")
        if tensor.device != device or not tensor.is_cuda:
            raise ValueError(f"workspace {name} must be on {device}")
        if tuple(tensor.shape) != shape or not tensor.is_contiguous():
            raise ValueError(f"workspace {name} must be contiguous with shape {shape}")
        if tensor.data_ptr() % 16 != 0:
            raise ValueError(f"workspace {name} must be 16-byte aligned")


def topk_select(
    topk_score: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_kv: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_kv: int,
    fragment_indices: torch.Tensor | None = None,
    schedule: IndexerSchedule | None = None,
    workspace: TopkSelectWorkspace | None = None,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select fixed MSA v2 causal TopK-128 blocks from FP16 or FP32 scores.

    FP16 scores use one packed 32-bit ranking key per candidate: the high 16
    bits encode the ordered score and the low 16 bits encode reverse block id.
    This makes exact ties prefer the smaller block id while public indices stay
    int32. The final visible block is reserved as the local block.
    """

    return indexer_topk(
        topk_score,
        cu_seqlens_q,
        cu_seqlens_kv,
        fragment_indices=fragment_indices,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_kv,
        init_blocks=0,
        local_blocks=1,
        causal=True,
        deterministic=deterministic,
        schedule=schedule,
        workspace=workspace,
    )


def allocate_indexer_workspace(
    *,
    total_q: int,
    max_seqlen_k: int,
    device: torch.device,
    init_blocks: int,
    local_blocks: int,
    causal: bool = True,
    deterministic: bool = False,
    use_fp16_score: bool = False,
) -> IndexerForwardWorkspace:
    """Allocate outputs; bind intermediate storage on the first warmup call.

    Candidate capacity depends on schedule visibility, which is not an input
    to this public allocator. Preparation and warmup must precede capture.
    """

    if type(use_fp16_score) is not bool:
        raise TypeError("use_fp16_score must be a Python bool")
    gemm = _get_kernel(causal, use_fp16_score=use_fp16_score)
    topk = _get_topk_kernel(
        causal,
        init_blocks,
        local_blocks,
        deterministic,
        use_fp16_score,
    )
    if total_q < 0:
        raise ValueError("total_q must be nonnegative")
    if max_seqlen_k <= 0:
        raise ValueError("max_seqlen_k must be positive")
    if max_seqlen_k > topk.max_kv_blocks * topk.block_size:
        raise ValueError("K2 supports at most 1M KV tokens")

    return IndexerForwardWorkspace(
        idx_lse=torch.empty(
            (total_q, gemm.q_heads), dtype=torch.float32, device=device
        ),
        topk_score=torch.empty(
            (0,),
            dtype=torch.float16 if use_fp16_score else torch.float32,
            device=device,
        ),
        block_lse_log2=torch.empty(
            (0,),
            dtype=torch.float32,
            device=device,
        ),
        topk_idx=torch.empty((total_q, topk.topk), dtype=torch.int32, device=device),
        topk_length=torch.empty((total_q,), dtype=torch.int32, device=device),
        topk_lse=torch.empty(
            (total_q, gemm.q_heads), dtype=torch.float32, device=device
        ),
    )


def _forward_intermediate_shapes(
    schedule: IndexerSchedule, total_q: int, max_seqlen_k: int, heads: int
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if schedule.compression_centers == 4:
        capacity = schedule.score_capacity
        if capacity is None:
            capacity = total_q * (((max_seqlen_k + 15) // 16 + 31) // 32 * 32)
        return (capacity,), (capacity,)
    blocks = (max_seqlen_k + 15) // 16
    stride = (blocks + 31) // 32 * 32
    return (total_q, stride), (total_q, stride)


def _validate_forward_workspace(
    workspace: IndexerForwardWorkspace,
    kernel: MsaIndexerForwardSm100,
    *,
    total_q: int,
    max_seqlen_k: int,
    device: torch.device,
) -> None:
    gemm = kernel.gemm
    topk = kernel.topk
    score_shape, block_lse_shape = _forward_intermediate_shapes(
        workspace.schedule, total_q, max_seqlen_k, gemm.q_heads
    )
    expected = (
        (
            workspace.idx_lse,
            (total_q, gemm.q_heads),
            torch.float32,
            "idx_lse",
        ),
        (
            workspace.topk_score,
            score_shape,
            torch.float16 if gemm.use_fp16_score else torch.float32,
            "topk_score",
        ),
        (
            workspace.block_lse_log2,
            block_lse_shape,
            torch.float32,
            "block_lse_log2",
        ),
        (
            workspace.topk_idx,
            (total_q, topk.topk),
            torch.int32,
            "topk_idx",
        ),
        (
            workspace.topk_length,
            (total_q,),
            torch.int32,
            "topk_length",
        ),
        (
            workspace.topk_lse,
            (total_q, gemm.q_heads),
            torch.float32,
            "topk_lse",
        ),
    )
    for tensor, shape, dtype, name in expected:
        if tensor.device != device or not tensor.is_cuda:
            raise ValueError(f"workspace {name} must be on {device}")
        if tensor.dtype != dtype or tuple(tensor.shape) != shape:
            raise ValueError(
                f"workspace {name} must have shape {shape} and dtype {dtype}"
            )
        if not tensor.is_contiguous():
            raise ValueError(f"workspace {name} must be contiguous")


def indexer_gemm_topk(
    qi: torch.Tensor,
    ki: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    cu_seqlens_ki: torch.Tensor | None = None,
    fragment_indices: torch.Tensor | None = None,
    schedule: IndexerSchedule | None = None,
    score_capacity: int | None = None,
    max_seqlen_q: int,
    max_seqlen_k: int,
    sm_scale: float,
    init_blocks: int,
    local_blocks: int,
    causal: bool = True,
    workspace: IndexerForwardWorkspace | None = None,
    deterministic: bool = False,
    use_fp16_score: bool = False,
    ignore_local_block: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run PDL K1+K2 and return the public four-tensor contract.

    ``topk_lse`` shares the mean partition function across index heads:
    ``logsumexp(per_head_lse) - log(16)``, broadcast to contiguous ``[Tq, 16]``.
    It covers selected blocks; ``idx_lse`` retains the per-head LSE over all
    visible keys.

    With ``ignore_local_block=True``, only ``topk_lse`` excludes the query's
    current block. Attention indices, lengths and full ``idx_lse`` are
    unchanged. Empty selected sets have LSE ``-inf``.

    Deterministic mode fixes TopK ties and index order so all four outputs are
    reproducible for the same input, device, and compiled binary.
    ``fragment_indices`` uses the same shared-K prefix contract as SM100 Pro
    sparse attention: K starts at the referenced fragment and ends at
    ``cu_seqlens_k[b + 1]``.
    With ``cu_seqlens_ki``, KI stores four compact centers per block16 and
    the metadata gives physical center offsets. Without it, KI has one row
    per original token. Logical token metadata and block IDs are unchanged.
    Prepare the matching schedule before Graph capture; its metadata can be
    reused until lengths or fragment mappings change.
    """

    _validate_score_capacity(score_capacity)
    compression_centers = 4 if cu_seqlens_ki is not None else 0
    if score_capacity is not None and compression_centers == 0:
        raise ValueError("score_capacity requires cu_seqlens_ki")
    if compression_centers == 4:
        if (
            cu_seqlens_ki.dtype != torch.int32
            or cu_seqlens_ki.device != cu_seqlens_k.device
            or cu_seqlens_ki.shape != cu_seqlens_k.shape
            or not cu_seqlens_ki.is_contiguous()
        ):
            raise ValueError(
                "cu_seqlens_ki must be contiguous int32 with the same device/shape as cu_seqlens_k"
            )
    if compression_centers and not causal:
        raise ValueError("compressed indexer currently requires causal attention")
    if type(ignore_local_block) is not bool:
        raise TypeError("ignore_local_block must be a Python bool")
    if ignore_local_block and not causal:
        raise ValueError("ignore_local_block requires causal attention")
    if type(use_fp16_score) is not bool:
        raise TypeError("use_fp16_score must be a Python bool")
    if (
        schedule is None
        and workspace is not None
        and workspace.schedule is not None
        and workspace.schedule.compression_centers == compression_centers
        and workspace.schedule._cu_seqlens_ki is cu_seqlens_ki
        and _schedule_binding_matches(
            workspace.schedule,
            cu_seqlens_q,
            cu_seqlens_k,
            fragment_indices,
            total_q=qi.shape[0],
            q_per_topk_cta=4 if use_fp16_score else 2,
        )
    ):
        schedule = workspace.schedule
    if schedule is not None and score_capacity is not None:
        if (
            schedule.score_capacity is not None
            and schedule.score_capacity != score_capacity
        ):
            raise ValueError("score_capacity must match the explicit schedule")
        if schedule.score_capacity is None:
            schedule.score_capacity = score_capacity
            schedule.generation += 1
    if (
        schedule is not None
        and workspace is not None
        and schedule._cu_seqlens_ki is cu_seqlens_ki
        and _workspace_matches(
            workspace,
            qi,
            ki,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            sm_scale,
            init_blocks,
            local_blocks,
            causal,
            deterministic,
            use_fp16_score,
            ignore_local_block,
            compression_centers,
            fragment_indices,
            schedule,
        )
    ):
        if (
            workspace._compiled is None
            or workspace._cute_tensors is None
            or workspace._runtime_args is None
        ):
            raise RuntimeError("bound workspace is missing compiled launch state")
        _call_compiled(
            workspace._compiled,
            *workspace._cute_tensors,
            *workspace._runtime_args,
        )
        return _forward_outputs(workspace)

    kernel = _get_forward_kernel(
        causal,
        init_blocks,
        local_blocks,
        deterministic,
        use_fp16_score=use_fp16_score,
        ignore_local_block=ignore_local_block,
    )
    gemm = kernel.gemm
    topk = kernel.topk
    if qi.dtype != torch.bfloat16 or ki.dtype != torch.bfloat16:
        raise TypeError("qi and ki must be BF16")
    if qi.ndim != 3 or tuple(qi.shape[1:]) != (gemm.q_heads, gemm.head_dim):
        raise ValueError(
            f"qi must have shape [total_q, {gemm.q_heads}, {gemm.head_dim}]"
        )
    if ki.ndim != 3 or tuple(ki.shape[1:]) != (gemm.kv_heads, gemm.head_dim):
        raise ValueError(
            f"ki must have shape [total_k, {gemm.kv_heads}, {gemm.head_dim}]"
        )
    if not qi.is_cuda or not ki.is_cuda or qi.device != ki.device:
        raise ValueError("qi and ki must be CUDA tensors on the same device")
    if not qi.is_contiguous() or not ki.is_contiguous():
        raise ValueError("qi and ki must be contiguous")
    if cu_seqlens_q.dtype != torch.int32 or cu_seqlens_k.dtype != torch.int32:
        raise TypeError("cu_seqlens_q and cu_seqlens_k must be int32")
    if not cu_seqlens_q.is_cuda or not cu_seqlens_k.is_cuda:
        raise ValueError("cu_seqlens tensors must be CUDA tensors")
    if cu_seqlens_q.device != qi.device or cu_seqlens_k.device != qi.device:
        raise ValueError("cu_seqlens tensors must be on the same device as qi")
    if not cu_seqlens_q.is_contiguous() or not cu_seqlens_k.is_contiguous():
        raise ValueError("cu_seqlens tensors must be contiguous")
    if cu_seqlens_q.ndim != 1 or cu_seqlens_k.ndim != 1:
        raise ValueError("cu_seqlens tensors must be one-dimensional")
    if cu_seqlens_q.numel() != cu_seqlens_k.numel():
        raise ValueError("Q and K cu_seqlens must have the same batch size")
    if cu_seqlens_q.numel() < 2:
        raise ValueError("batch must be positive")
    _validate_fragment_indices(fragment_indices, cu_seqlens_q, qi)
    if max_seqlen_q <= 0 or max_seqlen_k <= 0:
        raise ValueError("max_seqlen_q and max_seqlen_k must be positive")
    if max_seqlen_k > topk.max_kv_blocks * topk.block_size:
        raise ValueError("K2 supports at most 1M KV tokens")
    if not math_is_finite_positive(sm_scale):
        raise ValueError("sm_scale must be finite and positive")

    batch = cu_seqlens_q.numel() - 1
    total_q = qi.shape[0]
    if workspace is None:
        workspace = allocate_indexer_workspace(
            total_q=total_q,
            max_seqlen_k=max_seqlen_k,
            device=qi.device,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            causal=causal,
            deterministic=deterministic,
            use_fp16_score=use_fp16_score,
        )
    if schedule is None:
        schedule = prepare_indexer_schedule(
            cu_seqlens_q,
            cu_seqlens_k,
            total_q=total_q,
            fragment_indices=fragment_indices,
            schedule=workspace.schedule,
            use_fp16_score=use_fp16_score,
            cu_seqlens_ki=cu_seqlens_ki,
            score_capacity=score_capacity,
        )
    else:
        _validate_prepared_schedule(
            schedule,
            cu_seqlens_q,
            cu_seqlens_k,
            fragment_indices,
            total_q=total_q,
            device=qi.device,
            q_per_topk_cta=topk.q_per_cta,
        )
    if schedule.compression_centers != compression_centers:
        raise ValueError(
            "prepare schedule with the same compression_centers as forward"
        )
    if compression_centers == 4:
        if (
            schedule._cu_seqlens_ki is not cu_seqlens_ki
            or schedule.compression_centers != 4
        ):
            raise ValueError("prepare schedule with the same compact KI metadata")
    workspace.schedule = schedule
    if compression_centers == 4 and (
        schedule.score_row_offsets is None or not schedule.score_topk_buckets
    ):
        raise ValueError("prepare schedule with compact score metadata")
    score_shape, block_lse_shape = _forward_intermediate_shapes(
        schedule, total_q, max_seqlen_k, gemm.q_heads
    )
    score_dtype = torch.float16 if use_fp16_score else torch.float32
    for tensor, dtype, name in (
        (workspace.topk_score, score_dtype, "topk_score"),
        (workspace.block_lse_log2, torch.float32, "block_lse_log2"),
    ):
        if (
            tensor.dtype != dtype
            or tensor.device != qi.device
            or not tensor.is_contiguous()
        ):
            raise ValueError(
                f"workspace {name} has incompatible dtype, device or strides"
            )
    if (
        tuple(workspace.topk_score.shape) != score_shape
        or tuple(workspace.block_lse_log2.shape) != block_lse_shape
    ):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("warm up indexer workspace before Graph capture")
        workspace.topk_score = torch.empty(
            score_shape, dtype=score_dtype, device=qi.device
        )
        workspace.block_lse_log2 = torch.empty(
            block_lse_shape, dtype=torch.float32, device=qi.device
        )
    _validate_forward_workspace(
        workspace,
        kernel,
        total_q=total_q,
        max_seqlen_k=max_seqlen_k,
        device=qi.device,
    )
    idx_lse = workspace.idx_lse
    topk_score = workspace.topk_score
    block_lse_log2 = workspace.block_lse_log2
    topk_idx = workspace.topk_idx
    topk_length = workspace.topk_length
    topk_lse = workspace.topk_lse

    q_cute = _as_dynamic_tensor(qi.view(total_q * gemm.q_heads, gemm.head_dim))
    k_cute = _as_dynamic_tensor(ki.view(ki.shape[0], gemm.head_dim))
    topk_score_cute = _as_dynamic_tensor(topk_score)
    block_lse_log2_cute = _as_dynamic_tensor(block_lse_log2)
    idx_lse_cute = _as_dynamic_tensor(idx_lse)
    cu_q_cute = _as_dynamic_tensor(cu_seqlens_q)
    cu_k_cute = _as_dynamic_tensor(cu_seqlens_k)
    task_batch_cute = _as_dynamic_tensor(schedule.task_batch_idx)
    task_q_cluster_cute = _as_dynamic_tensor(schedule.task_q_cluster_begin)
    chunk_info_cute = partials_cute = task_info_cute = merge_table_cute = None
    if compression_centers == 4:
        task_info_cute = _as_dynamic_tensor(schedule.c4_task_info)
        partial_size = max(schedule.c4_partial_capacity, 1) * 256 * 2
        if (
            workspace.c4_partials is None
            or workspace.c4_partials.numel() != partial_size
        ):
            workspace.c4_partials = torch.empty(
                partial_size, dtype=torch.float32, device=qi.device
            )
        partials_cute = _as_dynamic_tensor(workspace.c4_partials)
        if schedule.c4_split_capacity:
            merge_table_cute = _as_dynamic_tensor(schedule.c4_merge_table)
    topk_task_batch_cute = _as_dynamic_tensor(schedule.topk_task_batch_idx)
    topk_task_q_local_cute = _as_dynamic_tensor(schedule.topk_task_q_local_begin)
    fragment_cute = (
        _as_dynamic_tensor(fragment_indices) if fragment_indices is not None else None
    )
    topk_idx_cute = _as_dynamic_tensor(topk_idx)
    topk_length_cute = _as_dynamic_tensor(topk_length)
    topk_lse_cute = _as_dynamic_tensor(topk_lse)

    device_index = qi.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device_index)
    kernel = _get_forward_kernel(
        causal,
        init_blocks,
        local_blocks,
        deterministic,
        capability == (10, 3),
        use_fp16_score,
        ignore_local_block,
        compression_centers,
        True,
        topk_config=(
            select_topk_config(
                topk_score.shape[1],
                schedule.num_topk_task_slots,
                torch.cuda.get_device_properties(device_index).multi_processor_count,
                use_fp16_score,
            )
            if compression_centers == 0
            else ()
        ),
        compact_topk_configs=tuple(
            select_topk_config(
                capacity,
                batches.numel(),
                torch.cuda.get_device_properties(device_index).multi_processor_count,
                use_fp16_score,
            )
            for capacity, batches, _ in schedule.score_topk_buckets
        ),
    )
    gemm = kernel.gemm
    topk = kernel.topk
    score_row_offsets_cute = (
        _as_dynamic_tensor(schedule.score_row_offsets)
        if compression_centers == 4
        else None
    )
    compact_ki_offsets_cute = (
        _as_dynamic_tensor(cu_seqlens_ki) if compression_centers == 4 else None
    )
    compact_topk_tasks = tuple(
        (
            _as_dynamic_tensor(batches),
            _as_dynamic_tensor(starts),
            Int32(batches.numel()),
        )
        for _, batches, starts in schedule.score_topk_buckets
    )
    compile_key = (
        "sm100_pro_indexer_forward_compact_score",
        capability,
        qi.dtype,
        *_k1_compile_signature(gemm),
        tuple(
            _k2_compile_signature(k)
            for k in (kernel.compact_topks if compression_centers == 4 else (topk,))
        ),
        fragment_indices is not None,
        merge_table_cute is not None,
    )
    if compile_key not in _compile_cache:

        def _do_compile():
            stream = _make_env_stream()
            return cute.compile(
                kernel,
                q_cute,
                k_cute,
                topk_score_cute,
                block_lse_log2_cute,
                idx_lse_cute,
                cu_q_cute,
                cu_k_cute,
                task_batch_cute,
                task_q_cluster_cute,
                topk_task_batch_cute,
                topk_task_q_local_cute,
                topk_idx_cute,
                topk_length_cute,
                topk_lse_cute,
                Int32(batch),
                Int32(total_q),
                Int32(schedule.num_topk_task_slots),
                Int32(max_seqlen_q),
                Float32(sm_scale),
                fragment_cute,
                chunk_info_cute,
                partials_cute,
                task_info_cute,
                merge_table_cute,
                Int32(schedule.c4_split_capacity),
                score_row_offsets_cute,
                compact_topk_tasks,
                compact_ki_offsets_cute,
                Int32(max_seqlen_k),
                stream,
                options="--enable-tvm-ffi",
            )

        _compile_cache[compile_key] = compile_or_load(
            compile_key,
            _do_compile,
            log_prefix="sm100_pro_indexer_forward",
        )

    compiled = _compile_cache[compile_key]
    cute_tensors = (
        q_cute,
        k_cute,
        topk_score_cute,
        block_lse_log2_cute,
        idx_lse_cute,
        cu_q_cute,
        cu_k_cute,
        task_batch_cute,
        task_q_cluster_cute,
        topk_task_batch_cute,
        topk_task_q_local_cute,
        topk_idx_cute,
        topk_length_cute,
        topk_lse_cute,
    )
    runtime_args = (
        Int32(batch),
        Int32(total_q),
        Int32(schedule.num_topk_task_slots),
        Int32(max_seqlen_q),
        Float32(sm_scale),
        fragment_cute,
        chunk_info_cute,
        partials_cute,
        task_info_cute,
        merge_table_cute,
        Int32(schedule.c4_split_capacity),
        score_row_offsets_cute,
        compact_topk_tasks,
        compact_ki_offsets_cute,
        Int32(max_seqlen_k),
    )
    _call_compiled(compiled, *cute_tensors, *runtime_args)
    workspace._binding = _IndexerForwardBinding(
        qi=qi,
        ki=ki,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        sm_scale=float(sm_scale),
        init_blocks=init_blocks,
        local_blocks=local_blocks,
        causal=causal,
        deterministic=deterministic,
        use_fp16_score=use_fp16_score,
        ignore_local_block=ignore_local_block,
        compression_centers=compression_centers,
        schedule_generation=schedule.generation,
        fragment_indices=fragment_indices,
        schedule=schedule,
        idx_lse=idx_lse,
        topk_score=topk_score,
        block_lse_log2=block_lse_log2,
        topk_idx=topk_idx,
        topk_length=topk_length,
        topk_lse=topk_lse,
    )
    workspace._cute_tensors = cute_tensors
    workspace._compiled = compiled
    workspace._runtime_args = runtime_args
    return _forward_outputs(workspace)


indexer_gemm_sm100 = indexer_gemm


__all__ = [
    "IndexerForwardWorkspace",
    "IndexerSchedule",
    "TopkSelectWorkspace",
    "allocate_indexer_schedule",
    "allocate_indexer_workspace",
    "allocate_topk_select_workspace",
    "indexer_gemm",
    "indexer_gemm_topk",
    "indexer_topk",
    "indexer_gemm_sm100",
    "prepare_indexer_schedule",
    "topk_select",
]
