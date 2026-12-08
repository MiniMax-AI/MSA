"""Public batch-one Func indexer with caller-owned runtime workspaces."""

from dataclasses import dataclass, field
import math

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
import torch

from msa_v2._common.aot_cache import compile_or_load
from msa_v2.indexer.interface import _call_compiled, _make_env_stream
from msa_v2.indexer_tree.indexer_forward_sm100 import TreeIndexerForwardSm100
from msa_v2.indexer_tree.plan import IndexerPlan, compile_plan


_COMPILE_CACHE: dict[tuple, object] = {}


@dataclass
class IndexerWorkspace:
    """Exclusive storage for one invocation stream or CUDA Graph instance.

    ``score`` and ``block_lse`` hold per-block statistics in row-aligned compact
    buffers sized by the sum of each query's visible blocks (each row rounded up
    to 32 blocks) and addressed via ``plan.score_row_offsets``. ``block_lse``
    stores one log2 partition function per block, summed over the index heads.
    """

    plan: IndexerPlan
    score: torch.Tensor
    block_lse: torch.Tensor
    index_lse: torch.Tensor
    topk_indices: torch.Tensor
    topk_lengths: torch.Tensor
    topk_lse: torch.Tensor
    _inputs: tuple | None = field(default=None, repr=False)
    _options: tuple | None = field(default=None, repr=False)
    _args: tuple | None = field(default=None, repr=False)
    _compiled: object | None = field(default=None, repr=False)


def allocate_workspace(
    plan: IndexerPlan, *, use_fp16_score: bool = False
) -> IndexerWorkspace:
    if type(use_fp16_score) is not bool:
        raise TypeError("use_fp16_score must be a Python bool")
    capacity = plan.score_capacity
    q_len = plan.q_len
    dtype = torch.float16 if use_fp16_score else torch.float32

    def empty(shape, dtype):
        return torch.empty(shape, dtype=dtype, device=plan.device)

    return IndexerWorkspace(
        plan,
        empty((capacity,), dtype),
        empty((capacity,), torch.float32),
        empty((q_len, 16), torch.float32),
        empty((1, q_len, 128), torch.int32),
        empty((1, q_len), torch.int32),
        empty((q_len, 16), torch.float32),
    )


def _check(tensor, shape, dtype, device, name, alignment=16):
    if tensor.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}")
    if tensor.device != device or not tensor.is_cuda:
        raise ValueError(f"{name} must be on {device}")
    if tuple(tensor.shape) != shape or not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous with shape {shape}")
    if tensor.data_ptr() % alignment:
        raise ValueError(f"{name} must be {alignment}-byte aligned")


def _dynamic(tensor):
    if tensor is None:
        return None
    return from_dlpack(
        tensor, assumed_align=16, enable_tvm_ffi=True
    ).mark_layout_dynamic(leading_dim=tensor.ndim - 1)


def forward(
    qi: torch.Tensor,
    ki: torch.Tensor,
    plan: IndexerPlan,
    *,
    sm_scale: float = 128**-0.5,
    block_bases: torch.Tensor | None = None,
    workspace: IndexerWorkspace | None = None,
    deterministic: bool = False,
    use_fp16_score: bool = False,
    init_blocks: int = 0,
    local_blocks: int = 1,
    ignore_local_block: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return indices, lengths, selected LSE and full-visible LSE.

    The plan is read-only and may be shared; writable workspaces must not be
    shared by concurrent invocations. All LSE outputs use natural logarithms.
    With ignore_local_block, only selected LSE excludes the query's current block;
    attention indices, lengths and full-visible LSE remain unchanged.
    """
    if type(deterministic) is not bool or type(use_fp16_score) is not bool:
        raise TypeError("deterministic and use_fp16_score must be Python bools")
    if type(ignore_local_block) is not bool:
        raise TypeError("ignore_local_block must be a Python bool")
    if not math.isfinite(sm_scale) or sm_scale <= 0:
        raise ValueError("sm_scale must be finite and positive")
    _check(qi, (plan.q_len, 16, 128), torch.bfloat16, plan.device, "qi")
    # Compact KI: center c stands for tokens [4c, 4c + 4) of the sequence.
    k_rows = (plan.k_len + 3) // 4 if plan.compressed_ki else plan.k_len
    _check(ki, (k_rows, 1, 128), torch.bfloat16, plan.device, "ki")
    if block_bases is not None:
        _check(block_bases, (plan.q_len,), torch.int32, plan.device, "block_bases")
    if workspace is None:
        workspace = allocate_workspace(plan, use_fp16_score=use_fp16_score)
    if workspace.plan is not plan:
        raise ValueError("workspace belongs to a different plan")
    capacity = plan.score_capacity
    score_dtype = torch.float16 if use_fp16_score else torch.float32
    expected = [
        ("score", (capacity,), score_dtype),
        ("block_lse", (capacity,), torch.float32),
        ("index_lse", (plan.q_len, 16), torch.float32),
        ("topk_indices", (1, plan.q_len, 128), torch.int32),
        ("topk_lengths", (1, plan.q_len), torch.int32),
        ("topk_lse", (plan.q_len, 16), torch.float32),
    ]
    for name, shape, dtype in expected:
        _check(getattr(workspace, name), shape, dtype, plan.device, name)
    inputs = (qi, ki, block_bases) + tuple(
        getattr(workspace, name) for name, _, _ in expected
    )
    options = (
        float(sm_scale),
        deterministic,
        use_fp16_score,
        init_blocks,
        local_blocks,
        ignore_local_block,
    )
    if (
        workspace._inputs is not None
        and len(inputs) == len(workspace._inputs)
        and all(a is b for a, b in zip(inputs, workspace._inputs))
        and workspace._options == options
    ):
        _call_compiled(workspace._compiled, *workspace._args)
        return (
            workspace.topk_indices,
            workspace.topk_lengths,
            workspace.topk_lse,
            workspace.index_lse,
        )
    capability = torch.cuda.get_device_capability(plan.device)
    key = (
        "tree_indexer_forward",
        capability,
        plan.is_prefix,
        plan.compressed_ki,
        deterministic,
        use_fp16_score,
        block_bases is not None,
        init_blocks,
        local_blocks,
        ignore_local_block,
    )
    tree = tuple(
        _dynamic(t)
        for t in (
            plan.tile_counts,
            plan.tile_indices,
            plan.block_masks,
            plan.local_block_positions.view(-1),
            plan.slot_bases,
        )
    )
    topk_tree = tuple(
        _dynamic(t)
        for t in (
            plan.candidate_counts,
            plan.candidate_indices,
            block_bases,
        )
    )
    # Packed score and block-LSE storage can exceed 2**31 elements. DLPack-built
    # dynamic layouts use 32-bit extents, so compile these two against int64
    # fake shapes and pass the torch tensors directly through TVM-FFI.
    stat_args = (workspace.score, workspace.block_lse)
    stat_fakes = (
        cute.runtime.make_fake_compact_tensor(
            cutlass.Float16 if use_fp16_score else cutlass.Float32,
            (cute.sym_int64(),),
            assumed_align=16,
        ),
        cute.runtime.make_fake_compact_tensor(
            cutlass.Float32,
            (cute.sym_int64(),),
            assumed_align=16,
        ),
    )
    args = tuple(
        _dynamic(t)
        for t in (
            qi.view(-1, 128),
            ki.view(-1, 128),
        )
    ) + stat_args + tuple(
        _dynamic(t)
        for t in (
            workspace.index_lse,
            plan.cu_q,
            plan.cu_k,
            plan.task_batches,
            plan.task_queries,
            workspace.topk_indices.view(plan.q_len, 128),
            workspace.topk_lengths.view(-1),
            workspace.topk_lse,
            plan.score_row_offsets,
        )
    ) + (
        tree,
        topk_tree,
        cutlass.Int32(plan.q_len),
        cutlass.Float32(sm_scale),
    )
    if key not in _COMPILE_CACHE:
        op = TreeIndexerForwardSm100(
            deterministic=deterministic,
            use_fp16_score=use_fp16_score,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            ignore_local_block=ignore_local_block,
            use_tmem_load_reduce=capability == (10, 3),
            compressed_ki=plan.compressed_ki,
        )
        compile_args = args[:2] + stat_fakes + args[4:]
        _COMPILE_CACHE[key] = compile_or_load(
            key,
            lambda: cute.compile(
                op, *compile_args, _make_env_stream(), options="--enable-tvm-ffi"
            ),
            log_prefix="tree_indexer_forward",
        )
    _call_compiled(_COMPILE_CACHE[key], *args)
    workspace._inputs, workspace._options = inputs, options
    workspace._args, workspace._compiled = args, _COMPILE_CACHE[key]
    return (
        workspace.topk_indices,
        workspace.topk_lengths,
        workspace.topk_lse,
        workspace.index_lse,
    )


__all__ = [
    "IndexerPlan",
    "IndexerWorkspace",
    "allocate_workspace",
    "compile_plan",
    "forward",
]
