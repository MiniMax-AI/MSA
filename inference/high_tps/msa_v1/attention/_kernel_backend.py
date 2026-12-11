"""Backend adapter of the TP4 decode Attention kernel extensions (non-mega and mega).

Both kinds of kernels share one module ABI per extension (attention._extensions): init(device),
batch_sizes(), arena_bytes(batch), mt_workspace_bytes(), mt_mailbox_reset(ptr, stream) (the TP4
workspace regions of the multi-request kernels and their one-time initialization),
Plan(tensors, scalars) and Plan.run(stream); the mega modules also bind cp4_rule(batch),
the instance's context-parallel rule (mega_attention.long_rule). This module validates a bound plan once and
assembles its launch parameters; the rank-private arena of each (extension arena key, request
count) is owned by the TP context and shared by every runner on it (AttentionTpContext.kernel_arena;
a build variant's extensions have their own keys). A call runs the kernel instance (or stage-kernel
chain) of its request count.
"""

import math

import torch

from inference.high_tps.msa_v1.attention.plan import BatchPlanInfo

_PAGE_DATA_BYTES = 128 * 64
_PAGE_SCALE_BYTES = 128 * 8
_MAX_PAGES = 8192
_E4M3_STORAGE = (torch.float8_e4m3fn, torch.uint8)
_BYTES = (torch.uint8,)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _byte_extent(tensor):
    span = sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
    return tensor.data_ptr(), tensor.data_ptr() + (span + 1) * tensor.element_size()


def _overlap(lhs, rhs):
    lhs_begin, lhs_end = _byte_extent(lhs)
    rhs_begin, rhs_end = _byte_extent(rhs)
    return lhs_begin < rhs_end and rhs_begin < lhs_end


def _dtype_names(dtypes):
    return " or ".join(str(dtype).removeprefix("torch.") for dtype in dtypes)


def _check_dense(name, tensor, shape, dtypes):
    _require(
        tuple(tensor.shape) == shape and tensor.dtype in dtypes and tensor.is_contiguous()
        and tensor.data_ptr() % 16 == 0,
        f"{name} must be contiguous, 16-byte aligned {_dtype_names(dtypes)} {list(shape)}",
    )


def _check_page_tensor(name, tensor, dtypes, row_bytes, page_bytes, pages):
    _require(tensor.dtype in dtypes, f"{name} must be {_dtype_names(dtypes)} storage")
    tensor = tensor.view(torch.uint8)
    _require(
        tensor.dim() in (3, 4) and tensor.size(-1) == row_bytes and tensor.size(-2) == 128,
        f"{name} must hold [pages, (1,) 128, {row_bytes}] bytes",
    )
    _require(tensor.dim() == 3 or tensor.size(1) == 1, f"{name} must have one KV head")
    _require(tensor.size(0) == pages, "every cache component must hold the same number of pages")
    _require(tensor.stride(-1) == 1 and tensor.stride(-2) == row_bytes,
             f"{name} rows must be dense inside a page")
    _require(
        page_bytes <= tensor.stride(0) < 2**40 and tensor.stride(0) % 16 == 0,
        f"{name} page stride must cover one page, be a multiple of 16 bytes and stay below 2^40",
    )
    _require(tensor.data_ptr() % 16 == 0, f"{name} must be 16-byte aligned")


def multi_token_workspace(family, device, max_tokens):
    """(Requested TP4 workspace bytes, reset) of a context with max_tokens rows.

    After the one-request layout, the TP4 workspace holds the regions of the multi-request kernels
    (csrc/common/kernel/include/tp4_multi_request_layout.hpp): the multi-token mailboxes through
    which calls of more than one request exchange their outputs and, for the mega kernels, the
    peer-exchange regions of their context-parallel indexer mode. Every module places the regions
    at the same offsets; the extension of `family` serving max_tokens / 8 requests sizes the
    workspace for the regions its kind uses and initializes them. reset(workspace) runs once on
    every rank before the context's first call.
    """
    module = family.get_module(device, max_tokens // 8)

    def reset(workspace):
        module.mt_mailbox_reset(workspace.unicast_ptr, torch.cuda.current_stream().cuda_stream)

    return int(module.mt_workspace_bytes()), reset


def _check_page_table(name, table, batch, max_pages):
    _require(
        table.dtype == torch.int32 and table.is_contiguous() and table.dim() == 2
        and table.size(0) == batch and 0 < table.size(1) <= max_pages,
        f"{name} must be contiguous int32 [{batch}, S] with 0 < S <= {max_pages}",
    )


def validate(plan, family):
    """The operand contract the kernels rely on, checked once per bound plan."""
    cache, buffers, info = plan.cache, plan.buffers, plan.plan_info
    batch = plan.batch_size
    rows = 8 * batch
    _require(1 <= batch <= family.max_batch,
             f"the {family.backend} backend serves 1..{family.max_batch} requests per call")
    _require(plan.layer_input.is_contiguous() and plan.layer_input.data_ptr() % 16 == 0,
             "layer_input must be contiguous and 16-byte aligned")
    for name in ("positions", "slot_mapping"):
        tensor = getattr(plan, name)
        _require(tensor.dtype == torch.int64 and tensor.is_contiguous(),
                 f"{name} must be contiguous int64 [{rows}]")
    rope = plan.cos_sin_cache
    _require(
        rope.dtype == torch.bfloat16 and rope.dim() == 2 and rope.size(0) > 0
        and rope.size(1) == 64 and rope.is_contiguous(),
        "cos_sin_cache must be contiguous BF16 [positions, 64]",
    )
    for name, shape, dtypes in (
        ("q", (rows, 16, 128), _E4M3_STORAGE),
        ("qi", (rows, 128), _E4M3_STORAGE),
        ("output", (rows, 16, 128), _E4M3_STORAGE),
        ("kv_block_indexes", (rows, 1, 16), (torch.int32,)),
        ("attention_residual", (rows, 6144), (torch.bfloat16,)),
        ("post_attention_norm", (rows, 6144), (torch.bfloat16,)),
    ):
        _check_dense(name, getattr(buffers, name), shape, dtypes)
    scale = buffers.output_scale
    # The 128x4 scale layout: 8192 bytes per 128-row tile of the 8 B physical rows.
    scale_bytes = 8192 * ((rows + 127) // 128)
    _require(scale.dtype == torch.uint8 and scale.is_contiguous() and scale.numel() >= scale_bytes,
             f"output_scale must be contiguous uint8 storage of at least {scale_bytes} bytes")
    outputs = [buffers.q, buffers.qi, buffers.output, scale, buffers.kv_block_indexes,
               buffers.attention_residual, buffers.post_attention_norm]
    inputs = [plan.layer_input, plan.positions, plan.slot_mapping, rope]
    _require(
        not any(_overlap(tensor, other) for i, tensor in enumerate(outputs)
                for other in outputs[i + 1:] + inputs),
        "the Attention outputs must not overlap each other or the inputs",
    )
    pages = cache.k.size(0)
    for name, dtypes, row_bytes, page_bytes in (
        ("k", _BYTES, 64, _PAGE_DATA_BYTES),
        ("v", _BYTES, 64, _PAGE_DATA_BYTES),
        ("ki", _BYTES, 64, _PAGE_DATA_BYTES),
        ("k_scale", _E4M3_STORAGE, 8, _PAGE_SCALE_BYTES),
        ("v_scale", _E4M3_STORAGE, 8, _PAGE_SCALE_BYTES),
        ("ki_scale", _E4M3_STORAGE, 8, _PAGE_SCALE_BYTES),
    ):
        _check_page_tensor(name, getattr(cache, name), dtypes, row_bytes, page_bytes, pages)
    table, indexer_table = cache.kv_indices, cache.indexer_page_table
    lengths = info.kv_segment_lens
    _require(
        lengths.dtype == torch.int32 and lengths.is_contiguous() and lengths.numel() == batch
        and lengths.device == plan.layer_input.device,
        f"plan_info must hold {batch} int32 KV lengths on the weights' device",
    )
    if batch == 1:
        _require(
            table.dtype == torch.int32 and table.dim() == 2 and table.size(0) == 1
            and 0 < table.size(1) <= _MAX_PAGES and table.is_contiguous(),
            f"kv_indices must be contiguous int32 [1, S] with 0 < S <= {_MAX_PAGES}",
        )
        _require(
            indexer_table.dtype == torch.int32 and indexer_table.is_contiguous()
            and indexer_table.numel() >= table.size(1),
            "indexer_page_table must be contiguous int32 covering every logical page",
        )
        capacity = table.size(1) * 128
    else:
        _check_page_table("kv_indices", table, batch, _MAX_PAGES)
        _check_page_table("indexer_page_table", indexer_table, batch, 2**31 - 1)
        capacity = min(table.size(1), indexer_table.size(1)) * 128
    if isinstance(info, BatchPlanInfo):
        kv_lens = info.kv_segment_lens.cpu().tolist()
    else:
        _require(info.kv_block_num == 16, "plan_info must describe TopK 16")
        kv_lens = list(info.kv_lens_cpu)
    _require(all(8 <= kv <= capacity for kv in kv_lens),
             "every request's KV length must lie in [8, the page-table capacity]")


def make_launch_plan(module, plan, arena, family):
    """Assemble the device launch parameters of one bound AttentionPlan."""
    runner = plan.runner
    weights, config = runner.weights, runner.config
    cache, buffers = plan.cache, plan.buffers
    workspace = runner.tp_context.workspace
    validate(plan, family)
    k, v, ki, k_scale, v_scale, ki_scale = (
        getattr(cache, name).view(torch.uint8)
        for name in ("k", "v", "ki", "k_scale", "v_scale", "ki_scale")
    )
    tensors = dict(
        projection=weights.projection.view(torch.uint8),
        projection_sf=weights.projection_sf,
        output_projection=weights.output_projection.view(torch.uint8),
        output_projection_sf=weights.output_projection_sf,
        input_norm=weights.input_norm,
        q_norm=weights.q_norm,
        k_norm=weights.k_norm,
        qi_norm=weights.qi_norm,
        ki_norm=weights.ki_norm,
        post_attention_norm_weight=weights.post_attention_norm,
        layer_input=plan.layer_input,
        cos_sin_cache=plan.cos_sin_cache,
        positions=plan.positions,
        slot_mapping=plan.slot_mapping,
        kv_segment_lens=plan.plan_info.kv_segment_lens,
        k=k, v=v, ki=ki, k_scale=k_scale, v_scale=v_scale, ki_scale=ki_scale,
        kv_indices=cache.kv_indices,
        indexer_page_table=cache.indexer_page_table,
        q=buffers.q.view(torch.uint8),
        qi=buffers.qi.view(torch.uint8),
        kv_block_indexes=buffers.kv_block_indexes,
        output=buffers.output.view(torch.uint8),
        output_scale=buffers.output_scale,
        attention_residual=buffers.attention_residual,
        post_attention_norm=buffers.post_attention_norm,
        arena=arena,
    )
    scalars = dict(
        tp_unicast_ptr=workspace.unicast_ptr,
        tp_multicast_ptr=workspace.multicast_ptr,
        tp_workspace_bytes=workspace.size,
        tp_rank=workspace.rank,
        # Every rank's workspace mapped into this process (create_attention_tp_context(
        # peer_mappings=True)), all 0 without the mappings: the mega kernels then score long
        # requests context-parallel over the four ranks.
        **{f"tp_peer_ptr{rank}": int(ptr) for rank, ptr in enumerate(workspace.peer_ptrs)},
        input_eps=config.input_norm_eps,
        head_eps=config.head_norm_eps,
        post_eps=config.post_attention_norm_eps,
        k_global=config.k_dequant_scale,
        v_global=config.v_dequant_scale,
        ki_global=config.ki_dequant_scale,
        sm_scale=config.sm_scale,
        batch=plan.batch_size,
        wait_timeout_ns=math.ceil(config.wait_timeout_s * 1e9),
    )
    return module.Plan(tensors, scalars)


class KernelAttentionBackend:
    """Binds plans to the kernel instances of `family`; each plan uses the context's arena of its
    request count (one per (extension arena key, request count), so every module keeps its own
    counters); run() enqueues the call's launches only."""

    def __init__(self, family):
        self.family = family

    def prepare(self, plan) -> None:
        device = plan.runner.weights.projection.device
        extension = self.family.extension_for(plan.batch_size)
        module = self.family.get_extension_module(extension, device.index)
        arena = plan.runner.tp_context.kernel_arena(
            extension.arena_key, plan.batch_size, module.arena_bytes(plan.batch_size), device
        )
        plan.backend_state = make_launch_plan(module, plan, arena, self.family)

    def run(self, plan) -> None:
        plan.backend_state.run(torch.cuda.current_stream().cuda_stream)
