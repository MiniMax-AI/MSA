"""Collective resources of the decode layer: two TP4 Attention groups and the TP8 MoE."""

import torch
import torch.distributed as dist

from inference.high_tps.msa_v1.attention import (
    MAX_BATCH,
    AttentionBuffers,
    create_attention_tp_context,
)
from inference.high_tps.msa_v1.attention.plan import ComposedBuffers
from inference.high_tps.msa_v1 import mega_moe, moe

GROUP_RANKS = 4
_HIDDEN, _HEADS, _HEAD_DIM, _TOPK = 6144, 16, 128, 16
# Attention backends that serve several requests per call (the decode layer's Attention kinds).
ATTENTION_BACKENDS = (None, "mega", "composed")
# MoE kinds: the mega MoE (the default) and the non-mega MoE (None).
MOE_BACKENDS = ("mega", None)


def _attention_buffers(rows, device, composed):
    """Attention outputs and intermediates for `rows` physical rows (8 per request)."""

    def empty(shape, dtype):
        return torch.empty(shape, dtype=dtype, device=device)

    tiles = (rows + 127) // 128
    scratch = None
    if composed:
        scratch = ComposedBuffers(
            input_norm=empty((rows, _HIDDEN), torch.bfloat16),
            input_quant=empty((rows, _HIDDEN), torch.float8_e4m3fn),
            input_scale=empty((128 * 192 * tiles,), torch.uint8),
            projection_output=empty((rows, 2560), torch.bfloat16),
            attention_bf16=empty((rows, _HEADS, _HEAD_DIM), torch.bfloat16),
            output_projection_local=empty((rows, _HIDDEN), torch.bfloat16),
            tp_sum=empty((rows, _HIDDEN), torch.bfloat16),
        )
    return AttentionBuffers(
        q=empty((rows, _HEADS, _HEAD_DIM), torch.float8_e4m3fn),
        qi=empty((rows, _HEAD_DIM), torch.float8_e4m3fn),
        projection_data=empty((rows * _HIDDEN,), torch.uint8),
        projection_scale=empty((rows * (_HIDDEN // 32),), torch.uint8),
        projection_grid_epoch=torch.zeros(32, dtype=torch.int32, device=device),
        projection_special_partial=empty((4 * 4 * rows * _HEAD_DIM,), torch.float32),
        projection_special_epochs=torch.zeros(128, dtype=torch.int32, device=device),
        kv_block_indexes=torch.full((rows, 1, _TOPK), -1, dtype=torch.int32, device=device),
        output=empty((rows, _HEADS, _HEAD_DIM), torch.float8_e4m3fn),
        output_scale=empty((8192 * tiles,), torch.uint8),
        attention_residual=empty((rows, _HIDDEN), torch.bfloat16),
        post_attention_norm=empty((rows, _HIDDEN), torch.bfloat16),
        composed=scratch,
    )


def _leading_rows(buffers, rows):
    """Views of the first `rows` physical rows of every row-indexed buffer."""
    tiles = (rows + 127) // 128
    scratch = buffers.composed
    if scratch is not None:
        scratch = ComposedBuffers(
            input_norm=scratch.input_norm[:rows],
            input_quant=scratch.input_quant[:rows],
            input_scale=scratch.input_scale[: 128 * 192 * tiles],
            projection_output=scratch.projection_output[:rows],
            attention_bf16=scratch.attention_bf16[:rows],
            output_projection_local=scratch.output_projection_local[:rows],
            tp_sum=scratch.tp_sum[:rows],
        )
    return AttentionBuffers(
        q=buffers.q[:rows],
        qi=buffers.qi[:rows],
        projection_data=buffers.projection_data[: rows * _HIDDEN],
        projection_scale=buffers.projection_scale[: rows * (_HIDDEN // 32)],
        projection_grid_epoch=buffers.projection_grid_epoch,
        projection_special_partial=buffers.projection_special_partial[: 4 * 4 * rows * _HEAD_DIM],
        projection_special_epochs=buffers.projection_special_epochs,
        kv_block_indexes=buffers.kv_block_indexes[:rows],
        output=buffers.output[:rows],
        output_scale=buffers.output_scale[: 8192 * tiles],
        attention_residual=buffers.attention_residual[:rows],
        post_attention_norm=buffers.post_attention_norm[:rows],
        composed=scratch,
    )


class DecodeLayerContext:
    """Collective resources shared by the sequential layer plans of every layer and request layout.

    The eight ranks of `group` form two data-parallel groups: the ranks at positions 4g..4g+3 of
    the group's rank order are group g, a TP4 Attention group serving its own requests. The context
    owns this group's TP4 process group (`attention_group`) and TP4 Attention context
    (`attention`, created for `attention_backend` with max_tokens = 8 * max_group_requests, and
    with peer mappings for the mega kernels, whose context-parallel indexer mode then serves long
    requests; the non-mega and mega kernels share one context kind, so a context created for
    either serves runners of both), the TP8 MoE context of `moe_backend` (`moe`: the mega MoE's for "mega", the
    non-mega MoE's for None) and one set of Attention buffers for
    max_group_requests requests (`attention_buffers(n)` returns leading-row views of them). Plans of
    every layer share this writable storage (with the Attention kernel arenas of `attention` and the
    MoE output and IPC arenas of `moe`), which is valid only because all calls on a context run
    serialized: every rank issues the same calls in the same order on one stream. This is the
    documented exception to the repository rule that plans do not share a writable workspace;
    calls that may run concurrently need separate contexts. Call close on every rank after all
    graphs and GPU work using the context have finished.
    """

    def __init__(
        self,
        *,
        group,
        group_id,
        attention_backend=None,
        moe_backend="mega",
        max_group_requests=MAX_BATCH,
    ):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("context creation is not allowed during capture")
        if not isinstance(group_id, str) or not group_id:
            raise ValueError("group_id must be a non-empty string")
        if attention_backend not in ATTENTION_BACKENDS:
            raise ValueError(
                f"attention_backend must be one of {ATTENTION_BACKENDS} (several requests per call)"
            )
        if moe_backend not in MOE_BACKENDS:
            raise ValueError(f"moe_backend must be one of {MOE_BACKENDS}")
        if type(max_group_requests) is not int or not 1 <= max_group_requests <= MAX_BATCH:
            raise ValueError(f"max_group_requests must be an integer in [1, {MAX_BATCH}]")
        if not dist.is_initialized() or dist.get_world_size(group) != 2 * GROUP_RANKS:
            raise ValueError("an initialized single-node eight-rank process group is required")
        self.group = group
        self.rank = dist.get_rank(group)
        self.data_parallel_group = self.rank // GROUP_RANKS
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.attention_backend = attention_backend
        self.moe_backend = moe_backend
        self.max_group_requests = max_group_requests
        self.closed = False
        configuration = (group_id, attention_backend, moe_backend, max_group_requests)
        configurations = [None] * dist.get_world_size(group)
        dist.all_gather_object(configurations, configuration, group=group)
        if any(value != configuration for value in configurations):
            raise ValueError("all eight ranks must create the same decode-layer context")
        ranks = dist.get_process_group_ranks(dist.group.WORLD if group is None else group)
        # Every process creates both TP4 groups, in the same order.
        attention_groups = [
            dist.new_group(ranks=ranks[GROUP_RANKS * g : GROUP_RANKS * (g + 1)]) for g in range(2)
        ]
        self.attention_group = attention_groups[self.data_parallel_group]
        self.attention, self.moe, error = None, None, None
        try:
            self.attention = create_attention_tp_context(
                backend=attention_backend,
                group=self.attention_group,
                group_id=f"{group_id}-attention-{self.data_parallel_group}",
                max_tokens=8 * max_group_requests,
                peer_mappings=attention_backend == "mega",
            )
        except Exception as exception:  # noqa: BLE001 - raise the failure on every rank
            error = f"{type(exception).__name__}: {exception}"
        errors = [None] * dist.get_world_size(group)
        dist.all_gather_object(errors, error, group=group)
        failed = [f"rank {rank}: {item}" for rank, item in enumerate(errors) if item]
        if failed:
            if self.attention is not None:
                self.attention.close()
            raise RuntimeError("decode-layer Attention context creation failed: " + "; ".join(failed[:4]))
        try:
            package = mega_moe if moe_backend == "mega" else moe
            self.moe = package.create_moe_dp2tp8_context(group=group, group_id=f"{group_id}-moe")
        except Exception:
            self.attention.close()
            raise
        self._buffers = _attention_buffers(
            8 * max_group_requests, self.device, attention_backend == "composed"
        )

    @property
    def layer_output(self):
        """The MoE output every plan of the context writes (each plan's `output` is its group's
        leading rows); the next layer's input."""
        return self.moe.output

    def attention_buffers(self, requests):
        """Leading-row views of the shared Attention buffers for a call of `requests` requests of
        this rank's group."""
        if type(requests) is not int or not 1 <= requests <= self.max_group_requests:
            raise ValueError(f"requests must be an integer in [1, {self.max_group_requests}]")
        return _leading_rows(self._buffers, 8 * requests)

    def close(self):
        if self.closed:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("context destruction is not allowed during capture")
        with torch.cuda.device(self.device):
            torch.cuda.synchronize()
            self.moe.close()
            self.attention.close()
        self.closed = True


def create_decode_layer_context(
    *,
    group=None,
    group_id,
    attention_backend=None,
    moe_backend="mega",
    max_group_requests=MAX_BATCH,
):
    """Create the layer's TP4 and TP8 resources collectively on each rank's current CUDA device.

    Every process of the default process group must call it (it creates the two TP4 process
    groups).
    """
    return DecodeLayerContext(
        group=group,
        group_id=group_id,
        attention_backend=attention_backend,
        moe_backend=moe_backend,
        max_group_requests=max_group_requests,
    )
