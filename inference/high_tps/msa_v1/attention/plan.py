"""Graph-stable bound inputs and outputs for one decode Attention call.

A call serves ``B`` requests (``B = 1`` for every backend; ``1 <= B <= 32`` for the ``mega`` and
``composed`` backends). Each request owns 8 physical rows with its ``q_len`` valid tokens at the
tail; request ``b`` occupies rows ``8 b .. 8 b + 7`` of every row-indexed tensor.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class AttentionCache:
    """Paged NVFP4 K/V/KI data and scales plus logical page metadata.

    ``k``, ``v``: uint8 ``[P, 1, 128, 64]`` packed E2M1 (low nibble first).
    ``ki``: uint8 ``[P, 1, 128, 64]`` (or ``[P, 128, 64]``).
    ``k_scale``, ``v_scale``: E4M3/uint8 ``[P, 1, 128, 8]``; ``ki_scale`` the same
    (or ``[P, 128, 8]``). One scale byte covers 16 values.

    Rows are dense inside a page (64 B data rows, 8 B scale rows). ``stride(0)``
    is the page stride in bytes: at least the dense page size (8192 B data,
    1024 B scales), below 2^40, and a multiple of 16 B (32 B, with a 32-byte-
    aligned base, for ``k``/``v`` data). Each component may use
    its own page stride, so the six tensors may be views into one or two larger
    per-page slabs. Dense tensors are the special case stride == dense size. The
    page-strided form is accepted by the mega, mega_v0 and whole-kernel paths; the
    composed backends still require dense contiguous tensors.

    ``kv_indices``: int32 ``[B, S]`` logical→physical page for attention, one row per request;
    ``indexer_page_table``: int32 contiguous, for KI: ``numel >= S`` when ``B = 1``, else
    ``[B, S]``.
    """

    k: torch.Tensor
    v: torch.Tensor
    ki: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    ki_scale: torch.Tensor
    kv_indices: torch.Tensor
    indexer_page_table: torch.Tensor


@dataclass(frozen=True)
class BatchPlanInfo:
    """Per-request KV lengths of a multi-request call (``api.create_batch_attention_plan``).

    ``kv_segment_lens``: int32 CUDA ``[B]``, read on the device by every call, so it may be
    updated in place between Graph replays (each length in ``[8, 128 S]``).
    """

    kv_segment_lens: torch.Tensor

    @property
    def batch_size(self) -> int:
        return int(self.kv_segment_lens.numel())


@dataclass(frozen=True)
class ComposedBuffers:
    """Preallocated storage for the multi-kernel backends."""

    input_norm: torch.Tensor
    input_quant: torch.Tensor
    input_scale: torch.Tensor
    projection_output: torch.Tensor
    attention_bf16: torch.Tensor
    output_projection_local: torch.Tensor
    tp_sum: torch.Tensor


@dataclass(frozen=True)
class AttentionBuffers:
    """Preallocated intermediate and output storage owned by the caller."""

    q: torch.Tensor
    qi: torch.Tensor
    projection_data: torch.Tensor
    projection_scale: torch.Tensor
    projection_grid_epoch: torch.Tensor
    projection_special_partial: torch.Tensor
    projection_special_epochs: torch.Tensor
    kv_block_indexes: torch.Tensor
    output: torch.Tensor
    output_scale: torch.Tensor
    attention_residual: torch.Tensor
    post_attention_norm: torch.Tensor
    composed: ComposedBuffers | None = None


class AttentionPlan:
    """Bind one slot's storage; run() performs no allocation or prepack."""

    def __init__(
        self,
        runner,
        *,
        q_len: int,
        batch_size: int = 1,
        layer_input: torch.Tensor,
        positions: torch.Tensor,
        slot_mapping: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        cache: AttentionCache,
        buffers: AttentionBuffers,
        plan_info,
    ) -> None:
        self.runner = runner
        self.q_len = q_len
        self.batch_size = batch_size
        self.layer_input = layer_input
        self.positions = positions
        self.slot_mapping = slot_mapping
        self.cos_sin_cache = cos_sin_cache
        self.cache = cache
        self.buffers = buffers
        self.plan_info = plan_info
        self.backend_state = None

    def run(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Valid rows of (attention_residual, post_attention_norm): ``[q_len, 6144]`` for one
        request, ``[B, q_len, 6144]`` views for ``B > 1``."""
        self.runner._backend.run(self)
        if self.batch_size == 1:
            return (
                self.buffers.attention_residual[-self.q_len :],
                self.buffers.post_attention_norm[-self.q_len :],
            )
        start = 8 - self.q_len
        return (
            self.buffers.attention_residual.view(self.batch_size, 8, 6144)[:, start:],
            self.buffers.post_attention_norm.view(self.batch_size, 8, 6144)[:, start:],
        )
