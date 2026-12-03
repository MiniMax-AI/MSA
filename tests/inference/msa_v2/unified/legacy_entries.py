"""Today's per-shape public entries, driven by the unified inputs.

These adapters let tests and benchmarks run the existing kernels on the shared
workloads wherever those kernels apply, without widening them:

* paged attention (``BatchAttentionWithPagedKVCacheWrapper``) on decode
  steps: one query length for every request, Q8KV8 ``q in {8, 16}``, Q8KV4
  ``1 <= q <= 16``, contiguous ``[P, 1, 128, D]`` pages (any page table);
* flat prefill attention (``sparse_attn_fp8_prefill_func`` for Q8KV8,
  ``BatchPrefillWithRaggedKVCacheWrapper`` for Q8KV4) on a flat copy of the
  paged cache;
* the Q8KV4 indexer runner: one request, even query length, at least 128
  visible blocks for its first row, natural-order contiguous pages.

``bind`` returns a zero-argument callable for one layer; flat copies and
gathered index pages are made there, outside any timed region.
"""

from __future__ import annotations

import torch

from tests.inference.msa_v2.unified.inputs import AttentionInputs, IndexerInputs
from tests.inference.msa_v2.unified.metadata import BLOCK_SIZE, PAGE_SIZE, TOPK_CAPACITY, StepMetadata

Q8KV8_DECODE_QLENS = (8, 16)
Q8KV4_DECODE_MAX_QLEN = 16
INDEXER_MAX_KV_LEN = 32768 * BLOCK_SIZE


def attention_route(step: StepMetadata, kv_format: str, kv_layout: str = "paged") -> str | None:
    """Name of today's entry serving this step in ``kv_layout``, or None."""

    if step.total_q == 0:
        return None
    if kv_layout == "flat":
        return "flat_prefill"
    q_lens = set(step.q_lens)
    if len(q_lens) != 1:
        return None
    q_len = q_lens.pop()
    if kv_format == "q8kv8" and q_len in Q8KV8_DECODE_QLENS:
        return "paged_decode"
    if kv_format == "q8kv4" and 1 <= q_len <= Q8KV4_DECODE_MAX_QLEN:
        return "paged_decode"
    return None


class LegacyAttention:
    """Plan today's entry once for a step; ``bind`` each layer's inputs."""

    def __init__(self, step: StepMetadata, kv_format: str, route: str, *, sm_scale: float):
        from inference.msa_v2.attention import (
            BatchAttentionWithPagedKVCacheWrapper,
            BatchPrefillWithRaggedKVCacheWrapper,
        )

        self.step, self.kv_format, self.route, self.sm_scale = step, kv_format, route, sm_scale
        self.wrapper = None
        if route == "paged_decode":
            self.wrapper = BatchAttentionWithPagedKVCacheWrapper()
            self.replan()
        elif route == "flat_prefill" and kv_format == "q8kv4":
            self.wrapper = BatchPrefillWithRaggedKVCacheWrapper()
            self.wrapper.plan(
                step.cu_seqlens_q, step.cu_seqlens_k_host, sm_scale=sm_scale, device=step.seq_lens.device
            )
        elif route != "flat_prefill":
            raise ValueError(f"unknown route {route}")

    def replan(self) -> None:
        """Plan (or refresh in place) the paged route for the step's current lengths and pages."""

        step = self.step
        self.wrapper.plan(
            step.cu_seqlens_q,
            step.seq_lens,
            step.page_table,
            sm_scale=self.sm_scale,
            kv_dtype=torch.uint8 if self.kv_format == "q8kv4" else torch.float8_e4m3fn,
        )

    def bind(self, inputs: AttentionInputs, out: torch.Tensor | None = None):
        """Zero-argument callable running one layer into ``out`` (allocated if None)."""

        from inference.msa_v2.attention import sparse_attn_fp8_prefill_func

        if out is None:
            out = torch.empty((inputs.q.shape[0], 128, 192), dtype=torch.bfloat16, device=inputs.q.device)
        q, indices, lengths = inputs.q, inputs.topk_indices, inputs.topk_length
        if self.route == "paged_decode":
            kv, kv_scale = inputs.cache.legacy_paged() or (None, None)
            if kv is None:
                raise ValueError("today's paged decode needs contiguous [P, 1, 128, D] pages")
            if self.kv_format == "q8kv8":
                kv = kv.view(-1, *kv.shape[2:])
            return lambda: self.wrapper.run(q, kv, indices, lengths, kv_scale=kv_scale, out=out)
        kv, kv_scale = inputs.flat()
        if self.kv_format == "q8kv4":
            return lambda: self.wrapper.run(q, kv, indices, lengths, kv_scale=kv_scale, out=out)
        step = self.step
        return lambda: sparse_attn_fp8_prefill_func(
            q,
            kv,
            indices,
            topk_length=lengths,
            cu_seqlens_q=step.cu_seqlens_q_device,
            cu_seqlens_k=step.cu_seqlens_k,
            softmax_scale=self.sm_scale,
            out=out,
        )


def indexer_route(step: StepMetadata) -> str | None:
    """``bs1_runner`` when today's Q8KV4 indexer accepts the step, else None."""

    if step.batch_size != 1:
        return None
    q_len, kv_len = step.q_lens[0], step.kv_lens[0]
    first_visible = (kv_len - q_len) // BLOCK_SIZE + 1
    if q_len < 2 or q_len % 2 or first_visible < TOPK_CAPACITY or kv_len > INDEXER_MAX_KV_LEN:
        return None
    return "bs1_runner"


class LegacyIndexer:
    """Today's bs=1 Q8KV4 indexer runner for one step."""

    def __init__(self, step: StepMetadata, *, use_fp16_score: bool = False):
        from inference.msa_v2.indexer.q8kv4 import InferenceIndexerRunner

        if indexer_route(step) is None:
            raise ValueError("today's indexer does not serve this step")
        self.step = step
        self.runner = InferenceIndexerRunner(
            step.q_lens[0], step.kv_lens[0], step.page_table.device, use_fp16_score=use_fp16_score
        )

    @property
    def scores(self) -> torch.Tensor:
        """The runner's stored score surface ``[q_len, stride]`` (a workspace view)."""

        return self.runner.workspace.topk_score

    def bind(self, inputs: IndexerInputs):
        """Zero-argument callable returning ``(topk_indices, topk_length)`` views.

        The runner reads logical page ``j`` at physical page ``j``: the request's
        pages are gathered into that order unless the step is already
        contiguous from page 0 in natural scale order.
        """

        pages = (self.step.kv_lens[0] + PAGE_SIZE - 1) // PAGE_SIZE
        page_ids = self.step.page_table[0, :pages].long()
        identity = bool(torch.equal(page_ids, torch.arange(pages, device=page_ids.device)))
        k, s = inputs.cache.legacy_paged(None if identity else page_ids)
        q, sm_scale = inputs.q, inputs.sm_scale
        return lambda: self.runner.run(q, k, s, sm_scale=sm_scale)

    def close(self) -> None:
        self.runner.close()


__all__ = [
    "LegacyAttention",
    "LegacyIndexer",
    "attention_route",
    "indexer_route",
]
