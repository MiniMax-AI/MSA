"""One layer's inputs of the unified attention and indexer ops, with their oracles."""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from tests.inference.msa_v2.unified.attention_oracle import (
    DEFAULT_SM_SCALE,
    attention_reference,
    flat_reader,
    paged_reader,
)
from tests.inference.msa_v2.unified.caches import (
    AttentionCache,
    IndexCache,
    make_attention_cache,
    make_attention_q,
    make_index_cache,
    make_index_q,
)
from tests.inference.msa_v2.unified.indexer_oracle import (
    DEFAULT_SM_SCALE as INDEX_SM_SCALE,
    IndexerReference,
    indexer_reference,
)
from tests.inference.msa_v2.unified.metadata import StepMetadata
from tests.inference.msa_v2.unified.topk import make_topk


def _layer_seed(seed: int, layer: int, part: int) -> int:
    return (seed * 1_000_003 + layer * 7_919 + part) & ((1 << 63) - 1)


@dataclass
class AttentionInputs:
    """Q, paged cache and TopK of one attention layer for ``step``."""

    step: StepMetadata
    kv_format: str
    cache: AttentionCache
    q: torch.Tensor
    topk_indices: torch.Tensor
    topk_length: torch.Tensor
    sm_scale: float
    seed: int
    layer: int = 0
    topk_mode: str = "uniform"
    topk_order: str = "score"
    sharpen: float = 1.0
    stale: str = "random"

    def reference(self, **kwargs):
        """FP64 oracle output over the paged cache (see ``attention_reference``)."""

        return attention_reference(
            self.q,
            paged_reader(self.step, self.cache),
            self.topk_indices,
            self.topk_length,
            self.step,
            sm_scale=self.sm_scale,
            **kwargs,
        )

    def flat(self):
        """Flat ``[total_k, 1, D]`` copies of the cache (and scales) for flat entries.

        In the strict stale modes 128 NaN guard tokens follow the copies.
        """

        return self.cache.flat(self.step, guard_tokens=0 if self.stale == "random" else 128)

    def flat_reference(self, kv: torch.Tensor, kv_scale: torch.Tensor | None = None, **kwargs):
        """FP64 oracle output over flat caches (the flat-KV form of the same layer)."""

        return attention_reference(
            self.q,
            flat_reader(self.step, kv, kv_scale),
            self.topk_indices,
            self.topk_length,
            self.step,
            sm_scale=self.sm_scale,
            **kwargs,
        )


def make_attention_inputs(
    step: StepMetadata,
    kv_format: str,
    *,
    layout: str = "separate",
    topk_mode: str = "uniform",
    topk_order: str = "score",
    sharpen: float = 1.0,
    sm_scale: float = DEFAULT_SM_SCALE,
    stale: str = "random",
    seed: int = 0,
    layer: int = 0,
) -> AttentionInputs:
    """Generate one layer; another ``layer`` of the same step reuses its metadata."""

    cache = make_attention_cache(
        step, kv_format, layout=layout, stale=stale, seed=_layer_seed(seed, layer, 1)
    )
    q = make_attention_q(step, seed=_layer_seed(seed, layer, 2), sharpen=sharpen)
    indices, lengths = make_topk(
        step, topk_mode, order=topk_order, seed=_layer_seed(seed, layer, 3)
    )
    return AttentionInputs(
        step, kv_format, cache, q, indices, lengths, sm_scale, seed, layer,
        topk_mode, topk_order, sharpen, stale,
    )


def with_topk(inputs: AttentionInputs, topk_indices: torch.Tensor, topk_length: torch.Tensor) -> AttentionInputs:
    """The same layer with another TopK (e.g. an indexer's selection in a layer chain)."""

    return replace(inputs, topk_indices=topk_indices, topk_length=topk_length)


def next_attention_layer(inputs: AttentionInputs, layer: int, **kwargs) -> AttentionInputs:
    """Another layer of the same step: own cache, Q and TopK, shared metadata."""

    options = dict(
        layout=inputs.cache.layout,
        topk_mode=inputs.topk_mode,
        topk_order=inputs.topk_order,
        sharpen=inputs.sharpen,
        stale=inputs.stale,
        sm_scale=inputs.sm_scale,
        seed=inputs.seed,
        layer=layer,
    )
    options.update(kwargs)
    return make_attention_inputs(inputs.step, inputs.kv_format, **options)


@dataclass
class IndexerInputs:
    """Index Q and compact index cache of one indexer layer for ``step``."""

    step: StepMetadata
    cache: IndexCache
    q: torch.Tensor
    sm_scale: float
    seed: int
    layer: int = 0

    def reference(
        self, *, max_kv_len: int | None = None, init_blocks: int = 0, local_blocks: int = 1
    ) -> IndexerReference:
        return indexer_reference(
            self.q,
            self.cache,
            self.step,
            sm_scale=self.sm_scale,
            max_kv_len=max_kv_len,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
        )

    def with_scale_order(self, scale_order: str) -> "IndexerInputs":
        """The same centers in the other scale order (a copy of the cache)."""

        if scale_order == self.cache.scale_order:
            return self
        natural = self.cache.natural_scale()
        if scale_order == "natural":
            k_scale = natural.contiguous()
        else:
            k_scale = natural.view(torch.uint8).unflatten(-1, (2, 4)).transpose(-3, -2).contiguous()
        cache = IndexCache(
            self.cache.k_cache,
            k_scale,
            scale_order,
            self.cache.layout,
            (*self.cache.storage, k_scale),
            self.cache.distribution,
        )
        return replace(self, cache=cache)


def make_indexer_inputs(
    step: StepMetadata,
    *,
    scale_order: str = "split",
    layout: str = "separate",
    distribution: str = "gaussian",
    sm_scale: float = INDEX_SM_SCALE,
    stale: str = "random",
    seed: int = 0,
    layer: int = 0,
    q_dtype: torch.dtype = torch.float8_e4m3fn,
) -> IndexerInputs:
    """``q_dtype``: E4M3 index Q (Q8KV4) or BF16 (Q4KV4, quantized inside the op)."""

    cache = make_index_cache(
        step,
        scale_order=scale_order,
        layout=layout,
        distribution=distribution,
        stale=stale,
        seed=_layer_seed(seed, layer, 4),
    )
    q = make_index_q(step, seed=_layer_seed(seed, layer, 5), dtype=q_dtype)
    return IndexerInputs(step, cache, q, sm_scale, seed, layer)


def next_indexer_layer(inputs: IndexerInputs, layer: int) -> IndexerInputs:
    """Another layer of the same step: own index cache and index Q."""

    return make_indexer_inputs(
        inputs.step,
        scale_order=inputs.cache.scale_order,
        layout=inputs.cache.layout,
        distribution=inputs.cache.distribution,
        sm_scale=inputs.sm_scale,
        seed=inputs.seed,
        layer=layer,
        q_dtype=inputs.q.dtype,
    )


__all__ = [
    "AttentionInputs",
    "IndexerInputs",
    "make_attention_inputs",
    "make_indexer_inputs",
    "next_attention_layer",
    "next_indexer_layer",
    "with_topk",
]
