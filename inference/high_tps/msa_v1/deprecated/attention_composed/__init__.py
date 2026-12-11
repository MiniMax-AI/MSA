"""B2 independent-operator Attention backend."""

from inference.high_tps.msa_v1.deprecated.attention_composed._composed import ComposedBase


class ComposedBackend(ComposedBase):
    """Keep the Attention Split-KV, combine, and quant kernel boundaries."""
