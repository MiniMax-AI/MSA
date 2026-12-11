"""B3 subgraph-fused Attention backend."""

from inference.high_tps.msa_v1.deprecated.attention_composed._composed import ComposedBase


class ComposedSubgraphBackend(ComposedBase):
    """Fuse projection postprocessing, Attention reduction/quant, and TP tail."""

    fused_postprocess = True
    cluster_attention = True
    fused_tail = True
