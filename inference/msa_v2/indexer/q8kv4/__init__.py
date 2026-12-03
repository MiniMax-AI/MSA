"""Caller-owned Q8KV4 MSA v2 inference indexer.

Create one :class:`InferenceIndexerRunner` per request, stream, or CUDA Graph.
The runner owns reusable capacity-sized workspace; process-global state holds
compiled launchers only. See :mod:`inference.msa_v2.indexer.q8kv4.interface`
for the numerical contract and lifecycle requirements.
"""

from inference.msa_v2.indexer.q8kv4.interface import InferenceIndexerRunner

__all__ = ["InferenceIndexerRunner"]
