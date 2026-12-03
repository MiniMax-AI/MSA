"""Shared inputs, oracles and scenario manifests for the unified TP1 MSA v2 ops.

The helpers describe one serving step the way sglang lays it out: ``B``
requests with per-request query lengths (zero, one, odd, MTP-sized or
chunk-sized), per-request KV lengths from 1 token to 1M, 128-token pages
addressed through a per-request page table inside a pool sized like a whole
cache, and component views with arbitrary page strides. Attention and indexer
tests, rulers and comparison harnesses build their inputs here so that every
consumer exercises the same workloads.

* :mod:`.metadata` -- request and row metadata, page pools and step growth.
* :mod:`.caches` -- Q8KV8/Q8KV4 KV caches and the compact NVFP4 index cache.
* :mod:`.topk` -- attention TopK generators and the TopK contract checks.
* :mod:`.inputs` -- one layer's attention/indexer inputs, layer copies, chains.
* :mod:`.attention_oracle` -- FP64 attention oracle and error gates.
* :mod:`.indexer_oracle` -- indexer scores and exact top-128 selection.
* :mod:`.scenarios` -- scenario classes, anchor rows and the test matrix.
* :mod:`.legacy_entries` -- today's per-shape public entries on these inputs.
"""
