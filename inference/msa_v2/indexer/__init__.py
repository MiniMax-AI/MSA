"""MSA v2 TP1 inference indexers for SM100/SM103.

:class:`BatchIndexerWithPagedKVCacheWrapper` is the entry point for decode,
verify, extend and prefill alike: it selects the exact top-128 blocks of every
query row of a batch of requests over a paged compact NVFP4 index cache, taking
E4M3 Q (``kv_format="q8kv4"``, the default) or BF16 Q (``kv_format="q4kv4"``),
and its TopK feeds the attention wrapper directly.

The format subpackages provide:

* :mod:`~inference.msa_v2.indexer.q8kv4` -- a bs=1 ``InferenceIndexerRunner``
  over an E4M3 query and NVFP4 key centers.
* :mod:`~inference.msa_v2.indexer.q4kv4` -- the batch kernels of the
  wrapper's Q4KV4 format.

All of them score Zero-LSE products of four key centers per logical block16
and select the exact top-128 blocks of each query row; the wrapper also
forces each row's first ``init_blocks`` and last ``local_blocks`` visible
blocks. The Q8KV4 runner and the wrapper own their mutable GPU workspace;
compiled launchers are reused process-wide. See each
variant's ``interface`` for its numerical contract, shape constraints and
CUDA Graph lifetime rules.
"""

from inference.msa_v2.indexer import q8kv4, q4kv4
from inference.msa_v2.indexer.interface import BatchIndexerWithPagedKVCacheWrapper

__all__ = [
    "BatchIndexerWithPagedKVCacheWrapper",
    "q8kv4",
    "q4kv4",
]
