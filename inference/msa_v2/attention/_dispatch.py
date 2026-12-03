"""Kernel-family selection of the MSA v2 attention entry points.

The public wrappers and functions call these predicates where they choose
between the TP1 decode and prefill kernels. On SM103 the paged entry point
(``select_family`` for ``BatchAttentionWithPagedKVCacheWrapper``) chooses a
plan's family by one criterion per KV format: ``sm103_q8kv8_uses_decode`` and
``sm103_q8kv4_uses_paged_prefill``. On SM100 it uses the row-count and
cost-model criteria below. Flat Q8KV4 plans choose by
``select_flat_q8kv4_path``, which differs from the Q8KV4 criterion of
``select_family``.
"""

from typing import Optional

import torch

from inference.msa_v2.attention._runtime import SPARSE_BLOCK_SIZE, TOPK_CAPACITY
from inference.msa_v2.attention.q8kv8.gqa128.decode_policy import TP1_DECODE_MAX_ROWS

# Compute capability whose paged plans choose by the SM103 criteria below.
SM103 = (10, 3)
# Q8KV8 on SM103: a plan runs the decode family when its rows fit one wave of
# the device's SMs, whatever their query lengths, or when it has at most `rows`
# rows and no request has more than `query` query rows for some (rows, query)
# entry of Q8KV8_SM103_DECODE_LIMITS; every other plan runs the paged prefill.
Q8KV8_SM103_DECODE_LIMITS = ((256, 16), (512, 8), (1024, 4))
Q8KV8_DECODE_MAX_QUERY = 16
# Q8KV8 on SM100: plans of at most Q8KV8_DECODE_ANY_QUERY_ROWS rows run the
# decode family whatever their query lengths; larger plans of at most
# Q8KV8_DECODE_MAX_ROWS rows run it when no request has more than
# Q8KV8_DECODE_MAX_QUERY query rows; every other plan runs the paged prefill.
Q8KV8_DECODE_ANY_QUERY_ROWS = 128
Q8KV8_DECODE_MAX_ROWS = TP1_DECODE_MAX_ROWS
# Q8KV4 on SM103: the decode kernel, which converts inside its own pipeline,
# runs every plan except those whose every request with query rows has at
# least Q8KV4_SM103_PREFILL_MIN_QUERY of them, with at least
# Q8KV4_SM103_PREFILL_MIN_ROWS rows in total over a capacity of at most
# Q8KV4_SM103_PREFILL_MAX_CAPACITY tokens: those run the paged prefill, whose
# per-request conversion is shared by the request's rows.
Q8KV4_SM103_PREFILL_MIN_QUERY = 16
Q8KV4_SM103_PREFILL_MIN_ROWS = 2048
Q8KV4_SM103_PREFILL_MAX_CAPACITY = 4096
# The SM103 Q8KV4 criterion covers plans of at most this many query rows per
# request; plans with longer requests select by the cost model below.
Q8KV4_SM103_MEASURED_MAX_QUERY = 129
# Q8KV4 cost model (every plan on SM100, and SM103 plans with a request of more
# than Q8KV4_SM103_MEASURED_MAX_QUERY query rows). The paged prefill converts
# the whole KV of every request with query rows into an E4M3 workspace that
# the attention reads back; the request's rows share that conversion, so its
# cost per query row falls with the request's query length. A request of at
# most Q8KV4_SHORT_REQUEST_ROWS rows whose capacity holds at least
# Q8KV4_SHORT_REQUEST_ROW_TOKENS tokens per row can have far more KV than its
# rows select, and is charged at least Q8KV4_SHORT_REQUEST_ROW_COST per row.
# The decode kernel converts inside its own pipeline at a flat cost per row.
# Costs are us per row: prefill by the request's query length (lower bound of
# each bracket), raised to the short-request cost for short requests; decode
# for every row. A plan runs the cheaper family by this estimate.
Q8KV4_PREFILL_ROW_COST = ((512, 0.074), (256, 0.081), (128, 0.091), (64, 0.111), (32, 0.15), (0, 0.23))
Q8KV4_SHORT_REQUEST_ROWS = 128
Q8KV4_SHORT_REQUEST_ROW_TOKENS = TOPK_CAPACITY * SPARSE_BLOCK_SIZE
Q8KV4_SHORT_REQUEST_ROW_COST = 0.18
Q8KV4_DECODE_ROW_COST = 0.105
# Many-request steps over long-capacity tables (at least
# Q8KV4_MANY_SHORT_REQUESTS requests of fewer than 32 rows, plan capacity of
# at least Q8KV4_LONG_CAPACITY tokens) use their own row costs: their few
# long-q requests (q < Q8KV4_UNION_SHARED_ROWS) sit over long prefixes, so the
# prefill family's union conversion is shared by few rows. Requests of at
# least Q8KV4_UNION_SHARED_ROWS rows keep the bracket cost, and every other
# plan keeps the estimate above.
Q8KV4_MANY_SHORT_REQUESTS = 128
Q8KV4_LONG_CAPACITY = 1 << 19
Q8KV4_UNION_SHARED_ROWS = 4096
Q8KV4_MANY_PREFILL_ROW_COST = 0.095
Q8KV4_MANY_PREFILL_SHORT_ROW_COST = 0.25
Q8KV4_MANY_DECODE_ROW_COST = 0.095


def _q8kv4_short_request(q: int, capacity: Optional[int]) -> bool:
    """Whether a request of ``q`` rows is short for its capacity (``None``:
    unbounded) in the Q8KV4 cost model."""
    if not 0 < q <= Q8KV4_SHORT_REQUEST_ROWS:
        return False
    return capacity is None or q * Q8KV4_SHORT_REQUEST_ROW_TOKENS <= capacity


def _q8kv4_prefill_cost(q_lens, capacity: Optional[int]) -> float:
    total = 0.0
    for q in q_lens:
        cost = next(cost for least, cost in Q8KV4_PREFILL_ROW_COST if q >= least)
        if _q8kv4_short_request(q, capacity):
            cost = max(cost, Q8KV4_SHORT_REQUEST_ROW_COST)
        total += q * cost
    return total


def _q8kv4_many_short_step(q_lens, capacity: Optional[int]) -> bool:
    """A many-request step (mostly decode / verify requests) over a long-capacity table."""
    if capacity is None or capacity < Q8KV4_LONG_CAPACITY:
        return False
    return sum(1 for q in q_lens if 0 < q < 32) >= Q8KV4_MANY_SHORT_REQUESTS


def _q8kv4_many_short_prefill_cost(q_lens) -> float:
    total = 0.0
    for q in q_lens:
        if q <= 0:
            continue
        if q < 32:
            cost = Q8KV4_MANY_PREFILL_SHORT_ROW_COST
        elif q < Q8KV4_UNION_SHARED_ROWS:
            cost = Q8KV4_MANY_PREFILL_ROW_COST
        else:
            cost = next(cost for least, cost in Q8KV4_PREFILL_ROW_COST if q >= least)
        total += q * cost
    return total


def sm103_q8kv8_uses_decode(q_lens, sm_count: int) -> bool:
    """Whether a Q8KV8 paged plan of these per-request query lengths runs the
    decode family on an SM103 device of ``sm_count`` SMs; the paged prefill
    otherwise.

    A plan of ``R`` query rows in total runs the decode family when
    ``R <= sm_count``, or when ``R <= rows`` and no request has more than
    ``query`` rows for some ``(rows, query)`` of ``Q8KV8_SM103_DECODE_LIMITS``.
    A plan without query rows runs the paged prefill, which launches nothing.
    """

    rows = sum(q_lens)
    if rows <= 0:
        return False
    longest = max(q_lens)
    return rows <= sm_count or any(rows <= limit and longest <= query for limit, query in Q8KV8_SM103_DECODE_LIMITS)


def sm103_q8kv4_measured(q_lens) -> bool:
    """Whether every request of a Q8KV4 plan lies in the query range of the
    SM103 criterion (``Q8KV4_SM103_MEASURED_MAX_QUERY`` rows)."""

    return max(q_lens, default=0) <= Q8KV4_SM103_MEASURED_MAX_QUERY


def _q8kv4_cost_model_uses_decode(q_lens, capacity: Optional[int]) -> bool:
    """Q8KV4 decode-versus-prefill cost model (SM100, and SM103 plans beyond
    the query range of the SM103 criterion)."""

    rows = sum(q_lens)
    if 0 < rows and rows * Q8KV4_DECODE_ROW_COST <= _q8kv4_prefill_cost(q_lens, capacity):
        return True
    return (
        0 < rows
        and _q8kv4_many_short_step(q_lens, capacity)
        and rows * Q8KV4_MANY_DECODE_ROW_COST <= _q8kv4_many_short_prefill_cost(q_lens)
    )


def sm103_q8kv4_uses_paged_prefill(q_lens, capacity: Optional[int]) -> bool:
    """Whether a Q8KV4 paged plan of these per-request query lengths over a KV
    capacity of ``capacity`` tokens (``None``: unbounded) runs the paged
    prefill on SM103; the decode kernel otherwise.

    The paged prefill runs a plan whose every request with query rows has at
    least ``Q8KV4_SM103_PREFILL_MIN_QUERY`` of them, with at least
    ``Q8KV4_SM103_PREFILL_MIN_ROWS`` rows in total, over a capacity of at most
    ``Q8KV4_SM103_PREFILL_MAX_CAPACITY`` tokens. A plan without query rows
    also runs the paged prefill, which launches nothing.
    """

    rows = sum(q_lens)
    if rows <= 0:
        return True
    return (
        rows >= Q8KV4_SM103_PREFILL_MIN_ROWS
        and capacity is not None
        and capacity <= Q8KV4_SM103_PREFILL_MAX_CAPACITY
        and all(q >= Q8KV4_SM103_PREFILL_MIN_QUERY for q in q_lens if q > 0)
    )


def select_family(
    q_lens, kv_dtype: torch.dtype, sm_count: int, capability: tuple[int, int], capacity: Optional[int] = None
) -> str:
    """Kernel family a paged plan of these per-request query lengths runs.

    ``q8kv8_decode`` / ``q8kv4_decode``: the paged decode kernels;
    ``q8kv8_prefill`` / ``q8kv4_prefill``: the paged prefill kernels. Depends
    only on the query layout, the KV format, the device's compute
    ``capability`` and SM count and, for Q8KV4, the plan's KV capacity in
    tokens (``max_kv_len`` or the page table's capacity), which decides
    which requests the cost model treats as short; ``None`` treats every
    request of at most ``Q8KV4_SHORT_REQUEST_ROWS`` rows as short.

    On SM103 the criteria are ``sm103_q8kv8_uses_decode`` and, for plans in
    its query range (``sm103_q8kv4_measured``),
    ``sm103_q8kv4_uses_paged_prefill``. SM100 selects by the row-count and
    cost-model criteria below.
    """

    if kv_dtype == torch.uint8:
        if capability == SM103 and sm103_q8kv4_measured(q_lens):
            return "q8kv4_prefill" if sm103_q8kv4_uses_paged_prefill(q_lens, capacity) else "q8kv4_decode"
        return "q8kv4_decode" if _q8kv4_cost_model_uses_decode(q_lens, capacity) else "q8kv4_prefill"
    if capability == SM103:
        return "q8kv8_decode" if sm103_q8kv8_uses_decode(q_lens, sm_count) else "q8kv8_prefill"
    rows = sum(q_lens)
    if 0 < rows <= Q8KV8_DECODE_ANY_QUERY_ROWS:
        return "q8kv8_decode"
    if 0 < rows <= Q8KV8_DECODE_MAX_ROWS and max(q_lens) <= Q8KV8_DECODE_MAX_QUERY:
        return "q8kv8_decode"
    return "q8kv8_prefill"


def _select_smallq_prefill_splits(total_q: int, total_k: int, batch: int) -> int:
    """KV splits of the small-Q launch (which runs on SM103 only) of a flat
    prefill of ``total_q`` query rows over ``total_k`` KV tokens in ``batch``
    requests; zero selects the general (persistent-row) prefill.

    Four KV splits run while at most 32 rows attend over prefixes that fill
    the TopK capacity (128 blocks of 16 tokens); otherwise one CTA per query
    row runs up to 128 rows and the persistent-row prefill beyond. The
    per-request KV lengths live on the device, so the prefix test is on the
    mean prefix of the batch.
    """
    total_prefix = total_k - total_q
    full_topk_prefix = total_prefix >= batch * TOPK_CAPACITY * SPARSE_BLOCK_SIZE
    if total_q <= 32 and full_topk_prefix:
        return 4
    if total_q <= 128:
        return 1
    return 0


def select_flat_prefill_splits(q, kv, out, batch: int, return_lse: bool) -> int:
    """KV splits of the small-Q decode-kernel launch that a flat Q8KV8 prefill
    of ``batch`` requests takes; zero selects the general prefill kernel.

    ``sparse_attn_fp8_prefill_func``, and through it the flat Q8KV8 route of
    ``BatchAttentionWithPagedKVCacheWrapper``, select by this one criterion.
    The small-Q launch runs on SM103 only, needs 128-byte aligned Q, KV and
    output and returns no LSE.
    """

    splits = _select_smallq_prefill_splits(q.shape[0], kv.shape[0], batch)
    if (
        return_lse
        or torch.cuda.get_device_capability(q.device) != (10, 3)
        or any(t.data_ptr() % 128 for t in (q, kv, out))
    ):
        splits = 0
    return splits


def select_flat_q8kv4_path(eligible_paths, q_lengths, kv_lengths):
    """Choose among native implementations from request shapes alone.

    The path (``"decode"`` or ``"prefill"``) of a flat Q8KV4 plan.
    ``BatchPrefillWithRaggedKVCacheWrapper``, and through it the flat Q8KV4
    route of ``BatchAttentionWithPagedKVCacheWrapper``, select by this one
    criterion. It differs from the Q8KV4 criterion of ``select_family`` for
    paged plans: 32 requests of 16 query rows over 4096-token KV run the
    prefill kernel here and the decode kernel there.
    """
    if "decode" not in eligible_paths:
        return "prefill"
    if "prefill" not in eligible_paths:
        return "decode"
    if len(q_lengths) >= 32 and q_lengths[0] == 16 and max(kv_lengths) <= 4096:
        return "prefill"
    return "decode"
