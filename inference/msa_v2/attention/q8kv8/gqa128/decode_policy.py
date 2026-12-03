"""Launch policy of the TP1 Q8KV8 paged decode kernel: a function of the plan's
query rows and of the occupancy limits of its device."""

from inference.msa_v2.common.device_limits import DeviceLimits

# The interface keys each compiled decode variant by one integer. A variant
# is (KV split ranks, head groups) per query row: the split ranks of one
# (query row, head group) form one cluster, every rank runs QK/PV over its KV
# range for its group's heads (all 128 rows with one group, M=64 on the owned
# half-subpartitions with strided groups), and the cluster merges its FP32
# partials over DSMEM for that head group's heads only. Head groups spend
# otherwise idle SMs to cut the DSMEM merge traffic to 1/head_groups.
TP1_DECODE_HEAD_GROUP_STRIDE = 16
# Multi-row unsplit variants: key TP1_DECODE_MULTI_ROW * (row-order
# capacity / 1024) + SM count. The grid holds up to one CTA per SM of a
# device with that many SMs (the kernel sizes it from the plan's row count),
# so the SM count is part of the variant (and thus of the compile key): parts
# that share a compute capability but not an SM count never share a
# multi-row artifact. Each CTA keeps its TMEM, barriers and pipelines across
# its rows; after the PDL wait every CTA orders all rows of the plan by their
# TopK step count (longest first, ties by row index) and serves its snake of
# slots of that order.
TP1_DECODE_MULTI_ROW = 1024
# SM counts with a multi-row variant (SM100/SM103 parts have 148 to 160).
TP1_DECODE_MULTI_ROW_SMS = range(64, 257)
# Row capacities of the in-kernel row order, one multi-row variant each per
# SM count: plans of up to 1024 query rows (128 requests of q_len 8) keep the
# shorter ordering pass of the 1024-row order; the 2048-row order covers the
# larger decode plans (up to 128 requests of q_len 16). On SM103 plans beyond
# _dispatch.Q8KV8_SM103_DECODE_LIMITS (at most 1024 rows) run the paged prefill
# instead (_dispatch.sm103_q8kv8_uses_decode), so there only the 1024-row order
# runs; the 2048-row order serves SM100 plans.
TP1_DECODE_MULTI_ROW_ORDERS = (1024, 2048)


def tp1_decode_variant(
    kv_splits: int,
    head_groups: int = 1,
    multi_row_sms: int = 0,
    multi_row_rows: int = TP1_DECODE_MULTI_ROW_ORDERS[0],
) -> int:
    """Encode (KV split ranks, head groups) or a multi-row (SM count, row-order
    capacity) as one key."""

    if multi_row_sms:
        assert kv_splits == 1 and head_groups == 1
        assert multi_row_sms in TP1_DECODE_MULTI_ROW_SMS
        assert multi_row_rows in TP1_DECODE_MULTI_ROW_ORDERS
        return (
            TP1_DECODE_MULTI_ROW * (multi_row_rows // TP1_DECODE_MULTI_ROW)
            + multi_row_sms
        )
    return kv_splits + TP1_DECODE_HEAD_GROUP_STRIDE * (head_groups - 1)


def tp1_decode_variant_shape(variant: int) -> tuple:
    """Decode a variant key into (KV split ranks, head groups)."""

    if variant >= TP1_DECODE_MULTI_ROW:
        return (1, 1)
    return (
        variant % TP1_DECODE_HEAD_GROUP_STRIDE,
        variant // TP1_DECODE_HEAD_GROUP_STRIDE + 1,
    )


def tp1_decode_variant_multi_row(variant: int) -> tuple:
    """(Device SM count, row-order capacity) of a multi-row key, (0, 0) for
    one row per CTA."""

    if variant < TP1_DECODE_MULTI_ROW:
        return (0, 0)
    return (
        variant % TP1_DECODE_MULTI_ROW,
        variant // TP1_DECODE_MULTI_ROW * TP1_DECODE_MULTI_ROW,
    )


# Decode variants the kernel is compiled for.
TP1_DECODE_VARIANTS = (
    1,
    2,
    tp1_decode_variant(2, 2),
    tp1_decode_variant(4, 2),
    tp1_decode_variant(4, 4),
    tp1_decode_variant(8, 4),
) + tuple(
    tp1_decode_variant(1, multi_row_sms=sms, multi_row_rows=rows)
    for rows in TP1_DECODE_MULTI_ROW_ORDERS
    for sms in TP1_DECODE_MULTI_ROW_SMS
)
# Variant code of eight KV split ranks per head group and four head groups:
# the widest split variant, and the one with a single-query implementation.
TP1_DECODE_SPLIT8_GROUPS4 = tp1_decode_variant(8, 4)

# Query rows the decode family serves in one launch: the largest multi-row
# order. Every row is an independent 128-head problem whose request comes
# from the plan's per-row table, so any mix of per-request query counts with
# at most this many rows in total runs on a decode variant.
TP1_DECODE_MAX_ROWS = TP1_DECODE_MULTI_ROW_ORDERS[-1]
# A decode CTA occupies a whole SM (TMEM and shared memory). A split variant
# runs head_groups clusters of kv_splits CTAs per query row and serves a plan
# only while the plan's device keeps all of them resident at once
# (DeviceLimits.one_wave_rows): one cluster more waits for resident ones to
# exit, which costs about a second wave. That bound alone ends the (8, 4)
# and (4, 2) tiers: where a device holds 15 eight-CTA clusters, (8, 4) serves
# three rows because a fourth needs 16.
# The other tiers also end at a row cap, set in query rows rather than by an
# occupancy limit.
_TP1_DECODE_SPLIT4_GROUPS4_MAX_ROWS = 8
# (2, 2): a device's CTA pairs hold a few rows more, where the grid takes up
# to every SM.
_TP1_DECODE_SPLIT2_GROUPS2_MAX_ROWS = 32
# Split 2: half the SMs of a 148-SM part.
_TP1_DECODE_SPLIT2_MAX_ROWS = 74


def select_tp1_decode_variant(total_rows: int, limits: DeviceLimits) -> int:
    """Return the decode variant for a plan of ``total_rows`` query rows
    (1 .. TP1_DECODE_MAX_ROWS, any per-request query counts) on a device with
    the occupancy ``limits``, one of TP1_DECODE_VARIANTS.

    ``limits`` is the ``device_limits`` record of the plan's device, which
    describes the whole device. The plan therefore assumes that its process
    has the device to itself: a device shared with another process's kernels
    keeps fewer CTAs and clusters resident than the record states.
    """

    if not 0 < total_rows <= TP1_DECODE_MAX_ROWS:
        raise ValueError(
            f"the decode family serves 1..{TP1_DECODE_MAX_ROWS} rows, got {total_rows}"
        )
    if total_rows <= limits.one_wave_rows(8, 4):
        # Eight KV split ranks per head group: half the serial KV steps and
        # gather bytes per rank of (4, 4) for the same per-rank head count.
        return tp1_decode_variant(8, 4)
    if total_rows <= min(
        limits.one_wave_rows(4, 4), _TP1_DECODE_SPLIT4_GROUPS4_MAX_ROWS
    ):
        return tp1_decode_variant(4, 4)
    if total_rows <= limits.one_wave_rows(4, 2):
        return tp1_decode_variant(4, 2)
    if total_rows <= min(
        limits.one_wave_rows(2, 2), _TP1_DECODE_SPLIT2_GROUPS2_MAX_ROWS
    ):
        return tp1_decode_variant(2, 2)
    if total_rows <= min(limits.one_wave_rows(2), _TP1_DECODE_SPLIT2_MAX_ROWS):
        return 2
    # One unsplit row per CTA while the rows fit in one wave. Larger plans
    # run the multi-row variant of the smallest row order that holds them:
    # up to one CTA per SM, each serving a balanced set of rows
    # (longest-first order of the actual step counts, snaked over the CTAs)
    # with the next row's loads pipelined behind the current row.
    # On a device that holds no clusters the unsplit variant serves every
    # plan of one wave, from one row up; where the head-group tiers end
    # early for want of clusters, split 2 and the unsplit variant start
    # below 33 rows. The kernel's evict-first L2 insertion of the KV gather
    # of these variants was chosen for plans of at least 33 query rows.
    sms = limits.sm_count
    if total_rows > sms and sms in TP1_DECODE_MULTI_ROW_SMS:
        for order_rows in TP1_DECODE_MULTI_ROW_ORDERS:
            if total_rows <= order_rows:
                return tp1_decode_variant(
                    1, multi_row_sms=sms, multi_row_rows=order_rows
                )
    return 1
