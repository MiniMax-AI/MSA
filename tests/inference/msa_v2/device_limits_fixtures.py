"""Device limits of measured and synthetic parts for host-only plan tests.

A plan policy is a function of its rows and a ``DeviceLimits`` record, so a
test passes one of these records instead of querying a GPU. The measured
records hold the SM count and cluster co-residency read on the part; the
synthetic ones exercise the rules on parts outside the measured table.
"""

from inference.msa_v2.common.device_limits import DEFAULT, QUERY, TABLE, DeviceLimits


def make_limits(sm_count: int, cluster_counts: tuple, cluster_sources: tuple = (QUERY,) * 4) -> DeviceLimits:
    """A record of ``sm_count`` SMs holding ``cluster_counts`` clusters of 1 / 2 / 4 / 8 CTAs."""

    return DeviceLimits(
        sm_count=sm_count,
        cluster_counts=tuple(cluster_counts),
        cluster_sources=tuple(cluster_sources),
    )


# Measured parts: the occupancy query agrees with the measured table.
B300_LIMITS = make_limits(148, (148, 74, 33, 15))
GB300_LIMITS = make_limits(152, (152, 76, 36, 15))
MEASURED_LIMITS = {"b300": B300_LIMITS, "gb300": GB300_LIMITS}

# Synthetic parts.
# A 64-SM part outside the measured table: every count is its occupancy reading.
PART_64_LIMITS = make_limits(64, (64, 32, 16, 8))
# A 148-SM part whose occupancy query reads fewer 4-CTA clusters than the table.
FEWER_QUADS_LIMITS = make_limits(148, (148, 74, 30, 15))
# A 148-SM part whose occupancy query reads fewer 8-CTA clusters than the table.
FEWER_OCTS_LIMITS = make_limits(148, (148, 74, 33, 6))
# The 148-SM part without an occupancy query: the measured table.
UNQUERIED_B300_LIMITS = make_limits(148, (148, 74, 33, 15), (TABLE,) * 4)
# A part outside the table without an occupancy query: one CTA per SM, no clusters.
UNQUERIED_PART_LIMITS = make_limits(140, (140, 0, 0, 0), (DEFAULT,) * 4)
SYNTHETIC_LIMITS = {
    "part_64": PART_64_LIMITS,
    "fewer_quads": FEWER_QUADS_LIMITS,
    "fewer_octs": FEWER_OCTS_LIMITS,
    "unqueried_b300": UNQUERIED_B300_LIMITS,
    "unqueried_part": UNQUERIED_PART_LIMITS,
}
