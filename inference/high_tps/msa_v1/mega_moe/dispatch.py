"""Host-only kernel selection of the mega MoE for a DP2 request layout (n_0, n_1)."""

# Kernels (one extension each, csrc/mega_moe/<kernel>), from the fewest to the most call tokens they serve:
# b1 one request, b2 one request per group, b3_4 3 or 4, b5_16 5 to 16 and b17_64 17 to 64 requests.
KERNELS = ("b1", "b2", "b3_4", "b5_16", "b17_64")
# Locality-domain variant of the kernel for 17 to 64 requests (its own extension,
# csrc/mega_moe/<kernel>): the same arithmetic, scheduled for routed weights placed by expert on the
# device's two locality domains.
LOCALITY_VARIANTS = {"b17_64": "b17_64_ld"}
# Native capacity of each kernel: (requests per group, requests per call).
CAPACITY = {
    "b1": (1, 1),
    "b2": (1, 2),
    "b3_4": (4, 6),
    "b5_16": (16, 32),
    "b17_64": (32, 64),
    "b17_64_ld": (32, 64),
}
ALL_KERNELS = KERNELS + tuple(LOCALITY_VARIANTS.values())
MAX_GROUP_REQUESTS = 32
MAX_REQUESTS = 64


def select_kernel(requests0, requests1, *, locality_domains=False):
    """The kernel for n_0 = requests0 and n_1 = requests1 requests of eight tokens.

    One request in either group runs b1, one request per group b2. Larger calls need at least one
    request in each group: 3 or 4 requests run b3_4, 5 to 16 requests b5_16 and 17 to 64 requests
    (at most 32 per group) b17_64. With `locality_domains`, b17_64 is replaced by its
    locality-domain variant b17_64_ld.
    """
    for value in (requests0, requests1):
        if type(value) is not int or value < 0:
            raise ValueError("request counts must be non-negative integers")
    total, largest = requests0 + requests1, max(requests0, requests1)
    if total == 1:
        return "b1"
    if requests0 == requests1 == 1:
        return "b2"
    if total == 0:
        raise ValueError("a call needs at least one request")
    if min(requests0, requests1) == 0:
        raise ValueError("a call of two or more requests needs at least one request in each group")
    if largest > MAX_GROUP_REQUESTS:
        raise ValueError(
            f"at most {MAX_GROUP_REQUESTS} requests per group and {MAX_REQUESTS} in total are "
            "supported"
        )
    # 4 | 5 is a tuning choice for B300, not a capacity limit (the runner's prepare(kernel=...)
    # overrides it): 5 and 6 requests of at most 4 per group also fit b3_4 (a fixed grid of 140
    # CTAs, expert groups of at most 8 routes, MMA width N8) but run b5_16, which streams calls of
    # up to 16 requests on every non-shared CTA of the device and gives an expert with more than 8
    # routes groups of 16 or 32 routes (MMA width N16 or N32).
    if total <= 4:
        return "b3_4"
    # 16 | 17 is a tuning choice for B300, not a capacity limit (the runner's prepare(kernel=...)
    # overrides it): 17 to 32 requests of at most 16 per group also fit b5_16, which streams calls
    # of more than 16 requests on 128 CTAs and leaves the device's further CTAs idle after their
    # input pack; b17_64 has those CTAs reduce the combine segments from the start of the call.
    if total <= 16:
        return "b5_16"
    kernel = "b17_64"
    return LOCALITY_VARIANTS[kernel] if locality_domains else kernel


def fits(kernel, requests0, requests1):
    """Whether `kernel`'s native capacity holds the layout (an explicit choice instead of
    select_kernel's)."""
    if kernel in ("b1", "b2"):
        return select_kernel(requests0, requests1) == kernel
    group, total = CAPACITY[kernel]
    return (
        min(requests0, requests1) >= 1
        and max(requests0, requests1) <= group
        and requests0 + requests1 <= total
    )
