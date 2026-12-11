"""Host-only kernel selection of the non-mega MoE for a DP2 request layout (n_0, n_1)."""

# Kernels (one extension each, csrc/moe/<kernel>), from the fewest to the most call tokens they serve.
KERNELS = ("b1", "b7_16", "b17_32", "b33_63", "b64")
# Native capacity of each kernel: (requests per group, requests per call).
CAPACITY = {
    "b1": (1, 1),
    "b7_16": (16, 32),
    "b17_32": (16, 32),
    "b33_63": (32, 64),
    "b64": (32, 64),
}
MIN_MULTI_REQUESTS = 7
MAX_GROUP_REQUESTS = 32
MAX_REQUESTS = 64


def select_kernel(requests0, requests1):
    """The kernel for n_0 = requests0 and n_1 = requests1 requests of eight tokens.

    One request in either group runs b1. Calls of 2 to 6 requests are not supported. Larger calls
    need at least one request in each group: 7 to 16 requests run b7_16 and 17 to 32 requests
    b17_32 (at most 16 per group), any other call of up to 63 requests (at most 32 per group) b33_63
    and 64 requests b64.
    """
    for value in (requests0, requests1):
        if type(value) is not int or value < 0:
            raise ValueError("request counts must be non-negative integers")
    total, largest = requests0 + requests1, max(requests0, requests1)
    if total == 1:
        return "b1"
    if total == 0:
        raise ValueError("a call needs at least one request")
    if total < MIN_MULTI_REQUESTS:
        raise ValueError(
            f"the non-mega MoE serves 1 or {MIN_MULTI_REQUESTS} to {MAX_REQUESTS} requests per call"
        )
    if min(requests0, requests1) == 0:
        raise ValueError("a call of two or more requests needs at least one request in each group")
    if largest > MAX_GROUP_REQUESTS or total > MAX_REQUESTS:
        raise ValueError(
            f"at most {MAX_GROUP_REQUESTS} requests per group and {MAX_REQUESTS} in total are "
            "supported"
        )
    if largest <= 16:
        return "b7_16" if total <= 16 else "b17_32"
    return "b64" if total == MAX_REQUESTS else "b33_63"


def fits(kernel, requests0, requests1):
    """Whether `kernel`'s native capacity holds the layout (an explicit choice instead of
    select_kernel's)."""
    if kernel == "b1":
        return requests0 + requests1 == 1 and min(requests0, requests1) == 0
    group, total = CAPACITY[kernel]
    return (
        min(requests0, requests1) >= 1
        and max(requests0, requests1) <= group
        and MIN_MULTI_REQUESTS <= requests0 + requests1 <= total
    )
