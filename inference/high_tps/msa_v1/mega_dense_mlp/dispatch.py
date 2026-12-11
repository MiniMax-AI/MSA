"""Host-only kernel selection of the mega dense MLP for a DP2 request layout (n_0, n_1)."""

# Kernels (one extension each, csrc/mega_dense_mlp/<kernel>), from the fewest to the most call tokens they serve.
KERNELS = ("b2", "b3_4", "b5_16", "b17_32", "b33_64")
# Native capacity of each kernel: (requests per group, requests per call).
CAPACITY = {"b2": (1, 2), "b3_4": (3, 4), "b5_16": (15, 16), "b17_32": (31, 32), "b33_64": (32, 64)}
MAX_GROUP_REQUESTS = 32


def select_kernel(requests0, requests1):
    """The kernel for n_0 = requests0 and n_1 = requests1 requests of eight tokens (both groups holding requests):
    one request per group runs b2, 3 or 4 requests b3_4, 5 to 16 requests b5_16, 17 to 32 b17_32, 33 to 64 b33_64."""
    for value in (requests0, requests1):
        if type(value) is not int or value < 0:
            raise ValueError("request counts must be non-negative integers")
    if min(requests0, requests1) == 0:
        raise ValueError("the mega dense MLP serves calls with requests in both groups")
    if max(requests0, requests1) > MAX_GROUP_REQUESTS:
        raise ValueError(f"the mega dense MLP serves at most {MAX_GROUP_REQUESTS} requests a group")
    total = requests0 + requests1
    if total == 2:
        return "b2"
    if total <= 4:
        return "b3_4"
    if total <= 16:
        return "b5_16"
    if total <= 32:
        return "b17_32"
    if total <= 64:
        return "b33_64"
    raise ValueError(f"the mega dense MLP serves at most 64 requests per call, not {(requests0, requests1)}")


def fits(kernel, requests0, requests1):
    """Whether `kernel`'s native capacity holds the layout."""
    if kernel == "b2":
        return requests0 == requests1 == 1
    group, total = CAPACITY[kernel]
    return min(requests0, requests1) >= 1 and max(requests0, requests1) <= group and requests0 + requests1 <= total
