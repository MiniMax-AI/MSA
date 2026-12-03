"""Host-only backend selection for fixed query lengths."""


def select_backend(backend, q_len):
    if type(q_len) is not int or not 1 <= q_len <= 8:
        raise ValueError("q_len must be an integer in [1, 8]")
    if backend not in ("auto", "mega", "composed"):
        raise ValueError("backend must be 'auto', 'mega', or 'composed'")
    if backend == "mega" and q_len != 8:
        raise ValueError("the mega backend supports only q_len=8; use auto or composed")
    return ("composed" if q_len < 8 else "mega") if backend == "auto" else backend
