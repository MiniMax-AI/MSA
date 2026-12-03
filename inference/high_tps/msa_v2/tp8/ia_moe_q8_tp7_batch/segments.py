"""Request-count segments of the multi-request TP7 stack (host mirror of ``csrc/common/include/sm103/segments.h``).

The segments partition B = 2 .. 64, so every request count's counter set has one writer. A segment's kernel extension
``ia_moe_q8_tp7_batch_<segment>`` holds the instances of its own copies of the layer kernels
(``csrc/<kernel>_<segment>/``, ``csrc/README.md``); the instances of every segment share the plan's slab, arenas and
packed weight pages, which the plan extension ``ia_moe_q8_tp7_batch`` makes.
"""

from __future__ import annotations

from typing import NamedTuple

MAX_REQUESTS = 64


class Segment(NamedTuple):
    index: int
    b_min: int
    b_max: int

    @property
    def name(self) -> str:
        return f"b{self.b_min}_{self.b_max}"

    @property
    def extension(self) -> str:
        return f"ia_moe_q8_tp7_batch_{self.name}"


SEGMENTS: tuple[Segment, ...] = tuple(Segment(i, lo, hi) for i, (lo, hi) in
                                      enumerate(((2, 4), (5, 8), (9, 16), (17, 32), (33, MAX_REQUESTS))))


def segment_of(n_requests: int) -> int:
    """The segment serving a call of ``n_requests`` requests (B = 1 has none: the single-request stack)."""

    for s in SEGMENTS:
        if s.b_min <= n_requests <= s.b_max:
            return s.index
    raise ValueError(f"no segment serves B = {n_requests} (segments cover 2 .. {MAX_REQUESTS})")
