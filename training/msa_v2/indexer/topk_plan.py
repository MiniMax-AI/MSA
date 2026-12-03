"""Finite execution plans for exact MSA block selection."""

from dataclasses import dataclass
from enum import Enum


class TopkFamily(Enum):
    REGISTER = "register"
    STREAMING = "streaming"


@dataclass(frozen=True)
class TopkPlan:
    family: TopkFamily
    threads: int
    min_blocks_per_sm: int
    register_capacity: int = 0

    def __post_init__(self):
        if self.threads not in (128, 256):
            raise ValueError("TopK plans require 128 or 256 threads")
        if self.family is TopkFamily.REGISTER:
            if self.register_capacity != 512:
                raise ValueError("Invalid register-row capacity")
        elif self.register_capacity != 0:
            raise ValueError("Streaming plans have no register-row capacity")

    @property
    def compile_key(self) -> tuple:
        return (
            self.family.value,
            self.threads,
            self.min_blocks_per_sm,
            self.register_capacity,
        )


def select_topk_plan(score_cols: int, use_fp16_score: bool) -> TopkPlan:
    """Use bounded register storage for short rows and stream longer rows.

    Actual row lengths, task counts and pointers are runtime values. All
    streaming lengths share one plan per precision; register plans differ
    only where the per-thread register array changes size.
    """
    threads = 128 if use_fp16_score else 256
    if score_cols <= 512:
        return TopkPlan(TopkFamily.REGISTER, threads, 16 if use_fp16_score else 8, 512)
    return TopkPlan(TopkFamily.STREAMING, threads, 16 if use_fp16_score else 8)
