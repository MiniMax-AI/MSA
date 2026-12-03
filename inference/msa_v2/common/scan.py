"""Warp scan shared by metadata and TopK preparation kernels."""

import cutlass
from cutlass import Int32
import cutlass.cute as cute


@cute.jit
def _warp_scan_inclusive_s32(value: Int32, lane: Int32) -> Int32:
    mask = cutlass.const_expr(0xFFFFFFFF)
    for step in cutlass.range_constexpr(5):
        offset = 1 << step
        other = cute.arch.shuffle_sync_up(
            value,
            offset,
            mask=mask,
            mask_and_clamp=0,
        )
        if lane >= Int32(offset):
            value = value + other
    return value
