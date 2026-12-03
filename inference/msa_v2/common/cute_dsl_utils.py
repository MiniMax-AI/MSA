import logging
import time
from dataclasses import dataclass, fields

import torch

logger = logging.getLogger(__name__)

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import NumericMeta

StaticTypes = (cutlass.Constexpr, NumericMeta, int, bool, str, float, type(None))


cute_compile_og = cute.compile


torch2cute_dtype_map = {
    torch.float16: cutlass.Float16,
    torch.bfloat16: cutlass.BFloat16,
    torch.float32: cutlass.Float32,
    torch.float8_e4m3fn: cutlass.Float8E4M3FN,
}


def _partition_fields(obj):
    all_fields = {field.name: getattr(obj, field.name) for field in fields(obj)}
    constexpr = {name: value for name, value in all_fields.items() if isinstance(value, StaticTypes)}
    non_constexpr = {
        name: value for name, value in all_fields.items() if not isinstance(value, StaticTypes)
    }
    return constexpr, non_constexpr


def _new_from_mlir_values(self, values):
    constexpr_fields, non_constexpr_fields = _partition_fields(self)
    for (name, field), n_items in zip(non_constexpr_fields.items(), self._values_pos):
        non_constexpr_fields[name] = cutlass.new_from_mlir_values(field, values[:n_items])
        values = values[n_items:]
    return self.__class__(**non_constexpr_fields, **constexpr_fields)


@dataclass
class ParamsBase:
    def __extract_mlir_values__(self):
        _, non_constexpr_fields = _partition_fields(self)
        values, self._values_pos = [], []
        for obj in non_constexpr_fields.values():
            obj_values = cutlass.extract_mlir_values(obj)
            values += obj_values
            self._values_pos.append(len(obj_values))
        return values

    __new_from_mlir_values__ = _new_from_mlir_values


def cute_compile_patched(*args, **kwargs):
    """A patched version of cute.compile.

    Logs JIT compile wall time at DEBUG level via this module's logger, tagged
    with the kernel's class name when available.
    """
    kernel_obj = args[0] if args else kwargs.get("op")
    kernel_name = type(kernel_obj).__name__ if kernel_obj is not None else "<unknown>"
    t0 = time.time()
    output = cute_compile_og(*args, **kwargs)
    dt = time.time() - t0
    logger.debug("[%s] compiled in %.1fs", kernel_name, dt)
    return output


# Monkey-patch cute.compile so every JIT compile across the repo gets timed
# without touching individual call sites.  Idempotent: only patches once.
if cute.compile is not cute_compile_patched:
    cute.compile = cute_compile_patched
