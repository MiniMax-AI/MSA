"""Compatibility import retained through 0.1.x; use inference.high_tps.msa_v2.tp16.ia_moe_q1_stack."""
import importlib as _importlib
import sys as _sys

_impl = _importlib.import_module("inference.high_tps.msa_v2.tp16.ia_moe_q1_stack")
_sys.modules[__name__ + ".interface"] = _importlib.import_module("inference.high_tps.msa_v2.tp16.ia_moe_q1_stack.interface")
_sys.modules[__name__] = _impl
