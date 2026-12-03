"""Compatibility import retained through 0.1.x; use inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8."""
import importlib as _importlib
import sys as _sys

_impl = _importlib.import_module("inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8")
_sys.modules[__name__ + ".interface"] = _importlib.import_module("inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8.interface")
_sys.modules[__name__] = _impl
