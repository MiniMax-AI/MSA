"""Compatibility import retained through 0.1.x; use inference.high_tps.msa_v2.tp16.dspark_draft."""
import importlib as _importlib
import sys as _sys

_impl = _importlib.import_module("inference.high_tps.msa_v2.tp16.dspark_draft")
_sys.modules[__name__ + ".interface"] = _importlib.import_module("inference.high_tps.msa_v2.tp16.dspark_draft.interface")
_sys.modules[__name__] = _impl
