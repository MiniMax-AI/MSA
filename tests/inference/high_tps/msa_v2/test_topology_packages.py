"""Topology source routing and backwards-compatible package identity."""

import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from inference.high_tps.msa_v2 import _build


ROOT = Path(__file__).resolve().parents[4]
PACKAGES = json.loads((ROOT / "release/module-renames.json").read_text())["packages"]


@pytest.mark.parametrize("legacy_first", [True, False])
def test_aliases_preserve_module_and_class_identity(legacy_first):
    # Fresh interpreters test both import orders; no CUDA initialization or JIT.
    code = """
import importlib, json, sys
for old, new in json.loads(sys.argv[1]).items():
    names = [old.replace('/', '.'), new.replace('/', '.')]
    if sys.argv[2] == 'False': names.reverse()
    packages = [importlib.import_module(n) for n in names]
    interfaces = [importlib.import_module(n + '.interface') for n in names]
    assert packages[0] is packages[1], names
    assert interfaces[0] is interfaces[1], names
    for name, value in vars(interfaces[0]).items():
        if isinstance(value, type):
            assert getattr(interfaces[1], name) is value
"""
    subprocess.run(
        [sys.executable, "-c", code, json.dumps(PACKAGES), str(legacy_first)],
        cwd=ROOT, check=True, timeout=60,
    )


def test_all_extension_sources_resolve_after_move():
    for module in _build._MODULES:
        host, cuda, _ = _build._module_files(module)
        assert all(path.is_file() for path in (*host, *cuda)), module
    for old, new in PACKAGES.items():
        assert (ROOT / new / "interface.py").is_file()
        assert not (ROOT / old / "csrc").exists()


def test_shared_verify_head_stays_shared():
    assert _build._module_spec("head_verify_q8").csrc == "head_verify_q8"
    assert _build._module_spec("head_verify_q8_tp8").csrc == "head_verify_q8"
