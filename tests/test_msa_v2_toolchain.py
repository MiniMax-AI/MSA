"""MSA v2 rejects unsupported DSL releases before importing GPU kernels."""

import importlib.metadata
from pathlib import Path
import runpy
import sys
import types

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "package,relative_path,children",
    [
        (
            "msa_v2",
            "training/msa_v2/__init__.py",
            ("attention", "indexer", "indexer_tree", "kl"),
        ),
        ("inference.msa_v2", "inference/msa_v2/__init__.py", ("attention", "indexer")),
    ],
)
@pytest.mark.parametrize(
    "version,supported",
    [
        ("4.5.2", False),
        ("4.8.0", False),
        ("4.8.1rc1", False),
        ("4.8.1", True),
        ("4.8.1+local", True),
        ("4.9.0", True),
    ],
)
def test_msa_v2_minimum_dsl(
    monkeypatch, package, relative_path, children, version, supported
):
    original_version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda name: (
            version if name == "nvidia-cutlass-dsl" else original_version(name)
        ),
    )
    # GPU modules are deliberately absent: rejection must happen before them.
    module = types.ModuleType(package)
    if supported:
        for child in children:
            setattr(module, child, types.ModuleType(f"{package}.{child}"))
    monkeypatch.setitem(sys.modules, package, module)
    if package.startswith("inference."):
        parent = types.ModuleType("inference")
        parent.msa_v2 = module
        monkeypatch.setitem(sys.modules, "inference", parent)

    if supported:
        result = runpy.run_path(str(ROOT / relative_path))
        assert set(result["__all__"]) == set(children)
    else:
        with pytest.raises(
            RuntimeError, match=r"MSA v2 requires nvidia-cutlass-dsl\[cu13\]>=4\.8\.1"
        ):
            runpy.run_path(str(ROOT / relative_path))
