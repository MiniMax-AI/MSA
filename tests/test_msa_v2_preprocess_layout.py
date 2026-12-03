"""Package discovery and dependency boundaries for MSA v2 preprocessing."""

import ast
from pathlib import Path

from setuptools import find_packages

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "inference/msa_v2"


def test_preprocess_packages_are_discoverable():
    packages = find_packages(str(ROOT), include=["inference*"])
    assert "inference.msa_v2.metadata" in packages
    assert "inference.msa_v2.attention.preprocess" in packages


def test_metadata_and_device_stages_do_not_import_operator_wrappers():
    sources = list((PACKAGE / "metadata").glob("*.py"))
    sources += [PACKAGE / "common/scan.py"]
    sources += [
        PACKAGE / "attention/preprocess" / name
        for name in ("q_cast.py", "topk_pack.py", "row_metadata.py")
    ]
    for source in sources:
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            for name in names:
                assert not name.startswith("inference.msa_v2.indexer"), source
                if source.parent.name == "metadata":
                    assert not name.startswith("inference.msa_v2.attention"), source
                else:
                    assert name not in {
                        "inference.msa_v2.attention.interface",
                        "inference.msa_v2.attention.preprocess.interface",
                    }, source


def test_preprocess_imports_and_shared_public_function():
    import importlib.util
    import subprocess
    import sys

    import pytest

    if (
        importlib.util.find_spec("torch") is None
        or importlib.util.find_spec("cutlass") is None
    ):
        pytest.skip("requires the project's Torch and CuTe DSL dependencies")
    script = """
from pathlib import Path
from inference.msa_v2.metadata import prepare_ragged_metadata
from inference.msa_v2.attention import prepare_ragged_metadata as attention_prepare
from inference.msa_v2.attention.preprocess import interface as preprocess
from inference.msa_v2.attention.preprocess import q_cast, topk_pack, row_metadata
from inference.msa_v2.indexer import BatchIndexerWithPagedKVCacheWrapper
assert prepare_ragged_metadata is attention_prepare
assert preprocess._CastBf16ToE4m3 is q_cast._CastBf16ToE4m3
assert preprocess._PackRowSlotTopk is topk_pack._PackRowSlotTopk
assert preprocess._RefreshRaggedRows is row_metadata._RefreshRaggedRows
assert Path(preprocess.__file__).resolve().is_relative_to(Path.cwd())
"""
    subprocess.run([sys.executable, "-c", script], cwd=ROOT, check=True, timeout=60)
