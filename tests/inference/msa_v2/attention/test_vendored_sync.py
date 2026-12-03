"""Track copied helpers and independently maintained inference implementations.

Copied helpers stay synchronized with training. Explicit inference forks retain
their recorded origin and reviewed upstream snapshot while evolving independently.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
MANIFEST = REPO_ROOT / "tests/inference/msa_v2/vendor_manifest.json"

REWRITE_DEST = "inference.msa_v2.common"
REWRITE_SOURCE = "msa_v2._common"
INFERENCE_FORKS = {
    "inference/msa_v2/common/aot_cache.py",
    "inference/msa_v2/common/copy_utils.py",
    "inference/msa_v2/common/cute_dsl_utils.py",
    "inference/msa_v2/common/mask.py",
    "inference/msa_v2/common/named_barrier.py",
    "inference/msa_v2/common/tile_scheduler.py",
    "inference/msa_v2/common/utils.py",
    "inference/msa_v2/attention/q8kv8/gqa128/prefill.py",
}
# Written for the inference package; no training original to vendor from.
INFERENCE_NATIVE = {
    "inference/msa_v2/common/device_limits.py",
    "inference/msa_v2/common/nvfp4_e4m3_ptx.py",
    "inference/msa_v2/common/scan.py",
}


def _vendored_entries() -> list[dict]:
    entries = json.loads(MANIFEST.read_text())
    return [
        entry
        for entry in entries
        if isinstance(entry.get("rewrites"), list)
        and entry["source"].startswith("training/")
    ]


def test_manifest_covers_all_vendored_files() -> None:
    entries = _vendored_entries()
    manifest_dests = {entry["dest"] for entry in entries}
    expected = {
        f"inference/msa_v2/common/{path.name}"
        for path in (REPO_ROOT / "inference/msa_v2/common").glob("*.py")
    } - INFERENCE_NATIVE
    expected.add("inference/msa_v2/attention/q8kv8/gqa128/prefill.py")
    assert manifest_dests == expected


def test_vendored_files_match_training_sources() -> None:
    mismatches = []
    for entry in _vendored_entries():
        source = (REPO_ROOT / entry["source"]).read_text()
        if entry.get("maintenance") == "inference":
            assert entry["dest"] in INFERENCE_FORKS
            # Training may advance after an inference fork. Retain its original
            # provenance while explicitly tracking a reviewed upstream snapshot.
            source_sha256 = entry.get("reviewed_source_sha256", entry["origin_sha256"])
            assert hashlib.sha256(source.encode()).hexdigest() == source_sha256
            continue
        assert "maintenance" not in entry
        vendored = (REPO_ROOT / entry["dest"]).read_text()
        normalized = vendored.replace(REWRITE_DEST, REWRITE_SOURCE)
        if normalized != source:
            mismatches.append(entry["dest"])
    assert not mismatches, (
        "vendored files drifted from training originals: "
        + ", ".join(mismatches)
        + " — re-vendor them (copy + rewrite msa_v2._common -> "
        "inference.msa_v2.common) instead of patching in place"
    )


def test_inference_forks_preserve_package_independence() -> None:
    forks = {
        entry["dest"]
        for entry in _vendored_entries()
        if entry.get("maintenance") == "inference"
    }
    assert forks == INFERENCE_FORKS
    for name in forks:
        tree = ast.parse((REPO_ROOT / name).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            else:
                continue
            assert all(
                module.split(".")[0] not in {"msa_v2", "training"} for module in modules
            ), name
