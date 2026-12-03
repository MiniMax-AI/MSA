"""Production logging and persistent CuTe AOT cache contracts."""

import ast
import logging
from pathlib import Path

import pytest

import msa_v2
from msa_v2._common import aot_cache
from msa_v2.indexer import interface as indexer_interface


def _write_source(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


class _FakeCompiled:
    def export_to_c(self, object_file_path: str, function_name: str) -> None:
        Path(object_file_path).write_text(function_name, encoding="utf-8")


def test_source_fingerprint_tracks_package_sources(tmp_path: Path) -> None:
    source_root = tmp_path / "msa_v2"
    kernel_path = source_root / "indexer" / "kernel.py"
    _write_source(source_root / "__init__.py", "")
    _write_source(source_root / "indexer" / "__init__.py", "")
    _write_source(kernel_path, "VALUE = 1\n")

    initial = aot_cache._hash_source_tree(source_root)
    _write_source(kernel_path, "VALUE = 2\n")

    assert aot_cache._hash_source_tree(source_root) != initial


def test_source_fingerprint_ignores_local_snapshot_dirs(tmp_path: Path) -> None:
    source_root = tmp_path / "msa_v2"
    _write_source(source_root / "__init__.py", "")
    initial = aot_cache._hash_source_tree(source_root)

    _write_source(source_root / "kl.0" / "kernel.py", "LOCAL_ONLY = True\n")

    assert aot_cache._hash_source_tree(source_root) == initial


def test_compile_or_load_is_silent_without_logging_configuration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(aot_cache, "_AOT_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(aot_cache, "_AOT_DISABLE", False)
    key = ("test_v2_aot_kernel", "config")

    compiled = aot_cache.compile_or_load(key, _FakeCompiled)

    assert isinstance(compiled, _FakeCompiled)
    assert Path(aot_cache._key_to_path(key) + ".o").is_file()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_compile_or_load_emits_debug_records_only_when_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(aot_cache, "_AOT_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(aot_cache, "_AOT_DISABLE", False)

    with caplog.at_level(logging.DEBUG, logger=aot_cache.__name__):
        aot_cache.compile_or_load(("test_v2_debug_kernel",), _FakeCompiled)

    assert "AOT cache miss" in caplog.text
    assert "cute.compile done" in caplog.text
    assert "Saved AOT kernel" in caplog.text


def test_source_fingerprint_tracks_runtime_abi(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_root = tmp_path / "msa_v2"
    _write_source(source_root / "__init__.py", "")
    initial = aot_cache._hash_source_tree(source_root)

    monkeypatch.setattr(aot_cache, "_CUTLASS_DSL_VERSION", "next-version")

    assert aot_cache._hash_source_tree(source_root) != initial


def test_cache_path_is_namespaced_by_source_fingerprint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(aot_cache, "_AOT_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(
        aot_cache,
        "_compute_source_fingerprint",
        lambda: "source-fingerprint",
    )

    cache_path = Path(aot_cache._key_to_path(("kernel/name", "config")))

    assert cache_path.parent == tmp_path / "source-fingerprint"
    assert cache_path.name.startswith("kernel_name_")


def test_fp16_score_uses_static_specializations_of_existing_kernels() -> None:
    k1_fp32 = indexer_interface._get_kernel(True, False, False)
    k1_fp16 = indexer_interface._get_kernel(True, False, True)
    k2_fp32 = indexer_interface._get_topk_kernel(True, 0, 1, False, False)
    k2_fp16 = indexer_interface._get_topk_kernel(True, 0, 1, False, True)

    assert type(k1_fp16) is type(k1_fp32)
    assert type(k2_fp16) is type(k2_fp32)
    assert k1_fp16.use_fp16_score is True
    assert k1_fp32.use_fp16_score is False
    assert indexer_interface._k1_compile_signature(
        k1_fp16
    ) != indexer_interface._k1_compile_signature(k1_fp32)
    assert indexer_interface._k2_compile_signature(
        k2_fp16
    ) != indexer_interface._k2_compile_signature(k2_fp32)


def test_production_modules_have_no_direct_print_calls() -> None:
    package_root = Path(msa_v2.__file__).parent
    violations = []
    for path in package_root.rglob("*.py"):
        relative = path.relative_to(package_root)
        if not path.stem.isidentifier() or any(
            not part.isidentifier() for part in relative.parts[:-1]
        ):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name) and node.func.id == "print":
                violations.append(f"{path}:{node.lineno}: print")
            if isinstance(node.func, ast.Attribute) and node.func.attr == "printf":
                violations.append(f"{path}:{node.lineno}: printf")
    assert not violations, "\n".join(violations)


@pytest.mark.parametrize("half", [False, True])
def test_topk_family_plan_ignores_runtime_grid_and_lengths(half):
    from msa_v2.indexer.indexer_topk import MsaIndexerTopkSm100, select_topk_config
    from msa_v2.indexer.topk_plan import TopkFamily

    keys = set()
    for low, high, family in (
        (1, 512, TopkFamily.REGISTER),
        (513, 131072, TopkFamily.STREAMING),
    ):
        previous = None
        for cols, tasks, sms in ((low, 1, 148), (high, 4096, 152)):
            config = select_topk_config(cols, tasks, sms, half)
            kernel = MsaIndexerTopkSm100(use_fp16_score=half, **dict(config))
            key = indexer_interface._k2_compile_signature(kernel)
            assert kernel.plan.family is family
            if previous is not None:
                assert key == previous
            previous = key
            keys.add(key)
    assert len(keys) == 2
