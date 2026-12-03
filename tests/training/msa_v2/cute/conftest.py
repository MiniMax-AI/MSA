"""Pytest configuration for the four MSA v2 CuTe kernel suites."""

from __future__ import annotations

import inspect
import time
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from datas.training.cases import metadata_digest
from tests.training.msa_v2.cute.cases import (
    EXPECTED_MANIFEST_DIGEST,
    FULL_CASE_COUNT,
    SMOKE_CASE_COUNT,
    full_manifest,
    manifest_digest,
    smoke_manifest,
    validate_manifest,
)

if TYPE_CHECKING:
    import torch

EXPECTED_METADATA_DIGEST = (
    "116faa50d1a8de18aaab87cd8ff0179750a942802a62d131ec31dcdc990800d7"
)
REPO_ROOT = Path(__file__).resolve().parents[4]
_SESSION_STARTED = time.monotonic()


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("msa-v2")
    group.addoption(
        "--msa-suite",
        choices=("full", "smoke"),
        default="full",
        help=(
            f"run the {FULL_CASE_COUNT}-item real 192K/CP16 workload or a "
            f"{SMOKE_CASE_COUNT}-item smoke subset"
        ),
    )
    group.addoption(
        "--msa-case-id",
        type=int,
        help=f"run one full-manifest item id (0..{FULL_CASE_COUNT - 1})",
    )


def pytest_configure(config: pytest.Config) -> None:
    config._msa_v2_started = _SESSION_STARTED  # type: ignore[attr-defined]


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "msa_case" not in metafunc.fixturenames:
        return
    case_id = metafunc.config.getoption("--msa-case-id")
    if case_id is not None:
        if not 0 <= case_id < FULL_CASE_COUNT:
            raise pytest.UsageError(f"--msa-case-id must be in [0, {FULL_CASE_COUNT})")
        cases = (full_manifest()[case_id],)
    elif metafunc.config.getoption("--msa-suite") == "smoke":
        cases = smoke_manifest()
    else:
        cases = full_manifest()
    metafunc.parametrize("msa_case", cases, ids=lambda item: item.pytest_id)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    elapsed = time.monotonic() - session.config._msa_v2_started  # type: ignore[attr-defined]
    suite = session.config.getoption("--msa-suite")
    limit = 300.0 if suite == "smoke" else 3600.0
    if any("msa_v1" in Path(str(item.path)).parts for item in session.items):
        v1_suite = session.config.getoption("--msa-v1-suite")
        limit += 300.0 if v1_suite == "smoke" else 3600.0
    print(f"MSA {suite} suite elapsed: {elapsed:.1f}s (limit {limit:.0f}s)")
    if exitstatus == pytest.ExitCode.OK and elapsed > limit:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
        print(f"MSA {suite} suite exceeded its runtime limit")


def _validate_public_api() -> None:
    import msa_v2
    from msa_v2 import attention, indexer, kl

    assert msa_v2.__all__ == ["attention", "indexer", "indexer_tree", "kl"]
    assert attention.__all__ == ["backward", "forward"]
    assert indexer.__all__ == [
        "IndexerSchedule",
        "TopkSelectWorkspace",
        "allocate_indexer_schedule",
        "allocate_topk_select_workspace",
        "forward",
        "prepare_indexer_schedule",
        "topk_select",
    ]
    assert kl.__all__ == ["backward"]
    assert (
        inspect.signature(indexer.forward).parameters["use_fp16_score"].default is False
    )
    topk_parameters = inspect.signature(indexer.topk_select).parameters
    assert {"init_blocks", "local_blocks", "causal"}.isdisjoint(topk_parameters)
    assert topk_parameters["schedule"].default is None
    assert topk_parameters["workspace"].default is None
    for function in (attention.forward, attention.backward, kl.backward):
        parameters = inspect.signature(function).parameters
        assert "cu_seqlens_q" in parameters
        assert "cu_seqlens_kv" in parameters
        assert "fragment_indices" in parameters
        assert not any("schedule" in name for name in parameters)
    assert "deterministic" in inspect.signature(kl.backward).parameters
    indexer_parameters = inspect.signature(indexer.forward).parameters
    assert "schedule" in indexer_parameters
    assert "fragment_indices" in indexer_parameters
    assert "deterministic" in indexer_parameters

    source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((REPO_ROOT / "training" / "msa_v2").rglob("*.py"))
    )
    assert "from src" not in source
    assert "import src" not in source
    assert "mSchedule" not in source
    assert "indexer_k2_schedule" not in source


@pytest.fixture(scope="session", autouse=True)
def release_preflight(request: pytest.FixtureRequest):
    """Validate environment, tracked data, manifest, and public surface once."""

    import cutlass
    import torch

    if not torch.cuda.is_available():
        pytest.skip("MSA CuTe release tests require CUDA")
    device = torch.device("cuda", torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    if capability not in ((10, 0), (10, 3)):
        pytest.skip(f"MSA requires SM100/SM103, got SM{capability}")
    from packaging.version import Version

    if Version(str(cutlass.__version__)) < Version("4.8.1"):
        raise AssertionError(f"CuTe DSL >=4.8.1 is required, got {cutlass.__version__}")
    print(
        f"MSA environment: GPU={torch.cuda.get_device_name(device)}, "
        f"DSL={cutlass.__version__}, CUDA backend={cutlass.CUDA_VERSION}"
    )

    manifest = full_manifest()
    validate_manifest(manifest)
    assert manifest_digest(manifest) == EXPECTED_MANIFEST_DIGEST
    assert (
        metadata_digest(item.rank_case for item in manifest) == EXPECTED_METADATA_DIGEST
    )
    _validate_public_api()
    yield
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()


@pytest.fixture(scope="session")
def cuda_device() -> "torch.device":
    import torch

    return torch.device("cuda", torch.cuda.current_device())


@pytest.fixture(autouse=True)
def separate_jit_timing(release_preflight, monkeypatch):
    # Public imports in preflight install the production compile wrappers first.
    import cutlass.cute as cute

    from tests.cuda_timing import time_compilation

    monkeypatch.setattr(cute, "compile", time_compilation(cute.compile))


def pytest_collection_modifyitems(config, items):
    if config.getoption("--msa-suite") != "smoke":
        return
    selected, deselected = [], []
    for item in items:
        if Path(str(item.path)).name != "test_indexer_tree.py":
            selected.append(item)
            continue
        manifest = getattr(item.module, "SMOKE_CASES", {})
        choice = manifest.get(item.originalname)
        if choice is None:
            selected.append(item)
            continue
        names, cases = choice
        values = tuple(item.callspec.params[name] for name in names)
        (selected if values in cases else deselected).append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected
