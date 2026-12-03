"""Pytest configuration shared by the training operator suites."""

from __future__ import annotations

import logging
import time
from typing import Callable, Iterator, TypeVar

import pytest

SUPPORTED_CAPABILITIES = ((10, 0), (10, 3))
RUN_DEADLINE_SECONDS = 30
logger = logging.getLogger(__name__)
T = TypeVar("T")


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("training-ops")
    group.addoption(
        "--ops-suite",
        choices=("smoke", "full"),
        default="full",
        help="run the full training operator suites or their smoke subsets",
    )
    group.addoption(
        "--ops-require-domains",
        action="store_true",
        default=False,
        help="fail instead of skipping die-dependent checks when the device does not report two locality domains",
    )


@pytest.fixture(scope="session")
def ops_suite(request: pytest.FixtureRequest) -> str:
    return request.config.getoption("--ops-suite")


@pytest.fixture(scope="session")
def cuda_device():
    """The current CUDA device; skips unless it is an SM100 or SM103 GPU."""
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    device = torch.device("cuda", torch.cuda.current_device())
    capability = torch.cuda.get_device_capability(device)
    if capability not in SUPPORTED_CAPABILITIES:
        pytest.skip(f"the training operators require SM100/SM103, got SM{capability[0]}{capability[1]}")
    return device


@pytest.fixture(scope="session")
def domain_device(request: pytest.FixtureRequest, cuda_device):
    """``cuda_device`` when it reports two locality domains; skips (or fails with --ops-require-domains) otherwise."""
    from ops.common import locality

    count = locality.domain_count(cuda_device)
    if count != 2:
        message = f"{cuda_device} reports {count} locality domain(s); die-dependent checks need two"
        if request.config.getoption("--ops-require-domains"):
            pytest.fail(message)
        pytest.skip(message)
    return cuda_device


@pytest.fixture(autouse=True)
def separate_jit_timing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exclude C++/CUDA and CuTe DSL compilation from the run deadline and log it separately."""
    from torch.utils import cpp_extension

    from tests.cuda_timing import time_compilation

    monkeypatch.setattr(cpp_extension, "load", time_compilation(cpp_extension.load))
    try:
        import cutlass.cute as cute
    except ImportError:
        return
    monkeypatch.setattr(cute, "compile", time_compilation(cute.compile))


@pytest.fixture
def bounded_test(request: pytest.FixtureRequest, cuda_device) -> Iterator[None]:
    """Bound the whole test body by the 30 s run deadline (JIT compilation excluded), synchronized before and after,
    and log its run time. Use with ``pytest.mark.usefixtures("bounded_test")``."""
    import torch

    from tests.cuda_timing import compile_seconds, run_deadline

    compilation_start = compile_seconds()
    with run_deadline(RUN_DEADLINE_SECONDS):
        torch.cuda.synchronize()
        start = time.monotonic()
        yield
        torch.cuda.synchronize()
    elapsed = time.monotonic() - start - (compile_seconds() - compilation_start)
    logger.info("%s ran in %.3fms", request.node.name, elapsed * 1000)


@pytest.fixture
def timed_run() -> Callable[[str, Callable[[], T]], T]:
    """``timed_run(name, call)``: run ``call`` under the 30 s deadline, synchronized before and after, and log its
    run time without JIT compilation."""
    import torch

    from tests.cuda_timing import compile_seconds, run_deadline

    def run(name: str, call: Callable[[], T]) -> T:
        compilation_start = compile_seconds()
        with run_deadline(RUN_DEADLINE_SECONDS):
            torch.cuda.synchronize()
            start = time.monotonic()
            result = call()
            torch.cuda.synchronize()
        elapsed = time.monotonic() - start - (compile_seconds() - compilation_start)
        logger.info("%s ran in %.3fms", name, elapsed * 1000)
        return result

    return run
