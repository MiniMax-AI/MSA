"""Opt-in gating and the process-group session for the high-TPS tests.

The tests run one pytest process per rank under ``torchrun`` (16 ranks in total, 4 GB300
nodes x 4 GPUs, or 8 ranks on one 8 x B300 node for the TP8 tests). They are skipped unless
``--high-tps-perf`` is given (or ``MINIMAX_HIGH_TPS_PERF=1`` is set) and the process is a member
of a ``torch.distributed`` job of the required world size (16 by default, ``--high-tps-world`` or
``MINIMAX_HIGH_TPS_WORLD`` selects 8) whose local CUDA device is SM103. A test written for one
world size skips in a job of the other (``require_world``; a module named ``test_<module>_tp16*`` or ``test_<module>_tp8*``
skips its multi-rank tests at collection).
"""

from __future__ import annotations

import os
import re
from typing import Iterator

import pytest
import torch

from tests.inference.high_tps.msa_v2.common import (
    GPU_SHARING_RATIO_LIMIT,
    GRAPH_LAUNCHES,
    Tp16Context,
    gpu_sharing_probe,
)

PERF_OPTION = "--high-tps-perf"
SAMPLES_OPTION = "--high-tps-samples"
LAUNCHES_OPTION = "--high-tps-launches"
WORLD_OPTION = "--high-tps-world"
PERF_ENV = "MINIMAX_HIGH_TPS_PERF"
WORLD_ENV = "MINIMAX_HIGH_TPS_WORLD"
SHARED_ENV = "MINIMAX_HIGH_TPS_SHARED"  # 1: a time-shared GPU only warns (correctness runs on a shared development node)
DEFAULT_WORLD_SIZE = 16
REQUIRED_WORLD_SIZE = DEFAULT_WORLD_SIZE  # the running session's requirement (set from the option / environment)
REQUIRED_CAPABILITY = (10, 3)


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("high-tps")
    group.addoption(
        PERF_OPTION,
        action="store_true",
        default=False,
        help="run the TP16 high-TPS decode-layer timing tests (16 SM103 ranks)",
    )
    group.addoption(
        SAMPLES_OPTION,
        type=int,
        default=64,
        help="number of timed CUDA-graph replays per case (for each of the two metrics)",
    )
    group.addoption(
        LAUNCHES_OPTION,
        type=int,
        default=GRAPH_LAUNCHES,
        help=(
            "run() calls captured in the steady-state graph "
            "(call i uses weight set i %% 8)"
        ),
    )
    group.addoption(
        WORLD_OPTION,
        type=int,
        default=None,
        help=f"world size of the torchrun job (16 or 8; default {WORLD_ENV} or {DEFAULT_WORLD_SIZE})",
    )


def pytest_configure(config: pytest.Config) -> None:
    global REQUIRED_WORLD_SIZE
    config.addinivalue_line(
        "markers",
        "high_tps_perf: decode-layer timing; needs --high-tps-perf and a 16- (or 8-) rank torchrun job",
    )
    try:
        world = config.getoption(WORLD_OPTION)
    except ValueError:
        world = None
    if world is None:
        world = int(os.environ.get(WORLD_ENV, DEFAULT_WORLD_SIZE))
    if world not in (8, 16):
        raise pytest.UsageError(f"{WORLD_OPTION} must be 16 or 8, got {world}")
    REQUIRED_WORLD_SIZE = world


def _perf_enabled(config: pytest.Config) -> bool:
    if os.environ.get(PERF_ENV, "") == "1":
        return True
    try:
        return bool(config.getoption(PERF_OPTION))
    except ValueError:
        return False


# The world size a test module is written for, from its name: test_<module>_tp16[_<what>].py / test_<module>_tp8[_<what>].py.
_MODULE_WORLD = re.compile(r"_tp(8|16)(?:_|$)")


def _module_world(item: pytest.Item) -> int | None:
    module = getattr(item, "module", None)
    match = _MODULE_WORLD.search(module.__name__.rsplit(".", 1)[-1]) if module is not None else None
    return int(match.group(1)) if match else None


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    if _perf_enabled(config):
        # a multi-rank test of a module written for the other world size skips (before its fixtures run)
        for item in items:
            world = _module_world(item)
            if world is not None and world != REQUIRED_WORLD_SIZE and "tp16" in getattr(item, "fixturenames", ()):
                item.add_marker(
                    pytest.mark.skip(reason=f"written for a {world}-rank job; this session has {REQUIRED_WORLD_SIZE} ranks")
                )
        return
    skip = pytest.mark.skip(reason=f"needs {PERF_OPTION} (or {PERF_ENV}=1)")
    for item in items:
        if item.get_closest_marker("high_tps_perf") is not None:
            item.add_marker(skip)


def tp16_skip_reason() -> str | None:
    """Return why this process cannot take part in a TP16 run, or ``None``."""

    if not torch.cuda.is_available():
        return "CUDA is required"
    if not torch.distributed.is_available():
        return "torch.distributed is required"
    if torch.distributed.is_initialized():
        world_size = torch.distributed.get_world_size()
    else:
        world_size = int(os.environ.get("WORLD_SIZE", "0"))
    if world_size != REQUIRED_WORLD_SIZE:
        return f"a {REQUIRED_WORLD_SIZE}-rank torchrun job is required"
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if local_rank >= torch.cuda.device_count():
        return "LOCAL_RANK does not name a visible CUDA device"
    if torch.cuda.get_device_capability(local_rank) != REQUIRED_CAPABILITY:
        return "SM103 is required"
    return None


def require_world(context: Tp16Context, world_size: int) -> None:
    """Skip a test written for ``world_size`` ranks when the session runs another group."""

    if context.world_size != world_size:
        pytest.skip(f"written for a {world_size}-rank job; this session has {context.world_size} ranks")


@pytest.fixture(scope="session")
def tp16() -> Iterator[Tp16Context]:
    """Join (or create) the NCCL process group of the session (16 ranks by default, 8 for the TP8 tests)."""

    reason = tp16_skip_reason()
    if reason is not None:
        pytest.skip(reason)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    created = False
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group(backend="nccl", device_id=device)
        created = True
    context = Tp16Context(
        rank=torch.distributed.get_rank(),
        world_size=torch.distributed.get_world_size(),
        local_rank=local_rank,
        device=device,
    )
    try:
        _require_exclusive_gpus(context)
        yield context
    finally:
        if created and torch.distributed.is_initialized():
            torch.distributed.barrier()
            torch.distributed.destroy_process_group()


def _require_exclusive_gpus(context: Tp16Context) -> None:
    """Fail the session on every rank if another CUDA context time-shares a GPU.

    Timing on a shared GPU is meaningless: worker ranks leaked by an earlier job doubled the
    indexer-attention steady-state latency and produced millisecond stalls while every output check still
    passed. The probe is collective, so all ranks fail together and none is left waiting.
    """

    rows: list[dict[str, float] | None] = [None] * context.world_size
    torch.distributed.all_gather_object(rows, gpu_sharing_probe(context.device))
    worst = max(range(len(rows)), key=lambda rank: rows[rank]["ratio"])
    row = rows[worst]
    summary = (
        f"GPU sharing probe: matmul single-launch {row['single_us']:.1f} us, "
        f"32-in-graph per-call {row['steady_us']:.1f} us "
        f"(worst rank {worst}, ratio {row['ratio']:.2f}, limit {GPU_SHARING_RATIO_LIMIT})"
    )
    if context.rank == 0:
        print(summary)
    if row["ratio"] > GPU_SHARING_RATIO_LIMIT:
        message = (
            f"{summary}: another CUDA context is time-sharing the GPU of rank {worst}; "
            "stop the foreign processes (nvidia-smi --query-compute-apps) and rerun"
        )
        if os.environ.get(SHARED_ENV, "") == "1":
            if context.rank == 0:
                print(f"WARNING: {message} (timings of this session are not meaningful)")
            return
        pytest.fail(message)


def _positive_option(config: pytest.Config, option: str, default: int) -> int:
    try:
        value = int(config.getoption(option))
    except ValueError:
        value = default
    if value < 1:
        raise ValueError(f"{option} must be positive")
    return value


@pytest.fixture(scope="session")
def timing_samples(request: pytest.FixtureRequest) -> int:
    """Timed replays per case, for the steady-state graph and for the single launches."""

    return _positive_option(request.config, SAMPLES_OPTION, 64)


@pytest.fixture(scope="session")
def graph_launches(request: pytest.FixtureRequest) -> int:
    """``run()`` calls captured in the steady-state graph (headline metric)."""

    return _positive_option(request.config, LAUNCHES_OPTION, GRAPH_LAUNCHES)
