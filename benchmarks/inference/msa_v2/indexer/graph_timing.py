"""CUDA Graph timing shared by the MSA v2 indexer benchmarks.

One graph launches every slot of a cold-L2 rotation once; a sample is the
replay time divided by the number of timed units. A measurement is
``warmup`` replays then ``replays`` timed replays; a case whose sample CV
exceeds ``max_cv`` is measured again, at most ``retries`` more times, and the
last measurement is reported with ``valid = False`` if none passes.
"""

from __future__ import annotations

import importlib.metadata
import logging
import statistics
import time

import torch

logger = logging.getLogger(__name__)

WARMUP = 5
REPLAYS = 20
MAX_CV = 0.03
RETRIES = 3
# Rotation working set, in multiples of the device L2 capacity.
ROTATION_L2_FACTOR = 2.0


def rotation_replicas(bytes_per_pass: int, device: torch.device) -> int:
    """Copies of the input bank that make one replay touch at least ``ROTATION_L2_FACTOR`` x L2."""
    l2 = int(torch.cuda.get_device_properties(device).L2_cache_size)
    return max(1, -(-int(ROTATION_L2_FACTOR * l2) // max(int(bytes_per_pass), 1)))


def capture(fn, device: torch.device) -> torch.cuda.CUDAGraph:
    """Run ``fn`` once on a side stream, then capture it into a graph."""
    stream = torch.cuda.Stream(device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        fn()
    torch.cuda.current_stream(device).wait_stream(stream)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        fn()
    torch.cuda.synchronize(device)
    return graph


def _samples(graph, units: int, warmup: int, replays: int) -> list[float]:
    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()
    out = []
    for _ in range(replays):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        out.append(start.elapsed_time(end) * 1e3 / units)
    return out


def measure(
    graph, units: int, *, warmup=WARMUP, replays=REPLAYS, max_cv=MAX_CV, retries=RETRIES
) -> dict:
    """Median per-unit microseconds of ``graph`` under the CV gate."""
    for attempt in range(1, retries + 2):
        samples = _samples(graph, units, warmup, replays)
        mean = statistics.fmean(samples)
        cv = statistics.stdev(samples) / mean if len(samples) > 1 and mean > 0 else 0.0
        if cv <= max_cv:
            break
        logger.warning("CV %.4f > %.2f on attempt %d", cv, max_cv, attempt)
    return dict(
        median_us=round(statistics.median(samples), 3),
        mean_us=round(mean, 3),
        min_us=round(min(samples), 3),
        cv=round(cv, 5),
        attempts=attempt,
        valid=cv <= max_cv,
    )


def environment(device: torch.device) -> dict:
    props = torch.cuda.get_device_properties(device)
    try:
        dsl = importlib.metadata.version("nvidia-cutlass-dsl")
    except importlib.metadata.PackageNotFoundError:
        dsl = None
    return dict(
        gpu=props.name,
        sm_count=props.multi_processor_count,
        compute_capability=f"{props.major}.{props.minor}",
        l2_mib=round(props.L2_cache_size / 2**20, 1),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        cutlass_dsl=dsl,
    )


def timed_call(label: str, fn):
    """Run ``fn`` with a device sync on both sides and log its host wall time."""
    torch.cuda.synchronize()
    t0 = time.time()
    out = fn()
    torch.cuda.synchronize()
    logger.info("%s in %.3fs", label, time.time() - t0)
    return out
