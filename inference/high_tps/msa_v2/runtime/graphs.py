"""CUDA-graph capture of a step: an eager warm-up of every launch, the capture on a side stream, one checking replay."""

from __future__ import annotations

from typing import Callable, Sequence

import torch

Launch = Callable[[], None]


def capture_graph(launches: Sequence[Launch], device: torch.device) -> torch.cuda.CUDAGraph:
    """Run ``launches`` once eagerly (lazy initializations happen outside the capture), capture them into one graph and
    replay it once. Every launch only enqueues work on the current stream."""

    for launch in launches:
        launch()
        torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.graph(graph, stream=stream):
        for launch in launches:
            launch()
    torch.cuda.current_stream(device).wait_stream(stream)
    graph.replay()
    torch.cuda.synchronize(device)
    return graph


__all__ = ["Launch", "capture_graph"]
