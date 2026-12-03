"""Device occupancy facts that the indexer score GEMMs bake into their launches.

Both values size grids and schedule thresholds of the compiled launch, so
callers must include them in the compile key. They are read from the shared
device limits (``inference.msa_v2.common.device_limits``) once per device
ordinal: a compile key and the kernel it names then always hold the same
values. The host interface reads them while planning, so a kernel
constructed while compiling takes the kept values; a device first read
there raises instead of querying under the compile lock.

The SM count is the device's. The CTA-pair count is that of the CUDA context
that is current at the first read, which is the first indexer constructed on
the device. A thread that has no context at that read reads the device's own,
which the query makes current.
"""

import functools

import cuda.bindings.driver as cuda
import torch

from inference.msa_v2.common.device_limits import DEFAULT, device_sm_count, stream_limits


@functools.lru_cache(maxsize=None)
def _device_capacity(device_ordinal: int) -> tuple[int, int]:
    # The default stream belongs to the context that is current, so the pair
    # count read on it is that context's: the device's where the context
    # spans the device (a measured part takes the smaller of the reading and
    # its measured count), the partition's own where it does not. It is read
    # on the stream and not taken from the device's kept record, which
    # repeats a failed probe a limited number of times only. A context that
    # cannot be queried raises there: it may be a partition, and the device's
    # pair count is not assumed for it. An exception is not cached, so every
    # later call queries again.
    limits = stream_limits(device_ordinal, torch.cuda.default_stream(device_ordinal), cluster_sizes=(2,))
    pairs = limits.clusters[2]
    if pairs == 0 and limits.provenance[2] == DEFAULT:
        # Neither an occupancy reading nor a measured entry: there is no pair
        # count to size the grids with.
        raise RuntimeError(f"cannot query the co-resident CTA pairs of CUDA device {device_ordinal}")
    return device_sm_count(device_ordinal), max(pairs, 1)


def device_capacity() -> tuple[int, int]:
    """Return ``(SM count, co-resident CTA pairs)`` kept for the current CUDA context's device.

    A thread that has no context yet reads the device it has selected: the
    one whose own context its first query makes current.
    """

    status, device = cuda.cuCtxGetDevice()
    selected = int(device) if status == cuda.CUresult.CUDA_SUCCESS else torch.cuda.current_device()
    return _device_capacity(selected)


def stream_sm_count(device: torch.device) -> int:
    """One-CTA-per-SM capacity of the current stream.

    The SM count of the stream's partition, read from the driver on every
    call: no probe kernel, no compile lock and nothing kept, so a stream
    destroyed and replaced in another partition is read anew. A plan of
    several row windows still queries once and passes the value on. Raises
    ``RuntimeError`` when the stream cannot be queried: the device's SM count
    is not assumed for a stream that may hold fewer.
    """

    return stream_limits(device).sm_count
