"""Locality domains of the mega MoE: routed weights placed by expert on the device's two domains.

A device of two locality domains (B300: two dies, each with its own HBM and L2 slice) splits its SMs
and memory between them; ordinary allocations interleave both. The locality-domain kernel of the
mega MoE (b17_64_ld, 17 to 64 requests) schedules each CTA's routed work by its SM's domain and
streams the weights of that domain's experts, so with experts 0..63 placed on domain 0 and experts
64..127 on domain 1 most weight reads stay on the reading die. Placement and the SM table need a driver with the
locality-domain API (CUDA 13.4 or newer user-mode driver) and a toolkit whose headers declare it; the
helper extension (csrc/mega_moe/locality) is built on first use like the kernels (ALLOW_JIT).
"""

import dataclasses
import logging
import threading
from pathlib import Path

import torch

from inference.high_tps.msa_v1.common import moe_runtime

_LOG = logging.getLogger(__name__)
_TREE = Path(__file__).resolve().parents[1] / "csrc" / "mega_moe" / "locality"
_SOURCES = ("locality_api.cu",)
# Routed weight and scale tensors, expert-major: placed by expert on the two domains.
ROUTED_TENSORS = ("routed_fc1_weight", "routed_fc1_weight_sf", "routed_fc2_weight", "routed_fc2_weight_sf")
_lock = threading.Lock()
_tables = {}  # device index -> host int8[256] SM table


def _extension():
    return moe_runtime.load_extension(_TREE, "mega_moe", "locality", _SOURCES, "mega MoE locality")


def _index(device):
    if device is None:
        return torch.cuda.current_device()
    return torch.device(device).index if not isinstance(device, int) else device


def locality_domains_supported(device=None):
    """Whether `device` (default: the current one) reports two locality domains to this process.

    False, with the reason logged, when the driver, the toolkit or the extension build does not
    provide the locality-domain API.
    """
    try:
        return _extension().domain_count(_index(device)) == 2
    except Exception as exception:  # noqa: BLE001 - any failure means no locality-domain support
        _LOG.warning("locality domains unavailable: %s", exception)
        return False


@torch.no_grad()
def place_routed_weights(weights):
    """A copy of `weights` whose routed tensors hold experts 0..63 on domain 0 and 64..127 on domain 1.

    Every tensor keeps its shape, strides and contents in one virtual address range; the other
    tensors are shared with `weights`. Raises when the device does not support locality domains.
    """
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("weight placement is not allowed during capture")
    device = weights.validate()
    if not locality_domains_supported(device):
        raise RuntimeError(f"{device} does not support locality domains")
    extension = _extension()
    placed = {}
    for name in ROUTED_TENSORS:
        tensor = getattr(weights, name)
        split = (tensor.shape[0] // 2) * tensor.stride(0) * tensor.element_size()
        placed[name] = extension.place_split(tensor, split)
    torch.cuda.synchronize(device)
    return dataclasses.replace(weights, **placed)


def routed_weights_placed(weights):
    """Whether every routed tensor of `weights` starts on domain 0 and ends on domain 1."""
    try:
        extension = _extension()
    except Exception:  # noqa: BLE001 - without the extension no placement can be observed
        return False
    for name in ROUTED_TENSORS:
        tensor = getattr(weights, name)
        if (
            extension.pointer_domain(tensor, 0) != 0
            or extension.pointer_domain(tensor, tensor.nbytes - 1) != 1
        ):
            return False
    return True


def sm_locality_table(device=None):
    """A new int8[256] CUDA tensor on `device`, owned by the caller: the locality domain of each SM id (-1: an SM of
    no domain). The probe runs once per device; only its host copy is cached."""
    index = _index(device)
    with _lock:
        if index not in _tables:
            _tables[index] = _extension().sm_domain_table(index).cpu()
        host = _tables[index]
    return host.to(torch.device("cuda", index))
