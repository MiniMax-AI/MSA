"""Rank0 stand-in of the single-layer checks of the multi-request TP7 attention kernel (ranks 1..7).

In a layer call it does what rank0's index kernel does for the attention ranks, with the block selection given by the
host (``tp7_batch_attn_stub.cu``): it advances rank0's slot epoch and use-count words, publishes every token's 23
selection records to ranks 1..7 once their ACKs show the slot's previous selection read, writes rank0's residual half
rows with their X-ready arrivals, and runs rank0's OWNER: the seven attention ranks' reduce-scatter records summed in
source order, rank0's 896 rows of the attention result into ``attn_out`` and their all-gather records to every rank.

The extension is built with the module's strict CUDA flags for ``-gencode arch=compute_103a,code=sm_103a`` and cached
like the module's own extensions; within a torch.distributed job local rank 0 builds while the others wait at a barrier.
"""

from __future__ import annotations

import hashlib
import logging
import os
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import torch

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[4]
COMMON_INCLUDE = ROOT / "inference/high_tps/msa_v2/tp8/ia_moe_q8_tp7_batch/csrc/common/include/sm103"
SOURCES = ("tp7_batch_attn_stub_api.cpp", "tp7_batch_attn_stub.cu")
HEADERS = ("tp7_batch_attn_stub.h",)
GENCODE = ("-gencode", "arch=compute_103a,code=sm_103a")
TOKEN_CAPACITY = 512
SEL_REC_PER_TOKEN = 23

logger = logging.getLogger(__name__)
_loaded: dict[str, ModuleType] = {}
_lock = threading.Lock()


def _build_module():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from inference.high_tps.msa_v2 import _build

    return _build


def _digest(build) -> str:
    digest = hashlib.sha256(b"tp7_batch_attn_stub")
    for name in (*SOURCES, *HEADERS, Path(__file__).name):
        digest.update(name.encode())
        digest.update((HERE / name).read_bytes())
    for path in sorted(COMMON_INCLUDE.glob("*")):
        if path.is_file():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    digest.update(Path(build.__file__).read_bytes())
    digest.update(sys.version.encode())
    digest.update(torch.__version__.encode())
    digest.update(str(build.cuda_home()).encode())
    return digest.hexdigest()[:16]


def _build_and_load() -> ModuleType:
    from torch.utils import cpp_extension

    build = _build_module()
    build.require_cuda_version((13, 4), component="TP7 multi-request attention stand-in")
    version = build.cuda_version()
    name = f"tp7_batch_attn_stub_cuda{version[0]}{version[1]}_{_digest(build)}"
    cache_dir = build._cache_root() / name
    cache_dir.mkdir(parents=True, exist_ok=True)
    previous_home = cpp_extension.CUDA_HOME
    previous_arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
    cpp_extension.CUDA_HOME = str(build.cuda_home())
    os.environ["TORCH_CUDA_ARCH_LIST"] = build.torch_cuda_arch("103a", component="high_tps")
    started = time.time()
    try:
        extension = cpp_extension.load(
            name=name,
            sources=[str(HERE / s) for s in SOURCES],
            extra_include_paths=[str(COMMON_INCLUDE), str(HERE)],
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=[*build._CUDA_FLAGS["strict"], *GENCODE],
            extra_ldflags=["-lcudart", f"-Wl,-rpath,{build.cuda_home() / 'lib64'}"],
            build_directory=str(cache_dir),
            verbose=False,
            with_cuda=True,
        )
    finally:
        cpp_extension.CUDA_HOME = previous_home
        if previous_arch_list is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = previous_arch_list
    logger.info("Compiled the TP7 attention rank0 stand-in in %.1fs", time.time() - started)
    return extension


def load_attn_stub() -> ModuleType:
    """Build once per process (local rank 0 first within a torch.distributed job) and return the extension."""

    import torch.distributed as dist

    with _lock:
        if "ext" in _loaded:
            return _loaded["ext"]
        if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
            extension = _build_and_load()
        else:
            local_rank = int(os.environ.get("LOCAL_RANK", dist.get_rank()))
            extension = _build_and_load() if local_rank == 0 else None
            dist.barrier()
            if extension is None:
                extension = _build_and_load()
        _loaded["ext"] = extension
        return extension


class Rank0Stub:
    """The stand-in on rank0 of one layer slot: a device buffer of the selection record words (written by the host
    between calls, read by the kernel, so a captured call publishes whatever selection the buffer holds) and the
    status words."""

    def __init__(self, device: torch.device) -> None:
        self.device = torch.device(device)
        self.ext = load_attn_stub()
        self.sel_words = torch.zeros((TOKEN_CAPACITY, SEL_REC_PER_TOKEN, 3), dtype=torch.int32, device=self.device)
        self.status = torch.zeros(int(self.ext.STATUS_WORDS), dtype=torch.int32, device=self.device)

    def set_selection(self, lists: Sequence[torch.Tensor], pasts: Sequence[int]) -> None:
        """Host write (outside capture) of the selection the next calls publish: ``lists[t]`` token t's blocks."""

        from tests.inference.high_tps.msa_v2.tp7_batch_attn_reference import encode_selection_records

        words = encode_selection_records(lists, pasts)
        self.sel_words.zero_()
        self.sel_words[: words.shape[0]].copy_(words.to(self.device))

    def launch(self, slot: dict, words: torch.Tensor, x: torch.Tensor, residual: torch.Tensor,
               residual_out: torch.Tensor, attn_out: torch.Tensor, work: int | None = None) -> None:
        """One call on the current stream: ``slot`` = the extension's slab_slot of the layer on rank0, ``words`` the
        parity's request table (int32 [132] on this device)."""

        if int(slot["rank"]) != 0:
            raise ValueError("the stand-in runs on rank0")
        self.ext.stub_launch(int(words.data_ptr()), [int(a) for a in slot["ia_main"]], int(slot["moe"][0]),
                             int(slot["control"][0]), self.sel_words, x, residual, residual_out, attn_out,
                             self.status, int(self.ext.WORK_ALL if work is None else work), self.device.index)

    def status_words(self) -> dict[str, int]:
        s = self.status.cpu().tolist()
        e = self.ext
        return {"pub_mismatch": s[int(e.STATUS_PUB_MISMATCH)], "epoch": s[int(e.STATUS_EPOCH)],
                "pub": s[int(e.STATUS_PUB)], "calls": s[int(e.STATUS_CALLS)]}


__all__ = ["GENCODE", "SOURCES", "Rank0Stub", "load_attn_stub"]
