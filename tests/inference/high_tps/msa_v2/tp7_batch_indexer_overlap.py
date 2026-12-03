"""Rank 0's index -> MoE chain of the multi-request TP7 stack on one 8-GPU node (torchrun, one rank per GPU): how far
the MoE kernel of a layer overlaps the index kernel's split call ahead of it under programmatic dependent launch.

The chain on rank 0 is the stack's: the index kernel's split call (index work with lookahead + the layer's owner work,
``INDEX_WORK | OWNER_WORK``, no predecessor) and then the MoE kernel as its programmatic dependent. The index kernel
triggers at entry, so the MoE grid launches at once and its CTAs take the SMs the index CTAs release under the split
call's exit rule (the CTAs outside the k late CTAs leave once the owner work is done and the remaining TOPK work fits
the late CTAs' window). Ranks 1..7 run the MoE layer as the MoE-only gates do (the test predecessor ``moe_feed``, then
the MoE kernel); the attention kernel is not launched (``run()`` is not used).

Arena wiring (rank 0). The MoE-only context gives every rank its MoE arena (CUDA IPC, the MoE kernel's peers) and a
local IA arena that the MoE kernel reads (the all-gather inbox and the X-ready lines). Rank 0's index plans take a
slot whose ``ia_main[0]`` is that IA arena and whose ``moe`` addresses are the context's MoE arenas, so the receive
call advances the epoch and use-count words of exactly the arenas the MoE kernel reads, arrives on the X-ready lines
the MoE kernel waits on and publishes owner 0's all-gather records into the inbox it polls. The slot's ``ia_main[p]``
(p = 1..7: the selection records and the owner-0 all-gather records for the attention ranks) are rank-0 stand-in
arenas that nothing reads; the control page (publication ticket, ACK words, panel barrier) is a rank-0 page.

Rank 0 does not call ``moe_feed`` in the index arms: both of its modes advance the epoch / use count and arrive on
the X-ready lines, which the receive call already does. Before each index call the host writes, on the current
stream, what ranks 1..7 would have delivered by then:
  - the reduce-scatter records of sources 1..7 for rank 0's owner rows (tag = the slot epoch after the receive
    advance, bank = tag & 1): source 1 carries owner 0's slice of the layer's attention rows, sources 2..7 +0, so the
    OWNER sum reproduces the rows bit for bit;
  - the all-gather records of owners 1..7 in the MoE kernel's inbox (the format and tag of ``moe_feed``);
  - the ACK words = the publication - 1.
The owner role's x rows are the MoE layer's residual rows and its residual rows are zero, so attn_residual_out is the
residual input of the MoE-only call bit for bit (inputs carry no -0). Every MoE output on the eight ranks must then
equal the MoE-only call's.

Arms per case (B requests of 8 rows, every past near the context C), interleaved in alternating order:
  pdl     rank 0: index split call -> MoE kernel (programmatic dependent; the stack's chain)
  serial  rank 0: index split call, then the MoE kernel without programmatic launch (no overlap; reference)
  base    rank 0 as ranks 1..7: moe_feed -> MoE kernel (no index kernel)
Gates (every call): no stall (each call bounded by the collective 30 s watchdog of the MoE-only gates); hidden /
output / residual_out / route_ids on every rank bit-equal to the MoE-only baseline call, which is checked against the
golden first; rank 0's attn_residual_out rows and attn_out rows equal the expected rows; every index CTA stamped its
entry and exit; the slot epoch advanced by one. Reported (rank 0, %globaltimer of the index trace and the MoE trace,
us after the first index CTA entry): the index span and phase ends, the exits of the CTAs outside / inside the k late
CTAs and the tail, the MoE CTAs' entry times, the overlap (index end - first MoE entry), the pairing of the i-th
early exit with the i-th MoE entry, the MoE FIN / OWNER ends and the chain's end; rank 1's MoE window beside it.

    torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v2.tp7_batch_indexer_overlap \\
        --out DIR [--cases B8_4K,B64_128K] [--reps 10] [--warmup 2]
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import os
import random
import statistics
import sys
import threading
import time
import traceback
from functools import partial
from pathlib import Path
from types import ModuleType

import torch
import torch.distributed as dist

from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import interface as tp7_batch
from tests.inference.high_tps.msa_v2 import tp7_batch_moe_check as chk
from tests.inference.high_tps.msa_v2 import tp7_batch_moe_reference as ref
from tests.inference.high_tps.msa_v2.tp7_batch_fixtures import Watchdog

logger = logging.getLogger("tp7_batch_indexer_overlap")

# ============================================================================================ extension
ROOT = Path(__file__).resolve().parents[4]
CSRC = ROOT / "inference/high_tps/msa_v2/tp8/ia_moe_q8_tp7_batch/csrc"
TEST_CSRC = Path(__file__).resolve().parent / "tp8/ia_moe_q8_tp7_batch/csrc"  # the test-only units
# The stack's test extension without the attention kernel's unit: the host API (slab, attention / index / MoE plans
# and blobs, kernel instances), the slab views and the MoE-only test entries; the MoE and index kernels of every B; the
# attention kernel's entries of a build without it (api_attn_absent.cpp: this check launches no attention).
HOST_SOURCES = (TEST_CSRC / "common/api/api_test_module.cpp",
                *(CSRC / "common/api" / f for f in ("api_slab.cpp", "api_attn.cpp", "api_indexer.cpp", "api_moe.cpp",
                                                    "api_kernels.cpp")),
                *(TEST_CSRC / "common/api" / f for f in ("api_slab_test.cpp", "api_moe_test.cpp",
                                                         "api_attn_absent.cpp")))
CUDA_SOURCES = (*(CSRC / f for f in ("moe/src/moeb_entry.cu", "idx/src/indexer_batch_entry.cu",
                                     "idx/src/indexer_batch_pack.cu")),
                *(CSRC / "common/src" / f for f in ("segment_info.cu", "moe_pack.cu", "moe_ipc.cu", "ia_pack.cu")),
                TEST_CSRC / "moe/src/moe_feed.cu", TEST_CSRC / "moe/src/moe_hog.cu")
INCLUDE_ROOTS = ("moe", "attn", "idx", "common")  # the stack extension's include order
_loaded: dict[str, ModuleType] = {}
_lock = threading.Lock()


def _build_module():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from inference.high_tps.msa_v2 import _build

    return _build


def _digest(build, arch: str) -> str:
    digest = hashlib.sha256(arch.encode())
    files = [*HOST_SOURCES, *CUDA_SOURCES]
    files += sorted(p for root in INCLUDE_ROOTS for p in (CSRC / root / "include").rglob("*") if p.is_file())
    for path in files:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    digest.update(Path(__file__).read_bytes())
    digest.update(Path(build.__file__).read_bytes())
    digest.update(sys.version.encode())
    digest.update(torch.__version__.encode())
    digest.update(str(build.cuda_home()).encode())
    return digest.hexdigest()[:16]


def _build_and_load(arch: str) -> ModuleType:
    from torch.utils import cpp_extension

    build = _build_module()
    build.require_cuda_version((13, 4), component="TP7 multi-request index overlap")
    version = build.cuda_version()
    name = f"tp7_batch_idx_overlap_{arch}_cuda{version[0]}{version[1]}_{_digest(build, arch)}"
    cache_dir = build._cache_root() / name
    cache_dir.mkdir(parents=True, exist_ok=True)
    previous_home = cpp_extension.CUDA_HOME
    previous_arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST")
    cpp_extension.CUDA_HOME = str(build.cuda_home())
    os.environ["TORCH_CUDA_ARCH_LIST"] = build.torch_cuda_arch(arch, component="high_tps")
    started = time.time()
    try:
        extension = cpp_extension.load(
            name=name,
            sources=[str(path) for path in (*HOST_SOURCES, *CUDA_SOURCES)],
            extra_include_paths=[*(str(CSRC / root / "include" / "sm103") for root in INCLUDE_ROOTS),
                                 str(CSRC / "common/api")],  # the host headers of the test units
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=list(build._CUDA_FLAGS["strict"]),
            extra_ldflags=["-lcuda", "-lcudart", f"-Wl,-rpath,{build.cuda_home() / 'lib64'}"],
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
    logger.warning("compiled the index overlap test extension in %.1f s", time.time() - started)
    return extension


def load_overlap_extension(device) -> ModuleType:
    """Build once per process (the node's first process first within a torch.distributed job) and return it."""

    arch = _build_module().target_arch(device)
    with _lock:
        if arch in _loaded:
            return _loaded[arch]
        if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
            extension = _build_and_load(arch)
        else:
            local_rank = int(os.environ.get("LOCAL_RANK", dist.get_rank()))
            extension = _build_and_load(arch) if local_rank == 0 else None
            dist.barrier()
            if extension is None:
                extension = _build_and_load(arch)
        _loaded[arch] = extension
        return extension


# ============================================================================================ layout
WORLD, GRID, H = chk.WORLD, chk.GRID, chk.H
TOKENS_PER_REQUEST = tp7_batch.TOKENS_PER_REQUEST
NCAP = tp7_batch.TOKEN_CAPACITY
OWNER_ROWS = H // WORLD                 # 896 rows per owner
OWNER_CHUNKS = OWNER_ROWS // 64         # 14 OWNER items per token
RS_RECS = 11                            # reduce-scatter records of a (token, chunk): six rows each
AG_GROUPS = OWNER_ROWS // 32            # 28 all-gather groups of 32 rows per owner
AG_RECS = AG_GROUPS * 6                 # 168 all-gather records per (token, owner)
# IA arena (ia_m3_abi.h, kNCap = 512): offsets the host mocks write; checked against the extension at start.
IA_ARENA_BYTES = 350670848
IA_EPOCH_ATTN = 786432                  # kEpochAttn [kGrid] u32
IA_INBOX1 = 64106496                    # RS records [token][bank 2][src 8][chunk 14][11][16 B]
IA_INBOX2 = 84291584                    # AG records [token][bank 2][owner 8][168][16 B]
IA_INBOX1_TOK = 2 * WORLD * OWNER_CHUNKS * RS_RECS * 16
IA_INBOX2_TOK = 2 * WORLD * AG_RECS * 16
IA_SEL_REC = 336998400
PANEL_BYTES = NCAP * H * 4
CONTROL_BYTES = 4096
PUB_TICKET_WORD = 32 // 4               # control page kPubTicket
ACK_WORD = 3200 // 4                    # control page kAck (+ p for attention rank p)
PAGE_ALIGN = 4096
MEGA_ARGS_BYTES = 1024
MEGA_TRACE_OFFSET = 384                 # MegaArgs::trace (ia_m3_abi.h; test_tp7_batch_abi pins it)
TRACE_SLOTS = 32
# Index kernel trace slots (indexer_batch_body.cuh body::TraceSlot)
IDX_ENTRY, IDX_NORM, IDX_PROJ, IDX_QKFIN, IDX_INDEX, IDX_LATE, IDX_EXIT = range(7)
IDX_TIMED = (IDX_ENTRY, IDX_NORM, IDX_PROJ, IDX_QKFIN, IDX_INDEX, IDX_EXIT)
IDX_NAMES = {IDX_ENTRY: "entry", IDX_NORM: "norm", IDX_PROJ: "proj", IDX_QKFIN: "qkfin", IDX_INDEX: "index",
             IDX_EXIT: "exit"}
# MoE kernel trace stamps (tp7_batch_moe_reference.STAMP_NAMES)
MOE_ENTRY, MOE_FIN, MOE_OWNER, MOE_TAIL = 0, 8, 9, 10
# Index plan of a case
MAX_REQUEST_ROWS = 128                  # rows of the block tables and the raw index-key rings
FORCE_BEGIN, FORCE_END = 1, 9           # the served model's forced index window
MAIN_HEADS, HEAD_DIM, VALUE_DIM, INDEX_DIM, INDEX_HEADS = 16, 256, 192, 128, 16
CONTEXTS = {"4K": 4096, "128K": 131072}
DEFAULT_CASES = ("B8_4K", "B16_4K", "B64_4K", "B8_128K", "B16_128K", "B64_128K")
ARMS = ("pdl", "serial", "base")


ALIGN_AHEAD_NS = 20_000_000  # the common launch instant: 20 ms after the latest rank asks (as the MoE skew check)


def late_ctas_default(b: int, context_sum: int) -> int:
    """k(B, context sum) of the default policy table (indexer_batch_policy.h); reported beside the observed k."""

    col = 0 if b <= 8 else 1 if b <= 16 else 2 if b <= 32 else 3
    row = 0 if context_sum < 1 << 19 else 1 if context_sum < 1 << 21 else 2
    return ((8, 8, 20, 20), (16, 16, 20, 20), (20, 20, 20, 20))[row][col]


def parse_case(text: str) -> tuple[int, int]:
    b, c = text.split("_")
    if not b.startswith("B") or c not in CONTEXTS:
        raise ValueError(f"case {text!r}: B<requests>_<{'|'.join(CONTEXTS)}>")
    return int(b[1:]), CONTEXTS[c]


def _positive_zeros(t: torch.Tensor) -> torch.Tensor:
    """-0 -> +0 in place (the OWNER sum from +0 and the residual add of +0 turn -0 into +0)."""

    return t.masked_fill_(t == 0, 0.0)


def _pack_words(lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """int32 words of BF16 pairs (int16 bit patterns): lo in bits 0..15, hi in bits 16..31."""

    w = (lo.to(torch.int64) & 0xFFFF) | ((hi.to(torch.int64) & 0xFFFF) << 16)
    return torch.where(w >= 1 << 31, w - (1 << 32), w).to(torch.int32)


def rs_records(attn: torch.Tensor, n: int) -> torch.Tensor:
    """[n, 7 sources, 14 chunks, 11, 4] int32: the reduce-scatter records of sources 1..7 for owner 0's rows (record
    r of chunk c: rows 64 c + 6 r .. + 5, two per word; source 1 the attention rows, sources 2..7 +0; word 3 = the
    tag, set per call)."""

    rows = attn[:n, :OWNER_ROWS].contiguous().view(torch.int16).view(n, OWNER_CHUNKS, 64)
    pad = torch.zeros((n, OWNER_CHUNKS, RS_RECS * 6 - 64), dtype=torch.int16, device=attn.device)
    pairs = torch.cat([rows, pad], dim=-1).view(n, OWNER_CHUNKS, RS_RECS, 3, 2)
    rec = torch.zeros((n, WORLD - 1, OWNER_CHUNKS, RS_RECS, 4), dtype=torch.int32, device=attn.device)
    rec[:, 0, :, :, :3] = _pack_words(pairs[..., 0], pairs[..., 1])
    return rec


def ag_records(attn: torch.Tensor, n: int) -> torch.Tensor:
    """[n, 7 owners, 168, 4] int32: the all-gather records of owners 1..7 as moe_feed writes them (record 6 g + p of
    owner o: rows o x 896 + 32 g + 6 p .., the group's 32 rows padded with 4 zero rows; word 3 = the tag)."""

    groups = attn[:n].contiguous().view(torch.int16).view(n, WORLD, AG_GROUPS, 32)
    pad = torch.zeros((n, WORLD, AG_GROUPS, 4), dtype=torch.int16, device=attn.device)
    pairs = torch.cat([groups, pad], dim=-1).view(n, WORLD, AG_GROUPS, 6, 3, 2)
    rec = torch.zeros((n, WORLD, AG_RECS, 4), dtype=torch.int32, device=attn.device)
    rec[..., :3] = _pack_words(pairs[..., 0], pairs[..., 1]).view(n, WORLD, AG_RECS, 3)
    return rec[:, 1:].contiguous()


# ============================================================================================ metrics
def _stats(v: torch.Tensor) -> list[float]:
    """[min, median, max] (us) of a 1-D tensor; [] when empty."""

    if v.numel() == 0:
        return []
    v = v.double()
    return [round(float(v.min()), 2), round(float(v.median()), 2), round(float(v.max()), 2)]


def _dist(v: torch.Tensor) -> list[float]:
    """[min, p10, median, p90, max] (us); [] when empty."""

    if v.numel() == 0:
        return []
    q = torch.quantile(v.double(), torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0], dtype=torch.float64))
    return [round(float(x), 2) for x in q]


def chain_metrics(it: torch.Tensor, mt: torch.Tensor) -> dict:
    """Rank 0's index trace ``it`` and MoE trace ``mt`` ([148, 32] %globaltimer ns of one call) in us after the first
    index CTA entry."""

    it, mt = it.to(torch.int64), mt.to(torch.int64)
    entry, leave = it[:, IDX_ENTRY], it[:, IDX_EXIT]
    out: dict = {"idx_ctas_complete": int(((entry > 0) & (leave > 0)).sum())}
    if out["idx_ctas_complete"] != GRID:
        return out
    t0 = int(entry.min())

    def us(v: torch.Tensor) -> torch.Tensor:
        return (v - t0).double() / 1e3

    late = it[:, IDX_LATE] == 1
    exits = us(leave)
    early_x, late_x = exits[~late].sort().values, exits[late].sort().values
    idx_end = float(exits.max())
    out.update(k=int(late.sum()), idx_span_us=round(idx_end, 2), idx_entry_spread_us=round(float(us(entry).max()), 2),
               early_exit_us=_stats(early_x), late_exit_us=_stats(late_x),
               tail_us=round(float(late_x.max() - early_x.max()), 2) if late_x.numel() and early_x.numel() else 0.0)
    for name, slot in (("norm_done_us", IDX_NORM), ("proj_done_us", IDX_PROJ), ("qkfin_done_us", IDX_QKFIN),
                       ("index_left_us", IDX_INDEX)):
        v = it[:, slot]
        out[name] = _stats(us(v[v > 0]))
    m_entry = mt[:, MOE_ENTRY]
    entries = us(m_entry[m_entry > 0]).sort().values
    out["moe_ctas"] = int(entries.numel())
    if entries.numel() == 0:
        return out
    out["moe_entry_us"] = _stats(entries)
    out["moe_entries_before_first_idx_exit"] = int((entries < float(exits.min())).sum())
    out["moe_entries_before_idx_end"] = int((entries < idx_end).sum())
    out["moe_entries_after_last_early_exit"] = (int((entries > float(early_x.max())).sum()) if early_x.numel()
                                                else int(entries.numel()))
    out["overlap_us"] = round(max(0.0, idx_end - float(entries[0])), 2)
    # the i-th MoE entry against the i-th exit (early exits first, then the late CTAs' exits)
    ne = min(int(early_x.numel()), int(entries.numel()))
    out["pair_early_delta_us"] = _dist(entries[:ne] - early_x[:ne])
    nl = min(int(late_x.numel()), int(entries.numel()) - ne)
    out["pair_late_delta_us"] = _dist(entries[ne:ne + nl] - late_x[:nl])

    def stamp(i: int) -> torch.Tensor:
        v = mt[:, i]
        return us(v[v > 0])

    fin, owner, tail = stamp(MOE_FIN), stamp(MOE_OWNER), stamp(MOE_TAIL)
    ends = torch.cat([owner, tail])
    out["moe_fin_us"] = _stats(fin)
    out["moe_end_us"] = round(float(ends.max()), 2) if ends.numel() else float("nan")
    out["moe_window_us"] = round(out["moe_end_us"] - float(entries[0]), 2)
    out["idx_end_minus_moe_fin_end_us"] = round(idx_end - float(fin.max()), 2) if fin.numel() else float("nan")
    both = (mt[:, MOE_FIN] > 0) & (mt[:, MOE_OWNER] > 0)
    out["moe_owner_phase_us"] = _stats((mt[both, MOE_OWNER] - mt[both, MOE_FIN]).double() / 1e3)
    return out


def aggregate(rows: list[dict]) -> dict:
    """Median over the reps of every scalar and, element-wise, of every list of equal length."""

    out: dict = {"reps": len(rows)}
    if not rows:
        return out
    for key in rows[0]:
        vals = [r.get(key) for r in rows]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            finite = [float(v) for v in vals if not math.isnan(float(v))]
            out[key] = round(statistics.median(finite), 2) if finite else float("nan")
        elif all(isinstance(v, list) and v and len(v) == len(vals[0]) for v in vals):
            out[key] = [round(statistics.median(x), 2) for x in zip(*vals)]
    return out


# ============================================================================================ harness
class OverlapHarness(chk.Harness):
    """The MoE-only harness (collective watchdog, golden check, MoE-only context) on the overlap test extension."""

    def __init__(self, args) -> None:  # noqa: D107 (the parent's construction with this extension)
        self.args = args
        local = int(os.environ["LOCAL_RANK"])
        self.device = torch.device("cuda", local)
        torch.cuda.set_device(self.device)
        dist.init_process_group("nccl", device_id=self.device)
        self.rank = dist.get_rank()
        if dist.get_world_size() != WORLD:
            raise SystemExit(f"the overlap check runs on {WORLD} ranks")
        self.cpu = dist.new_group(backend="gloo")
        torch.set_float32_matmul_precision("highest")
        t0 = time.time()
        self.ext = load_overlap_extension(self.device)
        self.log(f"extension ready in {time.time() - t0:.1f} s")
        self.lay = dict(self.ext.MOE_ARENA)
        self.ctx = self.ext.moe_only_open(self.rank, WORLD, self.device.index)
        self.wd = Watchdog()
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.gate = "overlap"
        self.root = "moe"  # the whole-range MoE root
        self.segment = False
        self.traced = True
        self.side: IndexSide | None = None
        self.index_probe = None
        self.launch_error = ""

    def probe(self, b: int) -> dict:
        out = super().probe(b)
        if self.index_probe is not None:
            out["index"] = self.index_probe()
        if self.launch_error:
            out["launch_error"] = self.launch_error
        return out


def _aligned(nbytes: int, device, keep: list, zero: bool = False) -> int:
    """A page-aligned address of ``nbytes`` bytes on ``device`` (the tensor kept alive in ``keep``)."""

    t = (torch.zeros if zero else torch.empty)(nbytes + PAGE_ALIGN, dtype=torch.uint8, device=device)
    keep.append(t)
    return t.data_ptr() + (-t.data_ptr()) % PAGE_ALIGN


class IndexSide:
    """Rank 0's fixed index-side state on the MoE-only context: the slot of the index plans, the stand-in arenas of
    ranks 1..7, the control page, the PROJ scratch and the views of the IA arena the host mocks write."""

    def __init__(self, hx: OverlapHarness) -> None:
        ext, dev = hx.ext, hx.device
        self.hx, self.ext, self.dev = hx, ext, dev
        lay = hx.lay
        expect = {"IA_ARENA_BYTES": (int(ext.IA_ARENA_BYTES), IA_ARENA_BYTES),
                  "SEL_REC_OFFSET": (int(ext.SEL_REC_OFFSET), IA_SEL_REC),
                  "ia_epoch": (int(lay["ia_epoch"]), IA_EPOCH_ATTN), "ia_bytes": (int(lay["ia_bytes"]), IA_ARENA_BYTES),
                  "GRID": (int(ext.GRID), GRID), "TOKEN_CAPACITY": (int(ext.TOKEN_CAPACITY), NCAP)}
        differ = {k: v for k, v in expect.items() if v[0] != v[1]}
        if differ:
            raise RuntimeError(f"the extension's layout differs from the mock's offsets: {differ}")
        ia = int(hx.ctx["ia_arena"])
        moe = [int(a) for a in hx.ctx["moe_arenas"]]
        if ia % PAGE_ALIGN or any(a % PAGE_ALIGN for a in moe):
            raise RuntimeError("the MoE-only context's arenas are not page aligned")
        self._keep: list[torch.Tensor] = []
        peers = [_aligned(IA_ARENA_BYTES, dev, self._keep) for _ in range(1, WORLD)]
        panel = _aligned(PANEL_BYTES, dev, self._keep)
        control = _aligned(CONTROL_BYTES, dev, self._keep, zero=True)
        self.slot = {"slot": 0, "rank": 0, "ia_main": [ia, *peers], "ia_tail": [peers[0], *peers], "moe": moe,
                     "control": [control] * WORLD, "panel": panel}
        self.ia_view = ext.address_view(ia, IA_ARENA_BYTES, dev.index)
        self.epoch_words = self.ia_view[IA_EPOCH_ATTN:IA_EPOCH_ATTN + 4 * GRID].view(torch.int32)
        self.inbox1 = self.ia_view[IA_INBOX1:IA_INBOX1 + NCAP * IA_INBOX1_TOK].view(torch.int32).view(
            NCAP, 2, WORLD, OWNER_CHUNKS, RS_RECS, 4)
        self.inbox2 = self.ia_view[IA_INBOX2:IA_INBOX2 + NCAP * IA_INBOX2_TOK].view(torch.int32).view(
            NCAP, 2, WORLD, AG_RECS, 4)
        self.ctl = ext.address_view(control, CONTROL_BYTES, dev.index).view(torch.int32)
        self.scratch = torch.empty(int(ext.PROJ_PARTIAL_SCRATCH_BYTES), dtype=torch.uint8, device=dev)
        self.trace = torch.zeros((GRID, TRACE_SLOTS), dtype=torch.int64, device=dev)

    def close(self) -> None:
        self.ia_view = self.epoch_words = self.inbox1 = self.inbox2 = self.ctl = None
        self._keep.clear()


class IndexCase:
    """Rank 0's index plans and inputs of one case (B requests, every past in [C - 520, C - 8]), the launch blob of
    the split call and the per-call mocks."""

    def __init__(self, side: IndexSide, b: int, context: int, attn: torch.Tensor, res: torch.Tensor,
                 seed: int) -> None:
        ext, dev = side.ext, side.dev
        self.side, self.ext, self.dev, self.b, self.n = side, ext, dev, b, TOKENS_PER_REQUEST * b
        self.attn, self.res = attn, res
        n = self.n
        rng = random.Random(seed)
        self.pasts = [context - TOKENS_PER_REQUEST - (0 if i == 0 else rng.randrange(512)) for i in range(b)]
        self.rids = rng.sample(range(MAX_REQUEST_ROWS), b)
        self.context_sum = sum(p + TOKENS_PER_REQUEST for p in self.pasts)
        self.k_default = late_ctas_default(b, self.context_sum)
        g = torch.Generator(device=dev)
        g.manual_seed(seed)
        bf = {"dtype": torch.bfloat16, "device": dev}
        u8 = {"dtype": torch.uint8, "device": dev}

        def randn(shape, scale):
            return (scale * torch.randn(shape, generator=g, device=dev, dtype=torch.float32)).to(torch.bfloat16)

        def e4m3(shape):  # E4M3 codes without NaN
            c = torch.randint(0, 256, shape, generator=g, **u8)
            return torch.where((c & 0x7F) == 0x7F, c - 1, c)

        def ue8m0(shape):
            return 112 + torch.randint(0, 8, shape, generator=g, **u8)

        # request table, block tables, pools and rings
        pages = [-(-(p + TOKENS_PER_REQUEST) // tp7_batch.PAGE_TOKENS) for p in self.pasts]
        pool_pages = sum(pages)
        pitch = tp7_batch.table_pitch(context)
        perm = torch.randperm(pool_pages, generator=torch.Generator().manual_seed(seed)).tolist()
        tables = torch.full((MAX_REQUEST_ROWS, pitch), -1, dtype=torch.int32)
        at = 0
        for rid, count in zip(self.rids, pages):
            tables[rid, :count] = torch.tensor(perm[at:at + count], dtype=torch.int32)
            at += count
        self.tables = tables.to(dev)
        self.requests = tp7_batch.BatchRequests.pack(list(zip(self.rids, self.pasts))).to(dev)
        self.positions = torch.tensor([p + j for p in self.pasts for j in range(TOKENS_PER_REQUEST)],
                                      dtype=torch.int64, device=dev)
        self.pool_ki = torch.randint(0, 256, (tp7_batch.PAGE_BLOCKS * pool_pages, 4, INDEX_DIM // 2), generator=g, **u8)
        self.pool_ki_scales = 0x30 + torch.randint(0, 16, (tp7_batch.PAGE_BLOCKS * pool_pages, 4, INDEX_DIM // 16),
                                                   generator=g, **u8)
        self.idx_tail = randn((MAX_REQUEST_ROWS, 32, INDEX_DIM), 0.5)
        angle = 6.283185307179586 * torch.rand((context + 2 * TOKENS_PER_REQUEST, 32), generator=g, device=dev)
        self.rope = torch.cat([angle.cos(), angle.sin()], dim=1).contiguous()
        # weights: rank 0's attention plan only keeps the gammas (no attention heads on rank 0; its projection
        # tensors are checked, not read); the index plan packs its own projection pages
        gamma = randn((H,), 0.1)
        q_gamma, k_gamma, compress = randn((INDEX_DIM,), 0.1), randn((INDEX_DIM,), 0.1), randn((INDEX_DIM,), 0.1)
        main = {"input_gamma": gamma, "q_gamma": randn((HEAD_DIM,), 0.1), "k_gamma": randn((HEAD_DIM,), 0.1),
                "wq": torch.zeros((MAIN_HEADS * HEAD_DIM, H), **u8),
                "wq_scales": torch.zeros((MAIN_HEADS * HEAD_DIM, H // 32), **u8),
                "wk": torch.zeros((HEAD_DIM, H), **u8), "wk_scales": torch.zeros((HEAD_DIM, H // 32), **u8),
                "wo": torch.zeros((H, MAIN_HEADS * VALUE_DIM), **u8),
                "wo_scales": torch.zeros((H, MAIN_HEADS * VALUE_DIM // 32), **u8),
                "idx_q_gamma": q_gamma, "idx_k_gamma": k_gamma, "idx_compress_query": compress}
        index_w = {"input_gamma": gamma, "wq": e4m3((INDEX_HEADS * INDEX_DIM, H)),
                   "wq_scales": ue8m0((INDEX_HEADS * INDEX_DIM, H // 32)), "wk": e4m3((INDEX_DIM, H)),
                   "wk_scales": ue8m0((INDEX_DIM, H // 32)), "q_gamma": q_gamma, "k_gamma": k_gamma,
                   "compress_query": compress}
        # rows: the carrier rows of the lookahead index; the owner role's x = the MoE layer's residual rows and
        # residual = 0 (attn_residual_out = the MoE-only call's residual input); its outputs on rank 0
        self.x_idx = randn((n, H), 1.5)
        self.zero_rows = torch.zeros((n, H), **bf)
        self.attn0 = torch.empty((n, H), **bf)
        self.rout0 = torch.empty((n, H), **bf)
        self.attn_state = self.index_state = None
        self.attn_state = ext.plan_attn(side.slot, 0, WORLD, dev.index, context, 1, 0, main, None)
        self.index_state = ext.plan_indexer(side.slot, dev.index, MAX_REQUEST_ROWS, context,
                                            tp7_batch.index_key_capacity_for(self.pasts), index_w, 1, side.scratch)
        main_blob, _ = ext.attn_args(self.attn_state, self.requests, self.tables, res, self.zero_rows,
                                     self.positions, self.rope, torch.empty(0, **u8), self.pool_ki,
                                     self.pool_ki_scales, self.idx_tail, FORCE_BEGIN, FORCE_END, self.attn0,
                                     self.rout0, self.x_idx)
        if len(main_blob) != MEGA_ARGS_BYTES:
            raise RuntimeError(f"MegaArgs blob of {len(main_blob)} bytes, expected {MEGA_ARGS_BYTES}")
        index_blob = bytearray(main_blob)
        index_blob[MEGA_TRACE_OFFSET:MEGA_TRACE_OFFSET + 8] = side.trace.data_ptr().to_bytes(8, "little")
        self.blob = ext.indexer_args(self.index_state, bytes(index_blob), main_blob,
                                     int(ext.INDEX_WORK) | int(ext.OWNER_WORK), None, False)
        if len(self.blob) != int(ext.INDEXER_LAUNCH_BYTES):
            raise RuntimeError(f"index launch blob of {len(self.blob)} bytes, expected {ext.INDEXER_LAUNCH_BYTES}")
        self.rs = rs_records(attn, n)
        self.ag = ag_records(attn, n)
        words = side.epoch_words
        if not bool((words == words[0]).all()):
            raise RuntimeError("the IA arena's per-CTA epoch words differ before the case")
        self.tag = 0
        self.raw: dict[str, list] = {"pdl": [], "serial": [], "base": []}
        torch.cuda.synchronize(dev)

    def moe_args(self, hx: OverlapHarness, state: dict, out: dict) -> bytes:
        """The MoE blob of the index arms: this case's request table, attn_out / residual rows of the owner role."""

        return hx.ext.moe_args(state, self.requests, self.attn0, self.rout0, out["hidden_states"], out["residual_out"],
                               out["output"], out["route_ids"])

    def prepare(self) -> None:
        """The per-call mocks of ranks 1..7 (records tagged with the slot epoch the receive advance yields, ACKs =
        publication - 1), sentinels and a cleared trace; stream-ordered ahead of the index launch."""

        side, n = self.side, self.n
        self.tag = int(side.epoch_words[0]) + 1
        bank = self.tag & 1
        ticket = int(side.ctl[PUB_TICKET_WORD])
        self.rs[..., 3] = self.tag
        side.inbox1[:n, bank, 1:] = self.rs
        self.ag[..., 3] = self.tag
        side.inbox2[:n, bank, 1:] = self.ag
        side.ctl[ACK_WORD + 1:ACK_WORD + WORLD] = ticket // GRID
        side.trace.zero_()
        for t in (self.attn0, self.rout0):
            t.view(torch.int16).fill_(chk.SENTINEL_BF16)

    def launch(self) -> None:
        self.ext.launch_indexer_args(self.blob, self.dev.index)

    def check_after(self) -> ref.Report:
        """Rank 0's functional checks of an index call (after the collective completion check)."""

        rep = ref.Report()
        words = self.side.epoch_words
        if not bool((words == self.tag).all()):
            rep.fail(f"slot epoch words {sorted(set(words.tolist()))[:4]} after the call, expected {self.tag}")
        if not ref.bit_equal(self.rout0, self.res[:self.n]):
            rep.fail("attn_residual_out differs from the MoE layer's residual rows")
        if not ref.bit_equal(self.attn0, self.attn[:self.n]):
            d = ref.bit_diff(self.attn0, self.attn[:self.n])
            cols = d.any(0).nonzero().flatten()
            rep.fail(f"attn_out differs on {int(d.sum())} elements (columns {cols[:4].tolist()}..)")
        t = self.side.trace
        missing = int(((t[:, IDX_ENTRY] == 0) | (t[:, IDX_EXIT] == 0)).sum())
        if missing:
            rep.fail(f"{missing} index CTAs without an entry or exit stamp")
        return rep

    def probe(self) -> dict:
        """Index trace stamps of a stalled call (copied on a side stream) and the slot epoch."""

        side = torch.cuda.Stream(device=self.dev)
        host = torch.empty((GRID, TRACE_SLOTS), dtype=torch.int64, pin_memory=True)
        with torch.cuda.stream(side):
            host.copy_(self.side.trace, non_blocking=True)
        side.synchronize()
        groups: dict = {}
        for c in range(GRID):
            stamps = tuple(i for i in IDX_TIMED if int(host[c, i]) != 0)
            groups.setdefault(stamps, []).append(c)
        epoch = self.ext.ia_arena_probe(self.side.hx.ctx, IA_EPOCH_ATTN, 4).view(torch.int32)
        return {"stamps": {",".join(IDX_NAMES[i] for i in k) or "none": v[:8] + [len(v)] for k, v in groups.items()},
                "late_ctas": int((host[:, IDX_LATE] == 1).sum()), "slot_epoch": int(epoch[0]),
                "expected_epoch": self.tag}

    def close(self) -> None:
        if self.index_state is not None:
            self.ext.close_indexer(self.index_state)
        if self.attn_state is not None:
            self.ext.close_attn(self.attn_state)


class OverlapLayer:
    """One planned NVFP4 bias0 MoE layer of N tokens (inputs without -0), its baseline and call buffers."""

    def __init__(self, hx: OverlapHarness, n: int) -> None:
        self.hx, self.n = hx, n
        self.w, inputs, _ = chk.case_layer("nvfp4", "bias0", n, hx.rank, hx.device)
        self.inp = tuple(_positive_zeros(t) for t in inputs[0])
        self.state = hx.plan("nvfp4", self.w)
        self.attn, self.res = hx.rows_of(self.inp, n)
        self.base, self.out = hx.buffers(n), hx.buffers(n)
        self.mb_base = hx.args_of(self.state, self.attn, self.res, self.base)
        self.mb_feed = hx.args_of(self.state, self.attn, self.res, self.out)
        self.mb_index: bytes | None = None

    def same_as_base(self, out: dict, why: str) -> ref.Report:
        rep = ref.Report()
        for key in chk.OUTPUT_KEYS:
            if not ref.bit_equal(out[key], self.base[key]):
                d = ref.bit_diff(out[key], self.base[key])
                rep.fail(f"{why}: {key} differs from the MoE-only baseline on {int(d.sum())} elements")
        return rep

    def close(self) -> None:
        self.hx.ext.close_moe(self.state)


def one_call(hx: OverlapHarness, layer: OverlapLayer, case: IndexCase | None, arm: str,
             label: str) -> tuple[ref.Report, dict | None]:
    """One traced call of ``arm`` on every rank: the mocks and buffers first, a host barrier (the eight ranks launch
    together), the launches, the collective completion check, then the checks and (rank 0) the trace metrics."""

    rep = ref.Report()
    index_arm = hx.rank == 0 and arm != "base"
    hx.fill_sentinel(layer.out)
    hx.ext.moe_trace_dump(hx.ctx)
    error = None
    if index_arm:
        try:
            case.prepare()
        except Exception as exc:  # noqa: BLE001 (agreed below)
            error = f"{type(exc).__name__}: {exc}"
    torch.cuda.synchronize(hx.device)
    if not hx.agree(error is None):
        raise RuntimeError(f"{label}: call preparation failed ({error or 'on another rank'})")
    # aligned launch: every rank spins to one CLOCK_REALTIME instant (the node's ranks share the clock), so that no
    # rank's kernel waits for a peer launched later
    target = torch.tensor([time.time_ns() + ALIGN_AHEAD_NS], dtype=torch.int64)
    dist.all_reduce(target, op=dist.ReduceOp.MAX, group=hx.cpu)
    while time.time_ns() < int(target):
        pass
    t_host = time.time_ns()
    if index_arm:
        hx.index_probe = case.probe
        try:
            case.launch()
            hx.ext.moe_launch_ex(layer.mb_index, False, arm == "pdl", hx.device.index, None, hx.ctx["trace"], 0)
        except Exception as exc:  # noqa: BLE001 (the collective check reports the stall)
            hx.launch_error = f"{label}: {type(exc).__name__}: {exc}"
            print(f"LAUNCH rank 0 {hx.launch_error}", flush=True)
    else:
        hx.issue(layer.mb_feed, layer.attn, layer.n, False, trace=True)
    hx.bounded(label, layer.n // TOKENS_PER_REQUEST)
    hx.index_probe = None
    mt = hx.ext.moe_trace_dump(hx.ctx).cpu()
    rep.merge(layer.same_as_base(layer.out, arm))
    summ = chk.trace_summary(mt)
    summ["t_host_ns"] = t_host
    rows = hx.gather_cpu(summ)
    if hx.rank != 0:
        return rep, None
    metrics: dict = {}
    if index_arm:
        rep.merge(case.check_after(), f"{arm} ")
        it = hx.side.trace.cpu()
        metrics = chain_metrics(it, mt)
        case.raw[arm].append({"index": it, "moe": mt})
    else:
        case.raw["base"].append({"moe": mt})
    for r in (0, 1):
        for key in ("window_us", "owner_start_us", "fin_end_us"):
            metrics[f"rank{r}_moe_{key}"] = rows[r].get(key, float("nan"))
    metrics["entry_offset_rank0_rank1_us"] = round((rows[0]["entry_ns"] - rows[1]["entry_ns"]) / 1e3, 2)
    launches = [r["t_host_ns"] for r in rows]
    metrics["launch_skew_us"] = round((max(launches) - min(launches)) / 1e3, 2)
    fins = [rows[r].get("fin_end_us", float("nan")) for r in range(len(rows))]
    metrics["fin_end_max_all_ranks_us"] = max(fins)
    if "moe_fin_us" in metrics:
        metrics["fin_end_us"] = metrics["moe_fin_us"][-1]  # rank 0, after the first index CTA entry
    return rep, metrics


def overlap_case(hx: OverlapHarness, b: int, context: int, name: str, seed: int) -> ref.Report:
    """One case: the MoE layer and its golden-checked baseline, rank 0's index plan, then warmup + reps of the three
    arms interleaved (alternating order); rank 0 keeps the per-rep metrics and raw traces."""

    rep = ref.Report()
    n = TOKENS_PER_REQUEST * b
    layer = OverlapLayer(hx, n)
    case = None
    try:
        error = None
        if hx.rank == 0:
            try:
                case = IndexCase(hx.side, b, context, layer.attn, layer.res, seed)
                layer.mb_index = case.moe_args(hx, layer.state, layer.out)
            except Exception as exc:  # noqa: BLE001 (agreed below)
                error = f"{type(exc).__name__}: {exc}"
                logger.error("rank 0 index plan %s: %s", name, traceback.format_exc())
        if not hx.agree(error is None):
            raise RuntimeError(f"rank 0 index plan: {error or 'failed on another rank'}")
        hx.fill_sentinel(layer.base)
        hx.issue(layer.mb_base, layer.attn, n, False)
        hx.bounded(f"{name} baseline", b)
        if hx.args.golden != "none":
            rep.merge(hx.check_call("base", "nvfp4", layer.w, layer.inp, layer.base, n, n, False, None, None))
        per_arm: dict[str, list[dict]] = {arm: [] for arm in ARMS}
        for it in range(hx.args.warmup + hx.args.reps):
            for arm in (ARMS if it % 2 == 0 else ARMS[::-1]):
                r, m = one_call(hx, layer, case, arm, f"{name} {arm} {it}")
                rep.merge(r, f"{arm} {it}: ")
                if it >= hx.args.warmup and m is not None:
                    per_arm[arm].append(m)
        if hx.rank == 0:
            summary = {arm: aggregate(rows) for arm, rows in per_arm.items()}
            pdl, serial = summary["pdl"], summary["serial"]
            summary["saving_us"] = round(serial.get("moe_end_us", float("nan")) - pdl.get("moe_end_us", float("nan")),
                                         2)
            summary["saving_fin_us"] = round(serial.get("fin_end_us", float("nan")) - pdl.get("fin_end_us", float("nan")),
                                             2)
            rep.stats.update(case={"B": b, "context": context, "pasts": case.pasts, "context_sum": case.context_sum,
                                   "k_default_policy": case.k_default}, summary=summary, per_rep=per_arm)
            torch.save(case.raw, hx.out / f"traces_{name}.pt")
            print(summary_line(name, case, summary), flush=True)
    finally:
        if case is not None:
            case.close()
        layer.close()
    return rep


def summary_line(name: str, case: IndexCase, s: dict) -> str:
    p, q, base = s["pdl"], s["serial"], s["base"]

    def f(d: dict, key: str) -> str:
        v = d.get(key)
        if isinstance(v, list):
            return "/".join(f"{x:g}" for x in v) or "-"
        return "-" if v is None else f"{v:g}"

    return (f"OVERLAP {name} k={f(p, 'k')} (policy table {case.k_default}) | pdl: idx_span {f(p, 'idx_span_us')} "
            f"early_exit {f(p, 'early_exit_us')} late_exit {f(p, 'late_exit_us')} tail {f(p, 'tail_us')} "
            f"moe_entry {f(p, 'moe_entry_us')} overlap {f(p, 'overlap_us')} "
            f"pair_delta(min/p10/med/p90/max) {f(p, 'pair_early_delta_us')} late {f(p, 'pair_late_delta_us')} "
            f"idx_end-fin_end {f(p, 'idx_end_minus_moe_fin_end_us')} chain_end {f(p, 'moe_end_us')} "
            f"moe_window r0 {f(p, 'moe_window_us')} r1 {f(p, 'rank1_moe_window_us')} | serial: idx_span "
            f"{f(q, 'idx_span_us')} chain_end {f(q, 'moe_end_us')} | saving {s['saving_us']:g} | base: moe_window r0 "
            f"{f(base, 'rank0_moe_window_us')} r1 {f(base, 'rank1_moe_window_us')} (us)\n"
            f"FINEND {name} (rank 0, after the first index CTA entry; aligned launch) fin_end pdl {f(p, 'fin_end_us')} "
            f"serial {f(q, 'fin_end_us')} saving_fin {s['saving_fin_us']:g} | chain_end pdl {f(p, 'moe_end_us')} "
            f"serial {f(q, 'moe_end_us')} saving {s['saving_us']:g} | moe_window r0 pdl {f(p, 'rank0_moe_window_us')} "
            f"serial {f(q, 'rank0_moe_window_us')} base {f(base, 'rank0_moe_window_us')} r1 base "
            f"{f(base, 'rank1_moe_window_us')} | launch_skew pdl {f(p, 'launch_skew_us')} serial "
            f"{f(q, 'launch_skew_us')} base {f(base, 'launch_skew_us')} (us)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", default=",".join(DEFAULT_CASES),
                    help=f"comma list of B<requests>_<context> ({'|'.join(CONTEXTS)}); "
                    f"default {','.join(DEFAULT_CASES)}")
    ap.add_argument("--reps", type=int, default=10, help="measured calls per arm and case")
    ap.add_argument("--warmup", type=int, default=2, help="unmeasured calls per arm and case")
    ap.add_argument("--golden", choices=("staged", "none"), default="staged",
                    help="golden of the baseline call (the MoE-only gates' staged check); none: skip it")
    ap.add_argument("--seed", type=int, default=3307)
    args = ap.parse_args()
    args.detail = False
    cases = [(c, *parse_case(c)) for c in args.cases.split(",") if c]
    for name, b, _ in cases:
        if not 1 <= b <= tp7_batch.MAX_REQUESTS:
            raise SystemExit(f"case {name}: B must lie in 1 .. {tp7_batch.MAX_REQUESTS}")
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    hx = OverlapHarness(args)
    init = hx.ext.kernels_init(hx.device.index)
    if not hx.agree(not init):
        hx.log(f"RESULT overlap FAIL kernels_init: {init or 'failed on another rank'}")
        return 1
    error = None
    if hx.rank == 0:
        try:
            hx.side = IndexSide(hx)
        except Exception as exc:  # noqa: BLE001 (agreed below)
            error = f"{type(exc).__name__}: {exc}"
    if not hx.agree(error is None):
        hx.log(f"RESULT overlap FAIL rank 0 index side: {error}")
        return 1
    results = {"gate": "overlap", "cases": {}, "params": {
        "reps": args.reps, "warmup": args.warmup, "golden": args.golden, "seed": args.seed,
        "device": torch.cuda.get_device_name(hx.device),
        "late_ctas_default": {name: late_ctas_default(b, b * c) for name, b, c in cases}}}
    t0 = time.time()
    for i, (name, b, context) in enumerate(cases):
        if not hx.run_case(results, name, partial(overlap_case, hx, b, context, name, args.seed + 101 * i)):
            results["aborted"] = name
            break
        torch.cuda.empty_cache()
    ok = hx.finish(results, f"{time.time() - t0:.0f} s; traces in {hx.out}")
    if hx.side is not None:
        hx.side.close()
    hx.ext.moe_only_close(hx.ctx)
    dist.destroy_process_group()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
