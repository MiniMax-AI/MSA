"""ABI checks of the multi-request TP7 module's frozen headers (CPU only).

The counter-line registry, the slot layout and the selection / ACK / publication and use-count
protocols of ``inference/high_tps/msa_v2/tp8/ia_moe_q8_tp7_batch/csrc/common/include/sm103``, checked
against independent Python models, and every frozen header compiled on its own. The pinned
constants are read from the headers' static assertions, so a header change that moves them fails
here until the model agrees. Request-table packing and page addressing: test_tp7_batch_layout.py.
"""

from __future__ import annotations

import ctypes
import logging
import os
import random
import re
import shutil
import subprocess
import time
from pathlib import Path

import pytest

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[4]
INCLUDE = ROOT / "inference/high_tps/msa_v2/tp8/ia_moe_q8_tp7_batch/csrc/common/include/sm103"
HEADERS = (
    "batch_layout.h",
    "request_table.h",
    "ia_m3_abi.h",
    "moe_m3_abi.h",
    "slot_layout.h",
    "moe_packet_input.cuh",
)

TOKENS_PER_REQUEST = 8
MAX_B = 64
NCAP = TOKENS_PER_REQUEST * MAX_B
GRID = 148
TOPK = 128
HIDDEN = 7168


def _text(name: str) -> str:
    return (INCLUDE / name).read_text()


def _pin(name: str, symbol: str) -> int:
    """The literal a header's static assertion pins ``symbol`` to."""
    values = {int(v) for v in re.findall(rf"\b{symbol}\s*==\s*(\d+)\b", _text(name))}
    assert len(values) == 1, (name, symbol, values)
    return values.pop()


def _enum(name: str, symbol: str) -> int:
    match = re.search(rf"\b{symbol}\s*=\s*(\d+)\b", _text(name))
    assert match, (name, symbol)
    return int(match.group(1))


class RequestTableTp7(ctypes.Structure):
    _fields_ = [
        ("n_tokens", ctypes.c_int32),
        ("n_requests", ctypes.c_int32),
        ("reserved", ctypes.c_int32 * 2),
        ("past", ctypes.c_int32 * MAX_B),
        ("req_id", ctypes.c_int32 * MAX_B),
    ]


class IndexerBatchArgs(ctypes.Structure):
    _fields_ = [
        ("requests", ctypes.c_void_p),
        ("block_tables", ctypes.c_void_p),
        ("pool_ki", ctypes.c_void_p),
        ("pool_ki_scales", ctypes.c_void_p),
        ("index_key_capacity", ctypes.c_int64),
        ("table_pitch", ctypes.c_int32),
        ("max_requests", ctypes.c_int32),
        ("max_context", ctypes.c_int32),
        ("sum_stride", ctypes.c_int32),
        ("proj_partial_scratch", ctypes.c_void_p),  # ABI revision 2
        ("proj_partial_bytes", ctypes.c_uint64),
    ]


def test_argument_blocks():
    from tests.inference.high_tps.msa_v2.tp7_batch_indexer_overlap import MEGA_TRACE_OFFSET

    assert ctypes.sizeof(RequestTableTp7) == _pin("request_table.h", r"sizeof\(RequestTableTp7\)")
    assert RequestTableTp7.past.offset == 4 * _enum("request_table.h", "kWordPast")
    assert ctypes.sizeof(IndexerBatchArgs) == _pin("ia_m3_abi.h", r"sizeof\(IndexerBatchArgs\)")
    assert IndexerBatchArgs.index_key_capacity.offset == 32
    assert IndexerBatchArgs.proj_partial_scratch.offset == _pin("ia_m3_abi.h",
                                                                r"offsetof\(IndexerBatchArgs, proj_partial_scratch\)")
    assert _pin("ia_m3_abi.h", r"kProjPartialScratchBytes") == 8 * 512 * 2176 * 4
    assert _pin("ia_m3_abi.h", r"sizeof\(MegaArgs\)") == 1024  # ABI revision 2
    assert _pin("ia_m3_abi.h", r"offsetof\(MegaArgs, k_tmap\)") == 512
    assert _pin("ia_m3_abi.h", r"offsetof\(MegaArgs, trace\)") == MEGA_TRACE_OFFSET == 384
    assert _pin("ia_m3_abi.h", r"offsetof\(MegaArgs, active_heads\)") == 396
    assert _pin("ia_m3_abi.h", r"offsetof\(MegaArgs, k_tmap_valid\)") == 400
    assert _pin("ia_m3_abi.h", r"sizeof\(TensorMapBytes\)") == 128
    text = _text("ia_m3_abi.h")
    for field in ("requests", "block_tables", "table_pitch", "qk_unit_pages", "wo_unit_pages", "trace",
                  "k_tmap_valid", r"k_tmap_pad\[24\]", "k_pool_rows", r"k_tmap\[kKTmapCount\]"):
        assert re.search(rf"\b{field};", text), field
    assert re.search(r"kKTmapBoxBytes\[kKTmapCount\] = \{64, 128, 256, 0\};", text)


# ---- counter lines ------------------------------------------------------------------------------
IA_LINES = {
    "kCntItemTicket": (39, 1),
    "kCntProjUnit": (54, 4),
    "kCntOImage": (58, 1),
    "kCntOprojPair": (59, 1),
    "kCntReserved": (60, 4),
    "kCntXqAttnReady": (64, 4),
    "kCntPvIn": (68, NCAP // 32),
}


def test_ia_counter_registry():
    used = set()
    for symbol, (first, count) in IA_LINES.items():
        assert _enum("ia_m3_abi.h", symbol) == first, symbol
        lines = set(range(first, first + count))
        assert not lines & used and max(lines) < _enum("ia_m3_abi.h", "kCntCount") == 96
        used |= lines


def test_slot_layout():
    ia = _pin("ia_m3_abi.h", "kArenaBytes")
    moe = _pin("moe_m3_abi.h", "kArenaBytes")
    panel = NCAP * HIDDEN * 4
    assert panel == _pin("slot_layout.h", "kPanelBytes")
    assert _pin("slot_layout.h", "kMoe") == 2 * ia
    assert _pin("slot_layout.h", "kPanel") == 2 * ia + moe
    assert _pin("slot_layout.h", "kSlotBytes") == 2 * ia + moe + panel + 4096
    assert all(x % 4096 == 0 for x in (ia, moe, panel))
    # header: 64 counter sets of 96 lines, then the epoch words and the 64 use-count arrays
    assert _pin("ia_m3_abi.h", "kCounterSetBytes") == 96 * 128
    assert _pin("ia_m3_abi.h", "kHeaderBytes") >= 64 * 96 * 128 + 1024 + 64 * 1024
    assert _enum("slot_layout.h", "kAck") + 8 * 4 <= 4096 and _enum("slot_layout.h", "kPubTicket") == 32


# ---- protocols ----------------------------------------------------------------------------------
MASK = 0xFFFFFFFF


def reached(value: int, target: int) -> bool:
    return ((value - target) & MASK) < 0x80000000


def test_use_count_targets_follow_the_request_count_sequence():
    """X-ready: 2 N per call on the set of B, target 2 N x use count of B (never the epoch)."""
    start = MASK - 100  # the counters wrap within the sequence
    counters = {b: start for b in range(1, MAX_B + 1)}
    use = {b: 0 for b in range(1, MAX_B + 1)}
    epoch_target_missed = False
    for epoch, b in enumerate([2, 2, 2, 2, 2, 3, 2, 3, 64, 2, 9, 9, 64], start=1):
        n = TOKENS_PER_REQUEST * b
        use[b] += 1
        target = (start + 2 * n * use[b]) & MASK
        assert not reached(counters[b], target)
        counters[b] = (counters[b] + 2 * n) & MASK
        assert reached(counters[b], target)
        epoch_target_missed |= not reached(counters[b], (start + 2 * n * epoch) & MASK)
    assert epoch_target_missed  # an epoch-valued multiplier misses the target once B changes


def test_publication_and_ack_agree_with_the_attention_epoch():
    """pub = old / 148 + 1 per compute call equals the attention ranks' slot epoch."""
    layers, pool, steps = 68, 4, 5
    ticket, epoch, ack = [0] * pool, [0] * pool, [0] * pool
    for _ in range(steps):
        for layer in range(layers):
            s = layer % pool
            pubs = {(ticket[s] + cta) // GRID + 1 for cta in range(GRID)}
            ticket[s] += GRID
            assert len(pubs) == 1
            pub = pubs.pop()
            assert ack[s] == pub - 1  # the previous use of the slot was read
            epoch[s] += 1
            assert pub == epoch[s]
            arrivals = [GRID * (epoch[s] - 1) + i for i in range(GRID)]
            assert sum(old == GRID * epoch[s] - 1 for old in arrivals) == 1
            ack[s] = epoch[s]


def selection_records(ids: list[int], blocks: int) -> list[tuple[int, int, int]]:
    keys = sorted((i % 8, i // 8) for i in ids)
    counts = [sum(1 for o, _ in keys if o == owner) for owner in range(8)]
    w0 = sum(c << (8 * i) for i, c in enumerate(counts[:4]))
    w1 = sum(c << (8 * i) for i, c in enumerate(counts[4:]))
    entries = [slot for _, slot in keys] + [0] * (22 * 6 - len(keys))
    records = [(w0, w1, len(ids) | (blocks << 8))]
    for r in range(22):
        e = entries[6 * r : 6 * r + 6]
        records.append(tuple(e[2 * w] | (e[2 * w + 1] << 16) for w in range(3)))
    return records


def decode_selection(records: list[tuple[int, int, int]]) -> tuple[list[int], int, int]:
    w0, w1, w2 = records[0]
    counts = [((w0 if o < 4 else w1) >> (8 * (o & 3))) & 0xFF for o in range(8)]
    entries = [(rec[w] >> (16 * h)) & 0xFFFF for rec in records[1:] for w in range(3) for h in range(2)]
    ids, cursor = [], 0
    for owner, c in enumerate(counts):
        ids += [slot * 8 + owner for slot in entries[cursor : cursor + c]]
        cursor += c
    return ids, w2 & 0xFF, w2 >> 8


def test_selection_record_format_round_trips():
    rng = random.Random(11)
    for blocks in (1, 5, 128, 129, 4096, 65537):
        ids = rng.sample(range(blocks), min(TOPK, blocks))
        decoded, count, got_blocks = decode_selection(selection_records(ids, blocks))
        assert sorted(decoded) == sorted(ids) and count == len(ids) and got_blocks == blocks
        assert max(i // 8 for i in ids) < 1 << 16 and blocks < 1 << 24
    assert _enum("batch_layout.h", "kSelRecPerTok") == 23


# ---- every frozen header compiles on its own ----------------------------------------------------
def _nvcc() -> Path | None:
    home = os.environ.get("CUDA_HOME")
    if home and (Path(home) / "bin/nvcc").exists():
        return Path(home) / "bin/nvcc"
    found = shutil.which("nvcc")
    return Path(found) if found else None


@pytest.mark.parametrize("header", HEADERS)
def test_header_compiles_standalone(tmp_path, header):
    nvcc = _nvcc()
    if nvcc is None:
        pytest.skip("needs the CUDA toolkit (CUDA_HOME or nvcc on PATH)")
    source = tmp_path / "only.cu"
    source.write_text(f'#include "{header}"\n')
    for arch in ("sm_100a", "sm_103a"):
        started = time.time()
        result = subprocess.run(
            [str(nvcc), "-std=c++17", f"-arch={arch}", "-ptx", f"-I{INCLUDE}", str(source),
             "-o", str(tmp_path / "only.ptx")],
            capture_output=True, text=True, check=False,
        )
        logger.info("Compiled %s for %s in %.1fs", header, arch, time.time() - started)
        assert result.returncode == 0, result.stderr
    host = tmp_path / "only.cpp"
    host.write_text(f'#include "{header}"\n')
    result = subprocess.run(
        [os.environ.get("CXX", "c++"), "-std=c++17", "-fsyntax-only", f"-I{INCLUDE}",
         f"-I{nvcc.parent.parent / 'include'}", str(host)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
