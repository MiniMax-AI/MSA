"""MoE-side layout checks of the multi-request TP7 module (CPU only).

The MoE arena's counter lines, the MoE kernel's argument block, the all-gather packet addressing,
the header-generation read rule of the packets under changing token counts, and the include
isolation of the module's sources from the single-request module's headers of the same names.
"""

from __future__ import annotations

import ctypes
import random
import re
from pathlib import Path

from tests.inference.high_tps.msa_v2.tp7_batch_moe_reference import MoeArgsMx

ROOT = Path(__file__).resolve().parents[4]
MODULE = ROOT / "inference/high_tps/msa_v2/tp8/ia_moe_q8_tp7_batch"
CSRC = MODULE / "csrc"
TEST_CSRC = Path(__file__).resolve().parent / "tp8/ia_moe_q8_tp7_batch/csrc"  # the test-only units
INCLUDE = CSRC / "common/include/sm103"  # the frozen headers (op root common/)
SINGLE = ROOT / "inference/high_tps/msa_v2/tp8/ia_moe_q8_tp7/csrc/include/sm103"

NCAP = 512
WORLD = 8
OWNER_PAGES = 14
PACKET_RECORDS = 9
REC_BYTES = 16


def _text(path: Path) -> str:
    return path.read_text()


def _pin(name: str, symbol: str) -> int:
    values = {int(v) for v in re.findall(rf"\b{symbol}\s*==\s*(\d+)\b", _text(INCLUDE / name))}
    assert len(values) == 1, (name, symbol, values)
    return values.pop()


def _enum(name: str, symbol: str) -> int:
    match = re.search(rf"\b{symbol}\s*=\s*(\d+)\b", _text(INCLUDE / name))
    assert match, (name, symbol)
    return int(match.group(1))


# ---- counter lines ------------------------------------------------------------------------------
def test_moe_counter_registry():
    experts, top = 384, 4
    groups_cap = min(experts, top * NCAP) + top * NCAP // 32
    down_tok = 64
    sh_blk = down_tok + -(-NCAP // 32)
    group_done = sh_blk + 1
    sh_q = group_done + -(-groups_cap // 32)
    end = sh_q + 1
    assert (groups_cap, sh_blk, group_done, sh_q, end) == (448, 80, 81, 95, 96)
    assert _enum("moe_m3_abi.h", "kCounterLines") == 128
    assert _enum("moe_m3_abi.h", "kReservedLine0") == end
    assert _enum("moe_m3_abi.h", "kCntDownTok") == down_tok
    # per-call tickets 0..30, the exit counter 31; lines 32..63 unused; the word arrays from 64
    assert _enum("moe_m3_abi.h", "kCntTailTicket") < 31 == _enum("moe_m3_abi.h", "kCntExit")
    unused0, unused = _enum("moe_m3_abi.h", "kUnusedLine0"), _enum("moe_m3_abi.h", "kUnusedLines")
    assert (unused0, unused) == (32, 32) and down_tok == unused0 + unused
    assert _pin("moe_m3_abi.h", "kCounterSetBytes") == 128 * 128


def _struct_fields(text: str, name: str) -> list[str]:
    """The member names of ``struct name`` in declaration order (comments dropped)."""
    body = re.search(rf"\bstruct {name} \{{(.*?)\n\}};", text, re.S).group(1)
    body = re.sub(r"//[^\n]*", "", body)
    return [re.search(r"(\w+)\s*(?:\[[^\]]*\])?$", d.strip()).group(1) for d in body.split(";") if d.strip()]


def test_moe_args_abi():
    assert ctypes.sizeof(MoeArgsMx) == _pin("moe_m3_abi.h", r"sizeof\(MoeArgsMx\)") == 240
    text = _text(INCLUDE / "moe_m3_abi.h")
    assert re.search(r"const m3batch::RequestTableTp7\s*\*requests;", text)
    # the mirror's members in the header's order: the delayed check of tp7_batch_validation patches delay_ns and
    # trace of the MoE blobs at the mirror's offsets
    assert [field[0] for field in MoeArgsMx._fields_] == _struct_fields(text, "MoeArgsMx")
    assert (MoeArgsMx.trace.offset, MoeArgsMx.delay_ns.offset) == (224, 232)


# ---- packets ------------------------------------------------------------------------------------
def moe_inbox2_off(base: int, epoch: int, owner: int, tok: int, rec: int) -> int:
    return base + (((tok * 2 + (epoch & 1)) * WORLD + owner) * OWNER_PAGES * PACKET_RECORDS + rec) * REC_BYTES


def test_packet_addressing():
    base = _pin("moe_m3_abi.h", "kMoeInbox2")
    region = 2 * WORLD * OWNER_PAGES * PACKET_RECORDS * REC_BYTES * NCAP
    assert base + region <= _pin("moe_m3_abi.h", "kRoute")
    seen = set()
    for column in range(0, 7168, 8):
        owner, local = divmod(column, 896)
        page, rec = local // 64, (local % 64) // 8
        assert column // 64 == owner * OWNER_PAGES + page  # the reader's row page index
        for epoch in (1, 2):
            off = moe_inbox2_off(base, epoch, owner, NCAP - 1, page * PACKET_RECORDS + rec)
            header = moe_inbox2_off(base, epoch, owner, NCAP - 1, page * PACKET_RECORDS + 8)
            assert off not in seen and base <= off and header + REC_BYTES <= base + region
            seen.add(off)


def derived_generation(epoch: int) -> int:
    return ((epoch + 1) >> 1) & 1


class Page:
    """One (token, bank) page of an owner: the header (epoch, generation) and one data record."""

    def __init__(self) -> None:
        self.header = (0, 0)  # plan-time zero
        self.data = (0, None)  # (generation, payload)


def accepts(reader: str, epoch: int, header: tuple[int, int], data: tuple[int, int | None]) -> bool:
    """The read rule: the header carries the call's epoch, the record the expected generation."""
    if header[0] != epoch:
        return False
    expected = header[1] if reader == "header" else derived_generation(epoch)
    return data[0] == expected


def run_calls(tokens_per_call: list[int], writer: str, reader: str, token: int):
    """Writes one token's page over the calls and checks every reader-visible interleaving.

    Returns (stale accepted, new rejected) counts over the calls that publish the token.
    """
    pages = {0: Page(), 1: Page()}
    stale = rejected = 0
    for epoch, n in enumerate(tokens_per_call, start=1):
        if token >= n:
            continue
        page = pages[epoch & 1]
        old_header, old_data = page.header, page.data
        gen = 1 - old_header[1] if writer == "header" else derived_generation(epoch)
        new_header, new_data = (epoch, gen), (gen, epoch)
        for header, data in ((old_header, old_data), (new_header, old_data), (old_header, new_data)):
            if accepts(reader, epoch, header, data) and data[1] != epoch:
                stale += 1
        if not accepts(reader, epoch, new_header, new_data):
            rejected += 1
        page.header, page.data = new_header, new_data
    return stale, rejected


def test_header_generation_reader_is_exact_for_changing_token_counts():
    rng = random.Random(1701)
    sequences = [[64] * 12, [64, 8, 8, 64, 64, 8, 64, 8, 8, 8, 64]]
    sequences += [[8 * rng.randrange(1, 65) for _ in range(40)] for _ in range(50)]
    for counts in sequences:
        for token in (0, 7, 8, 63, 200, 511):
            assert run_calls(counts, "header", "header", token) == (0, 0)


def test_derived_generation_agrees_only_while_every_call_writes_the_token():
    # constant N: the header writer's generations equal ((e + 1) >> 1) & 1 for e = 1..5
    pages, gens = {0: 0, 1: 0}, []
    for epoch in range(1, 6):
        pages[epoch & 1] = 1 - pages[epoch & 1]
        gens.append(pages[epoch & 1])
    assert gens == [derived_generation(e) for e in range(1, 6)] == [1, 1, 0, 0, 1]
    assert run_calls([64] * 12, "header", "derived", 10) == (0, 0)
    # N shrinks and grows again (8 requests -> 1 -> 1 -> 8): the derived rule reads old records or
    # never accepts the new ones; the header rule does neither
    shrink_grow = [64, 64, 8, 8, 8, 64, 64, 8, 8, 64, 64, 64]
    derived_with_header_writer = run_calls(shrink_grow, "header", "derived", 10)
    derived_with_derived_writer = run_calls(shrink_grow, "derived", "derived", 10)
    assert derived_with_header_writer[1] > 0
    assert derived_with_derived_writer[0] > 0
    assert run_calls(shrink_grow, "header", "header", 10) == (0, 0)


# ---- include isolation --------------------------------------------------------------------------
INCLUDE_RE = re.compile(r'^\s*#\s*include\s*(["<])([^">]+)[">]', re.MULTILINE)
SOURCE_SUFFIXES = {".h", ".hpp", ".cuh", ".cu", ".cpp", ".cc"}


def test_module_sources_include_no_single_request_header():
    sources = [p for p in (*CSRC.rglob("*"), *TEST_CSRC.rglob("*")) if p.suffix in SOURCE_SUFFIXES]
    assert (INCLUDE / "moe_packet_input.cuh") in sources and (TEST_CSRC / "moe/src/moe_feed.cu") in sources
    for path in sources:
        for kind, target in INCLUDE_RE.findall(_text(path)):
            if kind == "<":
                continue
            assert not target.startswith("/") and ".." not in Path(target).parts, (path, target)
            assert "ia_moe_q8_tp7/" not in target and "ia_moe_q8_dcp8/" not in target, (path, target)
            roots = [path.parent, INCLUDE, *(d for d in CSRC.glob("*/include/sm103"))]
            if TEST_CSRC in path.parents:  # the test builds add the module's common/api
                roots.append(CSRC / "common/api")
            for found in (root / target for root in roots):
                if found.exists():
                    assert CSRC in found.resolve().parents, (path, target)
                    break
    # the module's builds put only its own op roots' include/sm103 on the include path, the segment's roots first
    from inference.high_tps.msa_v2 import _build
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import segments as S

    for name in ("ia_moe_q8_tp7_batch", *(s.extension for s in S.SEGMENTS)):
        roots = _build._module_spec(name).op_roots
        assert roots[-1] == "common" and _build._module_files(name)[2] == [CSRC / r / "include/sm103" for r in roots]


def test_packet_reader_is_the_header_generation_reader():
    reader = _text(INCLUDE / "moe_packet_input.cuh")
    single = _text(SINGLE / "moe_packet_input.cuh")
    assert "constexpr bool kHeaderGenerationReader = true;" in reader
    derived = "((expected + 1u) >> 1) & 1u"
    assert derived in single and derived not in reader
    assert "kHeaderGenerationReader" not in single
