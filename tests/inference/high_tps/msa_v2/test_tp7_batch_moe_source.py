"""Source-level checks of the multi-request TP7 MoE kernel (CPU only).

The expert-major kernel of the module: no cache discard of the RS inbox after the OWNER poll; the
OWNER publishes the all-gather packets before it stores the own slice; the request-table shape trap
at entry; layers without a shared expert; the operator library and primitives taken over unchanged
from the single-request module; and the task partition tables of the FIN / OWNER / TAIL phases.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
CSRC = ROOT / "inference/high_tps/msa_v2/tp8/ia_moe_q8_tp7_batch/csrc"
INCLUDE = CSRC / "moe/include/sm103"  # the MoE kernel root (every request count)
MOE_SRC = CSRC / "moe/src"
COMMON = CSRC / "common"
SINGLE = ROOT / "inference/high_tps/msa_v2/tp8/ia_moe_q8_tp7/csrc"
GRID = 148
WORLD = 8
OWNER_PAGES = 14  # Down pages of an owner slice (896 rows / 64)


def _text(path: Path) -> str:
    return path.read_text()


def _function(src: str, signature: str) -> str:
    """The body of the function whose definition starts with `signature` (brace matched)."""

    start = src.index(signature)
    open_at = src.index("{", start)
    depth = 0
    for i in range(open_at, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[open_at : i + 1]
    raise AssertionError(f"unbalanced body of {signature}")


def _code(src: str) -> str:
    """Source without // comments."""

    return re.sub(r"//[^\n]*", "", src)


XE = _code(_text(INCLUDE / "moe_expert_major.cuh"))


def test_owner_has_no_inbox_discard():
    owner = _function(XE, "__device__ __forceinline__ void owner_tok(")
    assert "l2_discard" not in owner and "discard" not in owner
    # the two remaining discard sites: the GU group's packed / h rows and FIN's partial slices
    calls = [m.start() for m in re.finditer(r"\bl2_discard\(", XE)]
    definition = XE.index("void l2_discard(")
    assert len([c for c in calls if c != definition + len("void ")]) == 2
    fin = _function(XE, "__device__ __forceinline__ void fin_token(")
    assert fin.count("l2_discard(") == 1


def test_owner_publishes_before_the_own_slice():
    owner = _function(XE, "__device__ __forceinline__ void owner_tok(")
    publish = owner.index("ag_page_publish(")
    for store in ("a.hidden_states)[off]", "a.output)[off]", "a.aux_out)[off]"):
        assert owner.index(store) > publish, store
    # the sign ballot precedes the publish, separated by a consumer barrier
    ballot = owner.index("__ballot_sync(")
    assert ballot < publish and "consumer_sync();" in owner[ballot:publish]


def test_entry_traps_on_a_table_the_layout_cannot_hold():
    body = _function(XE, "__device__ __forceinline__ void moeb_body(")
    shape = body.index("m3batch::check_table_shape(tokens_in, requests_in)")
    seg = body.index("m3batch::seg::ThisRange::check_call(tokens_in, requests_in)")
    assert shape < seg < body.index("counter_set_off(requests)")
    assert seg < body.index("load_args(gb_args")
    assert "m3batch::table_n_tokens(margs.requests)" in body
    # N and B carry the instance's request-count range (segment.h) into every phase
    assert (
        "m3batch::seg::ThisRange::n(tokens_in)" in body
        and "m3batch::seg::ThisRange::b(requests_in)" in body
    )
    assert "m3batch::seg::ThisRange::n(args.tokens)" in body
    producer = _function(XE, "__device__ __forceinline__ void producer_lane(")
    assert (
        "m3batch::seg::ThisRange::n(a.tokens)" in producer
        and "a.tokens"
        not in producer.replace("m3batch::seg::ThisRange::n(a.tokens)", "")
    )
    assert '#include "segment.h"' in _text(INCLUDE / "moe_expert_major.cuh")


def test_layers_without_a_shared_expert():
    assert "return a.sh_gu_pages != nullptr;" in XE
    producer = _function(XE, "__device__ __forceinline__ void producer_lane(")
    body = _function(XE, "__device__ __forceinline__ void moeb_body(")
    for unit_count in ("shared_gu_units(", "shared_down_units(", "dn_half_shift("):
        for name, part in (("producer", producer), ("consumers", body)):
            calls = re.findall(re.escape(unit_count) + r"[^;]*", part)
            assert calls and all("shared" in c for c in calls), (
                name,
                unit_count,
                calls,
            )
    fin = _function(XE, "__device__ __forceinline__ void fin_token(")
    assert "shared ? uint32_t(kShDownUnitsPerBlock) : 0u" in fin
    assert "shared ? __ldcg(sh + R) : 0.f" in fin


def _unit_of_ticket(u: int, s: int, r: int) -> tuple[bool, int]:
    m = min(s, r)
    if u < 2 * m:
        return (u & 1) == 0, u >> 1
    return s > r, m + (u - 2 * m)


def test_ticket_mapping_without_shared_units_is_all_routed():
    for routed in (1, 7, 64, 1504):
        seen = [_unit_of_ticket(u, 0, routed) for u in range(routed)]
        assert all(not shared for shared, _ in seen)
        assert [idx for _, idx in seen] == list(range(routed))
    # with shared units every unit of both kinds is handed out exactly once
    for s, r in ((80, 472), (640, 3056), (112, 7)):
        got = [_unit_of_ticket(u, s, r) for u in range(s + r)]
        assert sorted(i for sh, i in got if sh) == list(range(s))
        assert sorted(i for sh, i in got if not sh) == list(range(r))


def _tail_parts(n: int, pmax: int) -> int:
    p = max(1, GRID // n)
    return min(p, pmax)


def test_owner_partition_and_free_ctas():
    # N -> (P', OWNER tasks, CTAs without an OWNER task)
    table = {
        16: (7, 112, 36),
        24: (6, 144, 4),
        64: (2, 128, 20),
        72: (2, 144, 4),
        128: (1, 128, 20),
        136: (1, 136, 12),
        148: (1, 148, 0),
        512: (1, 512, 0),
    }
    for n, (p, tasks, free) in table.items():
        got = _tail_parts(n, OWNER_PAGES // 2)
        assert (got, n * got, max(GRID - n * got, 0)) == (p, tasks, free), n
    for n in range(8, 513, 8):
        p = _tail_parts(n, WORLD)
        assert 1 <= p <= WORLD and (n * p <= GRID or p == 1)


def test_library_and_primitives_match_the_single_request_module():
    for name in (
        "moe_m3_mma.cuh",
        "moe_m3_quant.cuh",
        "moe_m3_ring.cuh",
        "moe_m3_sync.cuh",
    ):
        assert (INCLUDE / name).read_bytes() == (
            SINGLE / "include/sm103" / name
        ).read_bytes(), name
    assert (COMMON / "src/moe_ipc.cu").read_bytes() == (SINGLE / "src/moe_ipc.cu").read_bytes()
    assert (COMMON / "src/moe_pack.cu").read_bytes() == (SINGLE / "src/moe_pack.cu").read_bytes()
    assert '#include "moe_m3_pdl.cuh"' in XE


def test_stack_launch_is_a_programmatic_dependent():
    entry = _code(_text(MOE_SRC / "moeb_entry.cu"))
    launch = _function(entry, "int tp7b_moe_launch(const m3moe::MoeArgsMx")
    assert "tp7b_moe_launch_ex(moe, chain_out, 1, stream)" in launch
    assert entry.count("moeb_q8_tp7<") >= 8  # four instances, each set up and checked
