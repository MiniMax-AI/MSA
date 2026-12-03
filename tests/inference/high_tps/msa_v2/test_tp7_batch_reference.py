"""CPU checks of the multi-request batch golden framework: block-table gathers against the layout model, the selection
record decoder against the indexer reference's encoder, the precision gates (attention rows of a request, MoE rows) and
the score / selection reports on constructed data, the page and row guards against the step's append footprint, and
the coverage cells."""

import pytest
import torch

from tests.inference.high_tps.msa_v2 import tp7_batch_fixtures as F
from tests.inference.high_tps.msa_v2 import tp7_batch_reference as R


def _batch(pasts, seed=3):
    return F.make_batch(pasts, seed=seed)


def test_gathers_follow_the_block_tables():
    b = _batch([1000, 4087, 600, 9])
    t = b.tables.table
    pool = torch.zeros(F.pool_shapes(b.pool_pages)["k"], dtype=torch.int32)
    ki = torch.zeros(F.pool_shapes(b.pool_pages)["ki"], dtype=torch.int32)
    for rid, past in b.slots:
        for pos in range(past + 8):
            pool[F.k_row(t, rid, pos), 0, 0] = rid * 10_000_000 + pos
        for blk in range(F.ceil_div(past + 8, 16)):
            ki[F.block_slot(t, rid, blk), 0, 0] = rid * 10_000_000 + blk
    for rid, past in b.slots:
        rows = R.gather_k_rows(pool, t, rid, past + 8)
        assert torch.equal(rows[:, 0], rid * 10_000_000 + torch.arange(past + 8, dtype=torch.int32))
        codes, _ = R.gather_index_keys(ki, ki, t, rid, F.ceil_div(past + 8, 16))
        assert torch.equal(codes[:, 0, 0], rid * 10_000_000 + torch.arange(codes.shape[0], dtype=torch.int32))
        n = min(40, F.ceil_div(past + 8, 16))
        assert torch.equal(R.block_slots(t, rid, n), torch.tensor([F.block_slot(t, rid, x) for x in range(n)]))
    with pytest.raises(IndexError):
        R.block_slots(t, b.req_ids[3], 33)  # past 9: one page, block 32 is on an unallocated page


def test_selection_records_decode_to_the_encoded_ids():
    from tests.inference.high_tps.msa_v2 import tp7_batch_indexer_reference as idx_ref

    g = torch.Generator().manual_seed(5)
    lists = [torch.sort(torch.randperm(4000, generator=g)[:128]).values, torch.arange(37),
             torch.sort(torch.randperm(200, generator=g)[:128]).values]
    recs = torch.stack([idx_ref.selection_records(ids, int(ids.max()) + 1, 77) for ids in lists])
    for got, want in zip(R.decode_selection_records(recs), lists):
        assert torch.equal(got, want)
    bad = recs.clone()
    bad[0, 0, 2] += 1
    with pytest.raises(ValueError):
        R.decode_selection_records(bad)


def test_prefix_k_scale():
    """K history E4M3(randn x k_scale): 0.2 by default (the timing cells), the precision cells' 1.0 from the same
    draws; seeds by (seed, layer, request id) as the attention check's own fill."""
    b = _batch([1000, 4087, 600])
    shape = F.pool_shapes(b.pool_pages)["k"]
    pools = {}
    for name, kw in (("default", {}), ("0.2", {"k_scale": 0.2}), ("1.0", {"k_scale": 1.0})):
        pools[name] = torch.zeros(shape, dtype=torch.uint8)
        F.fill_paged_prefix([{"cache": pools[name]}], 3, b, seed=11, **kw)
    assert F.K_SCALE == 0.2 and torch.equal(pools["default"], pools["0.2"])
    flat = pools["1.0"].view(-1, F.PAGE_TOKENS, F.HEAD_DIM)
    for i, (rid, _) in enumerate(b.slots):
        pages = torch.tensor(b.pages(i), dtype=torch.long)
        g = torch.Generator().manual_seed(11 + 7919 * rid)
        want = torch.randn((len(pages), F.PAGE_TOKENS, F.HEAD_DIM), generator=g).to(torch.float8_e4m3fn)
        assert torch.equal(flat[pages], want.view(torch.uint8))
    ratio = pools["1.0"].view(torch.float8_e4m3fn).float().std() / pools["0.2"].view(torch.float8_e4m3fn).float().std()
    assert 4.9 < float(ratio) < 5.1


def test_stack_gate_mode_by_distribution():
    """The stack gate's mode: absolute on the service distribution (K x 1.0, the real top-k selection) at every history
    length; relative (max(3%, 1.1 x item floor), never tighter) on the stress distributions (K x 0.2, the other
    selections), where the requests beyond 3% are reported."""
    from tests.inference.high_tps.msa_v2 import tp7_batch_attn_reference as A

    assert A.gate_mode(k_scale=1.0, shape="topk") == A.GATE_ABSOLUTE
    assert all(A.gate_mode(k_scale=k, shape="topk") == A.GATE_RELATIVE for k in (0.2, 0.5, 2.0))
    assert all(A.gate_mode(k_scale=1.0, shape=s) == A.GATE_RELATIVE for s in A.SHAPES if s != "topk")
    g = torch.Generator().manual_seed(1)
    want = torch.randn(24, 64, generator=g)
    got = want.clone()
    got[16:24] = want[16:24] * 1.035  # request 2: 3.5 % off
    emulated = want.clone()
    emulated[16:24] = want[16:24] * 1.034  # the item numerics sit at 3.4 % there
    absolute = A.attention_gate(got, want, 3, emulated=emulated, mode=A.GATE_ABSOLUTE)
    relative = A.attention_gate(got, want, 3, emulated=emulated, mode=A.GATE_RELATIVE)
    assert len(absolute.failures) == 1 and "request 2" in absolute.failures[0] and not relative.failures
    assert absolute.stats["requests_beyond_contract"] == relative.stats["requests_beyond_contract"] == 1
    assert relative.stats["gate_bound_min"] == R.ATTN_MAX_REL
    assert abs(relative.stats["gate_bound_max"] - 1.1 * 0.034) < 1e-6  # FP32 tensors
    got[16:24] = want[16:24] * 1.04  # beyond 1.1 x the floor
    assert len(A.attention_gate(got, want, 3, emulated=emulated, mode=A.GATE_RELATIVE).failures) == 1
    with pytest.raises(ValueError):
        A.attention_gate(got, want, 3, mode=A.GATE_RELATIVE)


def test_contract_thresholds_have_one_definition():
    """ATTN_MAX_REL and MOE_MAX_REL are defined in tp7_batch_reference only; the gates use that object."""
    from tests.inference.high_tps.msa_v2 import tp7_batch_attn_reference as A
    from tests.inference.high_tps.msa_v2 import tp7_batch_moe_reference as M

    assert (R.ATTN_MAX_REL, R.MOE_MAX_REL) == (0.03, 2.0e-3)
    assert A.ATTN_MAX_REL is R.ATTN_MAX_REL and M.MOE_MAX_REL is R.MOE_MAX_REL and M.MAX_REL is R.MOE_MAX_REL


def test_moe_gate_per_row():
    g = torch.Generator().manual_seed(2)
    h = torch.randn(16, 32, generator=g).bfloat16()
    o = torch.randn(16, 32, generator=g).bfloat16()
    route = torch.randint(0, 384, (16, 4), generator=g)
    golden = {"hidden_states": h, "output": o, "route_ids_exact": route}
    outputs = {"hidden_states": torch.cat([h, torch.full((8, 32), float("nan")).bfloat16()]),
               "output": o.clone(), "route_ids": route.int()}
    outputs["output"][3] = (o[3].float() * 1.01).bfloat16()
    rep = R.PrecisionReport(4)
    R.moe_gate(rep, outputs, golden, 16)
    assert len(rep.failures) == 1 and "output: rows [3]" in rep.failures[0]
    assert rep.stats["route_rows_equal_exact"] == 1.0 and rep.stats["hidden_states_rel_l2_max"] == 0.0


def test_score_and_selection_reports():
    exact = torch.randn(8, 300, dtype=torch.float64)
    got = exact.half()
    stats = R.score_error_stats(got, exact)
    assert stats["elements"] == 2400 and stats["finite"] == 2400
    assert stats["ulp_max"] <= 1.0 and stats["frac_gt_1ulp"] == 0.0 and stats["ulp_p50"] <= 0.5
    off = got.clone()
    off[0, 0] = float("inf")
    assert R.score_error_stats(off, exact)["finite"] == 2399
    assert float(R.fp16_ulp(torch.tensor([1.0]))) == 2.0 ** -10
    a = R.selection_agreement([torch.tensor([1, 2, 3]), torch.tensor([1, 2])], [torch.tensor([1, 2, 3]),
                                                                              torch.tensor([1, 5])])
    assert a == {"tokens": 2, "tokens_equal": 1, "mean_overlap": 0.75}


def test_step_writes_match_the_append_footprint():
    b = _batch([4087, 509, 15, 131071])
    w = R.step_writes(b.tables.table, b.slots)
    rows = []
    for rid, past in b.slots:
        rows += [F.k_row(b.tables.table, rid, p) for p in range(past, past + 8)]
    assert w.k_rows.tolist() == rows
    done = [F.appended_rows(p)["completed_block"] for p in b.pasts]
    want = [F.block_slot(b.tables.table, rid, blk) for (rid, _), blk in zip(b.slots, done) if blk is not None]
    assert w.ki_slots.tolist() == want
    assert len(w.ring_rows) == 32 and w.ring_rows[0] == (b.req_ids[0], 4087 & 31)


def test_page_guard_flags_only_foreign_writes():
    b = _batch([100, 4088])
    w = R.step_writes(b.tables.table, b.slots)
    sh = F.pool_shapes(b.pool_pages)
    k = torch.zeros(sh["k"], dtype=torch.uint8)
    before = {"cache": k, "pool_ki": None}
    after = {"cache": k.clone(), "pool_ki": None}
    after["cache"].view(-1, 256)[w.k_rows] = 7
    assert R.page_guard(before, after, w) == []
    after["cache"].view(-1, 256)[int(w.k_rows.max()) + 1] = 9
    assert len(R.page_guard(before, after, w)) == 1
    ring = torch.zeros(b.max_requests, 32, 128, dtype=torch.bfloat16)
    ki = torch.zeros(sh["ki"], dtype=torch.uint8)
    kis = torch.zeros(sh["ki_scales"], dtype=torch.uint8)
    before = {"cache": None, "pool_ki": ki, "pool_ki_scales": kis, "idx_tail": ring}
    after = {"cache": None, "pool_ki": ki.clone(), "pool_ki_scales": kis.clone(), "idx_tail": ring.clone()}
    for rid, s in w.ring_rows:
        after["idx_tail"][rid, s] = 1.0
    after["pool_ki"][w.ki_slots] = 3
    assert R.page_guard(before, after, w) == []
    after["idx_tail"][b.req_ids[0], (100 + 9) & 31] = 2.0
    assert len(R.page_guard(before, after, w)) == 1
    x = torch.zeros(24, 4)
    y = x.clone()
    y[:16] = 1
    assert R.rows_guard({"x": x}, {"x": y}, 16) == []
    y[16] = 1
    assert R.rows_guard({"x": x}, {"x": y}, 16) == ["x rows >= 16 changed"]


def test_precision_cells_cover_the_spec():
    cells = dict(R.precision_cells())
    assert all(len(cells[f"B{b}@4K"]) == b for b in R.BATCHES)
    assert all(len(cells[f"B{b}@128Kedge"]) == b for b in R.EDGE_BATCHES) and set(R.EDGE_BATCHES) <= set(R.BATCHES)
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import segments as S

    for s in S.SEGMENTS:  # both ends of every segment (its policy forms: test_tp7_batch_attn_layout)
        assert {s.b_min, s.b_max} <= set(R.BATCHES), s
    edge = cells["B64@128Kedge"]
    assert min(edge) == R.EDGE_128K[0] and max(edge) == R.EDGE_128K[1]
    assert any(p < 131072 for p in edge) and any(p >= 131072 for p in edge)  # both sides of the long threshold
    assert {p % 16 for p in cells["B64@4K"]} == set(range(16))
    assert len(cells["2x1M"]) == 2 and min(cells["2x1M"]) > (1 << 20) - 600
    mixed = cells["1Mx1+4Kx7"]
    assert len(mixed) == 8 and mixed[0] > (1 << 20) - 600 and max(mixed[1:]) < 4096


def test_cell_groups_hold_the_acceptance_cells():
    """The cell groups of the acceptance run: unique labels; every B of 2 .. 64 at the 4K tier; the 128K-edge B of both
    lists; B requests of 1M history; one 1M request among 15 / 31 / 63 4K requests; each group on its windows."""
    groups = R.cell_groups()
    assert tuple(g.name for g in groups) == R.ACCEPTANCE_GROUPS
    labels = [label for g in groups for label, _ in g.cells]
    assert len(labels) == len(set(labels))
    by = {g.name: g for g in groups}
    assert [(label, list(p)) for label, p in by["default"].cells] == R.precision_cells()
    assert (by["default"].single_layers, by["default"].chain_windows) == (R.SINGLE_LAYERS, R.CHAIN_WINDOWS)
    cells = {label: p for g in groups for label, p in g.cells}
    assert {label for label in cells if label.endswith("@4K")} == {f"B{b}@4K" for b in range(2, F.MAX_REQUESTS + 1)}
    assert all(len(cells[f"B{b}@4K"]) == b and max(cells[f"B{b}@4K"]) < 4096 for b in range(2, F.MAX_REQUESTS + 1))
    edge = {int(label[1:].split("@")[0]) for label in cells if label.endswith("@128Kedge")}
    assert edge == set(R.EDGE_BATCHES) | set(R.COVERAGE_128K_BATCHES)
    for b in R.COVERAGE_1M_BATCHES:
        assert len(cells[f"B{b}@1M"]) == b and min(cells[f"B{b}@1M"]) > (1 << 20) - 600
    for k in R.MIXED_1M_SHORT:
        mixed = cells[f"1Mx1+4Kx{k}"]
        assert len(mixed) == k + 1 and mixed[0] > (1 << 20) - 600 and max(mixed[1:]) < 4096
    for name in ("cov4k", "cov128k", "cov1m", "mixed1m"):  # the coverage groups gate on default windows only
        g = by[name]
        assert set(g.single_layers) <= set(R.SINGLE_LAYERS) and set(g.chain_windows) <= set(R.CHAIN_WINDOWS)
        assert g.single_layers or g.chain_windows


def test_cell_selection_rejects_unknown_and_empty_names():
    picked = R.select_cells("cov1m,B8@4K")
    assert [g.name for g, _ in picked] == ["default", "cov1m"]
    assert [label for label, _ in picked[0][1]] == ["B8@4K"]
    assert len(picked[1][1]) == len(R.COVERAGE_1M_BATCHES)
    assert sum(len(c) for _, c in R.select_cells(",".join(R.ACCEPTANCE_GROUPS))) == sum(
        len(g.cells) for g in R.cell_groups())
    for bad in ("B8@4k", "default,cov2m", "", " , "):
        with pytest.raises(ValueError):
            R.select_cells(bad)


def test_validation_plan_and_arguments(tmp_path, monkeypatch):
    """The validation's windows of the selected cells (one plan per window, every cell on its group's windows), and
    its argument checks: an unknown or empty check list and an unknown cell fail before any GPU work."""
    import sys

    from inference.high_tps.msa_v2.runtime.config import ModelConfig
    from tests.inference.high_tps.msa_v2 import tp7_batch_validation as V

    plan = dict(V.precision_plan(ModelConfig(), ",".join(R.ACCEPTANCE_GROUPS), None))
    default = {label for label, _ in R.precision_cells()}
    every = {label for g in R.cell_groups() for label, _ in g.cells}
    assert list(plan)[:len(R.SINGLE_LAYERS)] == [(layer, 1) for layer in R.SINGLE_LAYERS]
    assert {label for label, _ in plan[(0, 1)]} == default
    four_k = {label for label in every if label.endswith("@4K")}
    assert {label for label, _ in plan[(35, 1)]} == every
    assert {label for label, _ in plan[(3, 1)]} == {label for label, _ in plan[(66, 2)]} == default | four_k
    assert all(len(V.precision_plan(ModelConfig(), "default", n)) == n for n in (1, 2))
    for argv in (["--checks", "precison"], ["--checks", ""], ["--checks", "precision", "--cells", "B8@4k"],
                 ["--checks", "functional", "--cells", ","], ["--checks", "steps", "--steps-tier", "8192"]):
        monkeypatch.setattr(sys, "argv", ["tp7_batch_validation", *argv, "--out", str(tmp_path / "r.json")])
        with pytest.raises(SystemExit) as exc:
            V.main()
        assert exc.value.code == 2, argv
    assert not (tmp_path / "r.json").exists()


def test_attention_check_arguments(monkeypatch):
    """The single-layer attention check refuses an unknown or empty check list and an unknown cell before any GPU
    work; its dry run takes the known ones."""
    import sys

    from tests.inference.high_tps.msa_v2 import tp7_batch_attn_check as AC

    for argv in (["--checks", "cels"], ["--checks", ""], ["--checks", "cells", "--cells", "B8@4k"],
                 ["--checks", "evolution", "--evolution-tier", "8192"]):
        monkeypatch.setattr(sys, "argv", ["tp7_batch_attn_check", *argv, "--dry-run"])
        with pytest.raises(SystemExit) as exc:
            AC.main()
        assert exc.value.code == 2, argv


def test_decode_steps_cross_every_segment():
    """The steps check's schedule runs every segment copy, and every copy reads rows another copy wrote and writes
    rows another copy reads (request 0 is a member of every step)."""
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import segments as S
    from tests.inference.high_tps.msa_v2 import tp7_batch_validation as V

    segs = [S.segment_of(b) for b in V.DECODE_STEPS]
    assert set(segs) == set(range(len(S.SEGMENTS))) and max(V.DECODE_STEPS) == F.MAX_REQUESTS
    for s in range(len(S.SEGMENTS)):
        assert any(segs[i] == s and segs[i - 1] != s for i in range(1, len(segs))), s
        assert any(segs[i] == s and segs[i + 1] != s for i in range(len(segs) - 1)), s
    assert V.DECODE_TIERS == (4096, 131072) and V.DECODE_LAYER not in V.ModelConfig().dense_ffn_layers


def _stale_views(tokens: int = 2):
    from tests.inference.high_tps.msa_v2 import tp7_batch_stale_records as S

    pv = tokens * S.PV_SLOTS * S.PV_HEADS * S.PV_RECS * 16
    return S.views(torch.zeros(S.PANEL_BYTES, dtype=torch.uint8), torch.zeros(pv, dtype=torch.uint8),
                   torch.zeros(pv, dtype=torch.uint8))


@pytest.mark.parametrize("e, e_tail", [(3, 3), (5, 6), (1 << 21, 1 << 21), ((1 << 23) + 1, (1 << 23) + 1),
                                       (0x00400000, 0x00400001)])
def test_stale_fills_forge_no_current_record(e, e_tail):
    """No fill class of the stale check carries a record its copy would take for one of the call (every checked word
    of the call's epoch at the copy's position); the copy's current records at every position (the positive control)
    are all found, so the predicate and the positions agree; the stale classes differ from the current records in the
    words they name (the alias keeps the call's tag)."""
    from tests.inference.high_tps.msa_v2 import tp7_batch_stale_records as S

    panel, pv_main, pv_tail = _stale_views()
    kinds = {"b5_8": 5, "b9_16": 3, "b17_32": 2}
    for seg in S.SEGMENTS:
        for cls in (*S.STALE, *S.FOREIGN):
            S.fill(cls, seg, panel, pv_main, pv_tail, e, e_tail)
            assert S.forged(seg, panel, pv_main, pv_tail, e, e_tail) == [], (seg, cls)
        S.own(seg, panel, pv_main, pv_tail, e, e_tail)
        assert len(S.forged(seg, panel, pv_main, pv_tail, e, e_tail)) == kinds[seg], seg
    u32 = 0xFFFFFFFF
    S.fill("epoch-alias", "b5_8", panel, pv_main, pv_tail, e, e_tail)
    assert int(panel[0, 3]) & u32 == S.rec_tag(e) and int(panel[0, 2]) & u32 == (e - (1 << 21)) & u32
    S.fill("epoch-alias", "b9_16", panel, pv_main, pv_tail, e, e_tail)
    rec5 = pv_tail[0, 2, 7, 5]
    assert int(rec5[3]) & u32 == S.nonfinite_tag(e_tail) and int(rec5[2]) & u32 != S.seg_check(e_tail)
    S.fill("epoch-alias", "b17_32", panel, pv_main, pv_tail, e, e_tail)
    split = panel[(S.TOKENS - 1) * S.HIDDEN // 4 + 9]
    assert [int(w) & u32 for w in split] == [9, S.rec_tag_nan(e), 0x5A175A17, (e - (1 << 22)) & u32]
    S.fill("tag-mismatch", "b9_16", panel, pv_main, pv_tail, e, e_tail)
    flag = panel[(56 + 4) * 4096]
    assert [int(w) & u32 for w in flag] == [S.nonfinite_tag(e - 1), 4, 0x7FA5C3E1, e]
    S.fill("other-word", "b5_8", panel, pv_main, pv_tail, e, e_tail)
    assert [int(w) & u32 for w in pv_main[1, 5, 3, 0]] == [S.f32(1000.0), e, e, S.rec_tag(e)]
    with pytest.raises(ValueError):
        S.fill("previous-epoch", "b2_4", panel, pv_main, pv_tail, e, e_tail)


def test_stale_check_cells():
    """The stale check runs B = 5..8 at 4K and one 128K-edge cell of attn_b5_8, and cells of attn_b9_16 (B = 9: G = 2
    segment records) and attn_b17_32 (B = 17, 18: the wide split; B > 18: the pair tags) on one plan."""
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import segments as G
    from tests.inference.high_tps.msa_v2 import tp7_batch_stale_records as S
    from tests.inference.high_tps.msa_v2 import tp7_batch_validation as V

    cells = [c for _, cs in R.select_cells(",".join(V.STALE_CELLS)) for c in cs]
    assert {label for label, _ in cells} == set(V.STALE_CELLS)
    segs = {G.SEGMENTS[G.segment_of(len(p))].name for _, p in cells}
    assert segs == set(S.SEGMENTS)
    b5_8 = {(len(p), label.endswith("@4K")) for label, p in cells if G.SEGMENTS[G.segment_of(len(p))].name == "b5_8"}
    assert {(b, True) for b in range(5, 9)} <= b5_8 and any(not k for _, k in b5_8)
    sizes = {len(p) for _, p in cells}
    assert {9, 17, 18} <= sizes and any(b > 18 for b in sizes if b <= 32)


def test_replan_calls_are_a_fresh_slots_first_calls():
    """The re-plan check's calls are the first three calls of a fresh slot through the copies with self-validating
    records (attn_b5_8 first, the PV records its fill places), and the check runs before every other check."""
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import segments as G
    from tests.inference.high_tps.msa_v2 import tp7_batch_validation as V

    cells = dict(c for _, cs in R.select_cells(",".join(V.REPLAN_CELLS)) for c in cs)
    assert [G.SEGMENTS[G.segment_of(len(cells[label]))].name for label in V.REPLAN_CELLS] == ["b5_8", "b9_16", "b17_32"]
    assert V.CHECKS[0] == "replan"
