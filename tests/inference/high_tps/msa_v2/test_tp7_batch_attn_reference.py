"""CPU tests of the multi-request TP7 attention golden and record formats (``tp7_batch_attn_reference``), small sizes.

The golden is compared with a naive implementation written here (per token and head, Python loops over the positions
and the pages), with the single-request reference's exact form, and with itself across the item partition.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from tests.inference.high_tps.msa_v2 import ia_moe_q8_dcp8_reference as ref
from tests.inference.high_tps.msa_v2 import tp7_batch_attn_reference as A
from tests.inference.high_tps.msa_v2 import tp7_batch_fixtures as F
from tests.inference.high_tps.msa_v2 import tp7_batch_reference as R

HEADS = 3  # a few query heads keep the CPU projections small


# ============================================================================================ fixtures
def _e4m3(shape, g, scale=1.0):
    return (torch.randn(shape, generator=g) * scale).to(torch.float8_e4m3fn).view(torch.uint8)


def _weights(seed: int, heads: int = HEADS) -> dict:
    """Plan tensors of a small attention rank: MXFP8 Wq / Wk / Wo bytes with UE8M0 scales near 2^-7 .. 2^-5."""

    g = torch.Generator().manual_seed(seed)
    h = A.HIDDEN
    sc = lambda shape: torch.randint(120, 123, shape, generator=g, dtype=torch.uint8)  # noqa: E731
    return {"input_gamma": (torch.randn(h, generator=g) * 0.1).bfloat16(),
            "q_gamma": (torch.randn(A.HEAD_DIM, generator=g) * 0.1).bfloat16(),
            "k_gamma": (torch.randn(A.HEAD_DIM, generator=g) * 0.1).bfloat16(),
            "wq": _e4m3((heads * A.HEAD_DIM, h), g), "wq_scales": sc((heads * A.HEAD_DIM, h // 32)),
            "wk": _e4m3((A.HEAD_DIM, h), g), "wk_scales": sc((A.HEAD_DIM, h // 32)),
            "wo": _e4m3((h, heads * A.VALUE_DIM), g), "wo_scales": sc((h, heads * A.VALUE_DIM // 32))}


def _rope(rows: int) -> torch.Tensor:
    inv = 5e5 ** (-torch.arange(0, 32, dtype=torch.float64) * 2 / 64)
    ang = torch.arange(rows, dtype=torch.float64)[:, None] * inv
    return torch.cat([ang.cos(), ang.sin()], 1).float()


def _batch(pasts, seed):
    batch = F.make_batch(pasts, seed=seed)
    pool = torch.zeros(F.pool_shapes(batch.pool_pages)["k"], dtype=torch.uint8)
    F.fill_paged_prefix([{"cache": pool}], 1, batch, seed=seed)
    return batch, pool


# ============================================================================================ naive golden
def _naive_rows(w, heads, x, r, batch, pool, rope, lists):
    """The staged-form and pure partial of one rank, naively: per token the visible positions of each selected block
    one by one, the K row through the block table, per head a Python softmax in FP64."""

    n = x.shape[0]
    xq = ref.mx_image_values(ref.gemma_norm(x.float() + r.float(), w["input_gamma"]))
    wq = ref.mx_dequant(w["wq"], w["wq_scales"]).double()
    wk = ref.mx_dequant(w["wk"], w["wk_scales"]).double()
    wo = ref.mx_dequant(w["wo"], w["wo_scales"]).double()
    o = torch.zeros((n, heads, A.VALUE_DIM), dtype=torch.float64)
    step_k = torch.zeros((n, A.HEAD_DIM), dtype=torch.float64)
    qs = torch.zeros((n, heads, A.HEAD_DIM), dtype=torch.float64)
    for tok in range(n):
        b, j = divmod(tok, A.TOKENS)
        rid, past = batch.slots[b]
        cs = rope[past + j]
        cos, sin = cs[:32], cs[32:64]
        q = ref.bf16_round((xq[tok].double() @ wq.T).float())
        k = ref.bf16_round((xq[tok].double() @ wk.T).float())
        for h in range(heads):
            qh = ref.rope_rows(ref.gemma_norm(q[h * 256:(h + 1) * 256], w["q_gamma"]), cos, sin)
            qs[tok, h] = qh.to(torch.float8_e4m3fn).double()
        step_k[tok] = ref.rope_rows(ref.gemma_norm(k, w["k_gamma"]), cos, sin).to(torch.float8_e4m3fn).double()
    for tok in range(n):
        b, j = divmod(tok, A.TOKENS)
        rid, past = batch.slots[b]
        keys = []
        for blk in lists[tok].tolist():
            for i in range(A.BLOCK_TOKENS):
                pos = blk * A.BLOCK_TOKENS + i
                if pos > past + j:
                    continue
                if pos >= past:
                    keys.append(step_k[A.TOKENS * b + pos - past])
                else:
                    page = int(batch.tables.table[rid, pos // A.PAGE_TOKENS])
                    row = (page * A.PAGE_BLOCKS + (pos // A.BLOCK_TOKENS) % A.PAGE_BLOCKS) * A.BLOCK_TOKENS + pos % 16
                    keys.append(pool.view(-1, 256)[row].view(torch.float8_e4m3fn).double())
        kt = torch.stack(keys)
        for h in range(heads):
            s = [float(qs[tok, h] @ kt[i]) / 16.0 for i in range(kt.shape[0])]
            m = max(s)
            e = [math.exp(v - m) for v in s]
            z = sum(e)
            o[tok, h] = sum((e[i] / z) * kt[i, 64:] for i in range(kt.shape[0]))
    flat = o.reshape(n, heads * A.VALUE_DIM)
    staged = ref.bf16_round((ref.mx_image_values(ref.bf16_round(flat.float())).double() @ wo.T).float())
    return staged, flat @ wo.T, step_k, qs


# ============================================================================================ selections
@pytest.mark.parametrize("shape", A.SHAPES)
def test_selection_shapes_are_valid_and_deterministic(shape):
    pasts = [0, 7, 2032, 2040, 2041, 4087, 131060, 1 << 20]  # all visible, the 128 / 129 boundary, long rows
    a = A.make_selections(pasts, shape, seed=11)
    b = A.make_selections(pasts, shape, seed=11)
    assert len(a) == A.TOKENS * len(pasts)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert A.check_selections(a, pasts) == []
    c = A.make_selections(pasts, shape, seed=12)
    assert any(not torch.equal(x, y) for x, y in zip(a, c))


def test_selection_check_rejects_bad_lists():
    pasts = [4000]
    lists = A.make_selections(pasts, "topk", seed=1)
    bad = [x.clone() for x in lists]
    bad[0] = bad[0][bad[0] != A.row_blocks(4000, 0) - 1]  # local block dropped
    bad[1][0] = bad[1][1]  # a repeat
    errors = A.check_selections(bad, pasts)
    assert any("local block" in e for e in errors) and any("distinct" in e for e in errors)


def test_selection_shapes_differ_in_overlap():
    pasts = [131000] * 4
    inflation = {}
    for shape in ("clustered", "uniform", "disjoint"):
        lists = A.make_selections(pasts, shape, seed=3)
        u = []
        for b in range(len(pasts)):
            rows = lists[A.TOKENS * b: A.TOKENS * (b + 1)]
            u.append(len(set(torch.cat(rows).tolist())) / A.TOP_K)
        inflation[shape] = sum(u) / len(u)
    assert inflation["clustered"] < 2.0 < inflation["uniform"] <= inflation["disjoint"] + 1e-9


# ============================================================================================ records
def test_selection_records_round_trip_and_match_s1_decoder():
    pasts = [5, 300, 4090, 131071]
    lists = A.make_selections(pasts, "topk", seed=7)
    words = A.encode_selection_records(lists, pasts)
    assert words.shape == (A.TOKENS * len(pasts), 23, 3) and words.dtype == torch.int32
    rows = A.decode_selection_records(words)
    s1 = R.decode_selection_records(torch.cat([words, torch.zeros_like(words[..., :1])], -1))
    for tok, (row, ids, asc) in enumerate(zip(rows, lists, s1)):
        b, j = divmod(tok, A.TOKENS)
        assert torch.equal(row.ids, A.owner_major(ids))
        assert row.count == ids.numel() == A.selection_count(pasts[b], j)
        assert row.blocks == A.row_blocks(pasts[b], j)
        assert torch.equal(asc, torch.sort(ids).values)


def test_owner_major_order():
    ids = torch.tensor([17, 8, 0, 9, 1, 23, 15])
    assert A.owner_major(ids).tolist() == [0, 8, 1, 9, 17, 15, 23]  # (owner, slot) ascending


def test_ag_and_rs_records_round_trip():
    g = torch.Generator().manual_seed(5)
    n, epoch = 16, 7
    rows = torch.randn((n, A.HIDDEN), generator=g).bfloat16()
    region = torch.zeros((n, 2, A.WORLD, A.AG_REC_PER_TOKEN, 4), dtype=torch.int32)
    region[:, epoch & 1] = A.encode_ag_records(rows, epoch)
    got, bad = A.decode_ag_rows(region.view(torch.uint8).reshape(-1), epoch, n)
    assert bad == 0 and torch.equal(got.view(torch.int16), rows.view(torch.int16))
    _, bad_other = A.decode_ag_rows(region.view(torch.uint8).reshape(-1), epoch + 2, n)
    assert bad_other == n * A.WORLD * A.AG_REC_PER_TOKEN
    part = torch.randn((n, A.OWNER_ROWS), generator=g).bfloat16()
    inbox = torch.zeros((n, 2, A.WORLD, A.OWNER_CHUNKS, A.RS_REC_PER_CHUNK, 4), dtype=torch.int32)
    inbox[:, epoch & 1, 3] = A.encode_rs_records(part, epoch)
    got, bad = A.decode_rs_slice(inbox.view(torch.uint8).reshape(-1), epoch, 3, n)
    assert bad == 0 and torch.equal(got.view(torch.int16), part.view(torch.int16))
    assert A.INBOX1_OFF + A.INBOX1_TOKEN_BYTES * 512 == A.INBOX2_OFF and A.INBOX1_OFF % 4096 == 0


# ============================================================================================ golden
def test_golden_matches_naive_implementation():
    pasts = [37, 2041, 4087]  # all-visible rows, the 128 / 129 boundary, a 4K history with the forced window
    batch, pool = _batch(pasts, seed=21)
    w = _weights(31)
    n = A.TOKENS * len(pasts)
    g = torch.Generator().manual_seed(41)
    x = (torch.randn((n, A.HIDDEN), generator=g) * 0.2).bfloat16()
    r = (torch.randn((n, A.HIDDEN), generator=g) * 0.2).bfloat16()
    rope = _rope(max(pasts) + 64)
    lists = A.make_selections(pasts, "topk", seed=5)
    gold = A.rank_golden(w, HEADS, x, r, batch.slots, pool, batch.tables.table, rope, lists)
    staged, pure, step_k, q = _naive_rows(w, HEADS, x, r, batch, pool, rope, lists)
    assert torch.equal(gold.q, q) and torch.equal(gold.step_k, step_k)
    assert (gold.pure - pure).abs().max() <= 1e-9 * pure.abs().max()
    rel = float((gold.staged.double() - staged.double()).norm() / staged.double().norm())
    assert rel < 2e-3  # FP64 sum orders differ only in BF16 / MXFP8 rounding ties


def test_golden_matches_single_request_exact_form():
    """The single-request reference's exact form (FP32 softmax) on the request's gathered contiguous K rows."""

    pasts = [2041, 4087]
    batch, pool = _batch(pasts, seed=22)
    w = _weights(32)
    n = A.TOKENS * len(pasts)
    g = torch.Generator().manual_seed(42)
    x = (torch.randn((n, A.HIDDEN), generator=g) * 0.2).bfloat16()
    r = (torch.randn((n, A.HIDDEN), generator=g) * 0.2).bfloat16()
    rope = _rope(max(pasts) + 64)
    lists = A.make_selections(pasts, "topk", seed=6)
    gold = A.rank_golden(w, HEADS, x, r, batch.slots, pool, batch.tables.table, rope, lists)
    saved = ref.HEADS
    ref.HEADS = HEADS
    try:
        for b, (rid, past) in enumerate(batch.slots):
            rows = slice(A.TOKENS * b, A.TOKENS * (b + 1))
            blocks = -(-(past + A.TOKENS) // A.BLOCK_TOKENS)
            k_rows = R.gather_k_rows(pool, batch.tables.table, rid, blocks * A.BLOCK_TOKENS)
            part, _, qn, kn = ref.attention_partial(w, x[rows], r[rows], past, rope, k_rows,
                                                    [torch.sort(t).values for t in lists[rows]])
            assert torch.equal(qn.double(), gold.q[rows]) and torch.equal(kn.double(), gold.step_k[rows])
            rel = float((gold.staged[rows].double() - part.double()).norm() / part.double().norm())
            assert rel < 1e-3  # FP64 against FP32 softmax: rare BF16 / MXFP8 rounding flips at most
    finally:
        ref.HEADS = saved


def _token_keys(seed: int, past: int = 3000, q_scale: float = 0.6, k_scale: float = 1.0):
    batch = F.make_batch([past], seed=seed)
    g = torch.Generator().manual_seed(seed + 1)
    pool = (torch.randn(F.pool_shapes(batch.pool_pages)["k"], generator=g) * k_scale).to(torch.float8_e4m3fn)
    pool = pool.view(torch.uint8)
    q = (torch.randn((A.TOKENS, HEADS, A.HEAD_DIM), generator=g) * q_scale).to(torch.float8_e4m3fn).double()
    step = (torch.randn((A.TOKENS, A.HEAD_DIM), generator=g) * k_scale).to(torch.float8_e4m3fn).double()
    lists = A.make_selections([past], "uniform", seed=seed)
    rid, p = batch.slots[0]
    return q, A.selected_keys(pool, batch.tables.table, rid, p, step, lists), lists, (batch, pool, step)


@pytest.mark.parametrize("segments", (1, 2, 4, 8))
def test_segment_partials_merge_to_the_exact_softmax(segments):
    q, tk, _, _ = _token_keys(51)
    o, lse = A.exact_heads(q, tk)
    so, sl = A.exact_segments(q, tk, segments)
    assert so.shape[0] == segments
    merged = A.merge_exact(so, sl)
    assert (merged - o).abs().max() <= 1e-12 * o.abs().max()
    assert (torch.logsumexp(sl, 0) - lse).abs().max() <= 1e-12


def test_segments_follow_the_t_arm_tiles():
    assert [A.segment_tiles(g, 4, 16) for g in range(4)] == [(0, 4), (4, 8), (8, 12), (12, 16)]
    assert [A.segment_tiles(g, 8, 9) for g in range(8)] == [(0, 2), (2, 4), (4, 6), (6, 8), (8, 9), (9, 9), (9, 9),
                                                            (9, 9)]
    q, tk, _, _ = _token_keys(52, past=600)  # 38 visible blocks: tiles 0..4, later segments empty
    so, sl = A.exact_segments(q, tk, 8)
    assert bool(torch.isinf(sl[3:]).all()) and bool((so[3:] == 0).all())


def test_item_emulation_error_follows_the_softmax_spread():
    """E4M3 P is the item numerics' dominant error: about 2-3% of the head outputs when the softmax is flat over ~2K
    keys (logits of std 0.6), well under 1% when it is peaked (std ~10)."""

    for q_scale, bound in ((0.6, 4e-2), (6.0, 1e-2)):
        q, tk, _, _ = _token_keys(53, q_scale=q_scale)
        o, _ = A.exact_heads(q, tk)
        for g in (1, 2, 4, 8):
            rel = float((A.emulate_items(q, tk, g).double() - o).norm() / o.norm())
            assert rel < bound, (q_scale, g, rel)
    q, tk, _, _ = _token_keys(53)
    # with BF16 segment outputs the merge tree changes the numerics; with FP32 ones it stays below the final rounding
    assert not torch.equal(A.emulate_items(q, tk, 1, "bf16"), A.emulate_items(q, tk, 8, "bf16"))
    o, _ = A.exact_heads(q, tk)
    for g in (1, 8):
        rel = {f: float((A.emulate_items(q, tk, g, f).double() - o).norm() / o.norm()) for f in A.ITEM_FORMS}
        assert rel["fp32"] < rel["bf16"], (g, rel)  # FP32 tile and segment outputs drop their BF16 roundings
    assert A.policy_for(16).item_form == "segment_bf16" and A.policy_for(16, item_form="bf16").item_form == "bf16"


def _raw(t: torch.Tensor) -> bytes:
    """The little-endian bytes of a CPU tensor."""

    return bytes(t.contiguous().view(torch.uint8).flatten().tolist())


@pytest.mark.parametrize("segments", (1, 2, 8))
def test_item_emulation_matches_the_item_contract_reference(tmp_path, segments):
    """emulate_items against the item-numerics reference (tp7_batch_attn_item_ref.h, T arm) on the same inputs
    (lists in the records' owner-major order)."""

    import shutil
    import subprocess

    cxx = shutil.which("g++")
    here = Path(__file__).resolve().parent
    assert (here / "tp7_batch_attn_item_ref.h").is_file(), "the item-numerics reference is part of the tests"
    if cxx is None:
        pytest.skip("g++ not available")
    exe = tmp_path / "item_ref_driver"
    subprocess.run([cxx, "-std=c++17", "-O1", "-ffp-contract=off", f"-I{here}", "-o", str(exe),
                    str(Path(__file__).with_name("tp7_batch_attn_item_ref_driver.cpp"))], check=True)
    q, tk, lists, (batch, pool, step) = _token_keys(54, past=2900, q_scale=2.0)
    rid, past = batch.slots[0]
    sel = torch.full((A.TOKENS, A.TOP_K), -1, dtype=torch.int32)
    for j, ids in enumerate(lists):
        om = A.owner_major(ids)
        sel[j, : om.numel()] = om.int()
    q8 = torch.zeros((A.TOKENS, 19, A.HEAD_DIM), dtype=torch.uint8)
    q8[:, :HEADS] = q.float().to(torch.float8_e4m3fn).view(torch.uint8)
    hist = R.gather_k_rows(pool, batch.tables.table, rid, past)
    blob = b"".join(_raw(t) for t in (torch.tensor([1, HEADS, segments, past], dtype=torch.int32),
                                      torch.tensor([x.numel() for x in lists], dtype=torch.int32), sel,
                                      torch.tensor([A.SOFTMAX_C], dtype=torch.float32), q8,
                                      step.float().to(torch.float8_e4m3fn).view(torch.uint8), hist))
    (tmp_path / "in.bin").write_bytes(blob)
    for form in ("segment_bf16", "fp32"):
        subprocess.run([str(exe), str(tmp_path / "in.bin"), str(tmp_path / "out.bin"), form], check=True)
        raw = torch.frombuffer(bytearray((tmp_path / "out.bin").read_bytes()), dtype=torch.float32)
        want = raw[: A.TOKENS * 19 * A.VALUE_DIM].view(A.TOKENS, 19, A.VALUE_DIM)[:, :HEADS]
        got = A.emulate_items(q, tk, segments, form)
        assert torch.equal(got.view(torch.int32), want.contiguous().view(torch.int32))
    current = A.emulate_items(q, tk, segments)
    assert torch.equal(current, got) == (segments == 1)
    assert not torch.equal(current, A.emulate_items(q, tk, segments, "bf16"))


def test_rank_golden_exposes_the_emulation():
    pasts = [4087, 900]
    batch, pool = _batch(pasts, seed=23)
    w = _weights(33)
    n = A.TOKENS * len(pasts)
    g = torch.Generator().manual_seed(43)
    x = (torch.randn((n, A.HIDDEN), generator=g) * 0.2).bfloat16()
    r = (torch.randn((n, A.HIDDEN), generator=g) * 0.2).bfloat16()
    rope = _rope(max(pasts) + 64)
    lists = A.make_selections(pasts, "clustered", seed=7)
    gold = A.rank_golden(w, HEADS, x, r, batch.slots, pool, batch.tables.table, rope, lists, A.policy_for(n))
    rel = float((gold.emulated.double() - gold.staged.double()).norm() / gold.staged.double().norm())
    assert 0 < rel < 5e-2  # the item floor of flat random fixtures: about 3% (E4M3 P, MXFP8 O image)
    rows = A.combine_ranks([gold.staged, gold.staged], "staged")
    assert torch.equal(rows, ref.bf16_round(gold.staged.float() * 2))


def test_attention_gate():
    g = torch.Generator().manual_seed(9)
    golden = torch.randn((16, A.HIDDEN), generator=g)
    ok = A.attention_gate((golden * 1.01).bfloat16(), golden, 2, pure=golden.double())
    assert not ok.failures and ok.stats["attn_rel_l2_max"] < 0.02 and "attn_rel_l2_pure_max" in ok.stats
    noisy = golden.clone()
    noisy[8:] += torch.randn((8, A.HIDDEN), generator=g) * 0.1
    bad = A.attention_gate(noisy.bfloat16(), golden, 2)
    assert len(bad.failures) == 1 and "request 1" in bad.failures[0] and "absolute" in bad.failures[0]


def test_relative_gate_follows_the_contract_floor():
    """Relative gate: rel <= max(3%, 1.1 x floor) per request; the ratio kernel / floor is reported."""

    g = torch.Generator().manual_seed(10)
    golden = torch.randn((24, A.HIDDEN), generator=g)
    noise = torch.randn((24, A.HIDDEN), generator=g)
    floor_scale = torch.tensor([0.035, 0.035, 0.01]).repeat_interleave(8)[:, None]  # floors 3.5%, 3.5%, 1%
    emulated = golden + noise * floor_scale
    kernel = golden + torch.randn((24, A.HIDDEN), generator=g) * torch.tensor([0.036, 0.05, 0.028]).repeat_interleave(
        8)[:, None]
    rep = A.attention_gate(kernel, golden, 3, emulated=emulated, mode=A.GATE_RELATIVE)
    # request 0: 3.6% <= 1.1 x 3.5%; request 1: 5% > 3.85%; request 2: 2.8% <= max(3%, 1.1%)
    assert len(rep.failures) == 1 and "request 1" in rep.failures[0] and "relative" in rep.failures[0]
    assert abs(rep.stats["contract_floor_max"] - 0.035) < 2e-3 and rep.stats["ratio_to_floor_max"] > 2.5
    absolute = A.attention_gate(kernel, golden, 3, emulated=emulated)
    assert len(absolute.failures) == 2  # requests 0 and 1 exceed 3% absolutely
    with pytest.raises(ValueError):
        A.attention_gate(kernel, golden, 3, mode=A.GATE_RELATIVE)  # the relative gate needs the floor


def test_gate_mode():
    """Absolute on the service distribution (K x 1.0, topk; the history length does not enter), relative on the
    stress distributions."""
    assert A.gate_mode(k_scale=1.0, shape="topk") == A.GATE_ABSOLUTE
    assert A.gate_mode(k_scale=0.2, shape="topk") == A.GATE_RELATIVE
    assert A.gate_mode(k_scale=1.0, shape="clustered") == A.GATE_RELATIVE


# ============================================================================================ policy / counters
def test_policy_mirror_matches_the_seed_table_anchors():
    # ia_tp7m_policy.h static_asserts and the measured anchors
    assert [A.item_segments(n) for n in (16, 64, 72, 128, 136, 512)] == [8, 2, 2, 1, 1, 1]
    p = A.policy_from_dump({"n_tokens": 72, "item_segments": 2, "proj_tail_ksplits": 14, "oproj_group_tokens": 128})
    assert p == A.Policy(n_tokens=72, segments=2, tail_ksplits=14, oproj_group_tokens=128)
    with pytest.raises(ValueError):
        A.Policy(n_tokens=16, arm="U")
    with pytest.raises(ValueError):
        A.Policy(n_tokens=16, segments=3)


def test_counter_model_matches_the_abi_arrival_counts():
    m = A.counter_model(16, A.policy_for(16), "main")
    assert m[(A.CNT_ITEM_TICKET, 0)] == 148 and m[(A.CNT_X_READY, 0)] == 32  # item_ticket_arrivals(16, 8)
    assert m[(A.CNT_PROJ_UNIT, 16)] == 8 and (A.CNT_PROJ_UNIT + 1, 0) not in m
    assert m[(A.CNT_PV_IN, 15)] == 8 and m[(A.CNT_OPROJ_PAIR, 0)] == 56 and m[(A.CNT_O_IMAGE, 0)] == 16
    big = A.counter_model(512, A.policy_for(512), "main")
    assert big[(A.CNT_ITEM_TICKET, 0)] == 512 and (A.CNT_PROJ_UNIT + 3, 0) in big  # item_ticket_arrivals(512, 1)
    assert [big[(A.CNT_O_IMAGE, g)] for g in range(4)] == [128] * 4 and big[(A.CNT_PV_IN + 15, 31)] == 1
    tail = A.counter_model(136, A.policy_for(136), "tail", tail_heads=2)
    assert tail == {(A.CNT_PROJ_UNIT + p, h): 28 for p in range(2) for h in range(2)}


def _header(calls: dict[int, int], deltas: dict[int, dict[tuple[int, int], int]]) -> A.HeaderWords:
    counters = torch.zeros((A.MAX_B, A.COUNTER_LINES, A.COUNTER_LINE_WORDS), dtype=torch.int64)
    use = torch.zeros((A.MAX_B, A.GRID), dtype=torch.int64)
    for b, k in calls.items():
        use[b - 1] = k
        for (line, word), v in deltas[b].items():
            counters[b - 1, line, word] = v * k
    epoch = torch.full((A.GRID,), sum(calls.values()), dtype=torch.int64)
    return A.HeaderWords(counters, epoch, use, epoch.clone(), use.clone())


def test_header_check():
    d = {2: {(64, 0): 32, (39, 0): 148}, 9: {(64, 0): 144, (68, 5): 2}}
    before, after = _header({2: 3, 9: 1}, d), _header({2: 3, 9: 2}, d)
    rep = A.check_header(before, after, 9, "ok")
    assert rep.failures == [] and int(rep.delta[68, 5]) == 2
    stray = _header({2: 3, 9: 2}, d)
    stray.counters[1, 39, 0] += 1  # a call of B = 9 touched set B = 2
    assert any("counter sets of B = [2]" in f for f in A.check_header(before, stray, 9, "x").failures)
    drift = _header({2: 3, 9: 2}, d)
    drift.counters[8, 64, 0] += 5  # not delta x use count
    drift_before = _header({2: 3, 9: 1}, d)
    assert any("!= per-call delta" in f for f in A.check_header(drift_before, drift, 9, "x").failures)
    skew = _header({2: 3, 9: 2}, d)
    skew.epoch[7] += 1
    assert any("epoch" in f for f in A.check_header(before, skew, 9, "x").failures)
    moe = _header({2: 3, 9: 2}, d)
    moe.moe_use[8, 0] = 0
    assert any("MoE" in f for f in A.check_header(before, moe, 9, "x").failures)
    assert A.model_mismatch(rep.delta, {(64, 0): 144, (68, 5): 2}, "m") == []
    mm = A.model_mismatch(rep.delta, {(64, 0): 144}, "m")
    assert len(mm) == 1 and "line 68: 1 words (first 5)" in mm[0] and "(2, 0)" in mm[0]


# ============================================================================================ the bench's host side
def test_check_host_side_dry_run():
    """Every call of the 8-GPU bench through its host side on the CPU: geometry (index_key_capacity included), batches,
    block tables, request-table validation, selections and records."""

    from tests.inference.high_tps.msa_v2 import tp7_batch_attn_check as C

    rep = C.host_dry_run(["standin", "cells", "shapes", "evolution"])
    assert {k: v["calls"] for k, v in rep.items()} == {"standin": 4, "cells": 18, "shapes": 8, "evolution": 12}
    assert all(not v["errors"] for v in rep.values()), rep
    long = C.host_dry_run(["evolution"], evolution_tier=131072)["evolution"]  # the 128K tier of the schedule
    assert long["calls"] == 12 and not long["errors"], long
    with pytest.raises(ValueError):
        C.EvolutionSchedule(8192)


def test_request_geometry_bounds_the_key_words():
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import interface as tp7_batch
    from tests.inference.high_tps.msa_v2 import tp7_batch_attn_check as C

    geom, plan = C.standin_plan()
    assert geom.index_key_capacity >= max(tp7_batch.index_key_capacity_for(batch.pasts) for _, _, batch in plan)
    small = tp7_batch.BatchRequests(device="cpu", batch_capacity=geom.batch_capacity, max_requests=geom.max_requests,
                             max_context=geom.max_context, pool_pages=geom.pool_pages, index_key_capacity=1)
    with pytest.raises(ValueError, match="index key words"):
        C.host_load(small, plan[0][2], C.ModelConfig(), "topk", 500)


def test_collectives_use_nccl_types():
    """NCCL gathers no int16: the check compares bitwise through integer word views, and the dtype check refuses the
    types the NCCL process group does not take."""

    from tests.inference.high_tps.msa_v2 import tp7_batch_attn_check as C

    bf = torch.randn((3, 896)).bfloat16()
    v = C.bit_view(bf)
    assert v.dtype == torch.int32 and v.shape == (3, 448) and torch.equal(v.view(torch.bfloat16).view(torch.int16),
                                                                          bf.view(torch.int16))
    assert C.bit_view(torch.zeros((2, 3), dtype=torch.int16)).dtype == torch.uint8  # 6 bytes per row
    assert C.bit_view(torch.zeros((5, 256), dtype=torch.uint8)).dtype == torch.int32
    with pytest.raises(TypeError):
        C.check_nccl_dtype(torch.zeros(4, dtype=torch.int16))
    assert C.check_nccl_dtype(bf).dtype == torch.bfloat16
    assert all(C.check_nccl_dtype(torch.zeros(4, dtype=d)).dtype == d for d in C.NCCL_DTYPES)
    with pytest.raises(TypeError):
        A.gather_partials(torch.zeros(4, dtype=torch.int16), 1)
