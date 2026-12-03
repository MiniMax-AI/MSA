"""CPU self-tests of the rank-0 multi-request indexer reference (small sizes, no GPU).

They pin the reference to the single-request rules it restates: the selection-record layout against the publisher's
stable rank sort, the projection certificate, cache-update addressing on paged and contiguous block tables, the token
path / row-clear rules, the header-generation packet read rule (and that a stale bank defeats an epoch-derived
generation), the owner sum order and the B-evolution sequences.
"""

from __future__ import annotations

import struct

import pytest
import torch

from tests.inference.high_tps.msa_v2 import ia_moe_q8_dcp8_reference as dref
from tests.inference.high_tps.msa_v2 import tp7_batch_indexer_reference as ref


def _publish_rule(ids: list[int], visible: int, epoch: int) -> list[list[int]]:
    """The publisher's construction: keys (id & 7) << 24 | id >> 3 (pads 0xffffffff), rank = smaller keys + equal keys
    before, slots[rank] = key & 0xffffff; record words as the kernel packs them (uint32)."""

    keys = [((i & 7) << 24) | (i >> 3) for i in ids] + [0xFFFFFFFF] * (128 - len(ids))
    counts = [0] * 8
    slots = [0] * 132
    for tid, key in enumerate(keys[:len(ids)]):
        rank = sum(1 for j, k in enumerate(keys) if k < key or (k == key and j < tid))
        counts[key >> 24] += 1
        slots[rank] = key & 0xFFFFFF
    recs = [[counts[0] | counts[1] << 8 | counts[2] << 16 | counts[3] << 24,
             counts[4] | counts[5] << 8 | counts[6] << 16 | counts[7] << 24, len(ids) | visible << 8, epoch]]
    for r in range(1, 23):
        s = slots[6 * (r - 1):6 * r]
        recs.append([s[0] | s[1] << 16, s[2] | s[3] << 16, s[4] | s[5] << 16, epoch])
    return recs


@pytest.mark.parametrize("visible", [1, 37, 128, 129, 700, 8193, 65536])
def test_selection_records_match_publisher(visible: int) -> None:
    g = torch.Generator().manual_seed(visible)
    n = min(128, visible)
    ids = torch.randperm(visible, generator=g)[:n].sort().values
    got = ref.selection_records(ids, visible, 77).long() & 0xFFFFFFFF
    want = torch.tensor(_publish_rule(ids.tolist(), visible, 77), dtype=torch.int64)
    assert torch.equal(got, want)


def _e4m3_rows(g: torch.Generator, n: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    codes = torch.randint(0, 256, (n, k), generator=g, dtype=torch.int32).to(torch.uint8)
    codes = torch.where((codes & 0x7F) == 0x7F, codes - 1, codes)
    scales = torch.randint(118, 130, (n, k // 32), generator=g, dtype=torch.int32).to(torch.uint8)
    return codes, scales


def test_projection_certificate() -> None:
    g = torch.Generator().manual_seed(3)
    xc, xs = _e4m3_rows(g, 8, 256)
    wc, ws = _e4m3_rows(g, 32, 256)
    xq = dref.mx_dequant(xc, xs)
    exact, mass = ref.projection_exact(xq, dref.mx_dequant(wc, ws))
    rounded = exact.float().bfloat16()
    assert not bool(ref.projection_failures(rounded, exact, mass).any())
    # one BF16 step away from a value far from the midpoint: not certified
    bits = rounded.view(torch.int16).clone()
    bits[0, 0] += 1
    off = bits.view(torch.bfloat16)
    far = (exact[0, 0] - (off[0, 0].double() + rounded[0, 0].double()) / 2).abs() > mass[0, 0] * 2.0 ** -16
    assert bool(ref.projection_failures(off, exact, mass)[0, 0]) == bool(far)
    # an exact value on the midpoint of two BF16 neighbours certifies either neighbour
    lo = torch.tensor([[1.0]], dtype=torch.bfloat16)
    hi = (lo.view(torch.int16) + 1).view(torch.bfloat16)
    mid = (lo.double() + hi.double()) / 2
    for got in (lo, hi):
        assert not bool(ref.projection_failures(got, mid, torch.ones_like(mid)).any())


@pytest.mark.parametrize("past", [0, 7, 8, 15, 16, 505, 511, 2040, 2047, 131071, 131080])
def test_cache_update_addressing(past: int) -> None:
    g = torch.Generator().manual_seed(past)
    pages = 300
    rid = 5
    table = torch.full((8, pages), -1, dtype=torch.int32)
    table[rid] = torch.randperm(pages, generator=g).to(torch.int32)
    ring = torch.zeros(32, 128, dtype=torch.bfloat16)
    k = torch.randn(8, 128, generator=g).bfloat16()
    query = torch.randn(128, generator=g).bfloat16()
    up = ref.cache_update(ring, k, past, query, table, rid)
    assert sorted(up.ring_rows) == sorted((past + t) % 32 for t in range(8))
    if past % 16 >= 8:
        block = past // 16
        assert up.block == block and up.slot == int(table[rid, block // 32]) * 32 + block % 32
        # the block's 16 ring rows: rows written now plus rows of the step before (zero here)
        assert up.codes.shape == (4, 64) and up.scales.shape == (4, 8)
    else:
        assert up.block is None
    # contiguous table from page p0: slot = p0 * 32 + block (the single-request layout shifted)
    table[rid] = torch.arange(11, 11 + pages, dtype=torch.int32)
    for b in (0, 31, 32, past // 16):
        assert ref.block_slot(table, rid, b) == 11 * 32 + b


def test_gather_contiguous_equals_slice() -> None:
    pool = torch.randint(0, 256, (32 * 20, 4, 64), dtype=torch.int32).to(torch.uint8)
    table = torch.arange(3, 23, dtype=torch.int32)[None, :]
    got = ref.gather_blocks(pool, table, 0, 200)
    assert torch.equal(got, pool[3 * 32:3 * 32 + 200])


def test_path_and_row_rules() -> None:
    pasts = list(range(0, 64)) + list(range(2025, 2073)) + list(range(131040, 131100)) + [4087, 65520, 1048568]
    for past in pasts:
        hist = ref.histogram_rows(past)
        for n in (8, 16, 64, 512):
            for t in range(8):
                path = ref.token_path(past, t, n)
                if path in ("compact", "quarter"):
                    assert hist[t], (past, t)
                if path == "streaming":
                    assert ref.group_max_rows(past), (past, t)
                if path == "trivial":
                    assert not hist[t]
                if path == "quarter":
                    assert n <= 16 and 4096 <= ref.token_blocks(past, t) <= 8192
        assert ref.group_max_rows(past) == (past >= 131065)


def test_q_image_roundtrip() -> None:
    g = torch.Generator().manual_seed(9)
    q = torch.randn(128, 128, generator=g).bfloat16().float()
    image = ref.q_image(q)
    assert image.numel() == 9216
    codes, scales = dref.nvfp4_encode(q)
    assert torch.equal(ref.q_image_values(image), dref.nvfp4_decode(codes, scales))


def test_packet_read_rule_and_stale_bank() -> None:
    g = torch.Generator().manual_seed(11)
    rows = torch.randn(64, generator=g).bfloat16()
    rows_old = torch.randn(64, generator=g).bfloat16()
    epoch = 26
    pk = ref.packet_records(rows, epoch, generation=1)
    assert torch.equal(ref.read_packet(pk, epoch).view(torch.int16), rows.view(torch.int16))
    assert ref.read_packet(pk, epoch + 2) is None
    # a bank written four calls back with the epoch-derived generation of this call
    gen_old = ref.derived_generation(epoch)
    old = ref.stale_bank(rows_old, epoch, gen_old)
    assert ref.read_packet(old, epoch) is None  # its own header is four calls old
    # the new header lands before the new data records: the header-generation reader rejects the old records
    torn = old.clone()
    torn[ref.PACKET_DATA] = ref.packet_records(rows, epoch, 1 - gen_old)[ref.PACKET_DATA]
    assert ref.read_packet(torn, epoch) is None
    # an epoch-derived reader accepts them (the alias the B-evolution tests must provoke)
    rec = torn.long() & 0xFFFFFFFF
    assert all((int(rec[r, 3]) >> 31) == ref.derived_generation(epoch) for r in range(ref.PACKET_DATA))


def test_owner_rows_source_order() -> None:
    vals = [2.0 ** 20, 1.0, -(2.0 ** 20), 1.0, 0.5, 0.25, -0.5, 3.0]
    parts = torch.tensor(vals, dtype=torch.float32).bfloat16().view(8, 1)
    acc = 0.0
    for v in parts.flatten().float().tolist():
        acc = struct.unpack("f", struct.pack("f", acc + v))[0]
    assert float(ref.owner_rows(parts)[0]) == float(torch.tensor(acc).bfloat16())


def test_fp16_selection_rejects_fp32_scores_at_cutoff() -> None:
    # There are 119 free blocks and 118 slots. Block 119 wins in FP32, but ties 1..118
    # after production scaling and rounding. Even rounding with the DCP8 scale breaks this tie.
    visible, past = 129, 128 * 16
    q = torch.zeros(128, 128)
    q[:, 0], q[:, 16] = 1.0, 2.0 ** -12
    codes = torch.zeros(visible, 4, 64, dtype=torch.uint8)
    codes[:, :, 0] = 2  # E2M1 1.0 in dimension 0
    codes[119, :, 8] = 2  # one additional 1.0 in dimension 16
    scales = torch.full((visible, 4, 8), 0x38, dtype=torch.uint8)
    keys = dref.selection_keys_fp16(q, codes, scales, visible)
    old_keys = dref.selection_keys(q, codes, scales, visible)
    assert keys[0, 119] == keys[0, 118] and old_keys[0, 119] > old_keys[0, 118]
    expected = torch.cat((torch.arange(119), torch.arange(120, 129)))
    assert torch.equal(ref.expected_ids(keys, past, 0, 1, 9), expected)
    assert ref.selection_failure(expected, keys, past, 0, 1, 9) is None
    assert ref.selection_failure(ref.expected_ids(old_keys, past, 0, 1, 9), keys, past, 0, 1, 9)


def test_fp16_score_scale_clamp_and_zero_keys() -> None:
    assert struct.pack(">f", dref.TP7_SCORE_SCALE).hex() == "3e0293ee"
    maxima = torch.tensor([1.0, -0.0, 0.0, -float("inf"), float("inf"), float("nan"), 1e10, -1e10])
    expected = torch.tensor([0.1275634765625, 0.0, 0.0, -65504, 65504, -65504, 65504, -65504])
    assert torch.equal(dref.fp16_score_keys(maxima), dref.desc_key(expected))


def test_selection_margin_allows_near_ties_only() -> None:
    visible, t, past = 300, 0, 300 * 16 - 16
    g = torch.Generator().manual_seed(6)
    scores = (torch.rand(8, visible, generator=g, dtype=torch.float64) + 0.5).double()
    keys = dref.desc_key(scores.float())
    ids = ref.expected_ids(keys, past, t, 1, 9)
    assert ref.selection_margin_failure(ids, scores, past, t, 1, 9) is None
    nb, ne, _ = dref.force_plan(visible, 1, 9)
    free = [i for i in ids.tolist() if nb <= i < ne]
    rest = [i for i in range(nb, ne) if i not in free]
    worst = min(free, key=lambda i: float(scores[t, i]))
    best_rest = max(rest, key=lambda i: float(scores[t, i]))
    swapped = torch.tensor(sorted([i for i in ids.tolist() if i != worst] + [best_rest]))
    # the swap keeps best_rest and leaves worst out: fine while worst outscores it by less than their two margins
    near = scores.clone()
    near[t, best_rest] = near[t, worst] * (1 - ref.SCORE_MARGIN)
    assert ref.selection_margin_failure(swapped, near, past, t, 1, 9) is None
    far = scores.clone()
    far[t, best_rest] = far[t, worst] * (1 - 3 * ref.SCORE_MARGIN)
    assert "beyond the score margin" in ref.selection_margin_failure(swapped, far, past, t, 1, 9)
    no_local = torch.tensor(sorted([i for i in ids.tolist() if i != visible - 1] + [best_rest]))
    assert ref.selection_margin_failure(no_local, scores, past, t, 1, 9) == "forced window missing"
    assert ref.selection_margin_failure(torch.arange(4), scores, 64, t, 1, 9) == "trivial selection differs"


@pytest.mark.parametrize("sequence", ref.B_SEQUENCES)
def test_evolution_sequences(sequence: tuple[int, ...]) -> None:
    steps = ref.evolution(sequence, 96, seed=sum(sequence))
    assert [len(s) for s in steps] == list(sequence)
    for s in steps:
        assert len(set(s)) == len(s) and all(0 <= r < 96 for r in s)


def _small_call() -> "check.IndexCall":
    from tests.inference.high_tps.msa_v2 import tp7_batch_indexer_check as check

    g = torch.Generator().manual_seed(23)
    pasts, rids = [2048, 3004], [3, 1]  # past % 16 = 0 (no completed block) and 12 (completes block 187)
    wq, wq_s = _e4m3_rows(g, 2048, 7168)
    wk, wk_s = _e4m3_rows(g, 128, 7168)
    weights = {"idx_wq": wq, "idx_wq_scales": wq_s, "idx_wk": wk, "idx_wk_scales": wk_s,
               "input_gamma": (torch.randn(7168, generator=g) * 0.1).bfloat16(),
               "idx_q_gamma": (torch.randn(128, generator=g) * 0.1).bfloat16(),
               "idx_k_gamma": (torch.randn(128, generator=g) * 0.1).bfloat16(),
               "idx_compress_query": (torch.randn(128, generator=g) * 0.1).bfloat16()}
    pages = 16
    table = torch.full((4, 8), -1, dtype=torch.int32)
    perm = torch.randperm(pages, generator=g).to(torch.int32)
    table[3, :8] = perm[:8]
    table[1, :8] = perm[8:]
    angles = torch.rand(4096, 32, generator=g) * 6.28
    rope = torch.cat([angles.cos(), angles.sin()], 1)
    ki_codes = torch.randint(0, 256, (32 * pages, 4, 64), generator=g, dtype=torch.int32).to(torch.uint8)
    ki_scales = torch.randint(0x30, 0x48, (32 * pages, 4, 8), generator=g, dtype=torch.int32).to(torch.uint8)
    return check.IndexCall(pasts=pasts, rids=rids, x_idx=torch.randn(16, 7168, generator=g).bfloat16(),
                           weights=weights, rope=rope, block_table=table,
                           ring_before=(torch.randn(4, 32, 128, generator=g) * 0.5).bfloat16(),
                           ki_codes_before=ki_codes, ki_scales_before=ki_scales, force_begin=1, force_end=9, epoch=5)


def test_index_gates_accept_reference_and_catch_corruption() -> None:
    from tests.inference.high_tps.msa_v2 import tp7_batch_indexer_check as check

    call = _small_call()
    views = check.reference_views(call)
    rep = check.check_index_call(call, views)
    assert rep.failures == [], rep.failures
    assert rep.tokens == 16 and rep.exact_selections == 16
    # the eight-GPU form: no index input rows, no records, no histogram rows
    lean = check.IndexCall(**{**call.__dict__, "x_idx": None, "epoch": None})
    v = check.reference_views(call)
    v.records = v.hist_rows = v.group_rows = None
    assert check.check_index_call(lean, v).failures == []
    v.ids[9, 50] = -1
    assert any(f.startswith("selection") for f in check.check_index_call(lean, v).failures)

    def corrupt(mutate, gate: str) -> None:
        v = check.reference_views(call)
        mutate(v)
        r = check.check_index_call(call, v)
        assert any(f.startswith(gate) for f in r.failures), (gate, r.failures)

    def flip_qk(v):
        bits = v.qk.view(torch.int16)
        bits[3, 100] += 64

    def bad_ring(v):
        v.ring_after[0, 0, 0] = 1.0  # request id 0 is not in the call

    def bad_id(v):
        v.ids[9, 50] = (v.ids[9, 49] + v.ids[9, 50]) // 2 if int(v.ids[9, 50] - v.ids[9, 49]) > 1 else -1

    def bad_record(v):
        v.records[4, 12, 7, 1] ^= 1

    v = check.reference_views(call)
    flip_qk(v)
    r = check.check_index_call(call, v)
    assert r.other == 1 and r.source == "input rows"
    assert not any(f.startswith("q-image-cache page guard") for f in r.failures)
    corrupt(bad_ring, "q-image-cache page guard")
    corrupt(bad_id, "selection")
    def bad_block(v):
        slot = ref.block_slot(call.block_table, 1, 3004 // 16)
        v.ki_codes_after[slot, 2, 5] ^= 0x11

    corrupt(bad_record, "records")
    corrupt(bad_block, "q-image-cache request 1: completed block")
    # a NaN the step leaves alone (a poisoned ring row of a request outside the call) is unchanged; a changed NaN
    # payload is a change
    nan = torch.tensor(0x7FC0, dtype=torch.int16).view(torch.bfloat16)
    poisoned = check.IndexCall(**{**call.__dict__, "ring_before": call.ring_before.clone()})
    poisoned.ring_before[0] = nan
    v = check.reference_views(poisoned)
    assert check.check_index_call(poisoned, v).failures == []
    v.ring_after[0, 3, 0] = torch.tensor(0x7FC1, dtype=torch.int16).view(torch.bfloat16)
    failures = check.check_index_call(poisoned, v).failures
    assert any(f.startswith("q-image-cache page guard: 1 ring rows") for f in failures)


def test_score_report_bound() -> None:
    from tests.inference.high_tps.msa_v2 import tp7_batch_indexer_check as check

    call = _small_call()
    views = check.reference_views(call)
    b, past, rid = 1, call.pasts[1], call.rids[1]
    blocks = ref.request_blocks(past)
    codes = ref.gather_blocks(views.ki_codes_after, call.block_table, rid, blocks)
    scales = ref.gather_blocks(views.ki_scales_after, call.block_table, rid, blocks)
    q = ref.q_image_values(views.q_images[b])
    exact_keys = dref.selection_keys_fp16(q, codes, scales, blocks)
    rep = check.score_report(exact_keys, views.q_images[b], views.ki_codes_after, views.ki_scales_after,
                             call.block_table, rid, past)
    assert rep["pass"] and 0 < rep["max_r"] <= 2.0 ** -11, rep
    # A single FP32 ULP is enough to fail the key gate.
    s = check.key_to_score(exact_keys).clone()
    assert torch.equal(dref.desc_key(s), exact_keys)
    s.view(torch.int32)[3, 7] += 1
    rep = check.score_report(dref.desc_key(s), views.q_images[b], views.ki_codes_after, views.ki_scales_after,
                             call.block_table, rid, past)
    assert not rep["pass"] and rep["beyond"] == 1, rep


def test_validation_index_gate_reads_the_arena(monkeypatch) -> None:
    """The eight-GPU index gate (tp7_batch_validation._index_gate) on rank0's view of a call: the reference outputs
    placed in a layer arena at the header's offsets pass; a corrupted Q image or a selection without its local block
    fails."""
    from types import SimpleNamespace

    from tests.inference.high_tps.msa_v2 import tp7_batch_indexer_check as check
    from tests.inference.high_tps.msa_v2 import tp7_batch_validation as V

    call = _small_call()
    views = check.reference_views(call)
    max_context = 4096
    arena = torch.zeros(check.arena_offsets()["group_max"] + 16 * check.group_stride(max_context) * 4,
                        dtype=torch.uint8)
    placed = check.arena_views(arena, len(call.pasts), max_context)
    placed["qk"].copy_(views.qk)
    placed["q_images"].copy_(views.q_images)
    w = call.weights
    codes, scales = dref.mx_image(dref.gemma_norm(call.x_idx.float(), w["input_gamma"]))
    check.place_token_image(arena, codes, scales)
    assert all(torch.equal(a, b) for a, b in zip(check.token_image(arena, codes.shape[0]), (codes, scales)))
    tensors = {"arena": arena, "wq": w["idx_wq"], "wq_scales": w["idx_wq_scales"], "wk": w["idx_wk"],
               "wk_scales": w["idx_wk_scales"], "input_gamma": w["input_gamma"], "q_gamma": w["idx_q_gamma"],
               "k_gamma": w["idx_k_gamma"], "compress_query": w["idx_compress_query"]}
    st = SimpleNamespace(
        stack=SimpleNamespace(_layers=[SimpleNamespace(index={"tensors": tensors}, look=0)],
                              geometry={"max_context": max_context}),
        caches=[{"idx_tail": views.ring_after, "pool_ki": views.ki_codes_after,
                 "pool_ki_scales": views.ki_scales_after}],
        rope=call.rope, model=SimpleNamespace(idx_force_begin=call.force_begin, idx_force_end=call.force_end))
    batch = SimpleNamespace(pasts=call.pasts, req_ids=call.rids, tables=SimpleNamespace(table=call.block_table))
    before = {"idx_tail": call.ring_before, "pool_ki": call.ki_codes_before, "pool_ki_scales": call.ki_scales_before}
    monkeypatch.setattr(V.dist, "broadcast", lambda t, src: None)
    ctx = SimpleNamespace(rank=0)
    flat = views.ids.long()
    failures, stats = V._index_gate(ctx, st, batch, 0, flat, before, call.x_idx)
    assert failures == [] and stats["tokens"] == 16 and stats["selections_equal_exact"] == 16, (failures, stats)
    assert stats["projection"]["other"] == 0 and stats["projection"]["source"] == "kernel"
    assert stats["projection"]["xq_codes_off_rows"] == 0 and stats["projection"]["other_rows"] == 0
    assert V._index_gate(SimpleNamespace(rank=3), st, batch, 0, flat, before, None) == ([], {})
    placed["q_images"][1, 17] ^= 0x10
    failures, _ = V._index_gate(ctx, st, batch, 0, flat, before, None)
    assert any("q-image-cache request 1: Q image" in f for f in failures), failures
    placed["q_images"].copy_(views.q_images)
    t = 8 + 7  # request 1, row 7: drop its local (last visible) block for an unchosen one
    visible = ref.token_blocks(call.pasts[1], 7)
    row = [i for i in flat[t].tolist() if i != visible - 1]
    spare = next(i for i in range(1, visible) if i not in row)
    flat[t] = torch.tensor(sorted(row + [spare]))
    failures, _ = V._index_gate(ctx, st, batch, 0, flat, before, None)
    assert any("request 1 token 7: forced window missing" in f for f in failures), failures
