"""CPU checks of the TP7 multi-request layout model: request-table packing, derived per-request quantities, page-pool
addressing against a brute-force model, the contiguous-run view onto the single-request layout, the step's append
footprint, history generation and the constants shared with the extension headers."""

import json
import re
from pathlib import Path

import pytest
import torch

from tests.inference.high_tps.msa_v2 import tp7_batch_fixtures as F

REPO = Path(__file__).resolve().parents[4]
TP7 = REPO / "inference/high_tps/msa_v2/tp8/ia_moe_q8_tp7"


def _table(pasts, req_ids=None):
    return F.RequestTable(pasts, req_ids if req_ids is not None else list(range(len(pasts))))


def test_request_table_words_round_trip():
    rt = _table([4087, 131072, 15, 1048568], [7, 3, 60, 0])
    w = rt.words()
    assert w.dtype == torch.int32 and w.numel() == F.RT_WORDS == 132
    assert int(w[F.RT_N_TOKENS]) == 32 and int(w[F.RT_N_REQUESTS]) == 4
    assert w[F.RT_RESERVED:F.RT_RESERVED + 2].tolist() == [0, 0]
    assert w[F.RT_PAST:F.RT_PAST + 4].tolist() == [4087, 131072, 15, 1048568]
    assert w[F.RT_REQ_ID:F.RT_REQ_ID + 4].tolist() == [7, 3, 60, 0]
    assert w[F.RT_PAST + 4:F.RT_REQ_ID].abs().sum() == 0 and w[F.RT_REQ_ID + 4:].abs().sum() == 0
    back = F.RequestTable.from_words(w)
    assert back.pasts == rt.pasts and back.req_ids == rt.req_ids
    words = torch.zeros(2, F.RT_WORDS, dtype=torch.int32)  # parity double buffer
    words[1] = w
    assert F.RequestTable.from_words(words[1]).pasts == rt.pasts


@pytest.mark.parametrize("bad", [dict(pasts=[], ids=[]), dict(pasts=[1] * 65, ids=list(range(65))),
                                 dict(pasts=[1, 2], ids=[3, 3]), dict(pasts=[-1], ids=[0])])
def test_request_table_rejects(bad):
    with pytest.raises(ValueError):
        F.RequestTable(bad["pasts"], bad["ids"])


def test_derived_quantities_match_brute_force():
    for past in [0, 7, 8, 15, 16, 4087, 131060, 131068, 131072, 131080, 131167, 1048568]:
        rt = _table([past, 1])
        i = rt.info(0)
        assert i.ctx == past + 8 and i.first_row == 0 and rt.info(1).first_row == 8
        assert i.blocks == len({p // 16 for p in range(past + 8)})
        for j, sel in enumerate(i.selections):
            visible = (past + j) // 16 + 1  # blocks holding positions 0 .. past + j
            assert sel == min(128, visible)
        assert i.score_stride % 8 == 0 and i.blocks <= i.score_stride < i.blocks + 8
        assert i.long == all((past + j) // 16 + 1 > F.LONG_MIN_BLOCKS for j in range(8))
    rt = _table([131068, 4087, 1048568])
    assert rt.positions().tolist()[:9] == [131068 + j for j in range(8)] + [4087]
    pre = rt.score_work_prefix()
    assert pre[0] == 0 and pre[-1] == sum(F.ceil_div(4 * rt.info(b).blocks, 128) for b in range(3))


def test_derived_quantities_match_the_batched_header_asserts():
    # the static_assert values of request_table.h (blocks_of, row_blocks, selection_count, score_stride, is_long)
    info = lambda past: _table([past, 1]).info(0)
    assert (info(0).blocks, info(8).blocks, info(9).blocks) == (1, 1, 2)
    assert info(7).selections[0] == 1 and info(8).selections[7] == 1 and info(8).selections[8 - 8] == 1
    assert _table([8, 1]).info(0).selections == tuple(min(128, (8 + t + 16) // 16) for t in range(8))
    assert info(4096).selections[0] == 128 and info(100).selections[3] == 7
    assert info(4088).score_stride == 256 and info(4089).score_stride == 264
    assert F.ceil_div(info(4088).blocks, F.PAGE_BLOCKS) == 8 and F.ceil_div(info(4089).blocks, F.PAGE_BLOCKS) == 9
    assert not info(8192 * 16 - 16).long and info(8192 * 16).long


def test_long_threshold_is_per_request():
    # a request is long iff its first token already sees more than 8192 blocks
    edge = 8192 * 16 - 16  # (past + 16) // 16 == 8192 -> not long
    assert not _table([edge, 0]).info(0).long
    assert _table([edge + 16, 0]).info(0).long


def _permuted(max_requests=6, max_context=4096 + 600, pool=80, seed=3):
    bt = F.BlockTables(max_requests, max_context, pool)
    ctx = {r: 1000 + 700 * r for r in range(max_requests)}
    bt.allocate(ctx, mode="permuted", seed=seed)
    return bt, ctx


def test_pool_addressing_is_a_bijection_onto_the_pool():
    bt, ctx = _permuted()
    rows, blocks, ring = {}, {}, set()
    for rid, c in ctx.items():
        for pos in range(c):
            r = F.k_row(bt.table, rid, pos)
            assert r not in rows, "two (request, position) pairs share a K row"
            rows[r] = (rid, pos)
            page = int(bt.table[rid, pos // 512])
            assert r == page * 512 + pos % 512  # the page holds 512 consecutive positions
        for blk in range(F.ceil_div(c, 16)):
            for cen in range(4):
                k = F.ki_row(bt.table, rid, blk, cen)
                assert k not in blocks
                blocks[k] = (rid, blk, cen)
                assert k // (32 * 4) == int(bt.table[rid, blk // 32])  # same page number as the K pool
        for pos in range(c - 40, c):
            ring.add(F.ring_row(rid, pos))
    assert max(rows) < F.pool_shapes(bt.pool_pages)["k"][0]
    assert max(blocks) < F.pool_shapes(bt.pool_pages)["ki"][0] * 4
    assert len(ring) == len(ctx) * 32
    with pytest.raises(IndexError):
        F.k_row(bt.table, 0, bt.table.shape[1] * 512 - 1)  # beyond the allocated pages


def test_gather_through_tables_reproduces_each_request():
    bt, ctx = _permuted(seed=11)
    pages = bt.pool_pages
    pool = torch.zeros(F.pool_shapes(pages)["k"], dtype=torch.int32)
    for rid, c in ctx.items():  # write (rid, pos) markers through the table
        for pos in range(c):
            pool[F.k_row(bt.table, rid, pos), 0, 0] = rid * 10_000_000 + pos
    for rid, c in ctx.items():  # gather back
        idx = torch.tensor([F.k_row(bt.table, rid, p) for p in range(c)])
        got = pool[idx, 0, 0]
        assert torch.equal(got, rid * 10_000_000 + torch.arange(c, dtype=torch.int32))


def test_contiguous_run_view_equals_single_request_layout():
    max_context, first = 5000, 3
    bt = F.BlockTables(4, max_context, 64)
    bt.allocate({2: max_context + 8}, mode="contiguous", first_page=first)
    sh = F.pool_shapes(64)
    k = torch.arange(sh["k"][0], dtype=torch.int32).view(-1, 1, 1).expand(sh["k"]).contiguous()
    ki = torch.arange(sh["ki"][0], dtype=torch.int32).view(-1, 1, 1).expand(sh["ki"]).contiguous()
    kis = torch.arange(sh["ki_scales"][0], dtype=torch.int32).view(-1, 1, 1).expand(sh["ki_scales"]).contiguous()
    rows, blocks = 128 * F.ceil_div(F.ceil_div(max_context + 8, 16), 8), F.ceil_div(max_context + 8, 16)
    v = F.contiguous_views(k, ki, kis, first, rows, blocks)
    for pos in [0, 1, 511, 512, 4999, max_context + 7]:
        assert int(v["cache"][pos, 0, 0]) == F.k_row(bt.table, 2, pos) == first * 512 + pos
    for blk in [0, 31, 32, blocks - 1]:
        assert int(v["idx_cache"][blk, 0, 0]) == F.block_slot(bt.table, 2, blk) == first * 32 + blk
        assert int(v["idx_cache_scales"][blk, 0, 0]) == first * 32 + blk
    assert v["cache"].shape[0] == rows and v["idx_cache"].shape[0] == blocks


def test_step_append_footprint():
    for past in range(0, 2048):
        a = F.appended_rows(past)
        assert a["pages"] == sorted({p // 512 for p in range(past, past + 8)})
        assert len(a["pages"]) == (2 if past % 512 > 504 else 1)
        done = [b for b in range((past + 8) // 16) if b >= past // 16]  # blocks completed by this step's rows
        assert (a["completed_block"] is not None) == bool(done)
        if done:
            assert a["completed_block"] == done[-1] and len(done) == 1


def test_make_pasts_covers_residues_and_forced_cases():
    for tier in (4096, 131072, 1048576):
        pasts = F.make_pasts(tier, 64, seed=5)
        assert all(tier - 8 - 512 - 16 < p <= tier - 8 for p in pasts)
        res = {p % 16 for p in pasts}
        assert res == set(range(16))
        assert {7, 8, 15} <= {p % 16 for p in pasts[:3]}
        assert all(505 <= p % 512 <= 511 for p in pasts[3:6])
    assert F.make_pasts(4096, 8, seed=1) == F.make_pasts(4096, 8, seed=1)
    lens = F.accept_lengths(64, seed=2)
    assert all(1 <= x <= 8 for x in lens) and len(set(lens)) > 1


def test_block_table_checks():
    bt = F.BlockTables(4, 4096, 32)
    bt.allocate({0: 4096, 1: 100}, mode="permuted", seed=1)
    assert bt.check(_table([4088, 90], [0, 1])) == []
    assert any("not allocated" in e for e in bt.check(_table([4088, 2000], [0, 1])))
    assert any("outside the table" in e for e in bt.check(_table([10, 10], [0, 9])))
    assert any("outside 2.." in e for e in bt.check(_table([10], [0])))
    with pytest.raises(ValueError):
        bt.allocate({0: 4096, 1: 4096, 2: 4096, 3: 4096 * 2}, mode="permuted")


def test_bias0_layers_zero_only_routed_bias():
    class Model:
        dense_ffn_layers = (0, 1)

    layers = [{"bias": torch.ones(4), "router": torch.ones(2)} for _ in range(4)]
    z = F.Bias0Layers(layers, Model(), 0.0)
    assert len(z) == 4
    assert torch.equal(z[0]["bias"], torch.ones(4)) and torch.equal(z[1]["bias"], torch.ones(4))
    assert torch.equal(z[2]["bias"], torch.zeros(4)) and torch.equal(z[3]["bias"], torch.zeros(4))
    assert torch.equal(layers[2]["bias"], torch.ones(4)), "the source layer must not be modified"
    assert F.distinct_experts(torch.tensor([[1, 2, 3, 4], [4, 5, 6, 1]])) == 6


def _header_constants(path: Path) -> dict[str, int]:
    text = path.read_text()
    out = {}
    for name, value in re.findall(r"constexpr\s+int\s+(k\w+)\s*=\s*([0-9]+)\s*;", text):
        out[name] = int(value)
    return out


def test_constants_match_the_extension_headers():
    c = _header_constants(TP7 / "csrc/include/sm103/batch_layout.h")
    assert c["kTokensPerRequest"] == F.TOKENS_PER_REQUEST and c["kMaxB"] == F.MAX_REQUESTS
    assert F.TOKEN_CAPACITY == F.TOKENS_PER_REQUEST * F.MAX_REQUESTS == 512
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7 import interface as tp7

    assert (tp7.BLOCK_TOKENS, tp7.TOP_K_BLOCKS, tp7.INDEX_RING, tp7.HEAD_DIM) == \
        (F.BLOCK_TOKENS, F.TOP_K_BLOCKS, F.INDEX_RING, F.HEAD_DIM)
    assert (tp7.INDEX_CENTROIDS, tp7.INDEX_CACHE_BYTES, tp7.INDEX_CACHE_SCALE_BYTES) == \
        (F.INDEX_CENTROIDS, F.INDEX_CODE_BYTES, F.INDEX_SCALE_BYTES)
    assert F.K_PAGE_BYTES == 131072 and F.KI_PAGE_BYTES == 8192 and F.KI_SCALE_PAGE_BYTES == 1024
    assert F.PAGE_BLOCKS * 4 == F.SCORE_TILE_ROWS  # one SCORE tile of index-key rows = one page


def test_batched_request_table_header_when_present():
    header = REPO / "inference/high_tps/msa_v2/tp8/ia_moe_q8_tp7_batch/csrc/common/include/sm103/request_table.h"
    if not header.exists():
        pytest.skip("the batched module's request_table.h is not written yet")
    text = header.read_text()
    m = re.search(r"struct\s+RequestTableTp7\s*{(.*?)};", text, re.S)
    assert m, "RequestTableTp7 not found"
    fields = re.findall(r"int32_t\s+(\w+)(?:\[(\w+)\])?\s*;", m.group(1))
    words, layout = 0, {}
    for name, count in fields:
        layout[name] = words
        words += 1 if not count else (F.MAX_REQUESTS if count == "kMaxB" else int(count))
    assert words == F.RT_WORDS
    assert (layout["n_tokens"], layout["n_requests"], layout["past"], layout["req_id"]) == \
        (F.RT_N_TOKENS, F.RT_N_REQUESTS, F.RT_PAST, F.RT_REQ_ID)


# --------------------------------------------------------------------------------------------- the module's host side
BATCH = REPO / "inference/high_tps/msa_v2/tp8/ia_moe_q8_tp7_batch"


def _requests(**kw):
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import interface as I

    geometry = {"device": "cpu", "batch_capacity": 8, "max_requests": 16, "max_context": 8192, "pool_pages": 64,
                "index_key_capacity": 10 ** 6}
    geometry.update(kw)
    return I, I.BatchRequests(**geometry)


def test_batch_requests_pack_the_request_table():
    I, r = _requests()
    slots = [(7, 4087), (3, 15), (12, 8190)]
    assert torch.equal(I.BatchRequests.pack(slots), F.RequestTable([p for _, p in slots], [q for q, _ in slots]).words())
    r.write(1, slots)
    assert torch.equal(r.words[1], F.RequestTable([4087, 15, 8190], [7, 3, 12]).words())
    assert r.words[0].abs().sum() == 0
    assert r.positions[1, :24].tolist() == F.RequestTable([4087, 15, 8190], [7, 3, 12]).positions().tolist()
    assert r.positions[1, 24:].abs().sum() == 0 and r.positions.shape == (2, 64)
    r.write_pages(3, [5, 9])
    assert r.block_tables[3].tolist() == [5, 9] + [-1] * (I.table_pitch(8192) - 2)
    for bad in ([(1, 1)] * 2, [(16, 1)], [(1, 8193)], [(i, 0) for i in range(9)]):
        with pytest.raises(ValueError):
            r.write(0, bad)
    with pytest.raises(ValueError):
        r.write_pages(3, [64])


def test_validate_requests_content_checks():
    I, r = _requests()
    b = F.make_batch([4087, 600, 509], seed=9, max_requests=16, max_context=8192, pool_pages=64)
    F.write_batch(r, 0, b)
    r.validate_requests(0)
    with pytest.raises(ValueError, match="request slots, got 1"):
        r.write(1, b.slots[:1])  # one request is served by the single-request stack
    # the page a step writes may not be another request's page; history pages only with allow_shared_history
    rid1 = b.req_ids[1]
    pages0, pages1 = b.pages(0), b.pages(1)
    r.write_pages(rid1, [pages0[0], pages1[1]])  # request 1 (past 600) writes its logical page 1 only
    r.validate_requests(0, allow_shared_history=True)
    with pytest.raises(ValueError, match="more than one request"):
        r.validate_requests(0)
    r.write_pages(rid1, [pages1[0], pages0[-1]])  # the page request 0 writes (positions 4087 .. 4094)
    with pytest.raises(ValueError, match="it writes"):
        r.validate_requests(0, allow_shared_history=True)
    r.write_pages(rid1, [])
    with pytest.raises(ValueError, match="unallocated"):
        r.validate_requests(0)
    F.write_batch(r, 0, b)
    r.positions[0, 3] += 1
    with pytest.raises(ValueError, match="positions"):
        r.validate_requests(0)
    _, small = _requests(index_key_capacity=I.index_key_capacity_for(b.pasts) - 1)
    F.write_batch(small, 0, b)
    with pytest.raises(ValueError, match="index key words"):
        small.validate_requests(0)


def test_host_helpers_match_the_layout_model():
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import interface as I

    for past in (0, 7, 8, 504, 505, 4087, 131072, (1 << 20) - 8):
        assert I.table_pitch(past) == F.table_pitch(past)
        assert I.score_stride(past) == F.RequestTable([past], [0]).info(0).score_stride
        assert I.index_key_words(past) == 8 * I.score_stride(past)
    s = I.pool_shapes(10, 5)
    assert (s["cache"], s["pool_ki"], s["pool_ki_scales"]) == (F.pool_shapes(10)["k"], F.pool_shapes(10)["ki"],
                                                               F.pool_shapes(10)["ki_scales"])
    assert s["idx_tail"] == (5, 32, 128)
    c0 = I.allocate_paged_caches(0, torch.device("cpu"), layers=2, pool_pages=3, max_requests=4)
    c1 = I.allocate_paged_caches(1, torch.device("cpu"), layers=2, pool_pages=3, max_requests=4)
    assert len(c0) == 2 and c0[0]["cache"] is None and c0[0]["idx_tail"].dtype == torch.bfloat16
    assert c1[1]["cache"].shape == (1536, 1, 256) and c1[1]["pool_ki"] is None


def test_constants_match_the_batched_headers():
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import interface as I

    inc = BATCH / "csrc/common/include/sm103"
    c = {**_header_constants(inc / "batch_layout.h"), **_header_constants(inc / "request_table.h"),
         **_header_constants(inc / "slot_layout.h")}
    assert (c["kTokensPerRequest"], c["kMaxB"], c["kBlockTokens"], c["kPageBlocks"]) == \
        (I.TOKENS_PER_REQUEST, I.MAX_REQUESTS, I.BLOCK_TOKENS, I.PAGE_BLOCKS)
    assert c["kTailRingSlots"] == I.INDEX_RING and c["kTailMaxHeads"] == I.TAIL_MAX_HEADS
    words = re.search(r"constexpr int kWordNTokens = (\d+), kWordNRequests = (\d+), kWordPast = (\d+), "
                      r"kWordReqId = 4 \+ kMaxB;", (inc / "request_table.h").read_text())
    assert words and tuple(map(int, words.groups())) == (I.WORD_N_TOKENS, I.WORD_N_REQUESTS, I.WORD_PAST)
    assert c["kScoreStrideAlign"] == I.SCORE_STRIDE_ALIGN
    assert I.WORD_REQ_ID == 4 + c["kMaxB"] and I.REQUEST_TABLE_WORDS == F.RT_WORDS
    assert (c["kPoolMin"], c["kPoolDefault"]) == (3, 4)


def test_schedule_and_weight_split_are_the_single_request_stacks():
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7 import interface as tp7
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import interface as I

    assert I._index_schedule is tp7._index_schedule and I._repartition is tp7._repartition
    assert I.IA_PLAN_TENSORS is tp7.IA_PLAN_TENSORS
    assert set(I._MOE_MXFP8_REQUIRED) | set(I._SHARED_EXPERT) == set(tp7.MOE_PLAN_TENSORS)


def test_build_specs_of_the_batched_extensions():
    from inference.high_tps.msa_v2 import _build
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import segments as S
    from tests.inference.high_tps.msa_v2 import tp7_batch_test_ext as X

    plan = _build._module_spec("ia_moe_q8_tp7_batch")  # the plan extension: host API and packers, no layer kernel
    full = _build._module_spec(X.KERNELS)  # the whole-range kernel instances
    assert plan.csrc == full.csrc == "tp8/ia_moe_q8_tp7_batch" and X.EXTENSION not in _build._MODULES
    assert plan.op_roots == ("idx", "common") and "common/api/api_kernels.cpp" not in plan.api_parts
    assert full.op_roots == ("moe", "attn", "idx", "common")  # kernel roots, then common
    assert full.api_parts == ("common/api/api_kernels.cpp",) and "common/src/segment_info.cu" in full.sources
    for s in S.SEGMENTS:  # a segment's copies of the three kernels, then common
        seg = _build._module_spec(s.extension)
        assert seg.op_roots == (f"moe_{s.name}", f"idx_{s.name}", f"attn_{s.name}", "common")
        assert seg.api == full.api and seg.api_parts == full.api_parts
    host, cuda, include = _build._module_files("ia_moe_q8_tp7_batch")
    k_host, k_cuda, k_include = _build._module_files(X.KERNELS)
    assert all(p.is_file() for p in (*host, *cuda, *k_host, *k_cuda))
    assert all(d.is_dir() for d in (*include, *k_include))
    # the test-only units live under tests/ and extend the plan and whole-range kernel sources there
    test_host, test_cuda, test_include = X.stack_test_files()
    test_only = {X.TEST_BINDING, *X.TEST_HOST, *X.TEST_CUDA}
    assert all(p.is_file() for p in (*test_host, *test_cuda)) and all(d.is_dir() for d in test_include)
    assert test_host[0] == X.TEST_BINDING and set(host[1:]) | set(k_host[1:]) < set(test_host)
    assert set(cuda) | set(k_cuda) < set(test_cuda)
    assert test_only == set(test_host) - set(host) - set(k_host) | set(test_cuda) - set(cuda) - set(k_cuda)
    assert all(X.TEST_CSRC in p.parents for p in test_only) and not list(X.CSRC.rglob("*test*"))
    assert test_include == [*dict.fromkeys([*k_include, *include]), X.CSRC / "common/api"]
    one = _build._module_spec("ia_moe_q8_tp7")  # the single-request modules keep their flat csrc/
    assert one.api_parts == () and one.op_roots == ()
    # the module's csrc/ holds op roots only (csrc/<op>/{api,src,include}) and its READMEs
    csrc = _build._ROOT / plan.csrc / "csrc"
    assert {p.name for p in csrc.iterdir() if p.is_file()} <= {"README.md", "README.zh-CN.md"}
    for root in (p for p in csrc.iterdir() if p.is_dir()):
        assert {d.name for d in root.iterdir() if d.is_dir()} <= {"api", "src", "include", "templates"}, root.name


def test_binding_units_register_every_part_once():
    from tests.inference.high_tps.msa_v2.tp7_batch_test_ext import TEST_CSRC

    api = [BATCH / "csrc/common/api", TEST_CSRC / "common/api"]  # the stack's units, then the test-only units
    text = {p.name: p.read_text() for d in api for p in d.glob("*.cpp")}
    defs = {}
    for name, body in text.items():
        for fn in re.findall(r"^void (tp7b_register_\w+)\([^;{]*\)\s*\{", body, re.MULTILINE):
            assert fn not in defs, f"{fn} defined twice"
            defs[fn] = name
    assert {"tp7b_register_slab", "tp7b_register_attn", "tp7b_register_indexer", "tp7b_register_moe",
            "tp7b_register_kernels", "tp7b_register_slab_test", "tp7b_register_moe_test"} <= set(defs)
    calls = {n: re.findall(r"(tp7b_register_\w+)\(m\)", text[n])
             for n in ("api_module.cpp", "api_kernel_module.cpp", "api_test_module.cpp")}
    plan = ["tp7b_register_slab", "tp7b_register_attn", "tp7b_register_indexer", "tp7b_register_moe"]
    assert calls["api_module.cpp"] == plan and calls["api_kernel_module.cpp"] == ["tp7b_register_kernels"]
    assert calls["api_test_module.cpp"] == plan + ["tp7b_register_kernels", "tp7b_register_slab_test",
                                                   "tp7b_register_moe_test"]
    for n in calls:  # every binding unit exports the layout constants once
        assert text[n].count("tp7b::register_layout_constants(m);") == 1, n
    assert all(t.count("PYBIND11_MODULE") <= 1 for t in text.values())


def test_batch_layers_drop_only_the_dense_shared_expert():
    class Model:
        dense_ffn_layers = (0,)

    layers = [{"bias": torch.ones(2), **{k: torch.zeros(1) for k in F.SHARED_EXPERT}} for _ in range(2)]
    z = F.BatchLayers(layers, Model())
    assert not set(F.SHARED_EXPERT) & set(z[0]) and set(F.SHARED_EXPERT) <= set(z[1])
    assert torch.equal(z[1]["bias"], torch.zeros(2)) and torch.equal(z[0]["bias"], torch.ones(2))
    assert set(F.SHARED_EXPERT) <= set(F.BatchLayers(layers, Model(), dense_shared=True)[0])


def test_mixed_batches_and_paged_prefix():
    pasts = F.mixed_pasts([(1, 1 << 20), (7, 4096)], seed=3)
    assert len(pasts) == 8 and pasts[0] > (1 << 20) - 600 and {7, 8, 15} <= {p % 16 for p in pasts[1:4]}
    b = F.make_batch(F.mixed_pasts([(2, 4096), (6, 8192)], seed=1), seed=5)
    assert len(set(b.req_ids)) == 8 and b.req_ids != sorted(b.req_ids)
    assert sum(len(b.pages(i)) for i in range(8)) == b.pool_pages - 3
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import interface as I
    from tests.inference.high_tps.msa_v2 import ia_moe_q8_dcp8_reference as ref

    c0 = I.allocate_paged_caches(0, torch.device("cpu"), layers=1, pool_pages=b.pool_pages, max_requests=b.max_requests)
    rope = torch.randn(9000, 64)
    w = {"idx_k_gamma": torch.randn(128).bfloat16() * 0.1, "idx_compress_query": torch.randn(128).bfloat16() * 0.1}
    F.fill_paged_prefix(c0, 0, b, rope=rope, index_weights=lambda layer: w)
    rid, past = b.slots[0]
    ring = c0[0]["idx_tail"][rid]
    part = range(past - past % 16, past)
    assert all(bool(ring[p & 31].ne(0).any()) for p in part)
    blk = past // 16 - 1  # the last completed block: its keys are those of its own rows
    codes = c0[0]["pool_ki"][F.block_slot(b.tables.table, rid, blk)]
    assert bool(codes.ne(0).any())
    F.poison_paged_pools(c0, 0, b)
    assert int(c0[0]["pool_ki"][F.block_slot(b.tables.table, rid, past // 16)][0, 0]) == F.E4M3_NAN
    assert torch.equal(c0[0]["pool_ki"][F.block_slot(b.tables.table, rid, blk)], codes)
    assert all(bool(ring[p & 31].ne(0).any()) and not bool(ring[p & 31].isnan().any()) for p in part)
    torch.manual_seed(0)
    keys = ref.bf16_round(torch.randn(16, 16, 128))
    q = ref.bf16_round(torch.randn(128) * 0.3)
    cc, ss = F._compress_blocks(keys, q)
    for i in range(16):
        c1, s1 = ref.compress_block(keys[i], q)
        assert torch.equal(c1, cc[i]) and torch.equal(s1, ss[i])


# --------------------------------------------------------------------------------------------- request-count segments
def test_segments_match_the_header_and_partition_the_batches():
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import segments as S

    text = (BATCH / "csrc/common/include/sm103/segments.h").read_text()
    table = re.search(r"kSegments\[\] = \{(.*?)\};", text, re.DOTALL).group(1)
    pairs = [(int(a), F.MAX_REQUESTS if b == "kMaxB" else int(b)) for a, b in re.findall(r"\{(\d+), (\w+)\}", table)]
    assert pairs == [(s.b_min, s.b_max) for s in S.SEGMENTS]
    covered = [b for s in S.SEGMENTS for b in range(s.b_min, s.b_max + 1)]
    assert covered == list(range(2, F.MAX_REQUESTS + 1))  # a partition: one writer per request count
    assert [S.segment_of(b) for b in (2, 4, 5, 8, 9, 16, 17, 32, 33, 64)] == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    for bad in (1, 65):
        with pytest.raises(ValueError):
            S.segment_of(bad)


def test_segment_directories_hold_their_own_copies():
    from inference.high_tps.msa_v2 import _build
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import segments as S
    from tests.inference.high_tps.msa_v2 import tp7_batch_segment_manifest as M

    assert [s.name for s in S.SEGMENTS] == ["b2_4", "b5_8", "b9_16", "b17_32", "b33_64"]
    for s in S.SEGMENTS:
        for kernel in M.KERNEL_SOURCES:
            header = (M.CSRC / M.root(s, kernel) / "include/sm103/segment.h").read_text()
            assert f"kThisSegment = {s.index};" in header and header == M.segment_header(s)
        spec = _build._module_spec(s.extension)
        assert spec.csrc == "tp8/ia_moe_q8_tp7_batch" and spec.api_parts == _build._module_spec(
            "ia_moe_q8_tp7_batch_full").api_parts
        assert spec.op_roots == M.segment_roots(s)  # the segment's roots before common
        own = [f for f in spec.sources if not f.startswith("common/")]
        assert sorted(own) == sorted(M.segment_translation_units(s))
        host, cuda, include = _build._module_files(s.extension)
        assert all(p.is_file() for p in (*host, *cuda)) and all(d.is_dir() for d in include)
    # each segment holds its own specialized copy of every listed source (it may differ from the kernel root, never go
    # missing) and the segment.h of its range
    differences = M.check()
    assert not [f for files in differences.values() for f in files if f.endswith((" (missing)", "segment.h"))]
    for s in S.SEGMENTS:
        for kernel, spec in M.KERNEL_SOURCES.items():
            root = M.CSRC / M.root(s, kernel)
            names = [f"src/{f}" for f in spec["src"]] + [f"include/sm103/{f}" for f in M.kernel_headers(kernel)]
            assert names and all((root / f).is_file() and (root / f).stat().st_size > 0 for f in names), root
    bad = M.gate(differences)
    assert not bad, f"segment copies missing or segment.h wrong: {bad[:6]}"
    base = (BATCH / "csrc/common/include/sm103/segment.h").read_text()
    assert "kThisSegment = -1;" in base and "using ThisRange = FullRange;" in base


def test_batch_requests_remember_the_host_written_batch():
    I, r = _requests()
    assert r.host_requests == [None, None]
    r.write(1, [(1, 10), (2, 20), (3, 30), (4, 40), (5, 50)])
    assert r.host_requests == [None, 5] and I.segment_of(r.host_requests[1]) == 1


def test_make_batch_headroom_covers_later_calls():
    """Consecutive calls append eight rows each: the tables of every call validate only when the pages of all the
    calls are allocated up front (headroom); without it a request crosses into an unallocated page."""
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import interface as I

    pasts = F.make_pasts(4096, 8, seed=21)
    plain = F.make_batch(pasts, seed=22, max_context=max(pasts) + 96)
    assert torch.equal(plain.tables.table, F.make_batch(pasts, seed=22, max_context=max(pasts) + 96,
                                                        headroom=0).tables.table)
    roomy = F.make_batch(pasts, seed=22, max_context=max(pasts) + 96, headroom=32)

    def errors(b, call):
        step = F.PagedBatch([x + 8 * call for x in pasts], b.req_ids, b.tables, b.max_requests, b.max_context)
        pos = torch.cat([torch.arange(x, x + 8) for x in step.pasts])
        return I.request_errors(step.table().words().tolist(), pos, b.tables.table, batch_capacity=8,
                                max_context=b.max_context, pool_pages=b.pool_pages, index_key_capacity=1 << 24)

    assert all(not errors(roomy, call) for call in range(5))
    assert not errors(plain, 0) and any(errors(plain, call) for call in range(1, 5))


def test_spread_grids_hold_the_spread_cells():
    from benchmarks.inference.high_tps.msa_v2 import benchmark_tp7_batch_stack as BS

    assert tuple(BS.GRIDS) == ("4k-all", "128k", "long-context", "spread-4k", "spread-128k", "anchors-16-layers")
    grids = (BS.GRIDS["spread-4k"], BS.GRIDS["spread-128k"])
    assert all(g.layers == 68 and g.dense == 4 for g in grids)
    cells = [c for g in grids for c in g.cells]
    want = {(p, b) for p in (4096, 131072) for b in (2, 3, 4, 8, 9, 16, 17, 32, 33, 48, 49, 64)}
    assert {(c.groups[0][1], c.batch) for c in cells} == want and len(cells) == len(want)
    assert grids[1].cells[-1].pasts() == [131072 + 37 * b for b in range(64)]
    assert all(c.aliasable for c in grids[1].cells) and not any(c.aliasable for c in grids[0].cells)
    every = {(c.groups, c.spread) for g in BS.GRIDS.values() for c in g.cells}  # aliasability aside
    assert len({BS.Cell(gr, spread=sp).label for gr, sp in every}) == len(every)  # one label, one seed per cell


def test_segment_gate_fails_on_missing_copies_only():
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import segments as S
    from tests.inference.high_tps.msa_v2 import tp7_batch_segment_manifest as M

    differences = {"b2_4": ["moe_b2_4/src/moeb_entry.cu", "attn_b2_4/include/sm103/x.cuh",
                            "idx_b2_4/include/sm103/y.cuh (missing)", "moe_b2_4/include/sm103/z.cuh (missing)",
                            "attn_b2_4/include/sm103/segment.h"]}
    assert M.gate(differences) == differences["b2_4"][2:]  # a copy may differ from its kernel root, never go missing
    prefix = "inference/high_tps/msa_v2/tp8/ia_moe_q8_tp7_batch/csrc"
    manifest = {}
    for kernel, spec in M.KERNEL_SOURCES.items():
        files = [f"src/{f}" for f in spec["src"]] + [f"include/sm103/{f}" for f in
                                                     (("a.cuh",) if spec["include"] == ("*",) else spec["include"])]
        for f in files:
            manifest[f"{prefix}/{kernel}/{f}"] = f"sha-{kernel}-{f}"
            for seg in S.SEGMENTS:
                manifest[f"{prefix}/{M.root(seg, kernel)}/{f}"] = f"sha-{kernel}-{f}"
        for seg in S.SEGMENTS:
            manifest[f"{prefix}/{M.root(seg, kernel)}/include/sm103/segment.h"] = "h"
    assert M.verify_manifest(manifest, prefix) == []
    manifest[f"{prefix}/attn/include/sm103/new.h"] = "n"  # a kernel root gained a header no segment copies
    manifest[f"{prefix}/moe_b5_8/src/moeb_entry.cu"] = "changed"  # a specialized copy: allowed
    manifest[f"{prefix}/attn_b9_16/src/ia_tp7m_kernel.cu"] = "changed"
    del manifest[f"{prefix}/idx_b33_64/include/sm103/segment.h"]
    bad = M.verify_manifest(manifest, prefix)
    assert sorted(bad) == sorted([f"{prefix}/{M.root(seg, 'attn')}/include/sm103/new.h (missing)"
                                  for seg in S.SEGMENTS]
                                 + [f"{prefix}/idx_b33_64/include/sm103/segment.h (missing)"])


def test_segment_copies_match_the_manifest():
    """The code of every segment copy (each file under a segment root) is the pinned one: an overwrite of a copy by its
    kernel root, a lost or an added file fails here; comment, layout and message edits do not."""
    from tests.inference.high_tps.msa_v2 import tp7_batch_segment_manifest as M

    pinned = json.loads(M.MANIFEST.read_text())
    tree = M.tree_manifest()
    assert sorted(tree) == sorted(pinned), (sorted(set(tree) ^ set(pinned)))[:8]
    differ = [k for k in tree if tree[k] != pinned[k]]
    assert not differ, f"segment copies whose code differs from the manifest: {differ[:8]}"
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import segments as S

    roots = {f"{M.root(s, k)}/" for s in S.SEGMENTS for k in M.KERNEL_SOURCES}
    assert {k.split("/", 1)[0] + "/" for k in pinned} == roots


def test_segment_manifest_digest_ignores_comments_and_messages_only():
    from tests.inference.high_tps.msa_v2 import tp7_batch_segment_manifest as M

    base = ('#include "a.h"\n#define K 4 // four\nstatic_assert(K == 4, "four" "rows");\n'
            "int f(int x) { return x - -K + 'a' + R\"d(raw)d\".size(); } /* end */\n")
    same = ('#include "a.h"\n#define K 4\n/* moved */ static_assert(K == 4,\n  "four rows, rewritten");\n'
            "int f(int x)\n{\n  return x - -K + 'a' + R\"e(other)e\".size();\n}\n")
    assert M.code_digest(base) == M.code_digest(same)
    for changed in (base.replace('"a.h"', '"b.h"'), base.replace("K 4 //", "K 5 //"), base.replace("- -K", "--K"),
                    base.replace("'a'", "'b'"), base.replace("#define K 4 // four\n", "#define K 4 // four\n;")):
        assert M.code_digest(changed) != M.code_digest(base), changed
    assert M.code_tokens("#if A\n#endif\nint b;")[:4] == ["#", "if", "A", "<eol>"]


def test_hash_compare_lists_the_differing_cells(tmp_path):
    import sys

    from tests.inference.high_tps.msa_v2 import tp7_batch_hash_compare as H

    def run(name, attn, rs):
        d = tmp_path / name / "stage"
        d.mkdir(parents=True)
        cell = {"cell": "B9@4K", "window": [0, 0],
                "hashes": {"1": {"attn_out": ["a", attn], "rs_records": ["r", rs]}, "0": {"attn_out": ["a", "b"]}}}
        (d / "result.json").write_text(json.dumps({"cells": {"cells": [cell]}}))
        return tmp_path / name

    a = run("a", "b", "r")
    assert list(H.load(a)) == [("stage", "B9@4K", (0, 0))]
    for b, internal, outputs in ((run("same", "b", "r"), 0, 0), (run("rs", "b", "x"), 1, 0),
                                 (run("out", "c", "r"), 0, 1)):
        out = tmp_path / f"{b.name}.json"
        argv, sys.argv = sys.argv, ["hash_compare", str(a), str(b), "--out", str(out)]
        try:
            rc = H.main()
        finally:
            sys.argv = argv
        summary = json.loads(out.read_text())["summary"]
        assert (summary["internal_diffs"], summary["output_diffs"]) == (internal, outputs)
        assert rc == (1 if outputs else 0)


# ------------------------------------------------------------------------------- host validation before device work
def _host_layer(I, *, nvfp4: bool = False, experts: int = 4, shared: bool = False) -> dict:
    """One layer's plan arguments: meta tensors (shape and dtype only) except the router, bias and global scales the
    checks read (CPU); a dense-FFN layer by default (four MXFP8 experts, zero router, bias 1 on them)."""
    meta = torch.device("meta")

    def tensor(dtype, shape, e=experts):
        return torch.empty(tuple(e if d == -1 else d for d in shape), dtype=dtype, device=meta)

    kw = {n: tensor(*spec) for n, spec in I.IA_PLAN_TENSORS.items()}
    specs = I.MOE_NVFP4_PLAN_TENSORS if nvfp4 else I.MOE_PLAN_TENSORS
    names = tuple(specs) if nvfp4 else I._MOE_MXFP8_REQUIRED + (I._SHARED_EXPERT if shared else ())
    kw.update({n: tensor(*specs[n]) for n in names})
    kw["router"] = torch.zeros(specs["router"][1], dtype=specs["router"][0])
    kw["bias"] = torch.zeros(specs["bias"][1], dtype=specs["bias"][0])
    if nvfp4:
        for n in ("gate_up_global", "down_global"):
            kw[n] = torch.ones(specs[n][1], dtype=specs[n][0])
        dtype, shape = specs["down_input_global"]
        kw["down_input_global"] = torch.full(shape, 16.0, dtype=dtype)
    else:
        kw["bias"][:experts] = 1
    return kw


@pytest.fixture
def host_checks(monkeypatch):
    """The batch interface with its tensor check on dtype and shape only (meta and CPU tensors mix)."""
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import interface as I

    def check(value, name, dtype, shape, device):
        if value.dtype != dtype or len(value.shape) != len(shape) or any(
                w != -1 and g != w for g, w in zip(value.shape, shape)):
            raise ValueError(f"{name}: dtype {value.dtype} / shape {tuple(value.shape)}")
        return value

    monkeypatch.setattr(I, "_check_tensor", check)
    return I


@pytest.mark.parametrize("form,segmented,refusal", [
    ({"experts": 384, "shared": True}, True, "whole-range instances only"),  # MXFP8 routed + shared expert
    ({"experts": 384}, False, "dense-FFN form, which has"),  # 384 MXFP8 experts without a shared expert
    ({"experts": 384, "shared": True}, False, None),
    ({}, True, None),  # the dense-FFN form serves every plan
    ({"nvfp4": True}, True, None),
])
def test_layer_validation_refuses_the_unbuilt_forms_on_the_host(host_checks, form, segmented, refusal):
    I = host_checks
    kw = _host_layer(I, **form)
    if refusal is None:
        names = I._validate_layer(kw, 3, 0, torch.device("meta"), segmented)
        assert bool(set(I._SHARED_EXPERT) & set(names)) == bool(form.get("shared") or form.get("nvfp4"))
    else:
        with pytest.raises(ValueError, match=refusal):
            I._validate_layer(kw, 3, 0, torch.device("meta"), segmented)
    if not form.get("nvfp4"):
        nvfp4 = {n: torch.empty((1,), device="meta") for n in I._MOE_NVFP4_ONLY}
        with pytest.raises(ValueError, match="mutually exclusive"):
            I._validate_layer({**kw, **nvfp4}, 3, 0, torch.device("meta"), segmented)


@pytest.fixture
def host_plan(host_checks, monkeypatch):
    """plan() on the host: an 8-rank group (rank 0) without collectives, a 148-SM device, the agreement local, and
    the extension loader failing the test when it is reached."""
    from types import SimpleNamespace

    from inference.high_tps.msa_v2 import _build

    I = host_checks
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *a, **k: 8)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda *a, **k: 0)
    monkeypatch.setattr(I, "_resolve_device", lambda device: torch.device("meta"))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(multi_processor_count=148))

    def agree(error, what):
        if error is not None:
            raise RuntimeError(f"{what} failed on rank 0: {error}")

    def loader(*args, **kwargs):
        raise AssertionError("an extension was loaded before the plan arguments were checked")

    monkeypatch.setattr(I, "_agree", agree)
    monkeypatch.setattr(_build, "load_extension", loader)

    def plan(layers, **overrides):
        args = dict(rank=0, world_size=8, device="cuda:0", batch_capacity=8, max_requests=16, max_context=4096,
                    pool_pages=64, index_key_capacity=1 << 20, layers=layers, first_layer=0, lookahead_distance=0)
        I.IaMoeStackTp7BatchWrapper().plan(**{**args, **overrides})

    return I, plan


def test_plan_refuses_out_of_range_bounds_before_any_load(host_plan):
    I, plan = host_plan
    layer = _host_layer(I)
    for layers, overrides, message in (
            ([layer] * (I._MAX_LAYERS + 1), {}, "layers must hold"),
            ([layer] * 3, {"arena_pool": 2}, "arena_pool must be an int >= 3"),
            ([layer], {"max_requests": I._MAX_REQUEST_IDS + 1}, "max_requests must be at most"),
            ([layer], {"max_context": I._MAX_CONTEXT + 1}, "max_context must be at most")):
        with pytest.raises(ValueError, match=message):
            plan(layers, **overrides)


def test_plan_refuses_invalid_layers_before_any_load(host_plan):
    I, plan = host_plan
    router = _host_layer(I)
    router["router"][0, 0] = 1  # a dense-FFN layer evaluates no router
    bias = _host_layer(I)
    bias["bias"][2] = 0.5  # its experts are chosen by bias 1 on 0 .. E - 1
    scale = _host_layer(I, nvfp4=True)
    scale["down_global"][7] = float("inf")
    shared = _host_layer(I, experts=384, shared=True)
    for layer, message in ((router, "dense-FFN form: router zero"), (bias, "dense-FFN form: router zero"),
                           (scale, "global scale"), (shared, "whole-range instances only")):
        with pytest.raises(RuntimeError, match="plan\\(\\) input validation") as info:
            plan([_host_layer(I), layer])
        assert message in str(info.value)


def test_plan_bounds_match_the_slot_layout():
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import interface as I

    text = (BATCH / "csrc/common/include/sm103/slot_layout.h").read_text()
    pinned = {k: int(v) for k, v in re.findall(r"constexpr int (kMaxLayers|kPoolMin) = (\d+);", text)}
    assert pinned == {"kMaxLayers": I._MAX_LAYERS, "kPoolMin": I._POOL_MIN}
