"""BatchAttentionWithPagedKVCacheWrapper: any batch, any per-request q, one entry point."""

import pytest
import torch

from inference.msa_v2.attention import (
    BatchAttentionWithPagedKVCacheWrapper,
    sparse_attn_fp8_prefill_func,
)

from inference.msa_v2.attention._dispatch import select_family

from .correctness import attention_reference, check_attention

PAGE = 128
BLOCK = 16
TOPK = 128


def _require_blackwell():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100 or SM103 is required")
    return torch.device("cuda", torch.cuda.current_device())


def _topk(qs, ks, device, generator):
    rows = []
    for q, k in zip(qs, ks):
        for i in range(q):
            local = (k - q + i) // BLOCK
            history = torch.randperm(local, generator=generator, device=device)[: TOPK - 1]
            rows.append(torch.cat([history, torch.tensor([local], device=device)]).to(torch.int32))
    indices = torch.full((1, len(rows), TOPK), -1, dtype=torch.int32, device=device)
    lengths = torch.zeros((1, len(rows)), dtype=torch.int32, device=device)
    for r, row in enumerate(rows):
        indices[0, r, : row.numel()] = row
        lengths[0, r] = row.numel()
    return indices, lengths


def _paged_inputs(qs, ks, seed=7):
    device = _require_blackwell()
    generator = torch.Generator(device=device).manual_seed(seed)
    pages_per_req = [(k + PAGE - 1) // PAGE for k in ks]
    max_pages = max(pages_per_req)
    live = sum(pages_per_req)
    pool = 2 * live + 3
    kv = (torch.randn((pool, PAGE, 256), generator=generator, device=device) * 0.5).to(torch.float8_e4m3fn)
    order = torch.randperm(pool, generator=generator, device=device)[:live].to(torch.int32)
    page_table = torch.zeros((len(ks), max_pages), dtype=torch.int32, device=device)
    start = 0
    for b, count in enumerate(pages_per_req):
        page_table[b, :count] = order[start : start + count]
        start += count
    q = (torch.randn((sum(qs), 128, 256), generator=generator, device=device) * 0.25).to(torch.float8_e4m3fn)
    indices, lengths = _topk(qs, ks, device, generator)
    return dict(
        q=q,
        qs=tuple(qs),
        ks=tuple(ks),
        indices=indices,
        lengths=lengths,
        pages=page_table,
        paged_kv=kv,
        paged_scale=None,
        sm_scale=256**-0.5,
        cu_q=torch.tensor([0] + list(torch.tensor(qs).cumsum(0).tolist()), dtype=torch.int32),
        seq_lens=torch.tensor(ks, dtype=torch.int32, device=device),
    )


@pytest.mark.parametrize(
    "variant,capability,expected",
    [
        # Every (8, 4) plan on SM103 runs it, whatever its query layout.
        (56, (10, 3), True),
        (56, (10, 0), False),
        (52, (10, 3), False),
        (20, (10, 3), False),
        (1, (10, 3), False),
    ],
)
def test_single_query_implementation_serves_every_split8_groups4_plan(variant, capability, expected):
    from inference.msa_v2.attention.q8kv8.gqa128.interface import _tp1_single_query_decode

    assert _tp1_single_query_decode(variant, capability) is expected


@pytest.mark.parametrize("qs", [(1,), (1, 1), (1, 1, 1), (0, 1), (2,), (3,), (1, 2)])
def test_single_query_plans_of_every_split8_groups4_layout_match_reference(qs):
    inputs = _paged_inputs(qs, tuple(4000 + 917 * b for b in range(len(qs))))
    wrapper = BatchAttentionWithPagedKVCacheWrapper()
    wrapper.plan(inputs["cu_q"], inputs["seq_lens"], inputs["pages"])
    state = wrapper._state
    if state.get("variant") != 56 or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("the device runs this plan on another variant")
    assert state["single_query"]
    out = wrapper.run(inputs["q"], inputs["paged_kv"], inputs["indices"], inputs["lengths"])
    expected, _ = attention_reference(inputs)
    result = check_attention(out, expected, "decode")
    assert result["passed"], result


@pytest.mark.parametrize("page_columns,padded", ((1, False), (127, False), (128, False), (129, False), (128, True)))
def test_single_query_graph_reads_changed_layers_at_page_table_boundaries(page_columns, padded):
    import faulthandler

    from inference.msa_v2.attention.q8kv8.gqa128 import interface

    inputs = _paged_inputs((1,), (page_columns * PAGE - 7,))
    device = inputs["q"].device
    if padded:
        cache = torch.empty_strided(
            inputs["paged_kv"].shape, (PAGE * 256 + 16, 256, 1),
            dtype=inputs["paged_kv"].dtype, device=device,
        )
        cache.copy_(inputs["paged_kv"])
        inputs["paged_kv"] = cache
    wrapper = BatchAttentionWithPagedKVCacheWrapper()
    wrapper.plan(inputs["cu_q"], inputs["seq_lens"], inputs["pages"])
    state = wrapper._state
    assert state["single_query"] is interface._tp1_single_query_decode(
        state["variant"], torch.cuda.get_device_capability(device)
    )
    # Compile before the run watchdog; the public run still binds the artifact.
    interface._compile_tp1_decode(
        device, state["variant"], not padded, single_query=state["single_query"]
    )
    out = torch.empty((1, 128, 192), dtype=torch.bfloat16, device=device)

    def run():
        return wrapper.run(
            inputs["q"], inputs["paged_kv"], inputs["indices"], inputs["lengths"], out=out
        )

    faulthandler.dump_traceback_later(30, exit=True)
    try:
        run()
        torch.cuda.synchronize()
        expected, _ = attention_reference(inputs)
        result = check_attention(out, expected, "decode")
        assert result["passed"], result
        initial = out.clone()
        artifacts = dict(state["compiled"])
        addresses = {key: inputs[key].data_ptr() for key in ("q", "paged_kv", "indices", "lengths")}
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()

        local = (inputs["ks"][0] - 1) // BLOCK
        maximum = min(TOPK, local + 1)
        for layer, length in enumerate((0, 1, min(37, maximum), maximum), start=1):
            source = _paged_inputs(inputs["qs"], inputs["ks"], seed=17 + layer)
            inputs["q"].copy_(source["q"])
            inputs["paged_kv"].copy_(source["paged_kv"])
            # Both valid-looking and out-of-range padding must be ignored.
            inputs["indices"].fill_(0 if layer % 2 else 2_000_000_000)
            if length:
                inputs["indices"][0, 0, : length - 1].copy_(source["indices"][0, 0, : length - 1])
                inputs["indices"][0, 0, length - 1] = local
            inputs["lengths"].fill_(length)
            expected, _ = attention_reference(inputs)
            out.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            result = check_attention(out, expected, "decode")
            assert result["passed"], (page_columns, length, result)
            replayed = out.clone()
            run()
            torch.cuda.synchronize()
            assert torch.equal(replayed, out)
            if not length:
                assert torch.count_nonzero(out).item() == 0
            assert not torch.equal(out, initial)
            assert wrapper._state is state
            assert all(state["compiled"][key] is value for key, value in artifacts.items())
            assert all(inputs[key].data_ptr() == value for key, value in addresses.items())
    finally:
        faulthandler.cancel_dump_traceback_later()


@pytest.mark.parametrize(
    "qs,ks",
    [
        ((1,), (9,)),
        ((1,) * 5, (17, 200, 2047, 2049, 40000)),
        ((4,) * 3, (300, 4100, 70000)),
        ((1, 4, 0, 7), (100, 5000, 64, 33333)),
        ((3, 130, 1, 16), (3000, 9000, 18, 70000)),
        ((40, 3, 70), (5000, 300, 66000)),
    ],
)
def test_any_query_lengths_match_reference(qs, ks):
    inputs = _paged_inputs(qs, ks)
    wrapper = BatchAttentionWithPagedKVCacheWrapper()
    wrapper.plan(inputs["cu_q"], inputs["seq_lens"], inputs["pages"])
    out = wrapper.run(inputs["q"], inputs["paged_kv"], inputs["indices"], inputs["lengths"])
    expected, _ = attention_reference(inputs)
    result = check_attention(out, expected, "decode")
    assert result["passed"], result
    again = wrapper.run(inputs["q"], inputs["paged_kv"], inputs["indices"], inputs["lengths"])
    assert torch.equal(again, out)


# Query layouts of measured Q8KV4 serving steps (an earlier GB300 measurement,
# CUDA Graph), each on the page-table capacity of its longest KV: the other
# family was at least 10% slower when forced. GB300 is an SM103 part, where
# the B300 criteria of test_dispatch.py now select; only SM100 keeps these
# crossovers.
EXTEND_16K = (1152, 960, 704, 128, 5760, 512, 1024, 2752, 1, 896, 1344, 384, 767)
EXTEND_32K = (1088, 2176, 640, 512, 576, 2816, 1472, 1088, 1280, 21120)
MIXED_512 = (1,) * 512 + (1280, 64, 1920, 1280, 576, 3072)


@pytest.mark.parametrize(
    "q_lens,kv_dtype,capacity,family",
    [
        ((1,) * 128, torch.float8_e4m3fn, None, "q8kv8_decode"),
        ((128,), torch.float8_e4m3fn, None, "q8kv8_decode"),
        ((129,), torch.float8_e4m3fn, None, "q8kv8_prefill"),
        ((16,) * 128, torch.float8_e4m3fn, None, "q8kv8_decode"),
        ((17,) * 8, torch.float8_e4m3fn, None, "q8kv8_prefill"),
        ((1,) * 2049, torch.float8_e4m3fn, None, "q8kv8_prefill"),
        ((0, 0), torch.float8_e4m3fn, None, "q8kv8_prefill"),
        ((4,) * 3, torch.uint8, 1 << 20, "q8kv4_decode"),
        ((4, 1, 0), torch.uint8, 1 << 20, "q8kv4_decode"),
        ((16,) * 4096, torch.uint8, 1 << 20, "q8kv4_decode"),
        ((64,) * 16, torch.uint8, 1 << 20, "q8kv4_decode"),
        ((100,), torch.uint8, 1 << 20, "q8kv4_decode"),
        # 128-row requests: the bracket cost over a short capacity, the
        # short-request cost (0.18 us per row) over a long one.
        ((128,), torch.uint8, 16384, "q8kv4_prefill"),
        ((128,), torch.uint8, 1 << 20, "q8kv4_decode"),
        ((128,), torch.uint8, None, "q8kv4_decode"),
        ((128,) * 512, torch.uint8, 1 << 20, "q8kv4_decode"),
        ((129,), torch.uint8, 1 << 20, "q8kv4_prefill"),
        ((1,) * 32 + (512,), torch.uint8, 1 << 20, "q8kv4_prefill"),
        ((1,) * 255 + (512,), torch.uint8, 1 << 20, "q8kv4_decode"),
        # Many short requests plus a few long ones over a long-capacity table
        # take the decode kernels; over a short table the bracket costs decide.
        ((1,) * 512 + (1024,) * 8, torch.uint8, 1 << 20, "q8kv4_decode"),
        ((1,) * 512 + (1024,) * 8, torch.uint8, 1 << 18, "q8kv4_prefill"),
        ((0, 0), torch.uint8, 1 << 20, "q8kv4_prefill"),
        # The measured steps: 16K- and 32K-row extends, 128 x 32 and 256 x 64
        # RL prefills, 16 x 8 and 16 x 16 verifies, a 512-decode mixed step.
        (EXTEND_16K, torch.uint8, 375168, "q8kv4_prefill"),
        (EXTEND_32K, torch.uint8, 458624, "q8kv4_prefill"),
        ((32,) * 128, torch.uint8, 921088, "q8kv4_decode"),
        ((64,) * 256, torch.uint8, 940032, "q8kv4_decode"),
        ((8,) * 16, torch.uint8, 32768, "q8kv4_decode"),
        ((16,) * 16, torch.uint8, 988416, "q8kv4_decode"),
        (MIXED_512, torch.uint8, 958592, "q8kv4_decode"),
    ],
)
def test_select_family_crossovers(q_lens, kv_dtype, capacity, family):
    assert select_family(q_lens, kv_dtype, 152, (10, 0), capacity=capacity) == family


@pytest.mark.parametrize("batch,q", [(1, 8), (3, 16), (32, 8)])
def test_uniform_decode_matches_reference(batch, q):
    inputs = _paged_inputs((q,) * batch, tuple(3000 + 911 * b for b in range(batch)))
    wrapper = BatchAttentionWithPagedKVCacheWrapper()
    wrapper.plan(inputs["cu_q"], inputs["seq_lens"], inputs["pages"])
    actual = wrapper.run(inputs["q"], inputs["paged_kv"], inputs["indices"], inputs["lengths"])
    expected, _ = attention_reference(inputs)
    result = check_attention(actual, expected, "decode")
    assert result["passed"], result


@pytest.mark.parametrize("qs", [(1, 1, 1), (2, 5)])
def test_refresh_in_place_keeps_graph_valid(qs):
    first = _paged_inputs(qs, (5000, 7000, 9000)[: len(qs)], seed=11)
    wrapper = BatchAttentionWithPagedKVCacheWrapper()
    wrapper.plan(first["cu_q"], first["seq_lens"], first["pages"])
    q, kv, indices, lengths = (first[k].clone() for k in ("q", "paged_kv", "indices", "lengths"))
    out = wrapper.run(q, kv, indices, lengths)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.run(q, kv, indices, lengths, out=out)
    # Next step: every request grew, the cache and TopK changed.
    second = _paged_inputs(qs, (5001, 7016, 9050)[: len(qs)], seed=12)
    wrapper.plan(second["cu_q"], second["seq_lens"], second["pages"])
    for name, tensor in (("q", q), ("paged_kv", kv), ("indices", indices), ("lengths", lengths)):
        tensor.copy_(second[name])
    graph.replay()
    expected, _ = attention_reference(second)
    result = check_attention(out, expected, "decode")
    assert result["passed"], result


def test_flat_kv_routes_to_the_flat_prefill():
    device = _require_blackwell()
    generator = torch.Generator(device=device).manual_seed(3)
    qs, ks = (5, 64), (4096, 8192)
    kv = (torch.randn((sum(ks), 1, 256), generator=generator, device=device) * 0.5).to(torch.float8_e4m3fn)
    q = (torch.randn((sum(qs), 128, 256), generator=generator, device=device) * 0.25).to(torch.float8_e4m3fn)
    indices, lengths = _topk(qs, ks, device, generator)
    cu_q = torch.tensor([0, qs[0], sum(qs)], dtype=torch.int32)
    cu_k = torch.tensor([0, ks[0], sum(ks)], dtype=torch.int32)
    wrapper = BatchAttentionWithPagedKVCacheWrapper()
    wrapper.plan(cu_q, torch.tensor(ks, dtype=torch.int32, device=device), cu_seqlens_k=cu_k)
    actual = wrapper.run(q, kv, indices, lengths).clone()
    expected = sparse_attn_fp8_prefill_func(
        q, kv, indices, topk_length=lengths, cu_seqlens_q=cu_q.to(device), cu_seqlens_k=cu_k.to(device)
    )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    "qs,ks",
    [
        ((1, 4, 0, 7), (100, 5000, 64, 33333)),
        ((3, 130, 1, 16), (3000, 9000, 18, 70000)),
        ((17,), (40000,)),
        ((2, 600, 0, 1), (3000, 9000, 64, 70000)),
    ],
)
def test_q8kv4_any_query_lengths_match_reference(qs, ks):
    from tests.inference.msa_v2.unified.attention_oracle import assert_attention_close
    from tests.inference.msa_v2.unified.inputs import make_attention_inputs
    from tests.inference.msa_v2.unified.metadata import make_step

    _require_blackwell()
    step = make_step(qs, ks, seed=5)
    inputs = make_attention_inputs(step, "q8kv4", layout="shared_row", stale="nan_tail", seed=5)
    wrapper = BatchAttentionWithPagedKVCacheWrapper()
    wrapper.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, kv_dtype=torch.uint8, max_kv_len=max(ks))
    out = wrapper.run(
        inputs.q, inputs.cache.kv, inputs.topk_indices, inputs.topk_length, kv_scale=inputs.cache.kv_scale
    )
    assert_attention_close(out, inputs.reference())
    again = wrapper.run(
        inputs.q, inputs.cache.kv, inputs.topk_indices, inputs.topk_length, kv_scale=inputs.cache.kv_scale
    )
    assert torch.equal(again, out)


@pytest.mark.parametrize(
    "qs,ks",
    [
        ((1, 4, 0, 7), (100, 5000, 64, 33333)),
        ((3, 130, 1, 16), (3000, 9000, 18, 70000)),
        ((40, 3, 70), (5000, 300, 66000)),
        ((2048,), (1_048_576,)),
    ],
)
def test_q8kv8_strided_stale_cache_matches_reference(qs, ks):
    from tests.inference.msa_v2.unified.attention_oracle import assert_attention_close
    from tests.inference.msa_v2.unified.inputs import make_attention_inputs
    from tests.inference.msa_v2.unified.metadata import make_step

    _require_blackwell()
    step = make_step(qs, ks, seed=9)
    inputs = make_attention_inputs(step, "q8kv8", layout="shared_row", stale="nan_tail", seed=9)
    wrapper = BatchAttentionWithPagedKVCacheWrapper()
    wrapper.plan(step.cu_seqlens_q, step.seq_lens, step.page_table)
    out = wrapper.run(inputs.q, inputs.cache.kv, inputs.topk_indices, inputs.topk_length)
    assert_attention_close(out, inputs.reference())


@pytest.mark.parametrize(
    "fmt,qs,ks",
    [
        ("q8kv8", (1, 4, 0, 7), (100, 5000, 64, 33333)),
        ("q8kv8", (3, 130, 1, 16), (100, 9000, 18, 70000)),
        ("q8kv4", (1, 4, 0, 7), (100, 5000, 64, 33333)),
        ("q8kv4", (3, 1030, 1), (100, 9000, 70000)),
    ],
)
def test_validate_metadata_rejects_each_contract_violation(fmt, qs, ks):
    from tests.inference.msa_v2.unified.inputs import make_attention_inputs
    from tests.inference.msa_v2.unified.metadata import make_step
    from tests.inference.msa_v2.unified.topk import CORRUPTIONS, corrupt_topk

    _require_blackwell()
    step = make_step(qs, ks, seed=5)
    inputs = make_attention_inputs(step, fmt, layout="shared_row", seed=5)
    wrapper = BatchAttentionWithPagedKVCacheWrapper()
    kv_dtype = torch.uint8 if fmt == "q8kv4" else torch.float8_e4m3fn
    wrapper.plan(step.cu_seqlens_q, step.seq_lens, step.page_table, kv_dtype=kv_dtype)
    caches = dict(kv_cache=inputs.cache.kv)
    if fmt == "q8kv4":
        caches["kv_scale"] = inputs.cache.kv_scale
    wrapper.validate_metadata(inputs.topk_indices, inputs.topk_length, **caches)
    for kind in CORRUPTIONS:
        indices, lengths, _ = corrupt_topk(step, inputs.topk_indices, inputs.topk_length, kind)
        with pytest.raises(ValueError):
            wrapper.validate_metadata(indices, lengths, **caches)
    with pytest.raises(ValueError, match="pages of the KV cache"):
        wrapper.validate_metadata(inputs.topk_indices, inputs.topk_length, kv_cache=inputs.cache.kv[:1])


@pytest.mark.parametrize(
    "max_rows,max_q_len,expected_route",
    [
        (24, 8, "decode_rows"),
        (160, 20, "paged_rows"),
    ],
)
def test_plan_ragged_and_refresh_ragged_replay_in_cuda_graph(max_rows, max_q_len, expected_route):
    device = _require_blackwell()
    batch_size = 4
    base = _paged_inputs((max_q_len,) * batch_size, (600, 5000, 12000, 3100), seed=53)
    wrapper = BatchAttentionWithPagedKVCacheWrapper()
    wrapper.plan_ragged(batch_size, max_rows, max_q_len, base["pages"])
    assert wrapper.route == expected_route
    assert wrapper.page_table is not None

    q_buf = torch.zeros((max_rows, 128, 256), dtype=torch.float8_e4m3fn, device=device)
    idx_buf = torch.full((1, max_rows, TOPK), -1, dtype=torch.int32, device=device)
    len_buf = torch.zeros((1, max_rows), dtype=torch.int32, device=device)
    cu_q_dev = torch.zeros((batch_size + 1,), dtype=torch.int32, device=device)
    seq_dev = torch.zeros((batch_size,), dtype=torch.int32, device=device)
    out = torch.empty((max_rows, 128, 192), dtype=torch.bfloat16, device=device)
    gen = torch.Generator(device=device).manual_seed(61)
    prefixes = [int(k) - max_q_len for k in base["ks"]]

    def stage_step(q_lens):
        cu = [0]
        for q in q_lens:
            cu.append(cu[-1] + q)
        total = cu[-1]
        cu_q_dev.copy_(torch.tensor(cu, dtype=torch.int32, device=device))
        ks = [prefixes[b] + q_lens[b] if q_lens[b] > 0 else 1 for b in range(batch_size)]
        seq_dev.copy_(torch.tensor(ks, dtype=torch.int32, device=device))
        q_buf.zero_()
        idx_buf.fill_(-1)
        len_buf.zero_()
        if total:
            q_live = (torch.randn((total, 128, 256), generator=gen, device=device) * 0.25).to(torch.float8_e4m3fn)
            q_buf[:total].copy_(q_live)
            live_idx, live_len = _topk(q_lens, ks, device, gen)
            idx_buf[:, :total].copy_(live_idx)
            len_buf[:, :total].copy_(live_len)
        return total, ks

    stage_step((5, 0, min(8, max_q_len), 3))
    wrapper.refresh_ragged(cu_q_dev, seq_dev, base["pages"])
    wrapper.validate_metadata(idx_buf, len_buf, kv_cache=base["paged_kv"])
    for _ in range(2):
        wrapper.refresh_ragged(cu_q_dev, seq_dev)
        wrapper.run(q_buf, base["paged_kv"], idx_buf, len_buf, out=out)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.refresh_ragged(cu_q_dev, seq_dev)
        wrapper.run(q_buf, base["paged_kv"], idx_buf, len_buf, out=out)

    for q_lens in ((5, 0, min(8, max_q_len), 3), (0, 0, max_q_len, 1), (0, 0, 0, 0)):
        total_live, ks = stage_step(q_lens)
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert bool(torch.isfinite(out).all())
        assert torch.count_nonzero(out[total_live:]).item() == 0
        if total_live == 0:
            continue
        active = [b for b, q in enumerate(q_lens) if q > 0]
        active_cu = torch.tensor(
            [0] + list(torch.tensor([q_lens[b] for b in active]).cumsum(0).tolist()), dtype=torch.int32
        )
        active_seq = torch.tensor([ks[b] for b in active], dtype=torch.int32, device=device)
        active_pages = base["pages"][active].contiguous()
        static = BatchAttentionWithPagedKVCacheWrapper()
        static.plan(active_cu, active_seq, active_pages)
        ref_out = static.run(
            q_buf[:total_live],
            base["paged_kv"],
            idx_buf[0, :total_live].clone().unsqueeze(0),
            len_buf[0, :total_live].clone().unsqueeze(0),
        )
        result = check_attention(out[:total_live], ref_out.float(), "decode")
        assert result["passed"], (expected_route, q_lens, result)


def test_public_refresh_in_place_inside_cuda_graph():
    first = _paged_inputs((2, 3), (5000, 7000), seed=71)
    wrapper = BatchAttentionWithPagedKVCacheWrapper()
    wrapper.plan(first["cu_q"], first["seq_lens"], first["pages"])
    q, kv, indices, lengths = (first[k].clone() for k in ("q", "paged_kv", "indices", "lengths"))
    seq_lens = first["seq_lens"].clone()
    out = wrapper.run(q, kv, indices, lengths)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.refresh(seq_lens)
        wrapper.run(q, kv, indices, lengths, out=out)
    second = _paged_inputs((2, 3), (5016, 7031), seed=72)
    wrapper.refresh(second["seq_lens"], second["pages"])
    seq_lens.copy_(second["seq_lens"])
    for name, tensor in (("q", q), ("paged_kv", kv), ("indices", indices), ("lengths", lengths)):
        tensor.copy_(second[name])
    graph.replay()
    torch.cuda.synchronize()
    expected, _ = attention_reference(second)
    result = check_attention(out, expected, "decode")
    assert result["passed"], result


def _mxfp8_ue8m0_reference(bf16_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference group-32 MXFP8 (E4M3FN + packed UE8M0 int32 column-major scale)."""

    rows = bf16_out.shape[0]
    flat = bf16_out.float().reshape(rows, -1, 32)
    amax = flat.abs().amax(dim=-1).clamp_min(1e-10)
    raw_bits = (amax * (1.0 / 448.0)).view(torch.int32)
    exp = ((raw_bits >> 23) & 0xFF) + ((raw_bits & 0x7FFFFF) != 0).to(torch.int32)
    exp = exp.clamp_max(254)
    inv_scale = ((254 - exp) << 23).view(torch.float32)
    q_fp8 = (flat * inv_scale.unsqueeze(-1)).to(torch.float8_e4m3fn).reshape_as(bf16_out)

    aligned_mn = ((rows + 3) // 4) * 4
    exp_u8 = torch.zeros((aligned_mn, exp.shape[1]), dtype=torch.uint8, device=bf16_out.device)
    exp_u8[:rows] = exp.to(torch.uint8)
    packed = (
        exp_u8.reshape(aligned_mn, 192, 4)
        .permute(1, 0, 2)
        .contiguous()
        .view(torch.int32)
        .reshape(192, aligned_mn)
    )
    return q_fp8, packed


@pytest.mark.parametrize(
    "qs,strided_pool,zero_first_row",
    [
        ((1,) * 75, True, False),
        ((8,) * 12, False, True),
        ((8,) * 32, False, False),
    ],
)
def test_unsplit_decode_emit_mxfp8_matches_bf16_group32_ue8m0_and_replays_graph(
    qs, strided_pool, zero_first_row
):
    ks = tuple(2048 + 337 * (b % 11) for b in range(len(qs)))
    inputs = _paged_inputs(qs, ks, seed=41)
    device = inputs["q"].device
    if strided_pool:
        cache = torch.empty_strided(
            inputs["paged_kv"].shape,
            (PAGE * 256 + 32, 256, 1),
            dtype=inputs["paged_kv"].dtype,
            device=device,
        )
        cache.copy_(inputs["paged_kv"])
        inputs["paged_kv"] = cache
    if zero_first_row:
        inputs["lengths"][0, 0] = 0
        inputs["indices"][0, 0].fill_(-1)

    wrapper = BatchAttentionWithPagedKVCacheWrapper()
    wrapper.plan(inputs["cu_q"], inputs["seq_lens"], inputs["pages"])
    from inference.msa_v2.attention.q8kv8.gqa128.decode_policy import tp1_decode_variant_shape

    if wrapper._route != "decode_rows" or tp1_decode_variant_shape(int(wrapper._state["variant"])) != (1, 1):
        pytest.skip("device occupancy runs this shape on a split or prefill variant")

    bf16_out = wrapper.run(
        inputs["q"], inputs["paged_kv"], inputs["indices"], inputs["lengths"]
    ).clone()
    ref_fp8, ref_scale_storage = _mxfp8_ue8m0_reference(bf16_out)

    res = wrapper.run(
        inputs["q"],
        inputs["paged_kv"],
        inputs["indices"],
        inputs["lengths"],
        emit_mxfp8=True,
    )
    assert isinstance(res, tuple) and len(res) == 2
    out_fp8, out_scale = res
    rows = sum(qs)
    aligned_mn = ((rows + 3) // 4) * 4
    assert out_fp8.dtype == torch.float8_e4m3fn and out_fp8.shape == (rows, 128, 192)
    assert out_scale.dtype == torch.int32 and out_scale.shape == (rows, 192)
    assert out_scale.stride() == (1, aligned_mn)
    torch.testing.assert_close(out_fp8.view(torch.uint8), ref_fp8.view(torch.uint8), rtol=0, atol=0)
    assert torch.equal(out_scale, ref_scale_storage.transpose(-1, -2)[:rows, :])
    if rows != aligned_mn:
        full_storage = wrapper._state["mxfp8_out"][1]
        assert torch.count_nonzero(full_storage[:, rows:]).item() == 0

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_fp8, g_scale = wrapper.run(
            inputs["q"],
            inputs["paged_kv"],
            inputs["indices"],
            inputs["lengths"],
            emit_mxfp8=True,
        )
    g_fp8.view(torch.uint8).fill_(0x7F)
    wrapper._state["mxfp8_out"][1][:, :rows].fill_(-1)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    assert torch.equal(g_scale, ref_scale_storage.transpose(-1, -2)[:rows, :])

    # Verify AOT disk-cache reload preserves exact 9-arg BF16 and 10-arg MXFP8 ABIs.
    from inference.msa_v2.attention.q8kv8.gqa128 import interface as gqa128_if

    gqa128_if._TP1_DECODE_COMPILE_CACHE.clear()
    wrapper._state["compiled"].clear()
    reloaded_bf16 = wrapper.run(inputs["q"], inputs["paged_kv"], inputs["indices"], inputs["lengths"]).clone()
    reloaded_fp8, reloaded_scale = wrapper.run(
        inputs["q"], inputs["paged_kv"], inputs["indices"], inputs["lengths"], emit_mxfp8=True
    )
    torch.cuda.synchronize()
    assert torch.equal(reloaded_bf16, bf16_out)
    assert torch.equal(reloaded_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    assert torch.equal(reloaded_scale, ref_scale_storage.transpose(-1, -2)[:rows, :])


def test_plan_ragged_emit_mxfp8_replays_in_cuda_graph():
    device = _require_blackwell()
    batch_size = 16
    max_q_len = 8
    max_rows = 83  # unsplit on SM100/SM103 and non-multiple of 4
    base = _paged_inputs((max_q_len,) * batch_size, tuple(1536 + 128 * b for b in range(batch_size)), seed=81)
    wrapper = BatchAttentionWithPagedKVCacheWrapper()
    wrapper.plan_ragged(batch_size, max_rows, max_q_len, base["pages"])
    from inference.msa_v2.attention.q8kv8.gqa128.decode_policy import tp1_decode_variant_shape

    if wrapper.route != "decode_rows" or tp1_decode_variant_shape(int(wrapper._state["variant"])) != (1, 1):
        pytest.skip("device occupancy runs max_rows=83 on a split variant")

    q_buf = torch.zeros((max_rows, 128, 256), dtype=torch.float8_e4m3fn, device=device)
    idx_buf = torch.full((1, max_rows, TOPK), -1, dtype=torch.int32, device=device)
    len_buf = torch.zeros((1, max_rows), dtype=torch.int32, device=device)
    q_lens = (5,) * 15 + (0,)
    cu = [0]
    for q in q_lens:
        cu.append(cu[-1] + q)
    total_live = cu[-1]
    cu_q_dev = torch.tensor(cu, dtype=torch.int32, device=device)
    ks = [int(base["ks"][b]) - max_q_len + q_lens[b] if q_lens[b] > 0 else 1 for b in range(batch_size)]
    seq_dev = torch.tensor(ks, dtype=torch.int32, device=device)
    gen = torch.Generator(device=device).manual_seed(82)
    q_buf[:total_live].copy_((torch.randn((total_live, 128, 256), generator=gen, device=device) * 0.25).to(torch.float8_e4m3fn))
    live_idx, live_len = _topk(q_lens, ks, device, gen)
    idx_buf[:, :total_live].copy_(live_idx)
    len_buf[:, :total_live].copy_(live_len)

    wrapper.refresh_ragged(cu_q_dev, seq_dev)
    bf16_out = wrapper.run(q_buf, base["paged_kv"], idx_buf, len_buf).clone()
    ref_fp8, ref_scale_storage = _mxfp8_ue8m0_reference(bf16_out)
    wrapper.run(q_buf, base["paged_kv"], idx_buf, len_buf, emit_mxfp8=True)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.refresh_ragged(cu_q_dev, seq_dev)
        g_fp8, g_scale = wrapper.run(q_buf, base["paged_kv"], idx_buf, len_buf, emit_mxfp8=True)
    g_fp8.view(torch.uint8).fill_(0x7F)
    wrapper._state["mxfp8_out"][1][:, :max_rows].fill_(-1)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    assert torch.equal(g_scale, ref_scale_storage.transpose(-1, -2)[:max_rows, :])
    assert torch.count_nonzero(wrapper._state["mxfp8_out"][1][:, max_rows:]).item() == 0


def test_sm100_16col_multirow_epilogue_emit_mxfp8_matches_reference():
    from cutlass import Float8E4M3FN, Float32, Int32
    import cutlass.cute as cute
    from inference.msa_v2.attention._runtime import _make_fake_tensor
    from inference.msa_v2.attention.q8kv8.gqa128.decode import (
        Mxfp8DecodeTp1Q8Kv8Entry,
        SparseAttentionDecodeTp1Q8Kv8Sm100,
    )
    from inference.msa_v2.attention.q8kv8.gqa128.decode_policy import tp1_decode_variant

    device = _require_blackwell()
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    if sms not in range(64, 257):
        pytest.skip("device SM count outside multi-row range")
    qs = (8,) * 24
    ks = tuple(1536 + 257 * b for b in range(len(qs)))
    inputs = _paged_inputs(qs, ks, seed=53)
    wrapper = BatchAttentionWithPagedKVCacheWrapper()
    wrapper.plan(inputs["cu_q"], inputs["seq_lens"], inputs["pages"])

    rows = sum(qs)
    aligned_mn = ((rows + 3) // 4) * 4
    variant = tp1_decode_variant(1, multi_row_sms=sms, multi_row_rows=1024)
    total_q = cute.sym_int64(divisibility=1)

    def _compile_sm100(emit_mxfp8: bool):
        from cutlass import BFloat16

        kern = SparseAttentionDecodeTp1Q8Kv8Sm100(
            head_dim=256,
            head_dim_v=192,
            qhead_per_kvhead=128,
            n_block_size=128,
            sparse_block_size=16,
            variant=variant,
            use_tmem_load_reduce=False,
            paged_kv=True,
            contiguous_pages=True,
            emit_mxfp8=emit_mxfp8,
        )
        assert kern.epilog_tmem_load_repetition == 16
        out_dtype = Float8E4M3FN if emit_mxfp8 else BFloat16
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        entry = Mxfp8DecodeTp1Q8Kv8Entry(kern) if emit_mxfp8 else kern
        args = [
            entry,
            _make_fake_tensor(Float8E4M3FN, (total_q, 128, 256), stride_order=(2, 1, 0), assumed_align=128),
            cute.runtime.make_fake_tensor(
                Float8E4M3FN, (cute.sym_int64(divisibility=1), 128, 256), stride=(128 * 256, 256, 1), assumed_align=16
            ),
            _make_fake_tensor(Int32, (1, total_q, 128), stride_order=(2, 1, 0), assumed_align=16),
            _make_fake_tensor(Int32, (1, total_q), stride_order=(1, 0), assumed_align=4),
            _make_fake_tensor(Int32, (total_q,), stride_order=(0,), assumed_align=4),
            _make_fake_tensor(Int32, (total_q,), stride_order=(0,), assumed_align=4),
            _make_fake_tensor(Int32, (cute.sym_int64(), cute.sym_int64()), stride_order=(1, 0), assumed_align=4),
            _make_fake_tensor(out_dtype, (total_q, 128, 192), stride_order=(2, 1, 0), assumed_align=128),
            Float32(1.0),
        ]
        if emit_mxfp8:
            args.append(
                _make_fake_tensor(Int32, (192, cute.sym_int64(divisibility=4)), stride_order=(1, 0), assumed_align=16)
            )
        args.append(stream)
        return cute.compile(*args, options="--enable-tvm-ffi --opt-level 3")

    compiled_bf16 = _compile_sm100(False)
    bf16_out = torch.empty((rows, 128, 192), dtype=torch.bfloat16, device=device)
    compiled_bf16(
        inputs["q"],
        inputs["paged_kv"],
        inputs["indices"],
        inputs["lengths"],
        wrapper._rows.row_local_valid,
        wrapper._rows.row_request,
        wrapper._state["page_table"],
        bf16_out,
        inputs["sm_scale"],
    )
    expected, _ = attention_reference(inputs)
    assert check_attention(bf16_out, expected, "decode")["passed"]
    ref_fp8, ref_scale_storage = _mxfp8_ue8m0_reference(bf16_out)

    compiled = _compile_sm100(True)
    out_fp8 = torch.empty((rows, 128, 192), dtype=torch.float8_e4m3fn, device=device)
    scale_storage = torch.zeros((192, aligned_mn), dtype=torch.int32, device=device)
    compiled(
        inputs["q"],
        inputs["paged_kv"],
        inputs["indices"],
        inputs["lengths"],
        wrapper._rows.row_local_valid,
        wrapper._rows.row_request,
        wrapper._state["page_table"],
        out_fp8,
        inputs["sm_scale"],
        scale_storage,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    assert torch.equal(scale_storage, ref_scale_storage)


def _swizzle_128x4_from_col_major(ref_scale_storage: torch.Tensor, rows: int) -> torch.Tensor:
    """Reference repack from column-major [192, aligned_mn] int32 to 128x4 uint8."""
    k4 = ref_scale_storage.shape[0]
    num_tiles = (rows + 127) // 128
    dst = torch.zeros((num_tiles, k4, 32, 4), dtype=torch.int32, device=ref_scale_storage.device)
    for r in range(rows):
        dst[r // 128, :, r % 32, (r % 128) // 32] = ref_scale_storage[:, r]
    return dst.view(torch.uint8).view(-1)


@pytest.mark.parametrize("qs", [(8,) * 12, (8,) * 20, (8,) * 24])
def test_unsplit_decode_emit_mxfp8_swizzled_128x4_matches_reference(qs):
    wrapper, inputs = _unsplit_decode_wrapper(qs, seed=71)
    bf16_out = wrapper.run(
        inputs["q"], inputs["paged_kv"], inputs["indices"], inputs["lengths"]
    ).clone()
    ref_fp8, ref_scale_storage = _mxfp8_ue8m0_reference(bf16_out)
    rows = sum(qs)
    ref_swiz = _swizzle_128x4_from_col_major(ref_scale_storage, rows)

    res = wrapper.run(
        inputs["q"],
        inputs["paged_kv"],
        inputs["indices"],
        inputs["lengths"],
        emit_mxfp8=True,
        mxfp8_scale_layout="swizzled_128x4",
    )
    assert isinstance(res, tuple) and len(res) == 2
    out_fp8, out_scale = res
    assert out_fp8.dtype == torch.float8_e4m3fn and out_fp8.shape == (rows, 128, 192)
    assert out_scale.dtype == torch.uint8 and out_scale.shape == ref_swiz.shape
    torch.cuda.synchronize()
    assert torch.equal(out_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    assert torch.equal(out_scale, ref_swiz)


def _unsplit_decode_wrapper(qs, seed):
    ks = tuple(2048 + 337 * (b % 11) for b in range(len(qs)))
    inputs = _paged_inputs(qs, ks, seed=seed)
    wrapper = BatchAttentionWithPagedKVCacheWrapper()
    wrapper.plan(inputs["cu_q"], inputs["seq_lens"], inputs["pages"])
    from inference.msa_v2.attention.q8kv8.gqa128.decode_policy import tp1_decode_variant_shape

    variant_shape = tp1_decode_variant_shape(int(wrapper._state["variant"]))
    if wrapper._route != "decode_rows" or variant_shape != (1, 1):
        pytest.skip("device occupancy runs this shape on a split or prefill variant")
    return wrapper, inputs


def _ue8m0_exponent_by_division(bf16_out: torch.Tensor) -> torch.Tensor:
    """Group-32 UE8M0 exponents from the definition ceil(log2(amax / 448)) in float64."""
    amax = bf16_out.double().reshape(bf16_out.shape[0], -1, 32).abs().amax(dim=-1).clamp_min(1e-10)
    return (torch.ceil(torch.log2(amax / 448.0)) + 127).clamp(max=254).to(torch.int32)


def test_mxfp8_ue8m0_test_reference_matches_exact_division_for_every_bf16_amax():
    # The mirrored reference (amax * fp32(1/448) plus a mantissa bump) must not move the
    # rounding at any power-of-two boundary of the exact division.
    bits = torch.arange(0, 0x7F80, dtype=torch.int32)
    amax_all = (bits << 16).view(torch.float32).to(torch.bfloat16)
    for start in range(0, amax_all.numel(), 2048):
        amax = amax_all[start : start + 2048]
        group = torch.zeros((amax.numel(), 128, 192), dtype=torch.bfloat16)
        group[:, 0, 0] = amax
        _, packed = _mxfp8_ue8m0_reference(group)
        got = (packed[0, : amax.numel()] & 0xFF).to(torch.int32)
        assert torch.equal(got, _ue8m0_exponent_by_division(group)[:, 0])


@pytest.mark.parametrize("layout", ["col_major", "swizzled_128x4"])
def test_unsplit_decode_emit_mxfp8_follows_the_ue8m0_definition(layout):
    qs = (8,) * 20
    wrapper, inputs = _unsplit_decode_wrapper(qs, seed=73)
    bf16_out = wrapper.run(inputs["q"], inputs["paged_kv"], inputs["indices"], inputs["lengths"]).clone()
    out_fp8, out_scale = wrapper.run(
        inputs["q"], inputs["paged_kv"], inputs["indices"], inputs["lengths"],
        emit_mxfp8=True, mxfp8_scale_layout=layout,
    )
    torch.cuda.synchronize()
    rows = sum(qs)
    want = _ue8m0_exponent_by_division(bf16_out)  # [rows, 768]
    if layout == "col_major":
        got = out_scale.contiguous().view(torch.uint8).reshape(rows, 768).to(torch.int32)
    else:
        tiles = out_scale.view(-1, 192, 32, 4, 4)  # [row tile, group quad, lane, quarter, byte]
        got = torch.empty((rows, 768), dtype=torch.int32, device=out_scale.device)
        for r in range(rows):
            got[r] = tiles[r // 128, :, r % 32, (r % 128) // 32, :].reshape(-1).to(torch.int32)
    assert torch.equal(got, want)
    # Dequantized E4M3 values stay within the FP8 rounding bound of the BF16 output.
    scale = torch.exp2((want - 127).double()).unsqueeze(-1)
    deq = out_fp8.double().reshape(rows, 768, 32) * scale
    ref = bf16_out.double().reshape(rows, 768, 32)
    assert bool((deq - ref).abs().le(ref.abs() * 2.0**-4 + scale * 2.0**-10 + 1e-30).all())


def test_unsplit_decode_emit_mxfp8_swizzled_128x4_replays_in_a_cuda_graph():
    qs = (8,) * 12
    wrapper, inputs = _unsplit_decode_wrapper(qs, seed=74)
    args = (inputs["q"], inputs["paged_kv"], inputs["indices"], inputs["lengths"])
    kwargs = dict(emit_mxfp8=True, mxfp8_scale_layout="swizzled_128x4")
    ref_fp8, ref_scale = wrapper.run(*args, **kwargs)
    ref_fp8, ref_scale = ref_fp8.clone(), ref_scale.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        g_fp8, g_scale = wrapper.run(*args, **kwargs)
    g_fp8.view(torch.uint8).fill_(0x7F)
    g_scale[ref_scale != 0] = 0xFF  # the zero padding rows are owned by the plan, not rewritten
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_fp8.view(torch.uint8), ref_fp8.view(torch.uint8))
    assert torch.equal(g_scale, ref_scale)


def test_launch_tp1_decode_checks_out_scale_against_the_artifact_scale_layout(monkeypatch):
    from inference.msa_v2.attention.q8kv8.gqa128 import interface as backend
    import inference.msa_v2.attention.interface as frontend

    qs = (8,) * 12  # 96 rows: 4-aligned storage is [192, 96], 128-aligned is [192, 128]
    wrapper, inputs = _unsplit_decode_wrapper(qs, seed=75)
    run_args = (inputs["q"], inputs["paged_kv"], inputs["indices"], inputs["lengths"])
    wrapper.run(*run_args, emit_mxfp8=True)
    launches = []
    real_launch = backend._launch_tp1_decode

    def recording_launch(*args, **kwargs):
        launches.append(args)
        return real_launch(*args, **kwargs)

    monkeypatch.setattr(frontend, "_launch_tp1_decode", recording_launch)
    wrapper.run(*run_args, emit_mxfp8=True)
    operands = launches[-1][1:]
    calls = []

    def record(*args):
        calls.append(args)

    device = inputs["q"].device
    col_major = torch.zeros((192, 96), dtype=torch.int32, device=device)
    swizzled = torch.zeros((192, 128), dtype=torch.int32, device=device)
    col_major_artifact = backend._Mxfp8DecodeArtifact(record, "col_major")
    swizzled_artifact = backend._Mxfp8DecodeArtifact(record, "swizzled_128x4")
    backend._launch_tp1_decode(col_major_artifact, *operands, out_scale=col_major)
    backend._launch_tp1_decode(swizzled_artifact, *operands, out_scale=swizzled)
    assert len(calls) == 2
    # Storage padded for the other layout would let the epilogue write past it.
    with pytest.raises(ValueError, match="out_scale"):
        backend._launch_tp1_decode(swizzled_artifact, *operands, out_scale=col_major)
    with pytest.raises(ValueError, match="out_scale"):
        backend._launch_tp1_decode(col_major_artifact, *operands, out_scale=swizzled)
    # A BF16 artifact takes no scale storage, and an MXFP8 artifact requires it.
    with pytest.raises(ValueError, match="out_scale"):
        backend._launch_tp1_decode(record, *operands, out_scale=col_major)
    with pytest.raises(ValueError, match="out_scale"):
        backend._launch_tp1_decode(col_major_artifact, *operands)
    assert len(calls) == 2


def test_emit_mxfp8_falls_back_to_bf16_on_split_prefill_and_caller_out():
    # Split decode plan (8 rows -> multi-split on SM100/SM103) returns BF16 tensor.
    split_in = _paged_inputs((1,) * 8, tuple(2048 + 128 * b for b in range(8)), seed=61)
    wrapper = BatchAttentionWithPagedKVCacheWrapper()
    wrapper.plan(split_in["cu_q"], split_in["seq_lens"], split_in["pages"])
    split_res = wrapper.run(
        split_in["q"], split_in["paged_kv"], split_in["indices"], split_in["lengths"], emit_mxfp8=True
    )
    assert isinstance(split_res, torch.Tensor) and split_res.dtype == torch.bfloat16

    # Unsplit decode plan with caller-supplied BF16 out buffer keeps BF16 destination.
    unsplit_in = _paged_inputs((1,) * 80, tuple(2048 + 64 * (b % 8) for b in range(80)), seed=62)
    wrapper.plan(unsplit_in["cu_q"], unsplit_in["seq_lens"], unsplit_in["pages"])
    caller_out = torch.empty((80, 128, 192), dtype=torch.bfloat16, device=unsplit_in["q"].device)
    out_res = wrapper.run(
        unsplit_in["q"],
        unsplit_in["paged_kv"],
        unsplit_in["indices"],
        unsplit_in["lengths"],
        out=caller_out,
        emit_mxfp8=True,
    )
    assert out_res is caller_out

    # Paged prefill plan (> SM count and > Q8KV8_DECODE_MAX_QUERY) returns BF16 tensor.
    prefill_in = _paged_inputs((257,), (4096,), seed=63)
    wrapper.plan(prefill_in["cu_q"], prefill_in["seq_lens"], prefill_in["pages"])
    assert wrapper._route == "paged_rows"
    prefill_res = wrapper.run(
        prefill_in["q"], prefill_in["paged_kv"], prefill_in["indices"], prefill_in["lengths"], emit_mxfp8=True
    )
    assert isinstance(prefill_res, torch.Tensor) and prefill_res.dtype == torch.bfloat16


@pytest.mark.parametrize("qs", [(1, 3), (257,)])
def test_bf16_q_saturates_matches_e4m3_and_replays_in_cuda_graph(qs):
    device = _require_blackwell()
    ks = tuple(2048 + 512 * b for b in range(len(qs)))
    inputs = _paged_inputs(qs, ks, seed=91)
    rows = sum(qs)
    gen = torch.Generator(device=device).manual_seed(92)
    q_bf16 = (torch.randn((rows, 128, 256), generator=gen, device=device) * 0.25).to(torch.bfloat16)
    q_bf16[0, 0, 0] = 600.0
    q_bf16[0, 0, 1] = -600.0
    q_e4m3_ref = q_bf16.float().clamp(-448.0, 448.0).to(torch.float8_e4m3fn)

    wrapper = BatchAttentionWithPagedKVCacheWrapper()
    wrapper.plan(inputs["cu_q"], inputs["seq_lens"], inputs["pages"])
    expected = wrapper.run(q_e4m3_ref, inputs["paged_kv"], inputs["indices"], inputs["lengths"]).clone()
    actual = wrapper.run(q_bf16, inputs["paged_kv"], inputs["indices"], inputs["lengths"]).clone()
    assert torch.equal(actual, expected)

    out = torch.empty_like(expected)
    wrapper.run(q_bf16, inputs["paged_kv"], inputs["indices"], inputs["lengths"], out=out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        wrapper.run(q_bf16, inputs["paged_kv"], inputs["indices"], inputs["lengths"], out=out)
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, expected)

    from inference.msa_v2.attention.preprocess import interface as preprocess

    preprocess._CAST_BF16_E4M3_CACHE.clear()
    reloaded = wrapper.run(q_bf16, inputs["paged_kv"], inputs["indices"], inputs["lengths"]).clone()
    assert torch.equal(reloaded, expected)


def test_global_blocks_and_row_packed_modes_match_paged_logical_and_replay_graph():
    from inference.msa_v2.attention import prepare_ragged_metadata
    from inference.msa_v2.attention.preprocess import interface as preprocess

    device = _require_blackwell()
    assert BatchAttentionWithPagedKVCacheWrapper.supports_topk_mode((8,) * 4, "global_blocks", device=device)
    assert not BatchAttentionWithPagedKVCacheWrapper.supports_topk_mode(
        (32,) * 8, "global_blocks", device=device
    )
    assert not BatchAttentionWithPagedKVCacheWrapper.supports_topk_mode(
        (8,) * 4, "global_blocks", kv_dtype=torch.uint8, device=device
    )
    assert BatchAttentionWithPagedKVCacheWrapper.supports_topk_mode((32,) * 8, "row_packed", device=device)

    qs = (8, 5, 3)
    ks = (3075, 4111, 2065)
    inputs = _paged_inputs(qs, ks, seed=103)
    rows = sum(qs)
    num_pages = int(inputs["paged_kv"].shape[0])

    logical = BatchAttentionWithPagedKVCacheWrapper()
    logical.plan(inputs["cu_q"], inputs["seq_lens"], inputs["pages"])
    ref_out = logical.run(inputs["q"], inputs["paged_kv"], inputs["indices"], inputs["lengths"]).clone()

    # Translate per-request logical TopK blocks into pool-global 16-token block IDs.
    row_req = torch.repeat_interleave(
        torch.arange(len(qs), device=device, dtype=torch.int64),
        torch.tensor(qs, device=device, dtype=torch.int64),
    )
    row_lens = torch.cat(
        [
            torch.arange(k - q + 1, k + 1, device=device, dtype=torch.int32)
            for q, k in zip(qs, ks)
        ]
    )
    global_idx = torch.full_like(inputs["indices"], -1)
    for r in range(rows):
        cnt = int(inputs["lengths"][0, r].item())
        log_b = inputs["indices"][0, r, :cnt].long()
        phys_pages = inputs["pages"][row_req[r], log_b // 8].to(torch.int32)
        global_idx[0, r, :cnt] = phys_pages * 8 + (log_b % 8).to(torch.int32)

    glob = BatchAttentionWithPagedKVCacheWrapper()
    glob.plan(
        inputs["cu_q"],
        inputs["seq_lens"],
        topk_mode="global_blocks",
        num_kv_pages=num_pages,
    )
    assert glob.topk_mode == "global_blocks" and glob.page_table is None
    glob.validate_metadata(global_idx, inputs["lengths"], kv_cache=inputs["paged_kv"])
    glob_out = glob.run(
        inputs["q"],
        inputs["paged_kv"].view(-1, 1, 256),
        global_idx,
        inputs["lengths"],
    ).clone()
    assert torch.equal(glob_out, ref_out)

    # Build row_packed KV with -1 holes and partial frontier block placed in the middle column (col 13).
    flat_blocks = inputs["paged_kv"].view(-1, BLOCK, 256)
    packed_kv = torch.zeros((rows * TOPK, BLOCK, 256), dtype=torch.float8_e4m3fn, device=device)
    # Strided slot_block_ids view (row stride 136 > 128) to exercise non-128 row strides.
    slot_storage = torch.full((rows, 136), -1, dtype=torch.int32, device=device)
    slot_ids = slot_storage[:, :TOPK]
    for r in range(rows):
        cnt = int(inputs["lengths"][0, r].item())
        last_log = int(inputs["indices"][0, r, cnt - 1].item())
        last_glob = int(global_idx[0, r, cnt - 1].item())
        packed_kv[r * TOPK + 13] = flat_blocks[last_glob]
        slot_ids[r, 13] = last_log
        avail = [c for c in range(TOPK) if c != 13 and c % 4 != 1][: cnt - 1]
        for j, col in enumerate(avail):
            packed_kv[r * TOPK + col] = flat_blocks[int(global_idx[0, r, j].item())]
            slot_ids[r, col] = int(inputs["indices"][0, r, j].item())
    # Note: if cnt - 1 > len(avail), keep exact subset in global_idx too so both attend identical blocks.
    keep_hist = min(int(inputs["lengths"][0].min().item()) - 1, 90)
    packed_kv.zero_()
    slot_ids.fill_(-1)
    trimmed_glob = torch.full_like(global_idx, -1)
    trimmed_len = torch.zeros_like(inputs["lengths"])
    for r in range(rows):
        cnt = int(inputs["lengths"][0, r].item())
        nh = min(cnt - 1, keep_hist)
        last_log = int(inputs["indices"][0, r, cnt - 1].item())
        last_glob = int(global_idx[0, r, cnt - 1].item())
        packed_kv[r * TOPK + 13] = flat_blocks[last_glob]
        slot_ids[r, 13] = last_log
        avail = [c for c in range(TOPK) if c != 13 and c % 5 != 2][:nh]
        for j, col in enumerate(avail):
            g_blk = int(global_idx[0, r, j].item())
            packed_kv[r * TOPK + col] = flat_blocks[g_blk]
            slot_ids[r, col] = int(inputs["indices"][0, r, j].item())
            trimmed_glob[0, r, j] = g_blk
        trimmed_glob[0, r, nh] = last_glob
        trimmed_len[0, r] = nh + 1

    ref_trimmed = glob.run(inputs["q"], inputs["paged_kv"], trimmed_glob, trimmed_len).clone()
    packed = BatchAttentionWithPagedKVCacheWrapper()
    packed.plan(inputs["cu_q"], inputs["seq_lens"], topk_mode="row_packed")
    assert packed.topk_mode == "row_packed" and packed.page_table is None
    packed.validate_metadata(slot_ids)
    packed_out = packed.run(inputs["q"], packed_kv, slot_ids, row_seq_lens=row_lens).clone()
    assert torch.equal(packed_out, ref_trimmed)

    # Ragged CUDA Graph replay with q_lens + prefix_lens + num_reqs across global_blocks and row_packed.
    batch_size, max_rows, max_q_len = 4, 24, 8
    q_lens_dev = torch.tensor([5, 0, 8, 3], dtype=torch.int32, device=device)
    prefix_dev = torch.tensor([1024, 2048, 3075, 1537], dtype=torch.int64, device=device)
    num_reqs_dev = torch.tensor([4], dtype=torch.int32, device=device)

    cu_q_r, seq_r, pref_r = prepare_ragged_metadata(
        q_lens_dev, prefix_lens=prefix_dev, num_reqs=num_reqs_dev
    )
    assert cu_q_r.tolist() == [0, 5, 5, 13, 16]
    assert seq_r.tolist() == [1029, 0, 3083, 1540]
    assert pref_r.tolist() == [1024, 0, 3075, 1537]

    rag_glob = BatchAttentionWithPagedKVCacheWrapper()
    rag_glob.plan_ragged(
        batch_size,
        max_rows,
        max_q_len,
        topk_mode="global_blocks",
        num_kv_pages=num_pages,
        device=device,
    )
    rag_pack = BatchAttentionWithPagedKVCacheWrapper()
    rag_pack.plan_ragged(
        batch_size,
        max_rows,
        max_q_len,
        topk_mode="row_packed",
        device=device,
    )
    q_rag = torch.zeros((max_rows, 128, 256), dtype=torch.float8_e4m3fn, device=device)
    q_rag[:rows].copy_(inputs["q"])
    glob_rag_idx = torch.full((1, max_rows, TOPK), -1, dtype=torch.int32, device=device)
    glob_rag_len = torch.zeros((1, max_rows), dtype=torch.int32, device=device)
    pack_rag_kv = torch.zeros((max_rows * TOPK, BLOCK, 256), dtype=torch.float8_e4m3fn, device=device)
    pack_rag_slots = torch.full((max_rows, TOPK), -1, dtype=torch.int32, device=device)
    glob_rag_idx[:, :rows].copy_(trimmed_glob)
    glob_rag_len[:, :rows].copy_(trimmed_len)
    pack_rag_kv[: rows * TOPK].copy_(packed_kv)
    pack_rag_slots[:rows].copy_(slot_ids)
    # Match prefix_dev + q_lens_dev = (8, 0, 5, 3) -> rows=16
    q_lens_dev.copy_(torch.tensor([8, 0, 5, 3], dtype=torch.int32, device=device))
    prefix_dev.copy_(torch.tensor([ks[0] - 8, 999, ks[1] - 5, ks[2] - 3], dtype=torch.int64, device=device))

    out_g = torch.empty((max_rows, 128, 192), dtype=torch.bfloat16, device=device)
    out_p = torch.empty((max_rows, 128, 192), dtype=torch.bfloat16, device=device)
    for _ in range(2):
        rag_glob.refresh_ragged(q_lens=q_lens_dev, prefix_lens=prefix_dev, num_reqs=num_reqs_dev)
        rag_glob.run(q_rag, inputs["paged_kv"], glob_rag_idx, glob_rag_len, out=out_g)
        rag_pack.refresh_ragged(q_lens=q_lens_dev, prefix_lens=prefix_dev, num_reqs=num_reqs_dev)
        rag_pack.run(q_rag, pack_rag_kv, pack_rag_slots, out=out_p)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        rag_glob.refresh_ragged(q_lens=q_lens_dev, prefix_lens=prefix_dev, num_reqs=num_reqs_dev)
        rag_glob.run(q_rag, inputs["paged_kv"], glob_rag_idx, glob_rag_len, out=out_g)
        rag_pack.refresh_ragged(q_lens=q_lens_dev, prefix_lens=prefix_dev, num_reqs=num_reqs_dev)
        rag_pack.run(q_rag, pack_rag_kv, pack_rag_slots, out=out_p)

    out_g.fill_(float("nan"))
    out_p.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g[:rows], out_p[:rows])
    assert check_attention(out_g[:rows], ref_trimmed.float(), "decode")["passed"]
    assert torch.count_nonzero(out_g[rows:]).item() == 0
    assert torch.count_nonzero(out_p[rows:]).item() == 0

    # Active num_reqs truncation (num_reqs = 1 -> only slot 0's 8 rows active).
    num_reqs_dev.fill_(1)
    glob_rag_len[:, 8:].zero_()
    pack_rag_slots[8:].fill_(-1)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_g[:8], out_p[:8])
    assert check_attention(out_g[:8], ref_trimmed[:8].float(), "decode")["passed"]
    assert torch.count_nonzero(out_g[8:]).item() == 0
    assert torch.count_nonzero(out_p[8:]).item() == 0

    # Verify AOT reload of _PackRowSlotTopk and _PrepareRaggedMetadata.
    from inference.msa_v2.metadata import interface as metadata

    preprocess._PACK_ROW_SLOT_TOPK_CACHE.clear()
    metadata._PREPARE_RAGGED_METADATA_CACHE.clear()
    num_reqs_dev.fill_(4)
    glob_rag_len[:, :rows].copy_(trimmed_len)
    pack_rag_slots[:rows].copy_(slot_ids)
    rag_glob.refresh_ragged(q_lens=q_lens_dev, prefix_lens=prefix_dev, num_reqs=num_reqs_dev)
    rag_pack.refresh_ragged(q_lens=q_lens_dev, prefix_lens=prefix_dev, num_reqs=num_reqs_dev)
    reloaded_g = rag_glob.run(q_rag, inputs["paged_kv"], glob_rag_idx, glob_rag_len).clone()
    reloaded_p = rag_pack.run(q_rag, pack_rag_kv, pack_rag_slots).clone()
    assert torch.equal(reloaded_p[:rows], reloaded_g[:rows])


def _unswizzle_128x4(sf: torch.Tensor, rows: int) -> torch.Tensor:
    """FlashInfer 128x4 UE8M0 bytes -> [rows, 768] (group k of token q)."""
    q = torch.arange(rows, device=sf.device)[:, None]
    k = torch.arange(768, device=sf.device)[None, :]
    off = (q // 128 * 192 + k // 4) * 512 + q % 32 * 16 + (q % 128) // 32 * 4 + k % 4
    return sf.view(torch.uint8).view(-1)[off]


def _paged_prefill_mxfp8_setup(qs, ks, *, seed: int, zero_first_three: bool = False):
    fi = pytest.importorskip("flashinfer")
    inputs = _paged_inputs(qs, ks, seed=seed)
    if zero_first_three:
        inputs["lengths"][0, :3] = 0
        inputs["indices"][0, :3].fill_(-1)
    wrapper = BatchAttentionWithPagedKVCacheWrapper()
    wrapper.plan(inputs["cu_q"], inputs["seq_lens"], inputs["pages"])
    if wrapper.route != "paged_rows" or torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("MXFP8 prefill O is built for the SM103 paged prefill")
    rows = sum(qs)
    args = (inputs["q"], inputs["paged_kv"], inputs["indices"], inputs["lengths"])
    bf16_out = wrapper.run(*args).clone()
    ref_q, ref_s = fi.mxfp8_quantize(bf16_out.view(rows, -1), is_sf_swizzled_layout=True, alignment=32)
    return wrapper, inputs, args, rows, ref_q, ref_s


@pytest.mark.parametrize("layout", ["col_major", "swizzled_128x4"])
@pytest.mark.parametrize(
    "qs,ks,pad",
    [
        ((8192,), (8192,), 0),
        ((16384,), (16384,), 0),
        ((4096, 4096), (6144, 12000), 0),
        ((1000, 2333), (3000, 9000), 0),
        ((4096, 4093), (6144, 12000), 22),
        ((4093,), (9000,), 3),
    ],
)
def test_paged_prefill_emit_mxfp8_matches_flashinfer(layout, qs, ks, pad):
    wrapper, inputs, args, rows, ref_q, ref_s = _paged_prefill_mxfp8_setup(
        qs, ks, seed=91 if pad == 0 else 93, zero_first_three=(pad == 0)
    )
    padded = rows + pad
    dev = inputs["q"].device
    big_o = (
        torch.full((padded, 128, 192), 0x7E, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
        if pad
        else None
    )
    if layout == "swizzled_128x4":
        sf_bytes = (padded + 127) // 128 * 128 * 768
        big_s = torch.full((sf_bytes,), 0x5A if pad else 0, dtype=torch.uint8, device=dev)
    else:
        start = 4 if pad else 0
        aligned_mn = (start + padded + 3) // 4 * 4
        s_storage = torch.full((192, aligned_mn), 0x5A5A5A5A if pad else 0, dtype=torch.int32, device=dev)
        big_s = s_storage.T[start : start + padded]

    out_fp8, out_scale = wrapper.run(
        *args,
        emit_mxfp8=True,
        mxfp8_scale_layout=layout,
        out=big_o[:rows] if big_o is not None else None,
        out_scale=big_s,
    )
    torch.cuda.synchronize()
    assert out_fp8.dtype == torch.float8_e4m3fn and out_fp8.shape == (rows, 128, 192)
    assert out_scale is big_s
    assert torch.equal(out_fp8.view(torch.uint8).view(rows, -1), ref_q.view(torch.uint8))
    if pad:
        assert out_fp8.data_ptr() == big_o.data_ptr()
        assert (big_o[rows:].view(torch.uint8) == 0x7E).all()

    ref_unswiz = _unswizzle_128x4(ref_s, rows)
    if layout == "swizzled_128x4":
        if pad:
            got = _unswizzle_128x4(big_s, padded)
            assert torch.equal(got[:rows], ref_unswiz)
            assert (got[rows:] == 0x5A).all()
        else:
            assert torch.equal(out_scale, ref_s.view(torch.uint8).view(-1))
    else:
        ref_col = ref_unswiz.contiguous().view(torch.int32)
        assert torch.equal(big_s[:rows], ref_col)
        if pad:
            assert (s_storage[:, :start] == 0x5A5A5A5A).all()
            assert (s_storage[:, start + rows :] == 0x5A5A5A5A).all()

    # Without a caller scale buffer the prefill keeps its BF16 O.
    plain = wrapper.run(*args, emit_mxfp8=True, mxfp8_scale_layout=layout)
    assert isinstance(plain, torch.Tensor) and plain.dtype == torch.bfloat16


def test_paged_prefill_emit_mxfp8_validation_and_empty_batch():
    wrapper, inputs, args, rows, _, _ = _paged_prefill_mxfp8_setup((4096,), (8192,), seed=95)
    dev = inputs["q"].device
    bad_layout_s = torch.empty((192, (rows + 3) // 4 * 4), dtype=torch.int32, device=dev).transpose(-1, -2)[:rows, :]
    with pytest.raises(ValueError, match="mxfp8_scale_layout"):
        wrapper.run(*args, emit_mxfp8=True, mxfp8_scale_layout="bad", out_scale=bad_layout_s)
    with pytest.raises(ValueError):
        wrapper.run(*args, emit_mxfp8=True, mxfp8_scale_layout="col_major", out_scale=bad_layout_s.contiguous())
    with pytest.raises(ValueError):
        wrapper.run(*args, emit_mxfp8=True, mxfp8_scale_layout="swizzled_128x4", out_scale=torch.empty(16, dtype=torch.uint8, device=dev))
    with pytest.raises(ValueError):
        wrapper.run(*args, emit_mxfp8=True, mxfp8_scale_layout="swizzled_128x4", out_scale=torch.empty((rows + 127) // 128 * 128 * 768, dtype=torch.uint8))

    # Empty batch (num_rows == 0) with valid out_scale must succeed without launching.
    wrapper._rows = type(wrapper._rows).allocate((), dev)
    empty_q = inputs["q"][:0]
    empty_idx = inputs["indices"][:, :0]
    empty_len = inputs["lengths"][:, :0]
    empty_col = torch.empty((192, 0), dtype=torch.int32, device=dev).transpose(-1, -2)
    o_col, s_col = wrapper.run(empty_q, inputs["paged_kv"], empty_idx, empty_len, emit_mxfp8=True, mxfp8_scale_layout="col_major", out_scale=empty_col)
    assert o_col.shape == (0, 128, 192) and o_col.dtype == torch.float8_e4m3fn and s_col is empty_col
    empty_swiz = torch.empty(0, dtype=torch.uint8, device=dev)
    o_swiz, s_swiz = wrapper.run(empty_q, inputs["paged_kv"], empty_idx, empty_len, emit_mxfp8=True, mxfp8_scale_layout="swizzled_128x4", out_scale=empty_swiz)
    assert o_swiz.shape == (0, 128, 192) and o_swiz.dtype == torch.float8_e4m3fn and s_swiz is empty_swiz
