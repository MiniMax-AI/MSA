"""Public Q8KV4 integration: full small outputs, ownership, replay and cache."""

import dataclasses

import cutlass
from packaging.version import Version
import pytest
import torch

from inference.msa_v2.attention import sparse_attn_fp8_prefill_func
from inference.msa_v2.common.device_limits import device_limits, device_sm_count
from inference.msa_v2.attention.q8kv4.gqa128 import compiled_kernels
from inference.msa_v2.attention.q8kv8.gqa128 import interface as q8kv8_interface
from tests.inference.msa_v2.attention.q8kv4.gqa128.utils import (
    assert_close,
    backend,
    dequantize_e4m3,
    make_inputs,
    plan,
    reference,
    run,
    timed_run,
    uniform_q,
)

pytestmark = pytest.mark.gpu

LAYERS_PER_STEP = 4


def _fail(*args, **kwargs):
    raise AssertionError("run must not allocate GPU storage or read device metadata")


def _host_only(method):
    """Allow a host-tensor method on CPU tensors only (no device reads)."""

    def guarded(self, *args, **kwargs):
        if self.is_cuda:
            raise AssertionError("plan must not read device metadata")
        return method(self, *args, **kwargs)

    return guarded


def _step_layer(inputs, seed):
    """Another layer of the same step: own TopK, Q, KV and scales."""
    layer = make_inputs(inputs.qs, inputs.ks, paged=inputs.paged, seed=seed)
    return dataclasses.replace(layer, pages=inputs.pages) if inputs.paged else layer


@pytest.fixture(autouse=True)
def require_blackwell():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("SM100 or SM103 is required")
    assert Version(cutlass.__version__) >= Version("4.8.1")
    assert cutlass.CUDA_VERSION.major >= 13
    torch.cuda.set_device(0)


@pytest.mark.parametrize(
    "qs,ks,paged",
    [
        ((8,), (2051,), True),
        ((16,), (4099,), True),
        ((8,) * 4, (2051, 2177, 2303, 2437), True),
        ((8,) * 9, tuple(2033 + 17 * b for b in range(9)), True),
        # Plans of more than one wave of rows on the persistent grid: mixed
        # TopK lengths (rows ordered by step count), equal lengths (index
        # order), and three waves with one-step rows.
        ((8,) * 24, tuple(2051 + 409 * b for b in range(24)), True),
        ((8,) * 24, (4099,) * 24, True),
        ((8,) * 64, tuple(24 + (997 * b) % 20000 for b in range(64)), True),
        # A split plan in which one request has a single TopK step.
        ((8,) * 3, (2051, 40, 4099), True),
        # Row-generic paged decode: any query length per request (zero
        # included), KV from one token up, and caches read in place through
        # their own page strides (split-8, -4, -2 and persistent plans).
        ((1,), (1,), "component"),
        ((1,) * 5, (1, 2, 15, 16, 17), "separate"),
        ((2, 3, 1, 4), (129, 2047, 18, 4099), "component"),
        ((0, 7, 0, 3), (0, 17, 129, 33), "separate"),
        ((17,), (4099,), True),
        ((1, 8), (1 << 20, (1 << 20) - 5), "separate"),
        ((9, 15, 16, 7, 1), (2049, 100001, 3000, 160, 20000), "component"),
        ((33, 2), (70000, 65), "separate"),
        (
            tuple((1, 2, 3, 4, 7, 8, 9, 15, 16)[b % 9] for b in range(40)),
            tuple(17 + (7919 * b) % 50000 for b in range(40)),
            "component",
        ),
        (
            tuple((1, 2, 3, 4, 7, 8, 9, 15, 16)[(5 * b) % 9] for b in range(256)),
            tuple(1 + (104729 * b) % 12000 for b in range(256)),
            "separate",
        ),
        # Past the in-kernel deal capacity: the strided persistent walk.
        ((16,) * 300, tuple(16 + (7919 * b) % 9000 for b in range(300)), "component"),
        # 2048 rows of 16-row requests over a 4096-token table: the decode
        # wrapper runs the paged prefill on SM103 and the decode kernel on SM100.
        ((16,) * 128, tuple(17 + (7919 * b) % 4079 for b in range(128)), True),
        ((7,), (17,), False),
        ((65,), (193,), False),
        ((7, 19, 2), (513, 771, 145), False),
        ((0, 7, 0, 3), (0, 17, 129, 33), False),
        ((8,), (1024,), False),
        ((16,) * 32, (1024,) * 32, False),
        ((127, 128, 129), (51073, 51209, 51523), False),
        # Off-grid shapes exercise rules, including unequal aligned KV segments.
        ((8, 8, 8), (1152, 1408, 1792), False),
        ((23, 5, 61), (789, 101, 1727), False),
        ((16,) * 48, (1536,) * 48, False),
        # Short queries over long KV: the small-Q launches on SM103 (four KV
        # splits, one CTA per row) and the general prefill beyond 128 rows,
        # with KV that does not fill a whole conversion span.
        ((8,), (60000,), False),
        ((32,), (131071,), False),
        ((160,), (270000,), False),
        ((1100,), (270000,), False),
        ((8,), (1500,), False),
        ((2,), (1900,), False),
        ((4,), (2000,), False),
    ],
)
def test_correctness_and_plan_owned_storage(qs, ks, paged):
    inputs = make_inputs(qs, ks, paged=paged)
    expected = reference(inputs)
    wrapper = plan(inputs)
    state = backend(wrapper)._state
    buffers = {
        f.name: getattr(state, f.name)
        for f in dataclasses.fields(state)
        if isinstance(getattr(state, f.name), torch.Tensor)
    }
    addresses = {name: value.data_ptr() for name, value in buffers.items()}
    for value in buffers.values():
        assert value.data_ptr() not in (
            inputs.q.data_ptr(),
            inputs.kv.data_ptr(),
            inputs.scales.data_ptr(),
        )
    # Only request metadata changes here; the plan must own an immutable
    # snapshot. Every layer passes its TopK to run() instead.
    for value in (inputs.pages, inputs.cu_q, inputs.cu_k, inputs.cu_q_host, inputs.cu_k_host):
        value.zero_()
    with timed_run():
        default = run(wrapper, inputs)
    assert_close(default, expected)
    if isinstance(paged, str):
        # The same values in contiguous pages give the same bits.
        contiguous = make_inputs(qs, ks, paged=True)
        with timed_run():
            assert torch.equal(run(wrapper, contiguous), default)
    out = torch.empty_like(expected)
    # Repeated publications catch intermittent cross-CTA ordering failures.
    for _ in range(10):
        with timed_run():
            actual = run(wrapper, inputs, out=out)
        assert actual is out
        assert_close(actual, expected)
        assert torch.equal(actual, default)
    assert {name: value.data_ptr() for name, value in buffers.items()} == addresses
    assert backend(wrapper)._state is state


@pytest.mark.parametrize("requests", [1, 3], ids=["one_request", "three_requests"])
@pytest.mark.parametrize("waves", [1, 4], ids=["one_wave", "four_waves"])
def test_prefill_of_whole_waves_of_rows(waves, requests):
    # Total query rows that are a multiple of the SM count the prefill launch
    # sizes its waves by leave no final partial wave to split along KV. One
    # request plans the single-sequence artifact, three of unequal query
    # lengths the batched one; short KV keeps the reference cheap.
    rows = waves * device_sm_count(torch.device("cuda", 0))
    qs = (rows,) if requests == 1 else (rows - 40, 23, 17)
    ks = tuple(q + extra for q, extra in zip(qs, (37, 1001, 129)))
    inputs = make_inputs(qs, ks, paged=False)
    expected = reference(inputs)
    wrapper = plan(inputs)
    assert backend(wrapper).selected_path == "prefill"
    with timed_run():
        out = run(wrapper, inputs)
    assert_close(out, expected)
    with timed_run():
        assert torch.equal(run(wrapper, inputs), out)


@pytest.mark.parametrize(
    "qs,ks",
    [
        # SM103 small-Q launches (four KV splits, one CTA per row), the
        # general prefill with static and dynamic rows, and empty requests.
        ((8,), (60000,)),
        ((7, 19, 2), (513, 771, 145)),
        ((160,), (270000,)),
        ((1100,), (270000,)),
        ((0, 7, 0, 3), (0, 17, 129, 33)),
        ((23, 5, 61), (789, 101, 1727)),
    ],
)
def test_flat_prefill_is_the_q8kv8_prefill_on_dequantized_kv(qs, ks):
    """The prefill output follows the Q8KV8 prefill numerics bit for bit on
    the E4M3 KV the data contract dequantizes."""
    inputs = make_inputs(qs, ks, paged=False)
    wrapper = plan(inputs)
    assert backend(wrapper).selected_path == "prefill"
    with timed_run():
        actual = run(wrapper, inputs)
        expected = sparse_attn_fp8_prefill_func(
            inputs.q,
            dequantize_e4m3(inputs.kv, inputs.scales),
            inputs.indices,
            topk_length=inputs.lengths,
            cu_seqlens_q=inputs.cu_q,
            cu_seqlens_k=inputs.cu_k,
            softmax_scale=1 / 16,
        )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    "qs,ks,paged",
    [
        ((8,), (2051,), True),
        ((8,) * 4, (2051, 2177, 2303, 2437), True),
        ((8,) * 9, tuple(2033 + 17 * b for b in range(9)), True),
        ((8,) * 24, tuple(2051 + 409 * b for b in range(24)), True),
        ((8,) * 3, (2051, 40, 4099), True),
        ((1, 3, 0, 8), (300, 2047, 1, 4097), "component"),
        (
            (1, 2, 3, 4, 7, 8, 9, 15, 16) * 4,
            tuple(17 + 997 * b for b in range(36)),
            "separate",
        ),
    ],
)
def test_dead_slots_and_kv_tails_are_never_read(qs, ks, paged):
    # E4M3 NaN scales fill every page the step does not reference and every
    # token slot past a request's KV length on its last page: TopK entries at
    # or past topk_length (and empty rows) must load nothing, and the masked
    # tail of the local block must contribute exact zeros.
    inputs = make_inputs(qs, ks, paged=paged, stale_nan=True)
    expected = reference(inputs)
    wrapper = plan(inputs)
    with timed_run():
        out = run(wrapper, inputs)
    assert_close(out, expected)
    with timed_run():
        assert torch.equal(run(wrapper, inputs), out)


@pytest.mark.parametrize(
    "qs,ks,paged",
    [
        ((8,), (2051,), True),
        ((16,) * 3, (1100, 2477, 4099), True),
        ((8,) * 4, (4099, 5107, 6143, 7171), True),
        ((8,) * 8, tuple(25387 + 7027 * b for b in range(8)), True),
        ((65,), (193,), False),
        ((7, 19), (513, 771), False),
        ((8,), (60000,), False),
        ((1, 3, 0, 8), (300, 2047, 0, 4097), "component"),
        (
            tuple((1, 4, 2, 8, 16, 3)[b % 6] for b in range(48)),
            tuple(129 + (7919 * b) % 30000 for b in range(48)),
            "separate",
        ),
    ],
)
@pytest.mark.parametrize("use_default_out", [False, True])
def test_graph_replay_refreshes_layer_data_without_allocations(
    monkeypatch, qs, ks, paged, use_default_out
):
    inputs = make_inputs(qs, ks, paged=paged)
    wrapper = plan(inputs)
    other = plan(inputs)
    state = backend(wrapper)._state
    other_state = backend(other)._state
    if paged is True and len(qs) in (4, 8):
        # 32 and 64 query rows: the plan keeps the device record it chose the
        # split from, and a device that holds 64 CTA pairs runs a split tier.
        limits = device_limits(inputs.q.device)
        assert state.limits == limits
        assert state.decode_variant == compiled_kernels.select_decode_variant(sum(qs), limits)
        assert state.decode_variant > 1 or limits.clusters[2] < 64, "exercise the production split protocol"
    for name in ("out", "workspace"):
        left, right = getattr(state, name), getattr(other_state, name)
        if left is not None:
            assert left.data_ptr() != right.data_ptr()
    out = torch.empty((sum(qs), 128, 192), dtype=torch.bfloat16, device="cuda")
    if use_default_out:
        out = state.out
    destination = None if use_default_out else out
    # One plan serves every layer of a step, each with its own TopK, Q, KV
    # and scales.
    layers = [inputs] + [
        _step_layer(inputs, 1900 + layer) for layer in range(1, LAYERS_PER_STEP)
    ]
    outs = [out] + [torch.empty_like(out) for _ in layers[1:]]
    destinations = [destination] + outs[1:]

    def run_step():
        for layer, layer_out in zip(layers, destinations):
            run(wrapper, layer, out=layer_out)

    with timed_run():
        assert run(wrapper, inputs, out=destination) is out
        run_step()
    assert_close(outs[-1], reference(layers[-1]))
    eager = [value.clone() for value in outs]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_step()
    for value in outs:
        value.fill_(float("nan"))
    with timed_run():
        graph.replay()
    for value, eager_bits in zip(outs, eager):
        assert torch.equal(value, eager_bits), "graph replay must match eager bits"
    for layer in range(3):
        new = make_inputs(qs, ks, paged=paged, seed=1800 + layer)
        inputs.q.copy_(new.q)
        inputs.kv.copy_(new.kv)
        inputs.scales.copy_(new.scales)
        # Captured runs read the current TopK contents as well.
        inputs.indices.copy_(new.indices)
        inputs.lengths.copy_(new.lengths)
        expected = reference(inputs)
        with timed_run():
            run(wrapper, inputs, out=destination)
        assert_close(out, expected)
        for value, eager_bits in zip(outs[1:], eager[1:]):
            assert torch.equal(value, eager_bits)
        current_eager = out.clone()
        for _ in range(3):
            out.fill_(float("nan"))
            with timed_run():
                graph.replay()
            assert_close(out, expected)
            assert torch.equal(out, current_eager), "Graph and eager must be bitwise identical"
            for value, eager_bits in zip(outs[1:], eager[1:]):
                assert torch.equal(value, eager_bits)

    torch.cuda.synchronize()
    allocations = torch.cuda.memory_stats()["allocation.all.allocated"]
    with monkeypatch.context() as patch:
        for name in (
            "empty",
            "zeros",
            "ones",
            "full",
            "empty_like",
            "zeros_like",
            "tensor",
        ):
            patch.setattr(torch, name, _fail)
        for name in ("cpu", "item", "tolist", "clone", "contiguous"):
            patch.setattr(torch.Tensor, name, _fail)
        patch.setattr(torch.cuda, "synchronize", _fail)
        run_step()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocations
    assert_close(out, expected)
    if not paged:
        return

    # The next step keeps B, qlen and page-table width: the replan refreshes
    # the plan-owned page table in place, reads no device data, and the
    # previously captured graph replays with the new mapping.
    next_pages = make_inputs(qs, ks, paged=True, seed=2100).pages
    assert not torch.equal(next_pages, inputs.pages)
    caller_pages = next_pages.clone()
    with monkeypatch.context() as patch:
        for name in ("cpu", "item", "tolist"):
            patch.setattr(torch.Tensor, name, _host_only(getattr(torch.Tensor, name)))
        patch.setattr(torch.cuda, "synchronize", _fail)
        plan(dataclasses.replace(inputs, pages=caller_pages), wrapper)
    caller_pages.fill_(-1)
    next_state = backend(wrapper)._state
    for name in ("page_table", "seq_lens", "out"):
        assert getattr(next_state, name).data_ptr() == getattr(state, name).data_ptr()
    with timed_run():
        graph.replay()
    next_layers = [dataclasses.replace(layer, pages=next_pages) for layer in layers]
    assert_close(out, reference(next_layers[0]))
    fresh = plan(next_layers[0])
    for layer, value in zip(next_layers, outs):
        with timed_run():
            assert torch.equal(value, run(fresh, layer))
    # The next decode step grows every request inside the planned page
    # capacity: the in-place replan refreshes the per-row local-block
    # metadata behind the captured graph.
    grown = make_inputs(qs, tuple(k + 1 for k in ks), paged=paged, seed=2300)
    assert grown.kv.shape == inputs.kv.shape and grown.pages.shape == inputs.pages.shape
    for name in ("q", "kv", "scales", "indices", "lengths"):
        getattr(inputs, name).copy_(getattr(grown, name))
    layer_data = ("q", "kv", "scales", "indices", "lengths")
    grown = dataclasses.replace(
        grown, **{name: getattr(inputs, name) for name in layer_data}
    )
    plan(grown, wrapper)
    assert backend(wrapper)._state.out.data_ptr() == state.out.data_ptr()
    with timed_run():
        graph.replay()
    assert_close(out, reference(grown))
    # Captured Graphs bake in the scale, so a new scale never reuses the plan.
    shape = (
        dict(q_len_per_req=qs[0])
        if uniform_q(inputs)
        else dict(cu_seqlens_q=inputs.cu_q_host)
    )
    backend(wrapper).plan_paged(next_pages, inputs.cu_k.diff(), sm_scale=0.5, **shape)
    assert backend(wrapper)._state.out.data_ptr() != next_state.out.data_ptr()


@pytest.mark.parametrize(
    "qs,ks,paged",
    [((8,), (1024,), False), ((17,), (193,), False)],
)
def test_metadata_alignment_replan_and_output_validation(qs, ks, paged):
    inputs = make_inputs(qs, ks, paged=paged)
    expected = reference(inputs)
    storage = torch.empty(inputs.indices.numel() + 1, dtype=torch.int32, device="cuda")
    shifted = torch.as_strided(
        storage,
        inputs.indices.shape,
        (inputs.indices.numel() + 37, 128, 1),
        storage_offset=1,
    )
    shifted.copy_(inputs.indices)
    assert shifted.data_ptr() % 16 != 0 and shifted.is_contiguous()
    aligned_indices = inputs.indices
    inputs.indices = shifted
    wrapper = plan(inputs)
    # run() never copies TopK, so it requires canonical 16-byte aligned rows.
    with pytest.raises(ValueError, match="topk_indices must use canonical"):
        run(wrapper, inputs)
    misaligned = storage[1:].view(aligned_indices.shape)
    assert misaligned.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="topk_indices must be 16-byte aligned"):
        run(wrapper, dataclasses.replace(inputs, indices=misaligned))
    inputs.indices = aligned_indices
    for name, value, message in (
        ("indices", aligned_indices.long(), "topk_indices must have dtype"),
        (
            "indices",
            aligned_indices.new_zeros((1, sum(qs), 64)),
            "topk_indices must have shape",
        ),
        ("lengths", inputs.lengths.long(), "topk_length must have dtype"),
        (
            "lengths",
            inputs.lengths.new_zeros((1, sum(qs) - 1)),
            "topk_length must have shape",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            run(wrapper, dataclasses.replace(inputs, **{name: value}))
    with pytest.raises(TypeError, match="topk_indices"):
        wrapper.run(inputs.q, inputs.kv, kv_scale=inputs.scales)
    wrapper.validate_metadata(inputs.indices, inputs.lengths)
    if qs == (17,):
        packed_storage = torch.empty(
            inputs.kv.numel() + 32, dtype=torch.uint8, device="cuda"
        )
        aligned_kv = packed_storage[32:].view(inputs.kv.shape)
        aligned_kv.copy_(inputs.kv)
        assert aligned_kv.data_ptr() % 128 == 32
        with timed_run():
            aligned_out = run(wrapper, inputs, kv=aligned_kv)
        assert_close(aligned_out, expected)
        misaligned_kv = packed_storage[8:-24].view(inputs.kv.shape)
        with pytest.raises(ValueError, match="kv.*16"):
            run(wrapper, inputs, kv=misaligned_kv)
    with timed_run():
        actual = run(wrapper, inputs)
    assert_close(actual, expected)
    with pytest.raises(ValueError, match="out"):
        run(wrapper, inputs, out=torch.empty_like(expected, dtype=torch.float32))
    backing = torch.empty(expected.numel() * 2, dtype=torch.uint8, device="cuda")
    alias_q = backing[: inputs.q.numel()].view(torch.float8_e4m3fn).view(inputs.q.shape)
    alias_out = backing.view(torch.bfloat16).view(expected.shape)
    with pytest.raises(ValueError, match="overlap"):
        run(wrapper, dataclasses.replace(inputs, q=alias_q), out=alias_out)
    inputs.lengths[0, 0] = 129
    # TopK contents are a run() contract checked only on request.
    with pytest.raises(ValueError, match="topk_length"):
        wrapper.validate_metadata(inputs.indices, inputs.lengths)
    with pytest.raises(ValueError, match="start at zero"):
        wrapper.plan(inputs.cu_q_host, inputs.cu_k_host - 1)
    with pytest.raises(RuntimeError, match="plan"):
        run(wrapper, inputs)


@pytest.mark.parametrize(
    "qs1,ks1,qs2,ks2,paged",
    [
        ((8,), (1024,), (8,), (2048,), False),
        ((7, 11), (513, 771), (13, 3, 17), (1025, 129, 513), False),
        ((16,) * 33, (3968,) * 33, (16,) * 48, (1536,) * 48, False),
        # Paged rows: batch, query lengths, KV lengths and cache strides all
        # change under one split variant.
        ((1, 2, 3), (17, 2047, 99), (4, 0, 4), (4099, 0, 129), "component"),
    ],
)
def test_replanning_different_shapes_reuses_compiled_artifact(
    qs1, ks1, qs2, ks2, paged
):
    first = make_inputs(qs1, ks1, paged=paged)
    wrapper = plan(first)
    state = backend(wrapper)._state
    artifacts = (state.compiled, state.compiled_smallq, state.dequant)
    caches = (
        compiled_kernels._COMPILE_CACHE,
        q8kv8_interface._PREFILL_COMPILE_CACHE,
        q8kv8_interface._SMALLQ_PREFILL_COMPILE_CACHE,
    )
    with timed_run():
        assert_close(run(wrapper, first), reference(first))
    keys = [set(cache) for cache in caches]
    second = make_inputs(qs2, ks2, seed=2025, paged="separate" if paged else False)
    plan(second, wrapper)
    state = backend(wrapper)._state
    assert (state.compiled, state.compiled_smallq, state.dequant) == artifacts
    assert [set(cache) for cache in caches] == keys
    with timed_run():
        out = run(wrapper, second)
    assert_close(out, reference(second))


@pytest.mark.parametrize("paged", [False, True])
def test_large_equal_logits_preserve_constant_values(paged):
    inputs = make_inputs((8,), (128,), paged=paged)
    inputs.q.fill_(448)
    inputs.kv.fill_(0x77)
    inputs.scales.fill_(448)
    wrapper = plan(inputs)
    with timed_run():
        out = run(wrapper, inputs)
    expected = reference(inputs)
    assert torch.equal(out, expected)
