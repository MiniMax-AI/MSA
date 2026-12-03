"""CPU contracts for production-shape attention input generation."""

from __future__ import annotations

import random

import pytest
import torch

from datas.inference.cases import load_prefill_benchmark_cases, load_prefill_test_cases
from datas.inference.msa_v2_inputs import _quantize_nvfp4, generate_inputs, shape_seed
from tests.inference.msa_v2.attention.run_validation import generate_cases


@pytest.mark.parametrize(
    "purpose,workload,smoke_count,full_count",
    [
        ("correctness", "prefill", 32, 512),
        ("performance", "prefill", 18, 128),
        ("correctness", "decode", 96, 256),
        ("performance", "decode", 2, 18),
    ],
)
def test_canonical_case_counts_and_smoke_subsets(
    purpose, workload, smoke_count, full_count
):
    smoke = generate_cases(suite="smoke", purpose=purpose, workload=workload)
    full = generate_cases(suite="full", purpose=purpose, workload=workload)
    assert len(smoke) == smoke_count
    assert len(full) == full_count
    assert len({c["case_id"] for c in full}) == full_count
    assert {c["case_id"] for c in smoke} <= {c["case_id"] for c in full}
    assert all(c in full for c in smoke)
    assert full == generate_cases(suite="full", purpose=purpose, workload=workload)
    if workload == "decode":
        assert all(set(c["q"]) == {8} for c in full)
        assert any(len(set(c["kv"])) > 1 for c in full)
        if purpose == "performance":
            assert {c["bs"] for c in full} == {32, 64, 128}
            assert {c["bs"] for c in smoke} == {128}
            assert {sum(c["kv"]) // c["bs"] for c in full} == {
                4_000, 5_000, 10_000, 50_000, 100_000, 200_000
            }
    else:
        selected = (
            load_prefill_test_cases("msa_v1_full")
            if purpose == "correctness"
            else tuple(e.case for e in load_prefill_benchmark_cases())
        )
        assert [(c["bs"], tuple(c["q"]), tuple(c["kv"])) for c in full] == [
            (c.batch_size, c.query_lens, c.final_kv_lens) for c in selected
        ]


def _check_pages(case, key_name):
    table = case["tensors"]["page_table"]
    pages = case["tensors"][key_name].shape[0]
    lengths = case["shape"]["kv"]
    counts = [(length + 127) // 128 for length in lengths]
    assert table.dtype == torch.int32
    assert tuple(table.shape) == (len(lengths), max(counts))
    active = torch.cat([row[:count] for row, count in zip(table, counts)])
    assert active.unique().numel() == sum(counts)
    assert int(table.min()) >= 0 and int(table.max()) < pages
    assert pages == sum(counts) + 1
    assert not torch.equal(active, torch.arange(sum(counts), dtype=torch.int32))


def _check_quantized_pair(keys, packed, scales):
    """Independent nearest-code oracle, comparing every nibble and scale."""
    grouped = keys.float().reshape(-1, 16)
    amax = grouped.abs().max(dim=-1).values
    expected_scales = (amax / 6).to(torch.float8_e4m3fn).float()
    expected_scales[amax == 0] = 1
    expected_scales[(amax != 0) & (expected_scales == 0)] = torch.finfo(
        torch.float8_e4m3fn
    ).tiny
    assert torch.equal(scales.float().flatten(), expected_scales)
    values = grouped / expected_scales[:, None]
    # Even codes come first so argmin independently implements ties-to-even.
    code_order = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7])
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])[code_order]
    distances = (values.abs()[..., None] - levels).abs()
    expected = code_order[distances.argmin(dim=-1)] + 8 * (values < 0)
    actual = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(-1, 16)
    assert torch.equal(actual.long(), expected)


@pytest.mark.parametrize("layout", ["flat", "paged"])
@pytest.mark.parametrize(
    "shape",
    [
        {"bs": 4, "q": [0, 7, 0, 3], "kv": [128, 257, 0, 769]},
        {"bs": 2, "q": [8, 8], "kv": [2051, 4099]},
        {"bs": 1, "q": [65], "kv": [65]},
    ],
)
def test_attention_tensors_and_full_causal_topk(shape, layout):
    pair = generate_inputs(shape, layout=layout, seed=12)
    t4, t8 = pair["q8kv4"]["tensors"], pair["q8kv8"]["tensors"]
    total_q = sum(shape["q"])
    assert tuple(t8["q"].shape) == (total_q, 128, 256)
    assert t8["q"].dtype == t8["kv"].dtype == torch.float8_e4m3fn
    assert t4["kv"].dtype == torch.uint8
    assert t4["kv_scale"].dtype == torch.float8_e4m3fn
    assert t8["q"] is t4["q"] and t8["topk_indices"] is t4["topk_indices"]
    assert t8["cu_seqlens_q"].diff().tolist() == shape["q"]
    assert t8["cu_seqlens_k"].diff().tolist() == shape["kv"]
    if layout == "paged":
        _check_pages(pair["q8kv8"], "kv")
        assert t8["seq_lens"].tolist() == shape["kv"]
        assert tuple(t8["kv"].shape[1:]) == (1, 128, 256)
    else:
        assert "page_table" not in t8
        assert tuple(t8["kv"].shape) == (sum(shape["kv"]), 1, 256)
    assert t4["kv"].shape[:-1] == t8["kv"].shape[:-1]
    assert t4["kv"].shape[-1] == 128
    assert t4["kv_scale"].shape[-1] == 16
    assert tuple(t8["topk_indices"].shape) == (1, total_q, 128)
    assert tuple(t8["topk_length"].shape) == (1, total_q)
    row = 0
    histories = []
    for q, kv in zip(shape["q"], shape["kv"]):
        for offset in range(q):
            local = (kv - q + offset) // 16
            count = min(128, local + 1)
            assert int(t8["topk_length"][0, row]) == count
            indices = t8["topk_indices"][0, row]
            live = indices[:count].tolist()
            assert len(set(live)) == count and live[-1] == local
            assert all(0 <= block < local for block in live[:-1])
            assert (indices[count:] == -1).all()
            histories.append(live[:-1])
            row += 1
    if max(shape["kv"]) > 2048:
        assert any(history != sorted(history) for history in histories)
    _check_quantized_pair(t8["kv"], t4["kv"], t4["kv_scale"])
    for tensors in (t4, t8):
        for tensor in tensors.values():
            assert tensor.device.type == "cpu" and tensor.is_contiguous()
            assert torch.isfinite(tensor.float()).all()


def test_nvfp4_zero_groups_midpoint_ties_and_signs():
    values = torch.tensor(
        [
            0,
            0.25,
            0.75,
            1.25,
            1.75,
            2.5,
            3.5,
            5,
            6,
            -0.25,
            -0.75,
            -1.75,
            -3.5,
            -5,
            -6,
            0,
        ]
    ).to(torch.float8_e4m3fn)
    keys = torch.cat((values, torch.zeros(16).to(values.dtype))).reshape(1, 1, 32)
    packed, scales = _quantize_nvfp4(keys)
    assert scales.float().flatten().tolist() == [1, 1]
    _check_quantized_pair(keys, packed, scales)


def test_generation_replays_shape_seed_and_preserves_global_rng():
    rng_state, python_state = torch.random.get_rng_state(), random.getstate()
    shapes = [
        {"bs": 1, "q": [q], "kv": [kv]} for q, kv in ((1, 16), (2, 129), (7, 257))
    ]

    def inputs(shape):
        return generate_inputs(shape, seed=shape_seed(shape, 321))

    def bytes_view(tensor):
        # A one-page table may legally have a zero singleton stride. Copy to
        # canonical strides before reinterpreting bytes, without changing values.
        return tensor.clone(memory_format=torch.contiguous_format).view(torch.uint8)

    first, second = (inputs(shape) for shape in shapes[1:3])
    replay = inputs(shapes[2])
    direct = generate_inputs(first["q8kv8"]["shape"], seed=first["q8kv8"]["seed"])
    for left, right in ((second, replay), (first, direct)):
        for precision in ("q8kv4", "q8kv8"):
            assert left[precision]["seed"] == right[precision]["seed"]
            for name, tensor in left[precision]["tensors"].items():
                assert torch.equal(
                    bytes_view(tensor),
                    bytes_view(right[precision]["tensors"][name]),
                )
    changed = generate_inputs(first["q8kv8"]["shape"], seed=first["q8kv8"]["seed"] + 1)
    assert not torch.equal(
        first["q8kv8"]["tensors"]["q"].view(torch.uint8),
        changed["q8kv8"]["tensors"]["q"].view(torch.uint8),
    )
    assert torch.equal(torch.random.get_rng_state(), rng_state)
    assert random.getstate() == python_state


@pytest.mark.parametrize(
    "shape,kwargs",
    [
        ({"bs": 2, "q": [1], "kv": [4096]}, {}),
        ({"bs": 1, "q": [True], "kv": [4096]}, {}),
        ({"bs": 1, "q": [0], "kv": [4096]}, {}),
        ({"bs": 1, "q": [3], "kv": [2]}, {}),
        ({"bs": 2, "q": [0, 0], "kv": [4096, 4096]}, {}),
        ({"bs": 1, "q": [2], "kv": [4096]}, {"layout": "unknown"}),
        ({"bs": 1, "q": [2], "kv": [4096]}, {"seed": -1}),
    ],
)
def test_invalid_inputs_are_rejected_before_allocation(shape, kwargs):
    with pytest.raises(ValueError):
        generate_inputs(shape, **kwargs)
