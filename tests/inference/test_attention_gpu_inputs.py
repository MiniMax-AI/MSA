"""Host metadata checks and full GPU input contracts for the benchmark."""

import pytest
import torch
from packaging.version import Version

from datas.inference.msa_v2_inputs import _quantize_nvfp4
from tests.inference.msa_v2.attention.input_preparation import (
    make_inputs_cuda,
    page_metadata,
    useful_attention_flops,
)


@pytest.mark.parametrize("kv_lens", [[1], [0, 128, 129, 0, 8193], [128, 256, 384]])
def test_page_metadata_is_disjoint_complete_and_rng_local(kv_lens):
    state = torch.random.get_rng_state()
    table, info = page_metadata(kv_lens, 123)
    assert torch.equal(state, torch.random.get_rng_state())
    assert table.shape[1] % 4 == 0
    expected = 0
    used = []
    for batch, length in enumerate(kv_lens):
        count = (length + 127) // 128
        ids = table[batch, :count].tolist()
        used.extend(ids)
        for page, physical in enumerate(ids):
            assert info[physical].tolist() == [
                expected + page * 128,
                min(128, length - page * 128),
            ]
        for physical in table[batch, count:].tolist():
            assert info[physical, 1] == 0
        expected += length
    assert len(set(used)) == len(used) == len(info) - 1
    assert int(info[:, 1].sum()) == sum(kv_lens)
    table2, info2 = page_metadata(kv_lens, 123)
    assert torch.equal(table, table2) and torch.equal(info, info2)


@pytest.mark.parametrize(
    "q_lens,kv_lens",
    [
        ([1], [1]),
        ([33], [33]),
        ([32], [2048]),
        ([33], [2064]),
        ([0, 3, 0, 5], [128, 257, 0, 769]),
        ([4096, 5], [8193, 524288]),
    ],
)
def test_useful_flops_matches_every_causal_row(q_lens, kv_lens):
    tokens = 0
    for q, kv in zip(q_lens, kv_lens):
        for position in range(kv - q, kv):
            history = min(127, position // 16)
            tokens += 16 * history + position % 16 + 1
    assert useful_attention_flops(q_lens, kv_lens) == 2 * 128 * (256 + 192) * tokens


@pytest.fixture
def gpu():
    if not torch.cuda.is_available():
        pytest.skip("requires an SM100/SM103 GPU")
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("requires SM100/SM103")
    import cutlass

    assert Version(cutlass.__version__) >= Version("4.5.2")
    assert (cutlass.CUDA_VERSION.major, cutlass.CUDA_VERSION.minor) >= (13, 1)


@pytest.mark.parametrize(
    "qs,ks",
    [
        ([1], [1]),
        ([3, 5], [2049, 8193]),
        ([0, 3, 0, 5], [128, 257, 0, 769]),
        ([128], [4096]),
    ],
)
def test_gpu_full_inputs_quantization_topk_layouts_and_replay(gpu, qs, ks):
    case = {"bs": len(qs), "q": qs, "kv": ks}
    cpu_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state()
    data8 = make_inputs_cuda(case, "q8kv8", 42)
    data4 = make_inputs_cuda(case, "q8kv4", 42)
    replay = make_inputs_cuda(case, "q8kv4", 42)
    assert torch.equal(cpu_state, torch.random.get_rng_state())
    assert torch.equal(cuda_state, torch.cuda.get_rng_state())
    for name, value in data4.items():
        if isinstance(value, torch.Tensor):
            assert value.is_cuda and value.is_contiguous()
            assert torch.equal(value.view(torch.uint8), replay[name].view(torch.uint8))
    for name in ("q", "indices", "lengths", "pages", "cu_q", "cu_k"):
        assert torch.equal(data4[name].view(torch.uint8), data8[name].view(torch.uint8))
    assert data4["seed"] == data8["seed"]
    assert torch.isfinite(data8["q"].float()).all()
    assert torch.isfinite(data8["paged_kv"].float()).all()
    q = data8["q"].float()
    std = 0.25
    assert abs(float(q.mean())) < 0.04 and 0.92 * std < float(q.std()) < 1.08 * std
    packed, scales = _quantize_nvfp4(data8["paged_kv"].cpu())
    assert torch.equal(packed, data4["paged_kv"].cpu())
    assert torch.equal(
        scales.view(torch.uint8), data4["paged_scale"].cpu().view(torch.uint8)
    )
    for data in (data4, data8):
        offset = 0
        for batch, length in enumerate(ks):
            ids = data["pages"][batch, : (length + 127) // 128].long()
            for flat_name, paged_name in (("kv", "paged_kv"), ("scale", "paged_scale")):
                if data[paged_name] is None:
                    continue
                selected = data[paged_name].view(torch.uint8).index_select(0, ids)
                expected = selected.reshape(-1, 1, data[paged_name].shape[-1])[:length]
                actual = data[flat_name].view(torch.uint8)[offset : offset + length]
                assert torch.equal(expected, actual)
            offset += length
    topk, lengths = data4["indices"].cpu()[0], data4["lengths"].cpu()[0]
    row = 0
    unordered = False
    for q_len, kv_len in zip(qs, ks):
        for position in range(kv_len - q_len, kv_len):
            local = position // 16
            count = min(128, local + 1)
            values = topk[row, :count].tolist()
            assert int(lengths[row]) == count
            assert len(values) == len(set(values))
            assert values[-1] == local
            assert all(0 <= value < local for value in values[:-1])
            assert torch.all(topk[row, count:] == -1)
            unordered |= values[:-1] != sorted(values[:-1])
            row += 1
    if min(ks) >= 2048:
        assert unordered
    other = make_inputs_cuda(case, "q8kv8", 43)
    assert not torch.equal(data8["q"].view(torch.uint8), other["q"].view(torch.uint8))
