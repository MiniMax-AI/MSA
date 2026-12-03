"""Kernel-family criteria of the attention entry points, as pure functions of the plan shape."""

import pytest
import torch

from inference.msa_v2.attention._dispatch import (
    _select_smallq_prefill_splits,
    select_family,
    sm103_q8kv4_uses_paged_prefill,
    sm103_q8kv8_uses_decode,
)

SM100, SM103 = (10, 0), (10, 3)
B300_SMS, GB300_SMS = 148, 152
FP8, NVFP4 = torch.float8_e4m3fn, torch.uint8


@pytest.mark.parametrize(
    "q_lens,decode",
    [
        # Rows up to the SM count decode whatever their query lengths.
        ((148,), True),
        ((149,), False),
        ((17,) * 8 + (12,), True),
        # Up to 256 rows decode while no request has more than 16 rows.
        ((1,) * 149, True),
        ((16,) * 16, True),
        ((16,) * 16 + (1,), False),
        ((17,) + (1,) * 239, False),
        # Up to 512 rows decode while no request has more than 8 rows, up to 1024
        # while none has more than 4.
        ((1,) * 257, True),
        ((8,) * 64, True),
        ((8,) * 64 + (1,), False),
        ((9,) + (1,) * 300, False),
        ((4,) * 256, True),
        ((4,) * 256 + (1,), False),
        ((5,) + (1,) * 600, False),
        ((16,) + (1,) * 240, True),
        ((17,) * 9, False),
        # Requests without query rows add none; a plan without rows launches nothing.
        ((0, 16, 0), True),
        ((0, 0), False),
    ],
)
def test_sm103_q8kv8_decode_criterion(q_lens, decode):
    assert sm103_q8kv8_uses_decode(q_lens, B300_SMS) is decode
    family = "q8kv8_decode" if decode else "q8kv8_prefill"
    assert select_family(q_lens, FP8, B300_SMS, SM103) == family


@pytest.mark.parametrize("sms", [B300_SMS, GB300_SMS])
def test_sm103_q8kv8_rows_up_to_the_sm_count_decode(sms):
    assert sm103_q8kv8_uses_decode((sms,), sms)
    assert not sm103_q8kv8_uses_decode((sms + 1,), sms)
    assert sm103_q8kv8_uses_decode((1,) * (sms + 1), sms)


@pytest.mark.parametrize(
    "batch_size,q_len_per_req,uses_prefill",
    [(16, 16, False), (17, 16, True), (64, 8, False), (65, 8, True), (18, 8, False)],
)
def test_sm103_uniform_q8kv8_boundaries(batch_size, q_len_per_req, uses_prefill):
    family = select_family((q_len_per_req,) * batch_size, FP8, B300_SMS, SM103)
    assert (family == "q8kv8_prefill") is uses_prefill


@pytest.mark.parametrize(
    "q_lens,family",
    [
        ((1,) * 128, "q8kv8_decode"),
        ((129,), "q8kv8_prefill"),
        ((16,) * 128, "q8kv8_decode"),
        ((1,) * 2049, "q8kv8_prefill"),
    ],
)
def test_sm100_q8kv8_keeps_its_crossovers(q_lens, family):
    assert select_family(q_lens, FP8, B300_SMS, SM100) == family


@pytest.mark.parametrize(
    "q_lens,capacity,prefill",
    [
        ((16,) * 128, 4096, True),
        # Every request with query rows needs at least 16 of them.
        ((16,) * 127 + (15,), 4096, False),
        ((16,) * 127 + (15, 1), 4096, False),
        ((16,) * 128 + (0,), 4096, True),
        ((2048,), 4096, True),
        # At least 2048 rows in total.
        ((16,) * 126 + (32,), 4096, True),
        ((16,) * 126 + (31,), 4096, False),
        ((2047,), 4096, False),
        # Over a capacity of at most 4096 tokens.
        ((16,) * 128, 4097, False),
        ((16,) * 128, 1 << 20, False),
        ((16,) * 128, None, False),
        ((129,), 1 << 20, False),
        # A plan without query rows launches nothing on the paged prefill.
        ((0, 0), 4096, True),
    ],
)
def test_sm103_q8kv4_paged_prefill_criterion(q_lens, capacity, prefill):
    assert sm103_q8kv4_uses_paged_prefill(q_lens, capacity) is prefill
    if max(q_lens) <= 129:
        family = "q8kv4_prefill" if prefill else "q8kv4_decode"
        assert select_family(q_lens, NVFP4, B300_SMS, SM103, capacity=capacity) == family


@pytest.mark.parametrize(
    "q_lens,capacity",
    [
        ((2048,), 4096),
        ((130,), 1 << 20),
        ((1,) * 32 + (512,), 1 << 20),
        ((1,) * 512 + (1024,) * 8, 1 << 18),
        ((5760,) + (16,) * 4, 375168),
    ],
)
def test_sm103_q8kv4_long_extends_keep_the_cost_model(q_lens, capacity):
    """Plans beyond the measured query range select as on SM100 (the earlier cost model)."""
    assert select_family(q_lens, NVFP4, B300_SMS, SM103, capacity=capacity) == select_family(
        q_lens, NVFP4, B300_SMS, SM100, capacity=capacity
    )


@pytest.mark.parametrize(
    "total_q,prefix,batch,splits",
    [
        # Four KV splits: at most 32 rows over prefixes of at least 2048 tokens.
        (32, 2048, 1, 4),
        (32, 2047, 1, 1),
        (1, 2048, 1, 4),
        (1, 65535, 1, 4),
        (16, 2 * 2048, 2, 4),
        (16, 2 * 2048 - 1, 2, 1),
        (33, 65536, 1, 1),
        # One CTA per query row up to 128 rows, the persistent prefill beyond.
        (32, 64, 1, 1),
        (128, 64, 1, 1),
        (128, 32 * 65536, 32, 1),
        (129, 64, 1, 0),
        (160, 40 * 1024, 40, 0),
    ],
)
def test_flat_small_q_splits(total_q, prefix, batch, splits):
    assert _select_smallq_prefill_splits(total_q, total_q + prefix, batch) == splits


def test_flat_small_q_launch_has_no_two_split_schedule():
    for total_q in range(1, 200):
        for prefix in (0, 64, 1024, 2047, 2048, 65536):
            for batch in (1, 4):
                assert _select_smallq_prefill_splits(total_q, total_q + batch * prefix, batch) in (0, 1, 4)
