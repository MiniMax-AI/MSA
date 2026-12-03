"""CPU regression checks for independent references and correctness-only runs."""

import json
import sys

import pytest
import torch

from tests.inference.msa_v2.attention import correctness as checks
from tests.inference.msa_v2.attention import run_validation as cli


def test_q8kv4_flat_prefill_rejects_int32_overflow():
    inputs = {"qs": [1, 1], "ks": [2**27, 19]}
    with pytest.raises(cli.UnsupportedShape, match="int32 range"):
        cli.make_arm("msa_prefill", "q8kv4", inputs)


def test_attention_reference_reads_pages_and_all_causal_outputs():
    generator = torch.Generator().manual_seed(710)
    q = (torch.randn(2, 2, 256, generator=generator) * 0.25).to(torch.float8_e4m3fn)
    pages = (torch.randn(3, 1, 128, 256, generator=generator) * 0.25).to(q.dtype)
    topk = torch.full((1, 2, 128), -1, dtype=torch.int32)
    topk[0, 0, 0] = 0
    topk[0, 1, :2] = torch.tensor([0, 1])
    inputs = {
        "q": q,
        "paged_kv": pages,
        "paged_scale": None,
        "pages": torch.tensor([[2]]),
        "qs": [2],
        "ks": [17],
        "indices": topk,
        "lengths": torch.tensor([[1, 2]]),
        "sm_scale": 0.0625,
    }
    out, lse = checks.attention_reference(inputs)
    for row, length in enumerate((16, 17)):
        keys = pages[2, 0, :length].float()
        scores = q[row].float() @ keys.T * 0.0625
        torch.testing.assert_close(out[row], scores.softmax(-1) @ keys[:, 64:])
        torch.testing.assert_close(lse[row], scores.logsumexp(-1))
    inputs["pages"].fill_(1)
    changed, _ = checks.attention_reference(inputs)
    assert not torch.equal(changed, out)
    bad = out.clone()
    bad[-1, -1, -1] = float("nan")
    with pytest.raises(AssertionError, match="NaN"):
        checks.check_attention(bad, out, "prefill")


def test_full_repeat_catches_reused_output_alias(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    out = torch.zeros(2, 2, 192)
    calls = 0

    def run():
        nonlocal calls
        calls += 1
        out.fill_(calls)

    with pytest.raises(AssertionError, match="buffer reuse"):
        checks.check_run(
            run,
            out,
            (torch.ones_like(out), None),
            workload="prefill",
            full=True,
            on_timeout=lambda: None,
        )


def test_fp4_reference_preserves_nibble_order_scales_and_fp8_rounding():
    nibbles = torch.arange(16, dtype=torch.uint8)
    packed = (nibbles[::2] | nibbles[1::2] << 4).repeat(2).reshape(1, 16)
    scales = torch.tensor([[0.75, 1.5]]).to(torch.float8_e4m3fn)
    values = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]
    )
    expected = torch.cat((values * 0.75, values * 1.5)).to(torch.float8_e4m3fn).float()
    assert torch.equal(checks.dequantize(packed, scales).flatten(), expected)


def test_adapted_decode_cases_keep_distinct_input_seeds():
    seeds = [
        cli.case_input_seed(c, 1701)
        for c in cli.generate_cases(purpose="correctness", workload="decode")
    ]
    assert len(set(seeds)) == 256
    assert cli.case_input_seed({"case_id": "custom-0"}, 91) == 91


@pytest.mark.parametrize("dtype", ["q8kv4", "q8kv8"])
@pytest.mark.parametrize("mode", ["correctness", "performance", "both"])
@pytest.mark.parametrize("failed", [False, True])
def test_modes_run_separate_cases_and_preserve_numerical_failures(
    tmp_path, monkeypatch, mode, failed, dtype
):
    path = tmp_path / "results.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bench",
            "--output",
            str(path),
            "--dtype",
            dtype,
            "--mode",
            mode,
            "--workload",
            "all",
            "--limit",
            "1",
            "--quick",
        ],
    )
    monkeypatch.setattr(cli, "prepare_environment", lambda args: {})
    monkeypatch.setattr(
        cli, "make_inputs", lambda *args, **kwargs: {"seed": 71, "useful_flops": 1000}
    )
    monkeypatch.setattr(
        cli, "make_arm", lambda *args, **kwargs: (lambda: None, torch.zeros(1))
    )
    monkeypatch.setattr(checks, "attention_reference", lambda inputs: None)
    calls = {"check": 0, "measure": 0}

    def verify(*args, **kwargs):
        calls["check"] += 1
        return {"passed": not failed, "rmse": 0.01}

    def measure(*args):
        calls["measure"] += 1
        return {"median_us": 10, "cv": 0}

    monkeypatch.setattr(checks, "check_run", verify)
    monkeypatch.setattr(cli, "measure", measure)
    expected_failed = failed and mode != "performance"
    assert cli.main() == (3 if expected_failed else 0)
    result = json.loads(path.with_suffix(".details.json").read_text())
    assert result["completed_cases"] == (4 if mode == "both" else 2)
    assert result["correctness_failed_cases"] == (2 if expected_failed else 0)
    expected_checks = 6 if dtype == "q8kv8" else 4
    assert calls["check"] == (expected_checks if mode != "performance" else 0)
    assert calls["measure"] == (4 if mode != "correctness" else 0)
    for case in result["cases"]:
        for arm in case["arms"].values():
            assert ("median_us" in arm) == (case["shape"]["purpose"] == "performance")
