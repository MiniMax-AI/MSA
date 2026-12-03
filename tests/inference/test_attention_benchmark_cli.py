"""CPU checks for the validation CLI's timing and reporting."""

import contextlib
import json
import sys
from types import SimpleNamespace

import pytest

from tests.inference.msa_v2.attention import run_validation as benchmark
from tests.inference.msa_v2.attention.run_validation import parse_args


@pytest.mark.parametrize("dtype", ["q8kv4", "q8kv8"])
@pytest.mark.parametrize(
    "flags,expected",
    [
        ([], (5, 20, 10)),
        (["--quick"], (2, 4, 5)),
        (["--quick", "--replays", "7"], (2, 7, 5)),
        (["--warmup", "3", "--calls-per-replay", "6", "--quick"], (3, 4, 6)),
        (["--warmup", "3", "--replays", "7", "--calls-per-replay", "6"], (3, 7, 6)),
    ],
)
def test_timing_preset_and_explicit_overrides(tmp_path, dtype, flags, expected):
    output = tmp_path / "not_created" / "result.csv"
    args = parse_args(["--output", str(output), "--dtype", dtype, *flags])
    assert (args.warmup, args.replays, args.calls_per_replay) == expected
    assert args.dtype == dtype
    assert args.input_backend == "cuda"
    assert args.suite == "full"
    cases = benchmark.load_cases(args)
    assert len(cases) == 146
    assert sum(c["workload"] == "prefill" for c in cases) == 128
    assert sum(c["workload"] == "decode" for c in cases) == 18
    assert all(c["purpose"] == "performance" for c in cases)
    assert not output.parent.exists()


@pytest.mark.parametrize("name", ["--warmup", "--replays", "--calls-per-replay"])
@pytest.mark.parametrize("value", ["0", "-1"])
def test_quick_does_not_hide_invalid_explicit_counts(tmp_path, name, value):
    with pytest.raises(SystemExit) as error:
        parse_args(["--output", str(tmp_path / "result.csv"), "--quick", name, value])
    assert error.value.code == 2


def test_cpu_input_backend_remains_explicit(tmp_path):
    args = parse_args(
        ["--output", str(tmp_path / "result.csv"), "--input-backend", "cpu", "--quick"]
    )
    assert args.input_backend == "cpu"
    assert (args.warmup, args.replays, args.calls_per_replay) == (2, 4, 5)


def test_case_suite_limit_and_custom_order(tmp_path):
    flags = ["--output", str(tmp_path / "out.csv")]
    args = parse_args(
        flags + ["--suite", "smoke", "--limit", "3", "--workload", "prefill"]
    )
    assert len(benchmark.load_cases(args)) == 3
    assert [c["case_id"] for c in benchmark.load_cases(args)] == [
        c["case_id"] for c in benchmark.generate_cases(suite="smoke")[:3]
    ]
    custom = [
        {"bs": 3, "q": [8, 0, 1], "kv": [8193, 0, 129]},
        {"bs": 1, "q": [7], "kv": [20487]},
    ]
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(custom))
    args = parse_args(
        flags + ["--cases", str(path), "--suite", "full", "--workload", "prefill"]
    )
    assert [
        {k: c[k] for k in ("bs", "q", "kv")} for c in benchmark.load_cases(args)
    ] == custom
    args.limit = 1
    assert [
        {k: c[k] for k in ("bs", "q", "kv")} for c in benchmark.load_cases(args)
    ] == custom[:1]


def test_best_uses_fastest_stable_path():
    records = {
        "msa_decode": {"median_us": 10.0, "status": "ok"},
        "msa_prefill": {"median_us": 20.0, "status": "ok"},
    }
    row = benchmark.result_columns({}, records, 1_000_000_000)
    assert row["Path 1 Latency"] == "10.000"
    assert row["Our Best TF"] == "100.000"
    records["msa_decode"] = {"median_us": 1.0, "status": "unstable"}
    row = benchmark.result_columns({}, records, 1_000_000_000)
    assert row["Path 1 Latency"] == "UNSTABLE"
    assert row["Our Best TF"] == "50.000"
    records["msa_prefill"]["status"] = "unstable"
    row = benchmark.result_columns({}, records, 1_000_000_000)
    assert "Our Best TF" not in row
    records["msa_decode"] = {"status": "unsupported"}
    row = benchmark.result_columns({}, records, 1_000_000_000)
    assert row["Path 1 Latency"] == "UNSUPPORTED"


def test_correctness_fails_when_any_arm_fails():
    records = {
        "msa_decode": {"status": "ok", "correctness": {"passed": True}},
        "msa_prefill": {
            "status": "correctness_failed",
            "correctness": {"passed": False},
            "median_us": 10.0,
        },
    }
    row = benchmark.result_columns({}, records, 1)
    assert row["Correctness"] == "FAIL"
    assert "Path 2 Latency" not in row and "Our Best TF" not in row
    records["msa_prefill"] = {"status": "ok", "correctness": {"passed": True}}
    assert benchmark.result_columns({}, records, 1)["Correctness"] == "PASS"


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "input",
        "msa_prefill",
        "coverage",
        "unstable",
    ],
)
def test_benchmark_records_stages_without_changing_quick_sampling(
    tmp_path, monkeypatch, failure
):
    counts = {"run": 0, "replay": 0}
    prepared = 0
    full_reports = []
    dumps = json.dumps

    def record_dumps(value, *args, **kwargs):
        if isinstance(value, dict) and value.get("cases"):
            full_reports.append(len(value["cases"]))
        return dumps(value, *args, **kwargs)

    monkeypatch.setattr(json, "dumps", record_dumps)

    class Graph:
        def replay(self):
            counts["replay"] += 1

    class Event:
        def __init__(self, **kwargs):
            pass

        def record(self):
            pass

        def synchronize(self):
            pass

        def elapsed_time(self, other):
            return 1.0 + (counts["replay"] % 2 if failure == "unstable" else 0)

    cuda = SimpleNamespace(
        CUDAGraph=Graph,
        Event=Event,
        graph=lambda graph: contextlib.nullcontext(),
        synchronize=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    output = tmp_path / "quick.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        ["bench", "--output", str(output), "--quick"],
    )
    monkeypatch.setattr(benchmark, "prepare_environment", lambda args: {})
    shape = {
        "bs": 1,
        "q": [8],
        "kv": [8192],
        "case_id": "mock",
        "purpose": "performance",
        "workload": "decode",
    }
    monkeypatch.setattr(benchmark, "load_cases", lambda args: [shape, shape])
    def inputs(case, precision, seed, backend, **kwargs):
        nonlocal prepared
        prepared += 1
        assert backend == "cuda"
        status = json.loads(output.with_suffix(".status.json").read_text())
        assert status["status"] == "initializing"
        # No completed rows or full history are written during this short run.
        assert len(output.read_text().splitlines()) == 1
        assert full_reports == []
        assert "cases" not in status and "environment" not in status
        if prepared == 2 and failure == "input":
            raise RuntimeError("input preparation failed")
        return {"seed": seed, "useful_flops": 123456}

    def arm(name, *args):
        if prepared == 2 and failure == "coverage" and name == "msa_decode":
            raise benchmark.UnsupportedShape("public runner rejects shape")
        if prepared == 2 and failure == name:
            raise RuntimeError("arm plan failed")

        def run():
            counts["run"] += 1

        return run, None

    monkeypatch.setattr(benchmark, "make_inputs", inputs)
    monkeypatch.setattr(benchmark, "make_arm", arm)
    expected_code = (
        2
        if failure == "coverage"
        else 1
        if failure in ("input", "msa_prefill")
        else 4
        if failure == "unstable"
        else 0
    )
    assert benchmark.main() == expected_code
    result = json.loads(output.with_suffix(".details.json").read_text())
    assert result["input_backend"] == "cuda"
    assert result["completed_cases"] == (1 if expected_code == 1 else 2)
    assert (
        result["status"]
        == {0: "complete", 1: "error", 2: "coverage_failed", 4: "unstable"}[
            expected_code
        ]
    )
    if expected_code != 1:
        assert result["missing_required_cases"] == (1 if expected_code == 2 else 0)
        assert [case["missing_required_arms"] for case in result["cases"]] == (
            [[], ["msa_decode"]]
            if expected_code == 2
            else [[], []]
        )
    status = json.loads(output.with_suffix(".status.json").read_text())
    assert status["status"] == result["status"]
    assert status["completed_cases"] == result["completed_cases"]
    assert len(result["cases"]) == 2
    assert len(output.read_text().splitlines()) == 3
    assert full_reports == [2]
    assert result["environment_seconds"] >= 0
    assert result["reporting_seconds"] >= 0
    case = result["cases"][0]
    assert case["input_preparation_seconds"] >= 0
    assert len(case["arms"]) == 2
    for record in case["arms"].values():
        assert record["samples_us"] == (
            [400.0, 200.0] * 2 if failure == "unstable" else [200.0] * 4
        )
        assert record["status"] == ("unstable" if failure == "unstable" else "ok")
        for field in (
            "plan_seconds",
            "first_call_seconds",
            "capture_seconds",
            "replay_wall_seconds",
        ):
            assert record[field] >= 0
    # Per arm: one first call, five calls captured, and two warmup + four timed replays.
    arms = {
        None: 4,
        "input": 2,
        "msa_prefill": 3,
        "coverage": 3,
        "unstable": 4,
    }[failure]
    assert counts == {"run": arms * 6, "replay": arms * 6}
