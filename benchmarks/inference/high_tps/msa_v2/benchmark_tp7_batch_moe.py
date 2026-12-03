"""MoE-only layer time of the multi-request expert-major MoE layer (8 GPUs of one node, one process per GPU).

The layer runs on its own, fed by the test predecessor (``moe_feed``) on the MoE-only context of the test extension.
Per case (``n<N>:<routing>``, routing bias0 / zipf on 384 NVFP4 experts, dense = the four-expert MXFP8 form without a
shared expert) the layer is planned once; an arm's graph holds ``--launches`` units of feed + MoE kernel (rank 0 also
the hog kernel of ``--hog``); a measurement is ``--warmup`` replays then ``--iters`` timed replays (CUDA events,
median per rank, max over the eight ranks), and each arm's value in a round is the SECOND of two consecutive
measurements. The feed alone is timed the same way and subtracted (kernel estimate = unit - feed). With ``--pair``
the base arm (no hog, no delay) and the test arm (the ``--hog`` / ``--delay-rank`` options; without them a second
graph of the base arm: the A/A of the method) are timed in alternating order (round r: base, test for even r, test,
base for odd r) for at least three rounds; ratio = geometric mean of test / base. One traced call per arm gives the
phase table of ranks 0 and 1 (us after each rank's first entry stamp), the MoE windows and rank 0's OWNER start.

    torchrun --standalone --nproc-per-node=8 -m benchmarks.inference.high_tps.msa_v2.benchmark_tp7_batch_moe \\
        --cases n16:bias0,n64:bias0,n512:bias0,n64:dense --pair --rounds 4 --hog smem:36,50 --out result.json

Hog arms (rank 0 only, ahead of the MoE kernel; the hog waits for the feed, then triggers the MoE kernel's launch):
``smem:k,T_ov`` holds k SMs for T_ov us; ``hbm:k,bytes`` streams ``bytes`` with k CTAs (a long-context index read:
``hbm:k,@P`` takes the bytes of a history of P million rows, 2.9 us per layer per million rows at 7.0e12 B/s).
With ``--pair`` every output of the test arm must equal the base arm's bit for bit: exit code 1 (status FAIL) when a
case differs, 0 otherwise.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist

from tests.inference.high_tps.msa_v2 import tp7_batch_moe_reference as ref
from tests.inference.high_tps.msa_v2.tp7_batch_fixtures import agree_all
from tests.inference.high_tps.msa_v2.tp7_batch_moe_check import (
    HBM_READ_BYTES_PER_S,
    HOG_SMEM_BYTES,
    KI_US_PER_LAYER_PER_MP,
    Harness,
    case_layer,
    hog_read_bytes,
    trace_summary,
)

logger = logging.getLogger("benchmark_tp7_batch_moe")
WORLD = 8
DEFAULT_CASES = "n16:bias0,n64:bias0,n128:bias0,n512:bias0,n64:zipf,n64:dense,n512:dense"


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cases", default=DEFAULT_CASES)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--launches", type=int, default=12, help="feed + MoE units per graph")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--pair", action="store_true", help="base and test arm in alternating order")
    ap.add_argument("--hog", default="", help="smem:k,T_ov_us | hbm:k,bytes | hbm:k,@P (P million history rows)")
    ap.add_argument("--hog-smem", type=int, default=HOG_SMEM_BYTES, help="dynamic smem bytes of a hog CTA")
    ap.add_argument("--delay-rank", type=int, default=-1, help="the rank that gets --delay-ns (test arm)")
    ap.add_argument("--delay-ns", type=int, default=20000)
    ap.add_argument("--allow-shared", action="store_true", help="time even when other processes hold a GPU")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.pair and a.rounds < 3:
        ap.error("--pair needs at least 3 rounds")
    return a


def parse_hog(spec: str, smem: int) -> dict | None:
    if not spec:
        return None
    kind, rest = spec.split(":")
    k, v = rest.split(",")
    if kind == "smem":
        return {"arm": "smem", "k": int(k), "smem": smem, "t_ov_us": float(v), "spin_ns": int(float(v) * 1000)}
    if kind == "hbm":
        if v.startswith("@"):
            p = float(v[1:])
            return {"arm": "hbm", "k": int(k), "smem": smem, "sum_p_m": p, "bytes": hog_read_bytes(p, int(k))}
        b = int(float(v))
        return {"arm": "hbm", "k": int(k), "smem": smem, "bytes": b - b % (16 * int(k))}
    raise ValueError(f"unknown hog arm {spec}")


def parse_cases(spec: str) -> list[tuple[int, str]]:
    out = []
    for item in [c for c in spec.split(",") if c]:
        n, routing = item.split(":")
        n = int(n.lstrip("n"))
        if n % 8 or not 8 <= n <= 512 or routing not in ("bias0", "zipf", "dense"):
            raise ValueError(item)
        out.append((n, routing))
    return out


class Arm:
    """One timed configuration of a planned layer: the graph of ``launches`` units and the feed-only graph."""

    def __init__(self, hx: Harness, state: dict, attn: torch.Tensor, res: torch.Tensor, n: int, launches: int,
                 hog: dict | None, delay_ns: int) -> None:
        self.hx, self.n, self.launches = hx, n, launches
        self.out = hx.buffers(n)
        self.m_b = hx.args_of(state, attn, res, self.out)
        self.attn, self.hog, self.delay_ns = attn, hog, delay_ns
        self.unit()
        hx.bounded("warm-up call", n // 8)
        self.graph = self.capture(self.unit)
        self.feed_graph = self.capture(lambda: hx.ext.moe_feed(hx.ctx, attn, n))

    def unit(self, trace: bool = False) -> None:
        self.hx.issue(self.m_b, self.attn, self.n, False, trace=trace, delay_ns=self.delay_ns, hog=self.hog)

    def capture(self, fn) -> torch.cuda.CUDAGraph:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(self.launches):
                fn()
        return g

    def measure(self, graph: torch.cuda.CUDAGraph, warmup: int, iters: int) -> float:
        """Median us per unit over ``iters`` timed replays (this rank)."""

        hx = self.hx
        for _ in range(warmup):
            graph.replay()
        hx.bounded("warm-up replays", self.n // 8)
        dist.barrier()
        samples = []
        for _ in range(iters):
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            stop.record()
            hx.bounded("timed replay", self.n // 8)
            samples.append(start.elapsed_time(stop) * 1000.0 / self.launches)
        return statistics.median(samples)

    def second_of_two(self, graph, warmup: int, iters: int) -> float:
        self.measure(graph, warmup, iters)
        return self.measure(graph, warmup, iters)

    def phases(self) -> dict:
        hx = self.hx
        hx.ext.moe_trace_dump(hx.ctx)
        self.unit(trace=True)
        hx.bounded("traced call", self.n // 8)
        return trace_summary(hx.ext.moe_trace_dump(hx.ctx).cpu())


def gather_max(hx: Harness, value: float) -> tuple[float, list[float]]:
    rows = hx.gather_cpu(value)
    return max(rows), [round(v, 3) for v in rows]


def cv(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = statistics.fmean(xs)
    return statistics.pstdev(xs) / m if m else 0.0


def geomean(xs: list[float]) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def run_case(hx: Harness, args, n: int, routing: str, hog: dict | None) -> dict:
    kind = "mxfp8" if routing == "dense" else "nvfp4"
    w, inputs, _ = case_layer(kind, routing, n, hx.rank, hx.device)
    state = hx.plan(kind, w)
    try:
        attn, res = hx.rows_of(inputs[0], n)
        test_delay = args.delay_ns if hx.rank == args.delay_rank else 0
        test_hog = hog if hx.rank == 0 else None
        arms = {"test": Arm(hx, state, attn, res, n, args.launches, test_hog, test_delay)}
        if args.pair:
            arms["base"] = Arm(hx, state, attn, res, n, args.launches, None, 0)
        rounds = []
        for r in range(args.rounds if args.pair else 1):
            order = ["base", "test"] if r % 2 == 0 else ["test", "base"]
            rec = {"round": r, "order": [a for a in order if a in arms]}
            for name in rec["order"]:
                rec[f"{name}_us"], rec[f"{name}_per_rank"] = gather_max(
                    hx, arms[name].second_of_two(arms[name].graph, args.warmup, args.iters))
            if args.pair:
                rec["ratio"] = rec["test_us"] / rec["base_us"]
            rounds.append(rec)
            if hx.rank == 0:
                print(f"TIMING n{n}:{routing} round {r}: "
                      + ", ".join(f"{a} {rec[f'{a}_us']:.2f} us" for a in rec["order"]), flush=True)
        row = {"name": f"n{n}_{routing}", "tokens": n, "routing": routing, "kind": kind, "rounds": rounds}
        for name, arm in arms.items():
            us = [rec[f"{name}_us"] for rec in rounds]
            feed, feed_rows = gather_max(hx, arm.second_of_two(arm.feed_graph, args.warmup, args.iters))
            ph = hx.gather_cpu(arm.phases())
            row[name] = {"unit_us": geomean(us), "cv": cv(us), "feed_us": feed, "feed_per_rank": feed_rows,
                         "kernel_us_estimate": geomean(us) - feed,
                         "phases": {"rank0": ph[0], "rank1": ph[1]},
                         "window_us_max": max(p["window_us"] for p in ph),
                         "rank0_owner_start_us": ph[0]["owner_start_us"]}
        if args.pair:
            row["ratio_test_over_base"] = geomean([rec["ratio"] for rec in rounds])
            row["ratio_spread"] = max(rec["ratio"] for rec in rounds) - min(rec["ratio"] for rec in rounds)
            row["bitwise_test_eq_base"] = all(ref.bit_equal(arms["test"].out[k], arms["base"].out[k])
                                              for k in ("hidden_states", "output", "residual_out", "route_ids"))
        row["distinct_experts"] = int(torch.unique(arms["test"].out["route_ids"]).numel())
        del arms
        return row
    finally:
        hx.ext.close_moe(state)


def main() -> int:
    args = parse()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    hog = parse_hog(args.hog, args.hog_smem)
    hx = Harness(argparse.Namespace(out=str(args.out.parent), quick=False))
    hx.gate = "benchmark"
    if hog is not None and hog["arm"] == "hbm" and hx.rank == 0:
        hog["src"] = torch.ones(hog["bytes"] + 4096, dtype=torch.uint8, device=hx.device)
    procs = torch.cuda.list_gpu_processes(hx.device)
    others = [p for p in procs.splitlines()[1:] if p.strip() and f"process {os.getpid()}" not in p]
    if not agree_all(not others or args.allow_shared):
        hx.log("RESULT benchmark FAIL: other processes hold a GPU (pass --allow-shared to time anyway)")
        return 2
    env = {"torch": torch.__version__, "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(hx.device),
           "hog": {k: v for k, v in (hog or {}).items() if k != "src"},
           "hog_params": {"ki_us_per_layer_per_mrow": KI_US_PER_LAYER_PER_MP, "hbm_read_bytes_per_s": HBM_READ_BYTES_PER_S},
           "delay_rank": args.delay_rank, "delay_ns": args.delay_ns if args.delay_rank >= 0 else 0,
           "other_gpu_processes": others}
    t0 = time.time()
    rows = []
    for n, routing in parse_cases(args.cases):
        with hx.wd.bounded(1800.0, f"benchmark n{n}:{routing}"):
            row = run_case(hx, args, n, routing, hog)
        rows.append(row)
        if hx.rank == 0:
            t = row["test"]
            msg = (f"RESULT n{n}:{routing}: unit {t['unit_us']:.2f} us, feed {t['feed_us']:.2f} us, kernel ~"
                   f"{t['kernel_us_estimate']:.2f} us, window max {t['window_us_max']} us, rank0 OWNER start "
                   f"{t['rank0_owner_start_us']} us")
            if args.pair:
                msg += f"; test / base {row['ratio_test_over_base']:.4f} (spread {row['ratio_spread']:.4f})"
            print(msg, flush=True)
        torch.cuda.empty_cache()
    # the test arm (hog / delay) must leave every output bit for bit equal to the base arm's
    differ = [row["name"] for row in rows if not row.get("bitwise_test_eq_base", True)]
    status = "FAIL" if differ else "PASS"
    if hx.rank == 0:
        args.out.write_text(json.dumps({"env": env, "args": {k: str(v) for k, v in vars(args).items()},
                                        "cases": rows, "status": status, "not_bitwise_equal": differ,
                                        "seconds": round(time.time() - t0, 1)}, indent=1))
        print(f"RESULT benchmark {status}" + (f": test arm differs from the base arm in {differ}" if differ else ""),
              flush=True)
    hx.ext.moe_only_close(hx.ctx)
    dist.destroy_process_group()
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
