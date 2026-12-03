"""Check the mega dense MLP (TP8 behind attention DP2 x TP4) against a reference with the kernel's quantization
points: MXFP8 input, BF16-rounded gate/up, the shared expert's SwiGLU-OAI and BF16 result, MXFP8 intermediate, this
rank's BF16 partial, the rank-ordered FP32 TP8 sum rounded once, then the residual. The reference accumulates in
FP32 (no TF32); every row that misses it must carry a single-decision certificate against the FP64-accumulation
reference (certificate.py). Also: bitwise repeat, bitwise agreement of a group's four ranks, sequential calls on
changing inputs over every kernel's layouts, and a CUDA Graph replay timing per layout. Run with eight processes:
    ALLOW_JIT=1 torchrun --standalone --nproc-per-node=8 -m tests.inference.high_tps.msa_v1.mega_dense_mlp.test_reference
"""

import argparse
import json
import os

import torch
import torch.distributed as dist

from inference.high_tps.msa_v1.mega_dense_mlp import (
    create_dense_mlp_dp2tp8_context,
    create_dense_mlp_dp2tp8_runner,
    select_kernel,
    shard_tp8_dense_weights,
)
from tests.inference.high_tps.msa_v1.mega_dense_mlp import certificate
from tests.inference.high_tps.msa_v1.mega_moe.reference import bf16_round, mx_decode, mx_quant, shared_activation

H, FULL, I, Q, WORLD = 6144, 12288, 1536, 8, 8
# Every kernel's boundaries and DP-imbalanced layouts (n_0, n_1).
LAYOUTS = [(1, 1), (1, 2), (2, 1), (2, 2), (1, 3), (3, 3), (4, 4), (5, 3), (8, 8), (1, 15), (9, 9), (1, 16), (16, 16),
           (17, 17), (16, 17), (12, 30), (32, 32)]


def full_weights(device, seed):
    """MXFP8 checkpoint-like weights: gate_up [2 x 12288, 6144] (gate rows, then up rows) and down [6144, 12288]."""
    g = torch.Generator(device=device).manual_seed(seed)
    w1 = torch.randn((2 * FULL, H), device=device, generator=g) * 0.03
    q1, s1 = mx_quant(w1)
    del w1
    w2 = torch.randn((H, FULL), device=device, generator=g) * 0.03
    q2, s2 = mx_quant(w2)
    return q1.view(torch.float8_e4m3fn), s1, q2.view(torch.float8_e4m3fn), s2


class Reference:
    """FP32-accumulation reference of every call token's output rows."""

    def __init__(self, q1, s1, q2, s2):
        self.w1 = mx_decode(q1.view(torch.uint8), s1)  # FP32 [2 FULL, H]
        self.w2 = mx_decode(q2.view(torch.uint8), s2)  # FP32 [H, FULL]

    def __call__(self, hidden, residual):
        xq, xs = mx_quant(hidden.float())
        gate_up = mx_decode(xq, xs) @ self.w1.T
        h = shared_activation(gate_up[:, :FULL], gate_up[:, FULL:])
        hq, hs = mx_quant(h)
        hd = mx_decode(hq, hs)
        total = torch.zeros((hidden.shape[0], H), dtype=torch.float32, device=hidden.device)
        for r in range(WORLD):
            total = total + bf16_round(hd[:, r * I : (r + 1) * I] @ self.w2[:, r * I : (r + 1) * I].T)
        return bf16_round(bf16_round(total) + residual.float())


def compare(out, ref):
    diff = (out.float() - ref).abs()
    return diff, {
        "max_abs": float(diff.max()),
        "mismatch": int((diff > 0).sum()),
        "rel_l2": float(diff.norm() / ref.norm()),
        "cosine": float(torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0)),
    }


def time_graph(plan, calls=20, replays=10):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for _ in range(3):
            plan.run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(calls):
            plan.run()
    torch.cuda.synchronize()
    dist.barrier()
    graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(replays):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    del graph
    return start.elapsed_time(end) * 1000 / (replays * calls)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=None)
    parser.add_argument("--layouts", default=None, help="n0:n1,... (default: every kernel's layouts)")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    device = torch.device("cuda", torch.cuda.current_device())
    cpu_group = dist.new_group(backend="gloo")
    group = rank // 4
    layouts = LAYOUTS if args.layouts is None else [tuple(int(v) for v in x.split(":")) for x in args.layouts.split(",")]
    q1, s1, q2, s2 = full_weights(device, 1234)
    weights = shard_tp8_dense_weights(rank, gate_up_weight=q1, gate_up_weight_sf=s1, down_weight=q2, down_weight_sf=s2)
    reference = Reference(q1, s1, q2, s2)
    decoded = certificate.DecodedWeights(q1, s1, q2, s2) if rank % 4 == 0 else None
    context = create_dense_mlp_dp2tp8_context(group=cpu_group, group_id="test-mega-dense-mlp")
    runner = create_dense_mlp_dp2tp8_runner(weights=weights, tp_context=context)
    report = {"layouts": []}
    for layout in layouts:
        tokens, first = Q * sum(layout), Q * layout[0] * group
        rows = Q * layout[group]
        hidden = torch.empty((rows, H), dtype=torch.bfloat16, device=device)
        residual = torch.empty((rows, H), dtype=torch.bfloat16, device=device)
        plan = runner.prepare(q_len=8, requests=layout, hidden=hidden, residual=residual)
        entry = {"layout": list(layout), "kernel": select_kernel(*layout), "calls": []}
        for rep in range(2):
            g = torch.Generator(device=device).manual_seed(1000 * layout[0] + 10 * layout[1] + rep)
            all_hidden = (torch.randn((tokens, H), device=device, generator=g) * (0.5 + 0.5 * rep)).bfloat16()
            all_residual = (torch.randn((tokens, H), device=device, generator=g) * 0.35).bfloat16()
            hidden.copy_(all_hidden[first : first + rows])
            residual.copy_(all_residual[first : first + rows])
            out = plan.run().clone()
            again = plan.run().clone()
            torch.cuda.synchronize()
            ref = reference(all_hidden, all_residual)[first : first + rows]
            diff, stats = compare(out, ref)
            gathered = [torch.empty((Q * layout[r // 4], H), dtype=torch.bfloat16, device=device) for r in range(WORLD)]
            dist.all_gather(gathered, out) if layout[0] == layout[1] else None
            stats["bitwise_repeat"] = bool(torch.equal(out.view(torch.int16), again.view(torch.int16)))
            if layout[0] == layout[1]:
                stats["group_ranks_identical"] = all(
                    torch.equal(gathered[4 * group].view(torch.int16), gathered[4 * group + j].view(torch.int16))
                    for j in range(4))
            else:
                # unequal row counts: compare through the CPU group
                outs = [None] * WORLD
                dist.all_gather_object(outs, out.view(torch.int16).cpu(), group=cpu_group)
                stats["group_ranks_identical"] = all(torch.equal(outs[4 * group], outs[4 * group + j]) for j in range(4))
            if decoded is not None:
                certificates = []
                for i in torch.nonzero(diff.amax(dim=1) > 0).flatten().tolist():
                    ok_row, why = certificate.certify_row(decoded, all_hidden[first + i], all_residual[first + i], out[i])
                    certificates.append({"token": i, "certified": ok_row, "why": why})
                stats["certificates"] = certificates
            entry["calls"].append(stats)
        entry["graph_us_per_call"] = time_graph(plan)
        report["layouts"].append(entry)
    reports = [None] * WORLD
    dist.all_gather_object(reports, report, group=cpu_group)
    if rank == 0:
        ok = all(
            c["bitwise_repeat"] and c["group_ranks_identical"] and all(x["certified"] for x in c.get("certificates", []))
            for r in reports for e in r["layouts"] for c in e["calls"])
        for e0, e4 in zip(reports[0]["layouts"], reports[4]["layouts"]):
            rows = []
            for e in (e0, e4):
                for c in e["calls"]:
                    bad = [x for x in c.get("certificates", []) if not x["certified"]]
                    rows.append(f"mism {c['mismatch']} cert {len(c.get('certificates', [])) - len(bad)}/{len(c.get('certificates', []))}"
                                f" rel {c['rel_l2']:.1e} rep {c['bitwise_repeat']} grp {c['group_ranks_identical']}")
                    for x in bad:
                        print(f"  NOT certified {e['layout']} token {x['token']}: {x['why']}")
            print(f"{tuple(e0['layout'])} {e0['kernel']}: {e0['graph_us_per_call']:.2f} us/call | " + " | ".join(rows))
        print("PASS" if ok else "FAIL")
        if args.output:
            with open(args.output, "w") as f:
                json.dump({"pass": ok, "ranks": reports}, f, indent=1)
    torch.cuda.synchronize()
    context.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
