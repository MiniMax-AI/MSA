"""Tokens per second of the decode runtime on real weights (16 GPUs, or 8 GPUs of one node, one process per GPU; the job's
world size selects the engine's tensor-parallel group and preshard).

Per prompt: prefill, then greedy decode in bursts. ``step_ms_p50`` is the median over bursts of the host wall time of
one burst (its replays and the one readback) divided by the burst's steps; ``tps_steady`` = mean accept length x
1000 / ``step_ms_p50`` and ``tps_wall`` = (generated tokens - 1) / decode wall time. ``--accept-length A`` (MTP mode)
fixes the accept length of step ``i`` to ``floor((i + 1) A) - floor(i A)`` (mean ``A``; stop tokens are then ignored),
which makes the throughput independent of the draft's acceptance on the given prompts.

Run on four nodes with four GPUs each (prompts: a JSON list of ``{"name", "input_ids", "eos"}``)::

    torchrun --nnodes=4 --nproc-per-node=4 --node-rank=<i> --rdzv-backend=c10d --rdzv-endpoint=<node0>:29500 \\
        -m benchmarks.inference.high_tps.msa_v2.runtime.benchmark --mode mtp --weights <preshard dir> \\
        --draft <draft dir> --prompts prompts.json --max-new 512 --accept-length 3.3 --out result.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist

from inference.high_tps.msa_v2.runtime import DecodeEngine, EngineConfig, GenerationConfig, PreshardedWeights


class FixedMeanAcceptance:
    """Accept ``floor((i + 1) a) - floor(i a)`` rows at step ``i``, clamped to [1, 8]: the mean accept length is ``a``."""

    def __init__(self, mean: float) -> None:
        if not 1.0 <= mean <= 8.0:
            raise ValueError("the mean accept length must lie in [1, 8]")
        self.mean = float(mean)

    def accept_length(self, step: int) -> int:
        k = int((step + 1) * self.mean) - int(step * self.mean)
        return max(1, min(8, k))


def run_prompt(engine: DecodeEngine, prompt: dict, args, world: int, profile: bool) -> dict:
    device = engine.device
    row: dict = {"name": prompt.get("name", ""), "prompt_tokens": len(prompt["input_ids"])}
    policy = FixedMeanAcceptance(args.accept_length) if args.accept_length else None
    gen = GenerationConfig(max_new_tokens=args.max_new, eos_token_ids=tuple(prompt.get("eos", ())),
                           ignore_eos=policy is not None or args.mode == "plain", acceptance=policy)
    t0 = time.time()
    tokens = [engine.prefill(list(prompt["input_ids"]))]
    torch.cuda.synchronize(device)
    row["prefill_s"] = round(time.time() - t0, 2)
    accepts: list[int] = []
    step_ms: list[float] = []
    if profile:
        torch.cuda.synchronize(device)
        torch.cuda.profiler.start()
    t_dec = time.time()
    t = time.perf_counter()
    for burst in engine.decode(gen):
        now = time.perf_counter()
        step_ms.append((now - t) * 1e3 / engine.cfg.burst_steps)
        t = now
        tokens.extend(burst.token_ids)
        accepts.extend(burst.accept_lengths)
    torch.cuda.synchronize(device)
    dec_s = time.time() - t_dec
    if profile:
        torch.cuda.profiler.stop()
    al = statistics.fmean(accepts) if accepts else None
    med = statistics.median(step_ms) if step_ms else None
    row.update(output_ids=tokens, steps=len(accepts), accept_mean=round(al, 3) if al else None,
               accept_hist={k: accepts.count(k) for k in range(1, 9)}, step_ms_p50=round(med, 3) if med else None,
               decode_s=round(dec_s, 2), tps_wall=round((len(tokens) - 1) / dec_s, 1) if dec_s > 0 else None,
               tps_steady=round(al * 1e3 / med, 1) if al and med else None)
    rows = [None] * world
    dist.all_gather_object(rows, (tokens, accepts))
    row["consistent_16_ranks"] = len({repr(r) for r in rows}) == 1
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("mtp", "plain"), default="mtp")
    ap.add_argument("--weights", required=True, help="preshard directory of the target checkpoint")
    ap.add_argument("--draft", default=None, help="DSpark draft checkpoint directory (MTP mode)")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--max-new", type=int, default=512, help="generated tokens per prompt, the first one included")
    ap.add_argument("--max-context", type=int, default=16384)
    ap.add_argument("--accept-length", type=float, default=0.0, help="fixed mean accept length (MTP mode); 0 = greedy")
    ap.add_argument("--profile-first-prompt", action="store_true",
                    help="bracket the first prompt's decode with cudaProfilerStart / Stop (nsys --capture-range=cudaProfilerApi)")
    ap.add_argument("--only", default="", help="comma list of prompt indices (default: all)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    local = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    dist.init_process_group(backend="nccl", device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()
    out = Path(args.out)
    rec: dict = {"rank": rank, "mode": args.mode, "max_context": args.max_context, "accept_length": args.accept_length,
                 "status": "running", "prompts": []}
    cfg = EngineConfig(mode=args.mode, max_context=args.max_context, world_size=world)
    engine = DecodeEngine(cfg, rank, device)
    try:
        t0 = time.time()
        engine.plan(PreshardedWeights(args.weights, rank, device, cfg.model, draft_dir=args.draft if args.mode == "mtp" else None,
                                      world_size=world))
        engine.capture()
        torch.cuda.synchronize(device)
        dist.barrier()
        rec["plan_s"] = round(time.time() - t0, 1)
        rec["mem_after_plan_gib"] = round(torch.cuda.memory_allocated(device) / 2**30, 1)
        prompts = json.loads(Path(args.prompts).read_text())
        only = {int(x) for x in args.only.split(",") if x}
        for i, prompt in enumerate(prompts):
            if only and i not in only:
                continue
            row = run_prompt(engine, prompt, args, world, profile=args.profile_first_prompt and not rec["prompts"])
            rec["prompts"].append({"i": i, **row})
            if rank == 0:
                print(f"prompt {i}: {len(row['output_ids'])} tokens in {row['steps']} steps, accept {row['accept_mean']}, "
                      f"step p50 {row['step_ms_p50']} ms, steady {row['tps_steady']} tok/s, consistent {row['consistent_16_ranks']}",
                      flush=True)
                out.write_text(json.dumps(rec, indent=1))
        rec["status"] = "ok"
        return 0
    except Exception as exc:  # noqa: BLE001 - the failure goes into the result file
        rec["status"] = "failed"
        rec["failure"] = repr(exc)[:4000]
        raise
    finally:
        if rank == 0:
            out.write_text(json.dumps(rec, indent=1))
        try:
            engine.close()
            dist.barrier()
            dist.destroy_process_group()
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    raise SystemExit(main())
