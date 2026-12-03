"""GPU-only DCP8 versus TP8-attention comparison; no local oracle allocation.

Same weights, key groups, quantization, input rows and index caches. Full attention
cache replicas are checked against the independent all-gather of DCP8 cache shards.
Every GPU invocation has a 30-second watchdog. No GPU clocks are modified.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import threading
import time

import torch
import torch.distributed as dist

_deadline = None


def watchdog():
    while True:
        deadline = _deadline
        if deadline is not None and time.monotonic() > deadline:
            os._exit(124)
        time.sleep(0.05)


def bounded(fn, device):
    global _deadline
    _deadline = time.monotonic() + 30
    try:
        fn()
        torch.cuda.synchronize(device)
    finally:
        _deadline = None


def compare_attention_paths(args, device, rank):
    threading.Thread(target=watchdog, daemon=True).start()
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8 import IaMoeStackDecodeTp8Wrapper, MOE_ALL_PLAN_TENSORS, local_blocks
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp8 import IaMoeStackAttentionTp8Wrapper
    from inference.high_tps.msa_v2.runtime.config import ModelConfig
    from inference.high_tps.msa_v2.runtime.weights import StackLayerArgs
    from tests.inference.high_tps.msa_v2.runtime_reference import SyntheticWeights

    ps = [int(x) for x in args.ps.split(',')]
    cap = ((max(ps) + 8 * (args.steps + 1) + 127) // 128) * 128
    local = local_blocks(cap)
    full_rows = local * 8 * 16
    lookahead = 2 if args.layers >= 3 else 0
    lookahead_source = getattr(args, 'lookahead_source', 'ffn')
    force_begin = getattr(args, 'force_begin', 1)
    force_end = getattr(args, 'force_end', 9)
    model = ModelConfig(num_layers=args.layers, dense_ffn_layers=tuple(range(min(2, args.layers))),
                        lookahead_distance=lookahead, lookahead_start=lookahead,
                        lookahead_source=lookahead_source)
    weights = SyntheticWeights(model, rank, device, world_size=8)
    stacks = {'dcp': IaMoeStackDecodeTp8Wrapper(), 'tp': IaMoeStackAttentionTp8Wrapper()}
    for label, stack in stacks.items():
        start = time.time()
        stack.plan(rank=rank, world_size=8, device=device, cache_capacity=cap,
                   layers=StackLayerArgs(weights, model, MOE_ALL_PLAN_TENSORS), first_layer=0,
                   lookahead_distance=lookahead, lookahead_source=lookahead_source)
        if rank == 0:
            print('PLAN', label, 'seconds', round(time.time() - start, 2), flush=True)
    inv = 5.0e6 ** (-torch.arange(0, 32, device=device, dtype=torch.float64) * 2 / 64)
    ang = torch.arange(cap + 8, device=device, dtype=torch.float64)[:, None] * inv
    rope = torch.cat([ang.cos(), ang.sin()], 1).float()
    del ang
    generator = lambda seed: torch.Generator(device=device).manual_seed(seed)
    rand = lambda shape, seed: (torch.randn(shape, generator=generator(seed), device=device) * 0.2).bfloat16()
    cases = []
    for index, p0 in enumerate(ps):
        caches = {'dcp': [], 'tp': []}
        for layer in range(args.layers):
            g = generator(8900 + layer)
            full = torch.randint(0, 127, (full_rows, 1, 256), dtype=torch.uint8, device=device, generator=g)
            full |= torch.randint(0, 2, full.shape, dtype=torch.uint8, device=device, generator=g) << 7
            shard = full.view(local * 8, 16, 1, 256)[rank::8].contiguous().view(local * 16, 1, 256)
            codes = torch.randint(0, 256, (local, 4, 64), dtype=torch.uint8, device=device,
                                  generator=generator(9900 + 100 * layer + rank))
            # The second 8K case may use zero index keys to exercise score ties.
            if ps.count(p0) > 1 and index == len(ps) - 1:
                codes.zero_()
            scales = torch.full((local, 4, 8), 0x38, dtype=torch.uint8, device=device)
            tail = rand((32, 128), 10900 + layer)
            for label, data in [('dcp', shard), ('tp', full)]:
                caches[label].append({'cache': data, 'idx_cache': codes.clone(),
                                      'idx_cache_scales': scales.clone(), 'idx_tail': tail.clone()})
        rings = {label: [torch.zeros((8, 7168), dtype=torch.bfloat16, device=device)
                         for _ in range(model.ring_slots)] for label in stacks}
        outputs = {label: {k: torch.empty((8, 7168), dtype=torch.bfloat16, device=device)
                           for k in ['hidden_states', 'residual_out', 'output', 'attn_out']} for label in stacks}
        for label in stacks:
            outputs[label]['route_ids'] = torch.empty((8, 4), dtype=torch.int32, device=device)
        past = torch.tensor([p0], dtype=torch.int32, device=device)
        positions = torch.arange(p0, p0 + 8, dtype=torch.int64, device=device)
        x, residual = rand((8, 7168), 12300), rand((8, 7168), 12301)

        def invoke(label):
            stacks[label].run(x, residual, past=past, past_max=cap - 8, positions=positions, rope=rope,
                ring=rings[label], caches=caches[label], idx_force_begin=force_begin,
                idx_force_end=force_end, **outputs[label])

        failures = []
        for step in range(args.steps):
            p = p0 + 8 * step
            past.fill_(p)
            positions.copy_(torch.arange(p, p + 8, dtype=torch.int64, device=device))
            x.copy_(rand((8, 7168), 12300 + step * 2))
            residual.copy_(rand((8, 7168), 12301 + step * 2))
            for label in stacks:
                bounded(lambda: invoke(label), device)
            for k in outputs['dcp']:
                if outputs['dcp'][k].is_floating_point():
                    for label in stacks:
                        if not torch.isfinite(outputs[label][k]).all():
                            failures.append([step, label, k, 'nonfinite'])
                if not torch.equal(outputs['dcp'][k], outputs['tp'][k]):
                    failures.append([step, k])
            for i, (a, b) in enumerate(zip(rings['dcp'], rings['tp'])):
                if not torch.equal(a, b):
                    failures.append([step, 'ring', i])
            for layer, (a, b) in enumerate(zip(caches['dcp'], caches['tp'])):
                for k in ['idx_cache', 'idx_cache_scales', 'idx_tail']:
                    if not torch.equal(a[k], b[k]):
                        failures.append([step, layer, k])
                gathered = torch.empty((full_rows, 1, 256), dtype=torch.uint8, device=device)
                dist.all_gather_into_tensor(gathered, a['cache'])
                expected = gathered.view(8, local, 16, 1, 256).transpose(0, 1).reshape(full_rows, 1, 256)
                if not torch.equal(expected, b['cache']):
                    failures.append([step, layer, 'replicated K cache'])
                del gathered, expected
        all_failures = [None] * 8
        dist.all_gather_object(all_failures, failures)
        assert not any(all_failures), all_failures
        graphs = {}
        for label in stacks:
            graphs[label] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graphs[label]):
                invoke(label)
            bounded(graphs[label].replay, device)
        for k in outputs['dcp']:
            assert torch.equal(outputs['dcp'][k], outputs['tp'][k]), ('graph', k)
            if outputs['dcp'][k].is_floating_point():
                assert torch.isfinite(outputs['dcp'][k]).all(), ('graph', k, 'nonfinite')

        timing_graphs = {}
        for label in stacks:
            timing_graphs[label] = torch.cuda.CUDAGraph()
            with torch.cuda.graph(timing_graphs[label]):
                for _ in range(args.graph_repeats):
                    invoke(label)

        def measure(label):
            for _ in range(5):
                bounded(timing_graphs[label].replay, device)
            samples = []
            for _ in range(args.iters):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                timing_graphs[label].replay()
                end.record()
                bounded(lambda: None, device)
                samples.append(start.elapsed_time(end) / args.graph_repeats)
            medians = [None] * 8
            dist.all_gather_object(medians, statistics.median(samples))
            return max(medians)
        timings = {label: [] for label in stacks}
        for label in ['dcp', 'tp', 'tp', 'dcp']:
            timings[label].append(measure(label))
        row = {'P': p0, 'layers': args.layers, 'steps': args.steps, 'bitwise': True,
               'lookahead_source': lookahead_source, 'forced_window': [force_begin, force_end],
               'graph_repeats': args.graph_repeats, 'timing_ms': timings}
        cases.append(row)
        if rank == 0:
            print('CASE_PASS', json.dumps(row), flush=True)
        del graphs, timing_graphs, caches, rings, outputs
    for stack in stacks.values():
        stack.close()
    return {'status': 'PASS', 'cases': cases}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ps', default='0,2040,4096,8192,131064')
    ap.add_argument('--layers', type=int, default=4)
    ap.add_argument('--steps', type=int, default=4)
    ap.add_argument('--iters', type=int, default=30)
    ap.add_argument('--graph-repeats', type=int, default=10)
    ap.add_argument('--lookahead-source', choices=['attn', 'ffn'], default='ffn')
    ap.add_argument('--force-begin', type=int, default=1)
    ap.add_argument('--force-end', type=int, default=9)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rank = int(os.environ['LOCAL_RANK'])
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', device_id=device)
    assert dist.get_world_size() == 8
    result = compare_attention_paths(args, device, rank)
    if rank == 0:
        Path(args.out).write_text(json.dumps(result, indent=2))
        print('PAIR_COMPLETE', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
