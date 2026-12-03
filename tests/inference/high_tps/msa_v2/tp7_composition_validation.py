"""Six-layer overlapped/serial equivalence, pooled arenas and Graph."""
import argparse
import json
import os
from pathlib import Path
import threading

import torch
import torch.distributed as dist

from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7 import IaMoeStackAttentionTp7Wrapper, MOE_ALL_PLAN_TENSORS
from inference.high_tps.msa_v2.runtime.config import EngineConfig, ModelConfig
from inference.high_tps.msa_v2.runtime.state import allocate_layer_caches
from inference.high_tps.msa_v2.runtime.weights import StackLayerArgs
from tests.inference.high_tps.msa_v2.runtime_reference import SyntheticWeights
from tests.inference.high_tps.msa_v2.tp7_seed_validation import bounded, watchdog, collective_check, equal_ranks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--contexts',default='1024,524288,1048576')
    args = ap.parse_args()
    threading.Thread(target=watchdog, daemon=True).start()
    rank = int(os.environ['LOCAL_RANK'])
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', device_id=device)
    model = ModelConfig(num_layers=6, dense_ffn_layers=tuple(range(6)),
                        lookahead_distance=2, lookahead_start=2)
    contexts = [int(x) for x in args.contexts.split(',')]
    cfg = EngineConfig(model=model, world_size=8, attention_parallel='tp7_index1', max_context=max(contexts)+64)
    source = SyntheticWeights(model, rank, device, world_size=8)
    wrappers = []
    for pool in (3, 6):
        w = IaMoeStackAttentionTp7Wrapper()
        w._overlap_indexer = pool == 3  # independent serial schedule in the reference plan
        w.plan(rank=rank, world_size=8, device=device, cache_capacity=cfg.cache_capacity,
               layers=StackLayerArgs(source, model, MOE_ALL_PLAN_TENSORS), first_layer=0,
               lookahead_distance=2, lookahead_source='ffn', arena_pool=pool)
        wrappers.append(w)
    gen = lambda seed: torch.Generator(device=device).manual_seed(seed)
    rand = lambda shape, seed: (torch.randn(shape, generator=gen(seed), device=device) * .2).bfloat16()
    cache0 = []
    for i in range(6):
        c = vars(allocate_layer_caches(cfg, rank, device))
        if rank == 0:
            c['idx_cache'].copy_(torch.randint(0, 256, c['idx_cache'].shape, generator=gen(100+i), device=device, dtype=torch.uint8))
            c['idx_cache_scales'].fill_(0x38)
            c['idx_tail'].copy_(rand(c['idx_tail'].shape, 200+i))
        else:
            c['cache'].copy_(rand(c['cache'].shape, 300+i).to(torch.float8_e4m3fn).view(torch.uint8))
        cache0.append(c)
    def buffers():
        return dict(x=rand((8,7168), 400), residual=rand((8,7168), 500),
            ring=[rand((8,7168), 600+i) for i in range(3)],
            caches=[{n: t.clone() if t is not None else None for n,t in c.items()} for c in cache0],
            aux=[torch.empty((8,7168), device=device, dtype=torch.bfloat16) for _ in range(3)],
            outputs={n:torch.empty((8,4) if n=='route_ids' else (8,7168), device=device,
                dtype=torch.int32 if n=='route_ids' else torch.bfloat16) for n in
                ['hidden_states','residual_out','output','attn_out','route_ids']})
    bufs = [buffers(), buffers()]
    past = torch.tensor([1024], dtype=torch.int32, device=device)
    positions = torch.arange(1024, 1032, dtype=torch.int64, device=device)
    angle = torch.arange(cfg.cache_capacity, device=device, dtype=torch.float64)[:, None] * (
        5e6 ** (-torch.arange(0,32,device=device,dtype=torch.float64)*2/64))
    rope = torch.cat([angle.cos(),angle.sin()],1).float()
    def call(i):
        b = bufs[i]
        wrappers[i].run(b['x'], b['residual'], past=past, past_max=cfg.max_context, positions=positions,
            rope=rope, ring=b['ring'], caches=b['caches'], idx_force_begin=1, idx_force_end=9,
            aux=b['aux'], aux_layers=(0,2,5), **b['outputs'])
    def flat(b):
        yield from b['outputs'].items()
        for i,t in enumerate(b['ring']): yield f'ring/{i}', t
        for i,t in enumerate(b['aux']): yield f'aux/{i}', t
        for i,c in enumerate(b['caches']):
            for n,t in c.items():
                if t is not None: yield f'cache/{i}/{n}',t
    for start in contexts:
        graphs = None
        for repeat in range(5):
            p = start+repeat*8
            past.fill_(p); positions.copy_(torch.arange(p,p+8,device=device))
            for b in bufs:
                b['x'].copy_(rand((8,7168), 700+repeat))
                b['residual'].copy_(rand((8,7168), 800+repeat))
            for i in range(2): bounded((lambda i=i: call(i)) if graphs is None else graphs[i].replay)
            failures = [n for (n,a),(m,b) in zip(flat(bufs[0]),flat(bufs[1])) if n != m or not torch.equal(a,b)]
            failures += [n+' ranks differ' for n,t in bufs[0]['outputs'].items() if not equal_ranks(t)]
            collective_check(failures, f'pooled/unpooled repeat {repeat}')
            if repeat == 1:
                graphs=[]
                for i in range(2):
                    g=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g): call(i)
                    graphs.append(g)
        graphs = None
    for w in wrappers: w.close()
    if rank == 0: args.out.write_text(json.dumps({'status':'PASS','layers':6,'pools':[3,6],'overlap_vs_serial':True,'repeats':5,'contexts':contexts}))
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
