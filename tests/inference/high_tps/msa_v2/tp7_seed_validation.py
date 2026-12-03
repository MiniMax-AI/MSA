"""Eight-GPU numerical validation of the dedicated-indexer backend.

Attention relative L2 must be at most 3% against exact softmax and 0.5% against item
emulation. For each MoE output the maximum addend-aware error is 8 ULP, at most 0.1%
of elements may exceed 1 ULP, and every row's relative L2 must be at most 0.2%.
"""
import argparse
import json
import os
from pathlib import Path
import threading
import time

import torch
import torch.distributed as dist

from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7 import (
    IaMoeStackAttentionTp7Wrapper, MOE_ALL_PLAN_TENSORS, heads_of_rank, head_base_of_rank,
)
from inference.high_tps.msa_v2.runtime.config import ModelConfig
from inference.high_tps.msa_v2.runtime.weights import StackLayerArgs
from tests.inference.high_tps.msa_v2.moe_nvfp4_reference import moe_half_reference
from tests.inference.high_tps.msa_v2.tp7_batch_fixtures import Tp7MoeWeights
from tests.inference.high_tps.msa_v2.runtime_reference import SyntheticWeights
from tests.inference.high_tps.msa_v2 import ia_moe_q8_dcp8_reference as ref

_deadline = None


def watchdog():
    while True:
        if _deadline is not None and time.monotonic() > _deadline:
            os._exit(124)
        time.sleep(0.05)


def bounded(fn):
    global _deadline
    _deadline = time.monotonic() + 30
    try:
        fn()
        torch.cuda.synchronize()
    finally:
        _deadline = None


def gather_weight(value, dim):
    parts = [torch.empty_like(value) for _ in range(8)]
    dist.all_gather(parts, value)
    return torch.cat(parts, dim=dim)


def equal_ranks(value):
    parts = [torch.empty_like(value) for _ in range(8)]
    dist.all_gather(parts, value)
    return all(torch.equal(parts[0], other) for other in parts[1:])


def collective_check(failures, label):
    records = [None] * 8
    dist.all_gather_object(records, failures)
    if any(records):
        raise AssertionError((label, records))


def relative_l2(got, expected):
    return float((got.double() - expected.double()).norm() / expected.double().norm().clamp_min(1e-30))


def check_index(state, weights, x, residual, past, rope, cache, before_codes, before_scales, failures):
    raw = state['qk'].clone()
    xq = ref.mx_image_values(ref.gemma_norm(x.float() + residual.float(), weights['input_gamma']))
    matrix = torch.cat([ref.mx_dequant(weights['idx_wq'], weights['idx_wq_scales']),
                        ref.mx_dequant(weights['idx_wk'], weights['idx_wk_scales'])])
    exact = xq.double() @ matrix.double().T
    rounded = exact.float().bfloat16()
    miss = raw != rounded
    if bool(miss.any()):
        got, want = raw[miss].double(), rounded[miss].double()
        mass = (xq.double().abs() @ matrix.double().abs().T)[miss]
        midpoint = (got + want) * 0.5
        certified = ((got - want).abs() <= want.abs() * 2.0**-7) & (
            (exact[miss] - midpoint).abs() <= mass * 2.0**-16)
        if not bool(certified.all()):
            failures.append('index projection has uncertified BF16 differences')
    cos, sin = rope[past:past + 8, :32], rope[past:past + 8, 32:]
    q = ref.index_head_rows(raw[:, :2048].float().reshape(8, 16, 128),
                            weights['idx_q_gamma'], cos[:, None], sin[:, None]).reshape(128, 128)
    codes, scales = ref.nvfp4_encode(q)
    packed = state['q_image'].clone()
    actual_codes = packed[:8192].view(4, 128, 16).permute(1, 0, 2).reshape(128, 64)
    actual_scales = packed[8192:].view(128, 8)
    if not torch.equal(codes, actual_codes) or not torch.equal(scales, actual_scales):
        failures.append('index Q codec or normalization differs')
    k = ref.index_head_rows(raw[:, 2048:].float(), weights['idx_k_gamma'], cos, sin).bfloat16()
    for t in range(8):
        if not torch.equal(cache['idx_tail'][(past + t) % 32], k[t]):
            failures.append('index tail differs')
    block = past // 16
    if past % 16 >= 8:
        rows = torch.stack([cache['idx_tail'][(block * 16 + i) % 32] for i in range(16)]).float()
        c, s = ref.compress_block(rows, weights['idx_compress_query'].float())
        if not torch.equal(cache['idx_cache'][block], c) or not torch.equal(cache['idx_cache_scales'][block], s):
            failures.append('completed index block differs from compression reference')
        before_codes[block].copy_(cache['idx_cache'][block])
        before_scales[block].copy_(cache['idx_cache_scales'][block])
    if not torch.equal(cache['idx_cache'], before_codes) or not torch.equal(cache['idx_cache_scales'], before_scales):
        failures.append('index update modified unrelated blocks')
    q_values = ref.nvfp4_decode(actual_codes, actual_scales)
    blocks = (past + 8 + 15) // 16
    keys = ref.selection_keys_fp16(q_values, cache['idx_cache'], cache['idx_cache_scales'], blocks)
    ids = state['ids'].clone()
    lists = []
    for t in range(8):
        visible = (past + t) // 16 + 1
        expected = ref.select_blocks(keys[t], visible, 1, 9)
        n = min(128, visible)
        actual = ids[t, :n].long()
        if not torch.equal(actual, expected):
            failures.append(f'index selection differs from independent FP64 score at token {t}')
        lists.append(actual)
    return lists


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--contexts', default='0,1024,2040,2041,131064,131072,524288,1048576')
    ap.add_argument('--sparse-moe', action='store_true')
    ap.add_argument('--collect-failures', action='store_true')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    threading.Thread(target=watchdog, daemon=True).start()
    rank = int(os.environ['LOCAL_RANK'])
    device = torch.device('cuda', rank)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group('nccl', device_id=device)
    contexts = [int(x) for x in args.contexts.split(',')]
    cap = ((max(contexts) + 64 + 127) // 128) * 128
    model = ModelConfig(num_layers=1, dense_ffn_layers=() if args.sparse_moe else (0,),
                        lookahead_distance=0, lookahead_start=0)
    source = Tp7MoeWeights(SyntheticWeights(model, rank, device, world_size=8), checkpoint_router=False)
    local_ia = source.ia(0)
    full = {name: gather_weight(local_ia[name], dim) for name, dim in [
        ('wq', 0), ('wq_scales', 0), ('wo', 1), ('wo_scales', 1), ('idx_wq', 0), ('idx_wq_scales', 0)]}
    oracle = dict(local_ia)
    if rank:
        h0, nh = head_base_of_rank(rank), heads_of_rank(rank)
        for name, width, dim in [('wq', 256, 0), ('wq_scales', 256, 0), ('wo', 192, 1), ('wo_scales', 6, 1)]:
            oracle[name] = full[name].narrow(dim, h0 * width, nh * width).contiguous()
    else:
        oracle['idx_wq'], oracle['idx_wq_scales'] = full['idx_wq'], full['idx_wq_scales']
    del full, local_ia
    moe_weights = source.moe(0)
    stack = IaMoeStackAttentionTp7Wrapper()
    stack.plan(rank=rank, world_size=8, device=device, cache_capacity=cap,
               layers=StackLayerArgs(source, model, MOE_ALL_PLAN_TENSORS), first_layer=0,
               lookahead_distance=0, lookahead_source='ffn')
    gen = lambda seed: torch.Generator(device=device).manual_seed(seed)
    rand = lambda shape, seed: (torch.randn(shape, device=device, generator=gen(seed)) * 0.2).bfloat16()
    inv = 5e6 ** (-torch.arange(0, 32, device=device, dtype=torch.float64) * 2 / 64)
    angles = torch.arange(cap, device=device, dtype=torch.float64)[:, None] * inv
    rope = torch.cat([angles.cos(), angles.sin()], 1).float()
    del angles
    cases = []
    all_failures = []
    for ci, start in enumerate(contexts):
        if rank == 0:
            codes = torch.randint(0, 256, (cap // 16, 4, 64), dtype=torch.uint8, device=device, generator=gen(9100 + ci))
            if start == 2041:
                codes.zero_()
            cache = {'cache': None, 'idx_cache': codes,
                     'idx_cache_scales': torch.randint(0x28, 0x49, (cap // 16, 4, 8), dtype=torch.uint8, device=device, generator=gen(9200 + ci)),
                     'idx_tail': rand((32, 128), 9300 + ci)}
        else:
            keys = (torch.randn((cap, 1, 256), device=device, generator=gen(9400 + ci)) * 0.2).to(torch.float8_e4m3fn).view(torch.uint8)
            cache = {'cache': keys, 'idx_cache': None, 'idx_cache_scales': None, 'idx_tail': None}
        x, residual = rand((8, 7168), 9500 + ci), rand((8, 7168), 9600 + ci)
        ring = [torch.zeros_like(x)]
        past = torch.tensor([start], dtype=torch.int32, device=device)
        positions = torch.arange(start, start + 8, dtype=torch.int64, device=device)
        outputs = {name: torch.empty_like(x) for name in ['hidden_states', 'residual_out', 'output', 'attn_out']}
        outputs['route_ids'] = torch.empty((8, 4), dtype=torch.int32, device=device)
        def invoke():
            stack.run(x, residual, past=past, past_max=cap - 8, positions=positions, rope=rope,
                       ring=ring, caches=[cache], idx_force_begin=1, idx_force_end=9, **outputs)
        for step in range(2):
            p = start + 8 * step
            past.fill_(p); positions.copy_(torch.arange(p, p + 8, dtype=torch.int64, device=device))
            x.copy_(rand((8, 7168), 9700 + ci * 2 + step))
            before_codes = cache['idx_cache'].clone() if rank == 0 else None
            before_scales = cache['idx_cache_scales'].clone() if rank == 0 else None
            bounded(invoke)
            failures = []
            for name, value in outputs.items():
                if value.is_floating_point() and not bool(torch.isfinite(value).all()):
                    failures.append(name + ' nonfinite')
                if not equal_ranks(value):
                    failures.append(name + ' ranks differ')
            lists = None
            if rank == 0:
                lists = check_index(stack._layers[0][4], oracle, x, residual, p, rope, cache,
                                    before_codes, before_scales, failures)
                packed_ids = torch.full((8, 128), -1, dtype=torch.int64, device=device)
                for t, ids in enumerate(lists): packed_ids[t, :ids.numel()] = ids
            else:
                packed_ids = torch.empty((8, 128), dtype=torch.int64, device=device)
            dist.broadcast(packed_ids, 0)
            lists = [row[row >= 0] for row in packed_ids]
            exact = torch.zeros_like(x, dtype=torch.float32)
            emulated = torch.zeros_like(exact)
            if rank:
                ref.HEADS = heads_of_rank(rank)
                exact, emulated, _, k_rows = ref.attention_partial(oracle, x, residual, p, rope,
                                                                 cache['cache'].view(-1, 256), lists)
                if not torch.equal(cache['cache'][p:p+8].view(torch.float8_e4m3fn).float().view(8, 256), k_rows):
                    failures.append('attention cache append differs from independent reference')
            exact_parts = [torch.empty_like(exact) for _ in range(8)]
            emu_parts = [torch.empty_like(exact) for _ in range(8)]
            dist.all_gather(exact_parts, exact); dist.all_gather(emu_parts, emulated)
            golden, golden_e = torch.zeros_like(exact), torch.zeros_like(exact)
            for peer in range(1, 8): golden.add_(exact_parts[peer]); golden_e.add_(emu_parts[peer])
            error = relative_l2(outputs['attn_out'], golden.bfloat16())
            error_e = relative_l2(outputs['attn_out'], golden_e.bfloat16())
            if error > 0.03 or error_e > 0.005:
                failures.append(f'attention golden error {error:.6f}/{error_e:.6f}')
            norm_record = stack._ext._read_moe_norm(stack._layers[0][1])
            rs = norm_record[:, 0].contiguous().view(torch.float32).view(8, 1)
            incoming_residual = (x.float() + residual.float()).bfloat16()
            if not torch.allclose(rs, ref.norm_factor(outputs['attn_out'], incoming_residual), rtol=1e-6, atol=0):
                failures.append('MoE normalization factor differs')
            if args.sparse_moe:
                mref = moe_half_reference(outputs['attn_out'], incoming_residual, moe_weights, rs)
            else:
                mref = ref.moe_reference(outputs['attn_out'], incoming_residual, moe_weights, {'rs': rs})
            if not torch.equal(outputs['residual_out'], mref['residual_out']) or not torch.equal(outputs['route_ids'], mref['route_ids']):
                failures.append('MoE residual or routes differ')
            addends = mref['addends']
            for name in ['hidden_states', 'output']:
                got, expected = outputs[name].float(), mref[name].float()
                scale = addends if name == 'hidden_states' else torch.maximum(addends, mref['residual_out'].float().abs())
                magnitude = torch.maximum(torch.maximum(got.abs(), expected.abs()), scale).clamp_min(2.0**-126)
                ulps = (got-expected).abs() / torch.exp2(torch.floor(torch.log2(magnitude))-7)
                relative = ((got-expected).norm(dim=-1)/expected.norm(dim=-1).clamp_min(1e-30)).max()
                if float(ulps.max()) > 8 or float((ulps > 1).float().mean()) > 1e-3 or float(relative) > 2e-3:
                    failures.append(f'MoE {name}: max_ulp={float(ulps.max()):.6f}, fraction_gt1={float((ulps>1).float().mean()):.6f}, row_rel_l2={float(relative):.6f}')
            failures_by_rank = [None]*8
            dist.all_gather_object(failures_by_rank, failures)
            if any(failures_by_rank):
                all_failures.append({'P':p, 'failures':failures_by_rank})
                if not args.collect_failures: collective_check(failures, f'P{p}')
            cases.append({'P': p, 'attn_rel_l2': error, 'attn_rel_l2_emulated': error_e,
                          'pass': not any(failures_by_rank)})
        bounded(invoke)
        eager = {k: v.clone() for k, v in outputs.items()}
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph): invoke()
        bounded(graph.replay)
        collective_check([name for name in outputs if not torch.equal(outputs[name], eager[name])], 'graph/eager')
        del graph, eager
        if rank == 0:
            print('NUMERICAL_CASE_DONE', start, 'failures', len(all_failures), flush=True)
    stack.close()
    if rank == 0:
        args.out.write_text(json.dumps({'status': 'FAIL' if all_failures else 'PASS', 'cases': cases, 'failures': all_failures, 'sparse_moe': args.sparse_moe}, indent=2))
    dist.destroy_process_group()
    if all_failures: raise AssertionError('Numerical gate failures recorded in output JSON')


if __name__ == '__main__':
    main()
