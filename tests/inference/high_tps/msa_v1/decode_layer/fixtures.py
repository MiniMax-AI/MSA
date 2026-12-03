"""Random operands of the decode-layer tests: per layer the TP4 Attention shard, the TP8 MoE shard and the KV pools.

Rank r belongs to data-parallel group r // 4 and holds TP4 shard r % 4 of the Attention weights (the same shard in
both groups); the norm gammas are replicated, and the four ranks of a group bind the same layer input, positions,
page tables and KV lengths, so they produce bitwise identical rows (the MoE input contract). Each rank's K and V
pools (its own KV head) hold NVFP4 rows of normalized random keys and random values, the cache format of a real
prefix. The indexer key path is identical on the four ranks of a group, the TP-replicated production layout the mega
Attention's context-parallel indexer mode relies on (the Attention README): the KI rows of the projection with their
scale block (mega_attention.fixtures.KI_ROWS, KI_SCALES) and input_norm / ki_norm come from the generator of the
replicated gammas, the KI pool with its scales, both page tables and the layer input from the group's generator.
The MoE router, replicated on all eight ranks, is solved from a call's rows so that it selects given route ids.
"""

import dataclasses

import torch
import torch.distributed as dist

from inference.high_tps.msa_v1.attention import AttentionCache, create_batch_attention_plan
from inference.high_tps.msa_v1.mega_moe import MoeTp8Weights

from tests.inference.high_tps.msa_v1.mega_attention import fixtures as attention_fx
from tests.inference.high_tps.msa_v1.mega_moe import reference as moe_ref

HIDDEN, PAGE, HEAD_DIM = 6144, 128, 128
EXPERTS, TOP, INTER = 128, 4, 384
GROUP_RANKS = 4
TARGET_LOGITS = (12.0, 10.0, 8.0, 6.0)
CACHE_FIELDS = ("k", "v", "ki", "k_scale", "v_scale", "ki_scale")
# Per-request KV lengths, cycled over the requests of a call: rows seeing one to 16 pages (every page selected),
# page boundaries and sparse rows choosing 15 of up to 256 history pages.
KV_CYCLE = (8, 129, 2048, 2057, 8192, 32769)
# The first request of each group of these layouts has LONG_KV tokens (2048 history pages): the long variant of the
# mega Attention scores it context-parallel inside the layer (its rule at 17-32 requests), the other kinds head-sharded.
LONG_LAYOUTS = ((32, 32),)
LONG_KV = 262145
INPUT_SCALE = 2.0**-5  # small next to the Attention contribution, so the residual stream reflects the Attention


def attention_weights(device, seed, tp_rank):
    """TP4 shard `tp_rank` of one layer (dense MXFP8 weights, random UE8M0 scales) with the replicated gammas and KI
    rows: the KI_ROWS of the projection and their KI_SCALES block are the same on every shard (the indexer key path)."""
    shard = attention_fx.make_weights(device, torch.Generator(device=device).manual_seed(31 * seed + tp_rank))
    replicated = attention_fx.make_weights(device, torch.Generator(device=device).manual_seed(31 * seed + 1000))
    for name, (lo, hi) in (("projection", attention_fx.KI_ROWS), ("projection_sf", attention_fx.KI_SCALES)):
        getattr(shard, name)[lo:hi].copy_(getattr(replicated, name)[lo:hi])
    names = ("input_norm", "q_norm", "k_norm", "qi_norm", "ki_norm", "post_attention_norm")
    return dataclasses.replace(shard, **{name: getattr(replicated, name) for name in names})


def moe_weights(device, seed, rank):
    """Rank-local TP8 MoE weights with a zero router (solve_router writes it per call)."""
    generator = torch.Generator(device=device).manual_seed(7919 * seed + rank)

    def normal(shape):
        return (torch.randn(shape, device=device, generator=generator) * 0.025).to(torch.float8_e4m3fn)

    def codes(shape, low, high):
        return torch.randint(low, high, shape, device=device, dtype=torch.uint8, generator=generator)

    return MoeTp8Weights(
        router_weight=torch.zeros((EXPERTS, HIDDEN), device=device),
        router_correction_bias=torch.zeros(EXPERTS, device=device),
        shared_fc1_weight=normal((2 * INTER, HIDDEN)),
        shared_fc1_weight_sf=codes((2 * INTER, HIDDEN // 32), 126, 129),
        shared_fc2_weight=normal((HIDDEN, INTER)),
        shared_fc2_weight_sf=codes((HIDDEN, INTER // 32), 126, 129),
        routed_fc1_weight=codes((EXPERTS, 2 * INTER, HIDDEN // 2), 0, 256),
        routed_fc1_weight_sf=codes((EXPERTS, 2 * INTER, HIDDEN // 16), 48, 65).view(torch.float8_e4m3fn),
        routed_fc1_alpha=torch.linspace(0.001, 0.008, EXPERTS, device=device),
        routed_fc2_weight=codes((EXPERTS, HIDDEN, INTER // 2), 0, 256),
        routed_fc2_weight_sf=codes((EXPERTS, HIDDEN, INTER // 16), 48, 65).view(torch.float8_e4m3fn),
        routed_fc2_alpha=torch.linspace(0.00025, 0.002, EXPERTS, device=device),
    )


def with_own_router(weights):
    """The same expert weights with a private router."""
    return dataclasses.replace(weights, router_weight=torch.zeros_like(weights.router_weight))


def _nvfp4_pages(pages, generator, device, *, normalized, scale=1.0):
    """[pages, 1, 128, 64] E2M1 data and [pages, 1, 128, 8] E4M3 scales of random rows, in chunks of pages."""
    data = torch.empty((pages, 1, PAGE, HEAD_DIM // 2), dtype=torch.uint8, device=device)
    scales = torch.empty((pages, 1, PAGE, HEAD_DIM // 16), dtype=torch.uint8, device=device)
    for start in range(0, pages, 512):
        stop = min(pages, start + 512)
        rows = torch.randn(((stop - start) * PAGE, HEAD_DIM), generator=generator, device=device)
        if normalized:
            rows = rows * torch.rsqrt(rows.pow(2).mean(-1, keepdim=True))
        packed, sf = moe_ref.nv_quant(rows * scale)
        data[start:stop] = packed.view(stop - start, 1, PAGE, HEAD_DIM // 2)
        scales[start:stop] = sf.view(stop - start, 1, PAGE, HEAD_DIM // 16)
    return data, scales.view(torch.float8_e4m3fn)


class GroupOperands:
    """One call's operands on this rank: its group's requests (rows 8 b .. 8 b + 7 of request b), their KV pools (K
    and V of this rank's KV head; the KI pool, its scales and the page tables identical on the group's four ranks) and
    a pristine copy of the pools."""

    def __init__(self, device, seed, rank, kv_lens):
        group = rank // GROUP_RANKS
        shared = torch.Generator(device=device).manual_seed(seed * 1009 + 17 * group)  # the same on the group's ranks
        own = torch.Generator(device=device).manual_seed(seed * 1009 + 101 * rank + 5)
        self.kv_lens = list(kv_lens)
        self.requests = len(self.kv_lens)
        counts = [(kv + PAGE - 1) // PAGE for kv in self.kv_lens]
        pool = sum(counts) + 1  # one spare page
        order = torch.randperm(sum(counts), generator=shared, device=device).to(torch.int32)
        table = torch.zeros((self.requests, max(counts)), dtype=torch.int32, device=device)
        base = 0
        for request, count in enumerate(counts):
            table[request, :count] = order[base:base + count]
            base += count
        k, k_scale = _nvfp4_pages(pool, own, device, normalized=True)
        v, v_scale = _nvfp4_pages(pool, own, device, normalized=False, scale=2.0)
        ki, ki_scale = _nvfp4_pages(pool, shared, device, normalized=True)  # the indexer key path: group-identical
        self.cache = AttentionCache(k=k, v=v, ki=ki, k_scale=k_scale, v_scale=v_scale, ki_scale=ki_scale,
                                    kv_indices=table, indexer_page_table=table.clone())
        self.pristine = {name: getattr(self.cache, name).clone() for name in CACHE_FIELDS}
        self.layer_input = (torch.randn((8 * self.requests, HIDDEN), generator=shared, device=device)
                            * INPUT_SCALE).to(torch.bfloat16)
        self.positions = torch.cat([torch.arange(kv - 8, kv, dtype=torch.int64, device=device)
                                    for kv in self.kv_lens])
        self.slot_mapping = self.slots()
        self.cos_sin = attention_fx.rope_cache(device, max(self.kv_lens))
        self.plan_info = create_batch_attention_plan(torch.tensor(self.kv_lens, dtype=torch.int32), device=device)

    def slots(self):
        """Physical slots (page * 128 + row) of every request's eight new rows."""
        rows = []
        for request, kv in enumerate(self.kv_lens):
            logical = torch.arange(kv - 8, kv, dtype=torch.int64, device=self.positions.device)
            physical = self.cache.kv_indices[request, logical // PAGE].long()
            rows.append(physical * PAGE + logical % PAGE)
        return torch.cat(rows)

    def restore(self):
        for name, value in self.pristine.items():
            getattr(self.cache, name).copy_(value)

    def operands(self, buffers):
        return dict(layer_input=self.layer_input, positions=self.positions, slot_mapping=self.slot_mapping,
                    cos_sin_cache=self.cos_sin, cache=self.cache, buffers=buffers, plan_info=self.plan_info)

    def new_rows(self, name):
        """The bytes of component `name` at the call's new-row slots."""
        width = HEAD_DIM // 16 if name.endswith("scale") else HEAD_DIM // 2
        return getattr(self.cache, name).view(torch.uint8).reshape(-1, width)[self.slot_mapping]

    def untouched_outside_new_rows(self):
        """Whether every cache byte outside the new-row slots equals the pristine pools."""
        for name in CACHE_FIELDS:
            width = HEAD_DIM // 16 if name.endswith("scale") else HEAD_DIM // 2
            expected = self.pristine[name].view(torch.uint8).reshape(-1, width).clone()
            actual = getattr(self.cache, name).view(torch.uint8).reshape(-1, width)
            expected[self.slot_mapping] = actual[self.slot_mapping]
            if not torch.equal(expected, actual):
                return False
        return True


def call_kv_lens(layout_index, requests):
    """KV lengths of every request of a call (group 0's requests first); the first request of each group of a
    LONG_LAYOUTS layout has LONG_KV tokens."""
    total = sum(requests)
    lengths = [KV_CYCLE[(layout_index + b) % len(KV_CYCLE)] for b in range(total)]
    if tuple(requests) in LONG_LAYOUTS:
        for first in (0, requests[0]):
            lengths[first] = LONG_KV
    return lengths


def gather_call_rows(rows, group):
    """All call rows [8 R, 6144] FP32 (group 0 first) from each group's first rank, on every rank."""
    gathered = [None] * dist.get_world_size(group)
    dist.all_gather_object(gathered, rows.float().cpu(), group=group)
    return torch.cat([gathered[0], gathered[GROUP_RANKS]]).to(rows.device)


def solve_router(weights, call_rows, route_ids, group):
    """Write a router selecting `route_ids` [8 R, 4] (logits 12, 10, 8, 6; every other expert -12) for
    `call_rows`; the first rank of `group` solves it and broadcasts it, so the replicated router is identical on
    every rank."""
    ids = torch.as_tensor(route_ids, dtype=torch.int64, device=call_rows.device)
    x = call_rows.float()
    holder = [None]
    if dist.get_rank(group) == 0:
        target = torch.full((x.shape[0], EXPERTS), -12.0, device=x.device)
        target.scatter_(1, ids, torch.tensor(TARGET_LOGITS, device=x.device).expand(x.shape[0], TOP))
        holder[0] = (torch.linalg.solve(x.double() @ x.double().T, target.double()).T @ x.double()).float().cpu()
    dist.broadcast_object_list(holder, src=dist.get_global_rank(group, 0), group=group)
    weights.router_weight.copy_(holder[0])
    raw = torch.sigmoid(x @ weights.router_weight.T)
    chosen = torch.argsort(raw + weights.router_correction_bias, dim=-1, descending=True, stable=True)[:, :TOP]
    if not torch.equal(chosen.sort(-1).values, ids.sort(-1).values):
        raise AssertionError("the solved router does not select the intended routes")


def synthetic_routes(requests_total, generator, active=24):
    """Route ids [8 R, 4]: each request spreads its 32 routes over its own `active` experts."""
    rows = []
    for _ in range(requests_total):
        experts = torch.randperm(EXPERTS, generator=generator)[:active]
        ids = experts[torch.arange(8 * TOP) % active].view(8, TOP)
        rows.append(ids[torch.randperm(8, generator=generator)])
    return torch.cat(rows)
