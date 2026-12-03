"""A plan built at page-table capacity must match plans built at the real kv_len.

CUDA-graph servers capture one graph per batch size, so the host-side variant
(Indexer items-per-thread tier, wave balance, uniform-full-pages shortcut) is
frozen at capture. This test builds ``plan_info`` once at ``kv_len = C - 1``
(``C = kv_indices.size(1) * 128``) and overwrites ``plan_info.kv_segment_lens``
in place with the real kv_len. It compares the whole-layer megakernel against

* ``exact``: a plan at the real kv_len with the same page-table width, and
* ``eager``: a plan at the real kv_len with ``ceil(kv_len / 128)`` pages,

and replays one captured CUDA graph per capacity with changing kv_len. Page
table entries past the real length point at a poison page whose keys would win
the Indexer TopK if they were ever read.

Only a different TopK page set, a cache byte, Q/QI, or Router TopK counts as a
mismatch; a reordered but identical TopK set is reported as ``topk_order``.

Each configuration is launched three times and the third (warm) result is
compared: the first launch after a different configuration can differ from warm
launches in the last bits of the Router weights / next_hidden (timing-dependent
reduction order upstream of the Router), independent of the plan. Those cold
differences are reported separately.

The graph holds two launches ("layers") that share one TP4 workspace, like a
model graph. A graph with a single launch per workspace must not be replayed
twice in a row: the kernel tags its cross-CTA handshakes with %gridid, which is
identical on every replay of the same graph node.

    torchrun --standalone --nproc-per-node=4 \\
        -m tests.inference.high_tps.msa_v1.deprecated.layer_tp4_mega.test_capacity_plan
"""

import argparse
import json
import os

import torch
import torch.distributed as dist

from inference.high_tps.msa_v1.attention import create_attention_plan
from inference.high_tps.msa_v1.common.communication import (
    create_tp_allreduce_workspace,
    destroy_tp_allreduce_workspace,
)
from inference.high_tps.msa_v1.deprecated.common.jit import get_m3_decode_variant
from tests.inference.high_tps.msa_v1.common.m3_decode_fixture import (
    PAGE_SIZE,
    TOKENS,
    configure_router,
    indexer_variant_configuration,
    launch,
    make_model_weights,
    make_slot,
    synchronize_checked,
)

# Capacities (tokens): tier 0, 8, 16, 16+wave-balanced, 32+wave-balanced, 32.
DEFAULT_CAPACITIES = (131072, 196608, 393216, 2256 * 128, 7456 * 128, 1048576)
CACHE_FIELDS = ("k", "v", "k_scale", "v_scale", "indexer_k", "indexer_k_scale")
OUTPUT_FIELDS = ("q", "indexer_q", "kv_block_indexes", "output", "output_sf",
                 "router_indices", "router_weights")


def _bytes(tensor):
    return tensor.view(torch.uint8)


def kv_lens_for(capacity):
    return sorted({8, 100, 2048 + 5, 16 * PAGE_SIZE + 1, capacity // 2 + 17, capacity - 1})


def make_base_cache(device, pages, seed):
    """Random NVFP4 pages plus one trailing poison page."""
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    total = pages + 1
    cache = {}
    for name in ("k", "v", "indexer_k"):
        data = torch.empty((total, 1, PAGE_SIZE, 64), dtype=torch.uint8, device=device)
        data.random_(0, 256, generator=generator)
        data[-1].fill_(0x77)  # +6.0 in both nibbles
        cache[name] = data
    for name in ("k_scale", "v_scale", "indexer_k_scale"):
        values = torch.rand((total, 1, PAGE_SIZE, 8), device=device, generator=generator)
        scale = (values * 1.75 + 0.25).to(torch.float8_e4m3fn)
        scale[-1].fill_(64.0)  # 6 * 64 stays finite in E4M3
        cache[name] = scale
    return cache


def page_table(kv_len, width, poison, device):
    used = (kv_len + PAGE_SIZE - 1) // PAGE_SIZE
    table = torch.full((width,), poison, dtype=torch.int32, device=device)
    table[:used] = torch.arange(used, dtype=torch.int32, device=device)
    return table


def build_slot(device, rank, seed, weights, base_cache, kv_len, width, plan_kv_len):
    slot = make_slot(device, rank, kv_len, seed, weights)
    poison = base_cache["k"].shape[0] - 1
    for name, tensor in base_cache.items():
        setattr(slot, name, tensor.clone())
    table = page_table(kv_len, width, poison, device)
    slot.kv_indices = table.view(1, width).clone()
    slot.indexer_page_table = table.clone()
    if plan_kv_len != kv_len:
        slot.plan = create_attention_plan(
            torch.tensor([TOKENS], dtype=torch.int32),
            torch.tensor([plan_kv_len], dtype=torch.int32),
            topk=16, device=device,
        )
        slot.plan.kv_segment_lens.fill_(kv_len)
    slot.post_attention_rms_weight.fill_(0.125)
    for name in OUTPUT_FIELDS:
        _bytes(getattr(slot, name)).zero_()
    configure_router(slot, slot.layer_input, 20)
    return slot


def snapshot(slot, workspace):
    result = {name: _bytes(getattr(slot, name)).clone() for name in OUTPUT_FIELDS}
    result["next_hidden"] = workspace.next_hidden.clone()
    for name in CACHE_FIELDS:
        result[name] = _bytes(getattr(slot, name)).clone()
    return result


# Fields produced before the TP4 all-reduce feeding the Router. The plan (host
# variant, kv_segment_lens) only influences these, so they must be bit-exact.
EXACT_FIELDS = ("q", "indexer_q", "kv_block_indexes", "output", "output_sf",
                "router_indices", *CACHE_FIELDS)


def differences(actual, expected):
    return [name for name in expected if not torch.equal(actual[name], expected[name])]


def exact_differences(actual, expected):
    """Bit differences in pre-Router fields.

    Different Indexer tiers may emit the same TopK page set in a different order;
    attention then accumulates pages in a different order and ``output`` /
    ``output_sf`` (and everything after) differ in the last bits. That case is
    reported as ``topk_order`` plus ``output~`` instead of a mismatch.
    """
    names = [name for name in differences(actual, expected) if name in EXACT_FIELDS]
    if "kv_block_indexes" in names:
        a = actual["kv_block_indexes"].view(torch.int32).view(8, 16)
        b = expected["kv_block_indexes"].view(torch.int32).view(8, 16)
        if torch.equal(a.sort(dim=1).values, b.sort(dim=1).values):
            names = [n for n in names if n not in ("kv_block_indexes", "output", "output_sf")]
            names.append("topk_order")
            if not torch.equal(actual["output"], expected["output"]):
                names.append("output~")
    return names


def is_mismatch(names):
    return any(name.split(":")[-1] not in ("topk_order", "output~") for name in names)


def moe_max_diff(actual, expected):
    return {
        "router_weights": float((actual["router_weights"].view(torch.float32)
                                 - expected["router_weights"].view(torch.float32)).abs().max()),
        "next_hidden": float((actual["next_hidden"].view(torch.bfloat16).float()
                              - expected["next_hidden"].view(torch.bfloat16).float())
                             .abs().max()),
    }


def run_eager(slot, workspace, device, label, repeats=3):
    """Launch `repeats` times; return (warm result, cold diff, warm diff)."""
    results = []
    for _ in range(repeats):
        dist.barrier()
        launch(slot, workspace, materialize_topk=True)
        synchronize_checked(device, label)
        dist.barrier()
        results.append(snapshot(slot, workspace))
    if repeats == 1:
        return results[0], [], []
    return (results[-1], differences(results[0], results[-1]),
            differences(results[-2], results[-1]))


def all_ranks(items):
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, sorted(set(items)))
    return sorted({item for rank_items in gathered for item in rank_items})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capacity", type=int, nargs="+", default=list(DEFAULT_CAPACITIES))
    parser.add_argument("--seed", type=int, default=20261020)
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("gloo")
    if dist.get_world_size() != 4:
        raise RuntimeError("capacity plan test requires single-node TP4")

    variants = set()
    for capacity in args.capacity:
        variants.add(indexer_variant_configuration(capacity - 1))
        for kv_len in kv_lens_for(capacity):
            variants.add(indexer_variant_configuration(kv_len))
    for items, wave_balanced in sorted(variants):
        get_m3_decode_variant(
            indexer_topk_items_per_thread=items, wave_balanced_indexer_pages=wave_balanced
        )
    dist.barrier()

    workspace = create_tp_allreduce_workspace(
        rank, 4, f"capacity-plan-{os.environ['MASTER_PORT']}", 0, device.index
    )
    failures = []
    try:
        weights = make_model_weights(device, args.seed + rank * 100003, zero_math=False)
        for capacity in args.capacity:
            width = capacity // PAGE_SIZE
            base_cache = make_base_cache(device, width, args.seed + 17 * rank + capacity)
            capacity_variant = indexer_variant_configuration(capacity - 1)
            expected_by_len = {}
            for kv_len in kv_lens_for(capacity):
                eager_width = (kv_len + PAGE_SIZE - 1) // PAGE_SIZE
                common = (device, rank, args.seed, weights, base_cache, kv_len)
                results = {}
                cold, warm = {}, {}
                for name, slot_width, plan_len in (
                    ("capacity", width, capacity - 1),
                    ("exact", width, kv_len),
                    ("eager", eager_width, kv_len),
                ):
                    slot = build_slot(*common, slot_width, plan_len)
                    results[name], cold[name], warm[name] = run_eager(
                        slot, workspace, device, f"{capacity}-{kv_len}-{name}")
                    del slot
                expected_by_len[kv_len] = results["eager"]
                record = {
                    "rank": rank, "capacity": capacity, "kv_len": kv_len,
                    "capacity_variant": capacity_variant,
                    "exact_variant": indexer_variant_configuration(kv_len),
                    "capacity_vs_exact": exact_differences(results["capacity"], results["exact"]),
                    "capacity_vs_eager": exact_differences(results["capacity"], results["eager"]),
                    "exact_vs_eager": exact_differences(results["exact"], results["eager"]),
                    "moe_capacity_vs_eager": moe_max_diff(results["capacity"], results["eager"]),
                    "moe_exact_vs_eager": moe_max_diff(results["exact"], results["eager"]),
                    "cold_vs_warm": {k: v for k, v in cold.items() if v},
                    "warm_nondeterministic": {k: v for k, v in warm.items() if v},
                }
                if any(is_mismatch(record[key]) for key in ("capacity_vs_exact",
                                                            "capacity_vs_eager",
                                                            "exact_vs_eager")):
                    failures.append(record)
                print(json.dumps(record), flush=True)

            # One graph (two layers sharing the workspace) captured at capacity,
            # replayed with changing kv_len written in place.
            first = kv_lens_for(capacity)[-1]
            layers = [build_slot(device, rank, args.seed, weights, base_cache, first,
                                 width, capacity - 1) for _ in range(2)]
            layers[1].plan = layers[0].plan  # one plan_info per graph, like SGLang
            for layer in layers:
                run_eager(layer, workspace, device, f"{capacity}-graph-warmup", repeats=1)
            graph = torch.cuda.CUDAGraph()
            dist.barrier()
            with torch.cuda.graph(graph):
                for layer in layers:
                    launch(layer, workspace, materialize_topk=True)
            synchronize_checked(device, f"{capacity}-graph-capture")
            dist.barrier()
            for kv_len in reversed(kv_lens_for(capacity)):
                fresh = build_slot(device, rank, args.seed, weights, base_cache, kv_len,
                                   width, capacity - 1)
                for layer in layers:
                    for name in (*CACHE_FIELDS, *OUTPUT_FIELDS, "kv_indices",
                                 "indexer_page_table", "slot_mapping", "positions",
                                 "layer_input", "router_weight", "router_bias"):
                        getattr(layer, name).copy_(getattr(fresh, name))
                layers[0].plan.kv_segment_lens.fill_(kv_len)
                del fresh
                for replay in range(3):
                    dist.barrier()
                    graph.replay()
                    synchronize_checked(device, f"{capacity}-{kv_len}-graph{replay}")
                    dist.barrier()
                    expected = expected_by_len[kv_len]
                    second = snapshot(layers[1], workspace)
                    diff = exact_differences(second, expected)
                    diff += [f"layer0:{name}" for name in
                             exact_differences(snapshot(layers[0], workspace), expected)]
                    record = {"rank": rank, "capacity": capacity, "kv_len": kv_len,
                              "replay": replay, "graph_vs_eager": diff,
                              "moe_graph_vs_eager": moe_max_diff(second, expected)}
                    if is_mismatch(diff):
                        failures.append(record)
                    print(json.dumps(record), flush=True)
            graph.reset()
            del graph, layers, base_cache
            torch.cuda.empty_cache()
        failed = all_ranks(json.dumps(item, sort_keys=True) for item in failures)
        if rank == 0:
            if failed:
                print(f"FAIL {len(failed)} capacity-plan mismatches", flush=True)
            else:
                print("PASS capacity plan matches exact and eager plans", flush=True)
        if failed:
            raise SystemExit(1)
    finally:
        destroy_tp_allreduce_workspace(workspace)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
