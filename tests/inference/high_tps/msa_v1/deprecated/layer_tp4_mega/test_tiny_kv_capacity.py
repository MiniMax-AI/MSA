"""Capacity-sized plans with tiny runtime kv_len (graph warmup / short prompts).

Case A (q=1, kv_len 1..7): the plan is built at ``kv_len = C - 1`` and
``kv_segment_lens`` is overwritten with the real kv_len, so the seven padded
rows see a visible length <= 0. The valid row is compared bit for bit with a
reference whose plan is a legal ``kv_len = 8`` and whose row ``r = kv_len - 1``
carries the same token: row ``r`` then sees exactly ``kv_len`` tokens. All
per-row outputs (Q/QI, KV/KI cache row, TopK, attention output and its MXFP8
scales, Router TopK, next_hidden) of that row must match, and padded rows must
not produce NaN/Inf in next_hidden.

Case B (q=8, kv_len 8..15): capacity plan vs. an eager plan at the real kv_len.

    torchrun --standalone --nproc-per-node=4 \\
        -m tests.inference.high_tps.msa_v1.deprecated.layer_tp4_mega.test_tiny_kv_capacity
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
from tests.inference.high_tps.msa_v1.deprecated.layer_tp4_mega.test_capacity_plan import (
    CACHE_FIELDS,
    OUTPUT_FIELDS,
    exact_differences,
    is_mismatch,
    make_base_cache,
    moe_max_diff,
    snapshot,
)

DEFAULT_CAPACITIES = (131072, 196608, 393216, 1048576)


def _bytes(tensor):
    return tensor.view(torch.uint8)


def _plan(kv_len, device):
    return create_attention_plan(
        torch.tensor([TOKENS], dtype=torch.int32),
        torch.tensor([kv_len], dtype=torch.int32),
        topk=16, device=device,
    )


def _slot(device, rank, seed, weights, base_cache, width, router_source=None):
    slot = make_slot(device, rank, TOKENS, seed, weights)
    poison = base_cache["k"].shape[0] - 1
    for name, tensor in base_cache.items():
        setattr(slot, name, tensor.clone())
    table = torch.full((width,), poison, dtype=torch.int32, device=device)
    table[0] = 0
    slot.kv_indices = table.view(1, width).clone()
    slot.indexer_page_table = table.clone()
    slot.post_attention_rms_weight.fill_(0.125)
    for name in OUTPUT_FIELDS:
        _bytes(getattr(slot, name)).zero_()
    if router_source is not None:
        slot.router_weight.copy_(router_source.router_weight)
        slot.router_bias.copy_(router_source.router_bias)
    return slot


def _sf_offsets(row, columns=64):
    """Byte offsets of one row's MXFP8 scales in the 128x4 swizzled layout."""
    return [
        (row // 128) * 128 * columns + (c // 4) * 512 + (row % 32) * 16
        + ((row % 128) // 32) * 4 + (c % 4)
        for c in range(columns)
    ]


def _row_differences(candidate, reference, kv_len):
    """Compare candidate row 7 with reference row r = kv_len - 1.

    Router weights and next_hidden come after the TP4 all-reduce, which is not
    bit-reproducible run to run; their max abs difference is reported instead.
    """
    r = kv_len - 1
    diffs = []
    pairs = {
        "q": (candidate["q"].view(8, -1)[7], reference["q"].view(8, -1)[r]),
        "indexer_q": (candidate["indexer_q"].view(8, -1)[7],
                      reference["indexer_q"].view(8, -1)[r]),
        "kv_block_indexes": (candidate["kv_block_indexes"].view(8, -1)[7],
                             reference["kv_block_indexes"].view(8, -1)[r]),
        "output": (candidate["output"].view(8, -1)[7], reference["output"].view(8, -1)[r]),
        "output_sf": (candidate["output_sf"][_sf_offsets(7)],
                      reference["output_sf"][_sf_offsets(r)]),
        "router_indices": (candidate["router_indices"].view(8, -1)[7],
                           reference["router_indices"].view(8, -1)[r]),
        "router_weights": (candidate["router_weights"].view(8, -1)[7],
                           reference["router_weights"].view(8, -1)[r]),
        "next_hidden": (candidate["next_hidden"].view(8, -1)[7],
                        reference["next_hidden"].view(8, -1)[r]),
    }
    noise = {}
    for name, (a, b) in pairs.items():
        if name in ("router_weights", "next_hidden"):
            dtype = torch.float32 if name == "router_weights" else torch.bfloat16
            noise[name] = float((a.view(dtype).float() - b.view(dtype).float()).abs().max())
        elif not torch.equal(a, b):
            diffs.append(name)
    for name in CACHE_FIELDS:
        row_bytes = 64 if "scale" not in name else 8
        if not torch.equal(candidate[name].view(-1, row_bytes),
                           reference[name].view(-1, row_bytes)):
            diffs.append(name)
    return diffs, noise


def _run(slot, workspace, device, label, q, repeats=3):
    """Return the warm (last) result of `repeats` launches; see test_capacity_plan."""
    for _ in range(repeats):
        dist.barrier()
        launch(slot, workspace, materialize_topk=True, logical_q_len=q)
        synchronize_checked(device, label)
        dist.barrier()
    return snapshot(slot, workspace)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capacity", type=int, nargs="+", default=list(DEFAULT_CAPACITIES))
    parser.add_argument("--seed", type=int, default=20261021)
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("gloo")

    for capacity in args.capacity:
        items, wave = indexer_variant_configuration(capacity - 1)
        for masked in (False, True):
            get_m3_decode_variant(indexer_topk_items_per_thread=items,
                                  wave_balanced_indexer_pages=wave,
                                  mask_padded_moe_routes=masked)
    get_m3_decode_variant()
    dist.barrier()
    workspace = create_tp_allreduce_workspace(
        rank, 4, f"tiny-kv-{os.environ['MASTER_PORT']}", 0, device.index
    )
    failures = 0
    try:
        weights = make_model_weights(device, args.seed + rank * 100003, zero_math=False)
        base_cache = make_base_cache(device, 1, args.seed + rank)
        for capacity in args.capacity:
            width = capacity // PAGE_SIZE
            # Case A: q=1, kv_len 1..7.
            for kv_len in range(1, 8):
                candidate = _slot(device, rank, args.seed, weights, base_cache, width)
                configure_router(candidate, candidate.layer_input, 4, q_len=1)
                reference = _slot(device, rank, args.seed, weights, base_cache, 1,
                                  router_source=candidate)
                r = kv_len - 1
                reference.layer_input[r].copy_(candidate.layer_input[7])
                candidate.plan = _plan(capacity - 1, device)
                candidate.plan.kv_segment_lens.fill_(kv_len)
                reference.plan = _plan(TOKENS, device)
                candidate.slot_mapping.fill_(-1)
                candidate.slot_mapping[7] = kv_len - 1
                candidate.positions.fill_(kv_len - 1)
                reference.slot_mapping.fill_(-1)
                reference.slot_mapping[r] = kv_len - 1
                reference.positions.fill_(kv_len - 1)
                got = _run(candidate, workspace, device, f"{capacity}-q1-{kv_len}-cap", 1)
                hidden = got["next_hidden"].view(torch.bfloat16).float()
                padded_nonfinite = int((~torch.isfinite(hidden.view(8, -1)[:7])).sum())
                valid_finite = bool(torch.isfinite(hidden.view(8, -1)[7]).all())
                ref = _run(reference, workspace, device, f"{capacity}-q1-{kv_len}-ref", 8)
                diff, noise = _row_differences(got, ref, kv_len)
                record = {"rank": rank, "case": "q1", "capacity": capacity, "kv_len": kv_len,
                          "valid_row_vs_reference": diff, "moe_max_diff": noise,
                          "valid_row_finite": valid_finite,
                          "padded_rows_nonfinite_values": padded_nonfinite}
                failures += bool(diff) or not valid_finite
                print(json.dumps(record), flush=True)
            # Case B: q=8, kv_len 8..15.
            for kv_len in range(8, 16):
                results = {}
                for name, slot_width, plan_len in (("capacity", width, capacity - 1),
                                                   ("eager", 1, kv_len)):
                    slot = _slot(device, rank, args.seed, weights, base_cache, slot_width)
                    configure_router(slot, slot.layer_input, 20)
                    slot.slot_mapping.copy_(torch.arange(kv_len - 8, kv_len, device=device))
                    slot.positions.copy_(torch.arange(kv_len - 8, kv_len, device=device))
                    slot.plan = _plan(plan_len, device)
                    slot.plan.kv_segment_lens.fill_(kv_len)
                    results[name] = _run(slot, workspace, device,
                                         f"{capacity}-q8-{kv_len}-{name}", 8)
                diff = exact_differences(results["capacity"], results["eager"])
                failures += is_mismatch(diff)
                print(json.dumps({"rank": rank, "case": "q8", "capacity": capacity,
                                  "kv_len": kv_len, "capacity_vs_eager": diff,
                                  "moe_max_diff": moe_max_diff(results["capacity"],
                                                               results["eager"])}),
                      flush=True)
        totals = [None] * dist.get_world_size()
        dist.all_gather_object(totals, failures)
        if rank == 0:
            print("PASS tiny kv_len capacity plans" if sum(totals) == 0
                  else f"FAIL {sum(totals)} tiny kv_len mismatches", flush=True)
        if sum(totals):
            raise SystemExit(1)
    finally:
        destroy_tp_allreduce_workspace(workspace)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
