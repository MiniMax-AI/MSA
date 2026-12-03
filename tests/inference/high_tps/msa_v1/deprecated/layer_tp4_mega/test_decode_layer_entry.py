"""The decode layer's deprecated whole-kernel structure against the original low-level ABI (four GPUs)."""

import argparse
import json
import os

import torch
import torch.distributed as dist

from inference.high_tps.msa_v1 import DecodeLayerWeights, create_decode_layer_runner
from inference.high_tps.msa_v1.attention import AttentionWeights
from inference.high_tps.msa_v1.attention.plan import AttentionBuffers, AttentionCache
from inference.high_tps.msa_v1.common.communication import (
    create_tp_allreduce_workspace,
    destroy_tp_allreduce_workspace,
)
from inference.high_tps.msa_v1.deprecated.common.jit import get_m3_decode_variant
from inference.high_tps.msa_v1.deprecated.layer_tp4_mega import prepack_router_weight_gamma
from inference.high_tps.msa_v1.deprecated.moe_tp4 import create_moe_tp_context
from tests.inference.high_tps.msa_v1.common.execution import moe_weights
from tests.inference.high_tps.msa_v1.common.m3_decode_fixture import (
    configure_router,
    graph_summary,
    indexer_variant_configuration,
    launch,
    launch_mega_atten,
    make_model_weights,
    make_slot,
    synchronize_checked,
)


def _report_final_difference(actual, expected, *, rank, experts, execution):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError("whole-layer output shape or dtype mismatch")
    reference = expected.float()
    candidate = actual.float()
    if not torch.isfinite(reference).all() or not torch.isfinite(candidate).all():
        raise AssertionError("whole-layer output contains non-finite values")
    difference = (candidate - reference).abs()
    tolerance = 0.008 + 0.008 * reference.abs()
    print(json.dumps({
        "type": "final_difference_report_only",
        "rank": rank,
        "experts": experts,
        "execution": execution,
        "max_abs": difference.max().item(),
        "violations": (difference > tolerance).sum().item(),
    }), flush=True)


def _attention_inputs(slot):
    weights = AttentionWeights(
        projection=slot.weights.attention_projection,
        projection_sf=slot.weights.attention_projection_sf,
        output_projection=slot.weights.output_projection,
        output_projection_sf=slot.weights.output_projection_sf,
        input_norm=slot.input_norm_weight,
        q_norm=slot.q_norm_weight,
        k_norm=slot.k_norm_weight,
        qi_norm=slot.qi_norm_weight,
        ki_norm=slot.ki_norm_weight,
        post_attention_norm=slot.post_attention_rms_weight,
    )
    cache = AttentionCache(
        k=slot.k,
        v=slot.v,
        ki=slot.indexer_k,
        k_scale=slot.k_scale,
        v_scale=slot.v_scale,
        ki_scale=slot.indexer_k_scale,
        kv_indices=slot.kv_indices,
        indexer_page_table=slot.indexer_page_table,
    )
    buffers = AttentionBuffers(
        q=slot.q,
        qi=slot.indexer_q,
        projection_data=slot.projection_workspace.data,
        projection_scale=slot.projection_workspace.scale,
        projection_grid_epoch=slot.projection_workspace.grid_epoch,
        projection_special_partial=slot.projection_workspace.special_partial,
        projection_special_epochs=slot.projection_workspace.special_epochs,
        kv_block_indexes=slot.kv_block_indexes,
        output=slot.output,
        output_scale=slot.output_sf,
        attention_residual=slot.split_attention_residual,
        post_attention_norm=slot.post_attention_norm,
    )
    return weights, cache, buffers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kv-len", type=int, default=8192)
    parser.add_argument("--active-experts", type=int, nargs="+", default=[20])
    parser.add_argument("--q", type=int, default=8)
    parser.add_argument(
        "--route-pattern", choices=("balanced", "skewed", "permuted", "random"),
        default="balanced",
    )
    args = parser.parse_args()
    if not 1 <= args.q <= 8:
        raise ValueError("Q must be in [1, 8]")
    rank = int(os.environ["RANK"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("gloo")
    if dist.get_world_size() != 4:
        raise RuntimeError("whole-layer test requires single-node TP4")

    reference_workspace = None
    tp_context = None
    graph = None
    try:
        from inference.high_tps.msa_v1.deprecated.common.backend import _get_cpp

        _get_cpp()
        dist.barrier()
        group_id = f"whole-layer-{os.environ['MASTER_PORT']}"
        reference_workspace = create_tp_allreduce_workspace(
            rank, 4, group_id + "-reference", 0, device.index
        )
        tp_context = create_moe_tp_context(
            group_id=group_id + "-migrated", backend="mega"
        )
        items, wave_balanced = indexer_variant_configuration(args.kv_len)
        get_m3_decode_variant(
            indexer_topk_items_per_thread=items,
            wave_balanced_indexer_pages=wave_balanced,
        )
        for case_index, active_experts in enumerate(args.active_experts):
            if not 4 <= active_experts <= min(32, 4 * args.q):
                raise ValueError("active_experts must be in [4, min(32, 4*Q)]")
            seed = 20261013 + case_index * 7919
            model_weights = make_model_weights(
                device, seed + rank * 100003, zero_math=False
            )
            reference = make_slot(device, rank, args.kv_len, seed, model_weights)
            candidate = make_slot(device, rank, args.kv_len, seed, model_weights)
            for slot in (reference, candidate):
                slot.post_attention_rms_weight.fill_(0.125)
                slot.slot_mapping[:8 - args.q] = -1

            dist.barrier()
            launch_mega_atten(reference, reference_workspace, materialize_topk=True)
            dist.barrier()
            synchronize_checked(device, "whole-layer-router-input")
            dist.barrier()
            router_source = reference.split_attention_residual
            if torch.count_nonzero(reference.post_attention_norm).item() == 0:
                raise AssertionError("post-attention input to MoE is all zero")
            for slot in (reference, candidate):
                configure_router(
                    slot, router_source, active_experts,
                    route_pattern=args.route_pattern, q_len=args.q,
                )
            reference.router_weight.copy_(
                prepack_router_weight_gamma(
                    reference.router_weight, reference.post_attention_rms_weight
                )
            )

            attention_weights, cache, buffers = _attention_inputs(candidate)
            runner = create_decode_layer_runner(
                structure="whole-kernel",
                weights=DecodeLayerWeights(
                    attention=attention_weights,
                    moe=moe_weights(candidate),
                ),
                tp_context=tp_context,
            )
            plan = runner.prepare(
                q_len=args.q,
                layer_input=candidate.layer_input,
                positions=candidate.positions,
                slot_mapping=candidate.slot_mapping,
                cos_sin_cache=candidate.cos_sin_cache,
                cache=cache,
                buffers=buffers,
                plan_info=candidate.plan,
                output=tp_context.mega_workspace.next_hidden,
            )
            dist.barrier()
            launch(reference, reference_workspace, materialize_topk=True)
            dist.barrier()
            synchronize_checked(device, "whole-layer-reference")
            dist.barrier()
            if not torch.equal(
                reference.router_indices, reference.expected_router_indices
            ):
                raise AssertionError("whole-layer Router did not select the target experts")
            expected = reference_workspace.next_hidden[-args.q:].clone()
            actual = plan.run()
            dist.barrier()
            synchronize_checked(device, "whole-layer-migration")
            dist.barrier()
            actual_router_indices = plan.scratch["router_topk_indices"]
            if not torch.equal(
                actual_router_indices, candidate.expected_router_indices
            ):
                raise AssertionError("migrated Router did not select the target experts")
            if plan.scratch["routed_route_count"].item() != 4 * args.q:
                raise AssertionError("whole-layer route count includes padded rows")
            route_tokens = plan.scratch["routed_route_token_ids"][:4 * args.q]
            if not torch.all(route_tokens >= 8 - args.q):
                raise AssertionError("whole-layer route schedule includes padded rows")
            route_topk = plan.scratch["routed_route_topk_ids"][:4 * args.q]
            route_experts = plan.scratch["routed_route_expert_ids"][:4 * args.q]
            actual_routes = (
                route_tokens * 4 * 128 + route_topk * 128 + route_experts
            )
            valid_tokens = torch.arange(8 - args.q, 8, device=device)
            expected_routes = (
                valid_tokens[:, None] * 4 * 128
                + torch.arange(4, device=device)[None, :] * 128
                + actual_router_indices[-args.q:]
            ).reshape(-1)
            if not torch.equal(torch.sort(actual_routes).values,
                               torch.sort(expected_routes).values):
                raise AssertionError("whole-layer route schedule does not match Router TopK")
            _report_final_difference(
                actual, expected, rank=rank, experts=active_experts,
                execution="direct",
            )
            assert torch.equal(candidate.k, reference.k)
            assert torch.equal(candidate.v, reference.v)
            assert torch.equal(candidate.indexer_k, reference.indexer_k)

            graph = torch.cuda.CUDAGraph(keep_graph=True)
            dist.barrier()
            plan.run()
            dist.barrier()
            synchronize_checked(device, "whole-layer-graph-warmup")
            dist.barrier()
            with torch.cuda.graph(graph):
                for _ in range(5):
                    graph_output = plan.run()
            assert graph_summary(graph)["kernel_count"] == 5
            dist.barrier()
            graph.replay()
            dist.barrier()
            synchronize_checked(device, "whole-layer-graph")
            _report_final_difference(
                graph_output, expected, rank=rank, experts=active_experts,
                execution="graph",
            )
            graph.reset()
            graph = None
            if rank == 0:
                print(
                    f"PASS whole-layer migration Q{args.q} E{active_experts} "
                    f"route={args.route_pattern}", flush=True,
                )
    finally:
        if graph is not None:
            graph.reset()
        if tp_context is not None:
            tp_context.close()
        if reference_workspace is not None:
            destroy_tp_allreduce_workspace(reference_workspace)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
