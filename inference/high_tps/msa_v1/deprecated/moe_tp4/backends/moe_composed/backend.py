"""FlashInfer routed experts and in-repo model-specific CUDA operators."""

import torch

from inference.high_tps.msa_v1.deprecated.moe_tp4.weights import _pack_scales
from inference.high_tps.msa_v1.deprecated.moe_tp4.backends.moe_composed.finalize_sm100 import (
    get_finalize_kernel,
)
from inference.high_tps.msa_v1.deprecated.moe_tp4.backends.moe_composed.operators import (
    get_operators,
)
from inference.high_tps.msa_v1.deprecated.moe_tp4.backends.moe_composed.routed import (
    prepare_routed_weights,
    run_routed,
)
from inference.high_tps.msa_v1.deprecated.moe_tp4.backends.moe_composed.router_sm100 import (
    get_router_kernel,
)


class ComposedBackend:
    @torch.no_grad()
    def __init__(self, weights, config):
        self.config = config
        self.weights = weights
        self.ops = get_operators(weights.router_weight.device.index)
        self.routed_weights = prepare_routed_weights(weights)
        self.shared_fc1_sf = _pack_scales(weights.shared_fc1_weight_sf)
        self.shared_fc2_sf = _pack_scales(weights.shared_fc2_weight_sf)

    @torch.no_grad()
    def refresh(self):
        prepared = prepare_routed_weights(self.weights)
        for name in prepared.__dataclass_fields__:
            target = getattr(self.routed_weights, name)
            source = getattr(prepared, name)
            if target.data_ptr() != source.data_ptr():
                target.copy_(source)
        self.shared_fc1_sf.copy_(_pack_scales(self.weights.shared_fc1_weight_sf))
        self.shared_fc2_sf.copy_(_pack_scales(self.weights.shared_fc2_weight_sf))

    def prepare(self, plan):
        plan.output = torch.empty_like(plan.hidden)
        plan.reduced = torch.empty_like(plan.hidden)
        plan.local = torch.empty_like(plan.hidden)
        plan.logits = torch.empty(
            (plan.hidden.shape[0], 128), dtype=torch.float32, device=plan.hidden.device
        )
        plan.gate_up = torch.empty(
            (plan.hidden.shape[0], 1536),
            dtype=torch.bfloat16,
            device=plan.hidden.device,
        )
        plan.middle = torch.empty(
            (plan.hidden.shape[0], 768), dtype=torch.bfloat16, device=plan.hidden.device
        )
        plan.shared = torch.empty_like(plan.hidden)
        plan.branch_stream = torch.cuda.Stream(device=plan.hidden.device)
        plan.fork = torch.cuda.Event()
        plan.join = torch.cuda.Event()
        plan.router_kernel = get_router_kernel(
            plan.hidden,
            self.weights.router_weight,
            plan.logits,
            threads=256,
            enable_pdl=self.config.enable_pdl,
        )
        sample_routed = torch.empty(
            (plan.hidden.shape[0] * 4, 6144),
            dtype=torch.bfloat16,
            device=plan.hidden.device,
        )
        sample_mapping = torch.empty(
            (plan.hidden.shape[0] * 4,),
            dtype=torch.int32,
            device=plan.hidden.device,
        )
        sample_weights = torch.empty(
            (plan.hidden.shape[0], 4),
            dtype=torch.bfloat16,
            device=plan.hidden.device,
        )
        plan.finalize_kernel = get_finalize_kernel(
            sample_routed,
            sample_mapping,
            sample_weights,
            plan.shared,
            plan.local,
            enable_pdl=self.config.enable_pdl,
        )

    def _shared(self, plan):
        from flashinfer import mxfp8_quantize
        from flashinfer.gemm import mm_mxfp8

        activation, scales = mxfp8_quantize(
            plan.hidden,
            is_sf_swizzled_layout=True,
            enable_pdl=self.config.enable_pdl,
        )
        mm_mxfp8(
            activation,
            self.weights.shared_fc1_weight.T,
            scales,
            self.shared_fc1_sf,
            out=plan.gate_up,
            backend="cute-dsl",
        )
        self.ops.shared_activation(plan.gate_up, plan.middle)
        activation, scales = mxfp8_quantize(
            plan.middle,
            is_sf_swizzled_layout=True,
            enable_pdl=self.config.enable_pdl,
        )
        mm_mxfp8(
            activation,
            self.weights.shared_fc2_weight.T,
            scales,
            self.shared_fc2_sf,
            out=plan.shared,
            backend="cute-dsl",
        )

    def run(self, plan):
        current = torch.cuda.current_stream(plan.hidden.device)
        plan.fork.record(current)
        plan.router_kernel(plan.hidden, self.weights.router_weight, plan.logits)
        routed, route_weights, mapping = run_routed(
            plan.hidden,
            plan.logits,
            self.weights.router_correction_bias,
            self.routed_weights,
            self.config.routed_scaling_factor,
            self.config.enable_pdl,
        )
        with torch.cuda.stream(plan.branch_stream):
            plan.branch_stream.wait_event(plan.fork)
            self._shared(plan)
            plan.join.record(plan.branch_stream)
        current.wait_event(plan.join)
        plan.finalize_kernel(routed, mapping, route_weights, plan.shared, plan.local)
        plan.tp_context._all_reduce(plan.local, plan.reduced, self.config.enable_pdl)
        self.ops.add_residual(plan.reduced, plan.residual, plan.output)
        return plan.output
