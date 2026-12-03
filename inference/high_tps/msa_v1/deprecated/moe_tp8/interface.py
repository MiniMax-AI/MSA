"""Fixed q=8 MoE TP8 runner for the TP8 attention layout on one eight-GPU NVLink node."""

import math

import torch

from inference.high_tps.msa_v1.deprecated.moe_tp8.plan import MoeTp8Plan
from inference.high_tps.msa_v1.mega_moe.weights import MoeTp8Weights


class MoeTp8Runner:
    """Own immutable rank-local weights, shared by fixed-query plans."""

    @torch.no_grad()
    def __init__(self, *, weights, tp_context, routed_scaling_factor):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("runner creation is not allowed during capture")
        if not isinstance(weights, MoeTp8Weights):
            raise TypeError("weights must be MoeTp8Weights")
        if not math.isfinite(routed_scaling_factor) or routed_scaling_factor <= 0:
            raise ValueError("routed_scaling_factor must be finite and positive")
        self.device = weights.validate()
        if tp_context.closed or self.device != tp_context.device:
            raise ValueError("weights require an open TP context on the same device")
        if self.device.index != torch.cuda.current_device():
            raise ValueError("select the weights' CUDA device before preparation")
        if torch.cuda.get_device_capability(self.device) not in ((10, 0), (10, 3)):
            raise ValueError("the TP8 MoE requires SM100 or SM103")
        self.weights = weights
        self.tp_context = tp_context
        self.routed_scaling_factor = float(routed_scaling_factor)
        # The kernel applies one effective FC2 scale per expert.
        self.fc2_alpha = weights.routed_fc2_alpha * self.routed_scaling_factor

    def _check_prepare(self, q_len):
        if q_len != 8:
            raise ValueError("the TP8 MoE supports only q_len=8")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("plan preparation is not allowed during capture")
        if self.tp_context.closed:
            raise RuntimeError("the TP context is closed")
        if self.device.index != torch.cuda.current_device():
            raise ValueError("select the weights' CUDA device before preparation")

    def prepare(self, *, q_len, hidden, residual):
        """Collectively bind BF16 [8, 6144] views without copying data."""
        self._check_prepare(q_len)
        for tensor in (hidden, residual):
            if (
                tensor.shape != (8, 6144)
                or tensor.dtype != torch.bfloat16
                or tensor.device != self.device
                or not tensor.is_contiguous()
                or tensor.requires_grad
                or tensor.data_ptr() % 16
            ):
                raise ValueError(
                    "inputs must be aligned contiguous BF16 [8, 6144] on the weights' CUDA "
                    "device, without gradients"
                )
        return MoeTp8Plan(self, hidden, residual)


def create_moe_tp8_runner(*, weights, tp_context, routed_scaling_factor=2.0):
    """Bind rank-local TP8 weights; FC2 alpha excludes routed_scaling_factor."""
    return MoeTp8Runner(
        weights=weights, tp_context=tp_context, routed_scaling_factor=routed_scaling_factor
    )
