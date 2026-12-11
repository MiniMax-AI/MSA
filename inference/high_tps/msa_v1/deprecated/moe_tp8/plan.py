"""Bound input views for one fixed q=8 TP8 invocation."""

import torch


class MoeTp8Plan:
    """Sequential execution plan with stable input and output addresses.

    Warm up collectively before graph capture. Retain this plan, its runner,
    and its TP context until all graphs using it are destroyed. Output is
    overwritten by the next invocation; plans of one context share output.
    """

    def __init__(self, runner, hidden, residual):
        from inference.high_tps.msa_v1.deprecated.moe_tp8._native import NativePlan

        self.runner = runner
        self.hidden = hidden
        self.residual = residual
        self.tp_context = runner.tp_context
        self.output = self.tp_context.output
        workspace = self.tp_context._native_workspace()
        self._native = NativePlan(
            workspace, runner.weights, runner.fc2_alpha, hidden, residual, self.output
        )

    @torch.no_grad()
    def run(self):
        """Enqueue the complete MoE boundary on the current stream."""
        if self.tp_context.closed:
            raise RuntimeError("the TP context is closed")
        if torch.cuda.current_device() != self.hidden.device.index:
            raise RuntimeError("select the plan's CUDA device before execution")
        self._native.run()
        return self.output
