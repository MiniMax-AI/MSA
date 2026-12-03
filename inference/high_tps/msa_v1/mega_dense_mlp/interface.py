"""Mega dense MLP: context, runner and plan of a dense-layer MLP TP8 behind attention DP2 x TP4."""

import torch
import torch.distributed as dist

from inference.high_tps.msa_v1.common import moe_runtime
from inference.high_tps.msa_v1.mega_dense_mlp._build import FAMILY
from inference.high_tps.msa_v1.mega_dense_mlp.dispatch import MAX_GROUP_REQUESTS, fits, select_kernel
from inference.high_tps.msa_v1.mega_dense_mlp.weights import HIDDEN, DenseMlpTp8Weights


class DenseMlpDp2Tp8Context(moe_runtime.Dp2Tp8Context):
    """Collectively created resources of sequential mega dense MLP plans (one IPC workspace per kernel, one
    shared output of 8 * MAX_GROUP_REQUESTS rows). Calls on a context run serialized: every rank issues the same
    calls in the same order on one stream. Call close on every rank after all uses and graphs have finished."""

    family = FAMILY
    max_group_requests = MAX_GROUP_REQUESTS


def create_dense_mlp_dp2tp8_context(*, group=None, group_id):
    """Create the mega dense MLP resources collectively on each rank's current CUDA device."""
    return DenseMlpDp2Tp8Context(group=group, group_id=group_id)


class DenseMlpDp2Tp8Runner:
    """Own one dense layer's immutable rank-local TP8 weights, shared by the plans of every request layout."""

    family = FAMILY

    @torch.no_grad()
    def __init__(self, *, weights, tp_context):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("runner creation is not allowed during capture")
        if not isinstance(weights, DenseMlpTp8Weights):
            raise TypeError("weights must be DenseMlpTp8Weights")
        if not isinstance(tp_context, DenseMlpDp2Tp8Context):
            raise TypeError("tp_context must be a DenseMlpDp2Tp8Context")
        self.device = weights.validate()
        if tp_context.closed or self.device != tp_context.device:
            raise ValueError("weights require an open TP context on the same device")
        if self.device.index != torch.cuda.current_device():
            raise ValueError("select the weights' CUDA device before construction")
        if torch.cuda.get_device_capability(self.device) not in ((10, 0), (10, 3)):
            raise ValueError("the mega dense MLP requires SM100 or SM103")
        self.weights = weights
        self.tp_context = tp_context

    def select_kernel(self, requests):
        return select_kernel(*requests)

    def prepare(self, *, q_len, requests, hidden, residual, kernel=None):
        """Collectively bind this rank's BF16 [8 n_g, 6144] rows (hidden = post-attention norm, residual = the
        attention residual) of a call of `requests` = (n_0, n_1); the four ranks of a group pass bitwise identical
        rows. Every rank must prepare the same layouts in the same order."""
        title = FAMILY.title
        if q_len != 8:
            raise ValueError(f"the {title} supports only q_len=8")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("plan preparation is not allowed during capture")
        context = self.tp_context
        if context.closed:
            raise RuntimeError(f"the {title} context is closed")
        if not isinstance(requests, tuple) or len(requests) != 2:
            raise ValueError("requests must be a tuple (n_0, n_1)")
        chosen = select_kernel(*requests)
        if kernel is None:
            kernel = chosen
        elif not fits(kernel, *requests):
            raise ValueError(f"kernel {kernel!r} cannot serve the layout {requests}")
        layouts = [None] * 8
        dist.all_gather_object(layouts, (requests, kernel), group=context.group)
        if len(set(layouts)) != 1:
            raise ValueError("all eight ranks must prepare the same layout and kernel")
        rows = 8 * requests[context.data_parallel_group]
        error = None
        for tensor in (hidden, residual):
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.shape != (rows, HIDDEN)
                or tensor.dtype != torch.bfloat16
                or tensor.device != self.device
                or not tensor.is_contiguous()
                or tensor.requires_grad
                or tensor.data_ptr() % 16
            ):
                error = (
                    f"hidden and residual must be aligned contiguous BF16 [{rows}, {HIDDEN}] on the weights' "
                    "CUDA device, without gradients"
                )
        moe_runtime.raise_on_every_rank(context.group, error, title)
        return DenseMlpDp2Tp8Plan(self, kernel, requests, hidden, residual)


class DenseMlpDp2Tp8Plan:
    """Sequential plan with stable input and output addresses; `output` is this group's [8 n_g, 6144] rows of the
    context's shared output, overwritten by the next call of any plan of the context."""

    def __init__(self, runner, kernel, requests, hidden, residual):
        self.runner = runner
        self.kernel = kernel
        self.requests = requests
        self.hidden = hidden
        self.residual = residual
        self.tp_context = runner.tp_context
        self.output = self.tp_context.output[: hidden.shape[0]]
        self.workspace = self.tp_context.workspace(kernel)
        w = runner.weights
        self._native, error = None, None
        try:
            layout = () if kernel in FAMILY.implicit_layout else (requests[0], requests[1])
            self._native = self.workspace.module.Plan(
                self.workspace.native,
                *layout,
                hidden,
                residual,
                self.output,
                w.fc1_weight,
                w.fc1_weight_sf,
                w.fc2_weight,
                w.fc2_weight_sf,
            )
        except Exception as exception:  # noqa: BLE001 - raise the failure on every rank
            error = f"{type(exception).__name__}: {exception}"
        moe_runtime.raise_on_every_rank(self.tp_context.group, error, FAMILY.title)

    @torch.no_grad()
    def run(self):
        """Enqueue the call on the current stream; returns this group's output rows."""
        if self.tp_context.closed or self.workspace.closed:
            raise RuntimeError(f"the {FAMILY.title} context is closed")
        if torch.cuda.current_device() != self.tp_context.device.index:
            raise RuntimeError("select the plan's CUDA device before execution")
        self._native.run()
        return self.output


def create_dense_mlp_dp2tp8_runner(*, weights, tp_context):
    """Bind one dense layer's rank-local TP8 weights."""
    return DenseMlpDp2Tp8Runner(weights=weights, tp_context=tp_context)
