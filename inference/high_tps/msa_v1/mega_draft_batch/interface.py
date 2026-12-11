"""Host interface of the multi-request draft backbone: kernel selection, the TP4 context (one IPC arena per kernel
and rank, created collectively on first use) and plans bound to graph-stable step buffers."""

from __future__ import annotations

import socket
from dataclasses import dataclass

import torch
import torch.distributed as dist

from inference.high_tps.msa_v1.common import moe_runtime
from inference.high_tps.msa_v1.mega_draft.backbone import LAYERS, ROWS, TP, DraftBackboneWeights

# Kernels (one extension each, csrc/mega_draft_batch/<kernel>) and the requests per call each serves.
KERNELS = ("b1", "b2_4", "b5_16", "b17_32")
CAPACITY = {"b1": 1, "b2_4": 4, "b5_16": 16, "b17_32": 32}


def select_kernel(requests):
    """The kernel of a call of `requests` draft blocks: 1 b1, 2 to 4 b2_4, 5 to 16 b5_16, 17 to 32 b17_32."""
    if type(requests) is not int or not 1 <= requests <= 32:
        raise ValueError(f"the multi-request draft backbone serves 1 to 32 requests, not {requests}")
    return "b1" if requests == 1 else "b2_4" if requests <= 4 else "b5_16" if requests <= 16 else "b17_32"


def _fits(kernel, requests):
    return 1 <= requests <= CAPACITY[kernel]


FAMILY = moe_runtime.KernelFamily(
    name="mega_draft_batch",
    title="multi-request draft backbone",
    kernels=KERNELS,
    sources=("api/draft_api.cpp", "src/draft_kernel.cu"),
    implicit_layout=frozenset(),
    select_kernel=select_kernel,
    fits=_fits,
)


def _gather_errors(group, error):
    errors = [None] * dist.get_world_size(group)
    dist.all_gather_object(errors, error, group=group)
    return [item for item in errors if item]


class _Workspace:
    def __init__(self, context, kernel):
        self.closed = False
        self.native = None
        error = None
        try:
            self.module = moe_runtime.get_module(FAMILY, kernel)
            self.native = self.module.Workspace(context.device.index, context.rank)
        except Exception as exception:  # noqa: BLE001 - propagate the failure to every rank
            error = str(exception)
        if errors := _gather_errors(context.group, error):
            if self.native is not None:
                self.native.close()
            raise RuntimeError(f"draft backbone workspace creation failed ({kernel}): {errors}")
        peers = [None] * TP
        dist.all_gather_object(
            peers, (socket.gethostname(), self.native.device_uuid(), self.native.ipc_handle()), group=context.group
        )
        if len({p[0] for p in peers}) != 1 or len({p[1] for p in peers}) != TP:
            raise ValueError("the draft backbone requires four distinct CUDA devices of one node")
        try:
            self.native.connect([p[2] for p in peers])
        except Exception as exception:  # noqa: BLE001
            error = str(exception)
        if errors := _gather_errors(context.group, error):
            self.native.close_imports()
            dist.barrier(group=context.group)
            self.native.close()
            raise RuntimeError(f"draft backbone IPC connection failed ({kernel}): {errors}")
        self.group = context.group

    def close(self):
        if self.closed:
            return
        torch.cuda.synchronize()
        dist.barrier(group=self.group)
        self.native.close_imports()
        dist.barrier(group=self.group)
        self.native.close()
        self.closed = True


class DraftBatchTpContext:
    """Collectively created resources of sequential plans (one TP4 group of four ranks on one node). Calls on a
    context run serialized: every rank, the same order, one stream. Call close on every rank after all uses and
    graphs have finished."""

    def __init__(self, group=None):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("context creation is not allowed during capture")
        if not dist.is_initialized() or dist.get_world_size(group) != TP:
            raise ValueError("an initialized single-node TP4 process group is required")
        self.group = group
        self.rank = dist.get_rank(group)
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.closed = False
        self._workspaces = {}

    def workspace(self, kernel):
        if kernel not in self._workspaces:
            self._workspaces[kernel] = _Workspace(self, kernel)
        return self._workspaces[kernel]

    def close(self):
        if self.closed:
            return
        for workspace in self._workspaces.values():
            workspace.close()
        self._workspaces.clear()
        self.closed = True


def create_draft_batch_tp_context(group=None) -> DraftBatchTpContext:
    """Collectively create the TP4 context; all four ranks call together."""
    return DraftBatchTpContext(group)


@dataclass
class DraftBatchInputs:
    """Graph-stable step inputs of B requests (request-major rows), rewritten in place before every replay."""

    input_ids: torch.Tensor  # int64 [7 B]
    positions: torch.Tensor  # int64 [7 B]
    slot_mapping: torch.Tensor  # int64 [7 B]: cache slot of each row, -1 skips the write
    page_table: torch.Tensor  # int32 [B, max_pages]
    kv_len: torch.Tensor  # int32 [B]: cached tokens of each request including its block
    cos_sin: torch.Tensor  # f32 [positions, 64]: cos | sin
    k_caches: list  # LAYERS x bf16 [slots, 128]
    v_caches: list  # LAYERS x bf16 [slots, 128]


class DraftBatchPlan:
    """Bound tensors of B requests for one fixed set of step buffers; ``run`` is graph-capturable.

    ``out`` (bf16 [7 B, 6144]) receives the final-normed hidden, identical on every rank; every call writes the
    blocks' K/V rows into the caches. Rank r's embedding shard must hold the ids [r V, (r + 1) V).
    """

    def __init__(self, context: DraftBatchTpContext, weights: DraftBackboneWeights, inputs: DraftBatchInputs,
                 out: torch.Tensor, kernel=None):
        if context.closed:
            raise RuntimeError("draft backbone context is closed")
        if len(weights.layers) != LAYERS:
            raise ValueError(f"the draft backbone has {LAYERS} layers")
        requests = int(inputs.kv_len.numel())
        kernel = kernel or select_kernel(requests)
        if int(weights.vocab_start) != context.rank * int(weights.embed.shape[0]):
            raise ValueError("rank r's embedding shard must start at r * vocab_rows")
        if inputs.input_ids.numel() != ROWS * requests:
            raise ValueError(f"{requests} requests take {ROWS * requests} rows")
        self.context = context
        tensors = []
        for i, layer in enumerate(weights.layers):
            tensors += [layer.qkv, layer.qkv_sf, layer.o, layer.o_sf, layer.gate_up, layer.gate_up_sf, layer.down,
                        layer.down_sf, layer.input_norm, layer.post_norm, layer.q_norm, layer.k_norm,
                        inputs.k_caches[i], inputs.v_caches[i]]
        tensors += [weights.embed, weights.final_norm, inputs.input_ids, inputs.positions, inputs.slot_mapping,
                    inputs.page_table, inputs.kv_len, inputs.cos_sin, out]
        workspace = context.workspace(kernel)
        self.native = workspace.module.Plan(workspace.native, requests, float(weights.eps), *tensors)
        self.out = out

    def run(self) -> torch.Tensor:
        if self.context.closed:
            raise RuntimeError("draft backbone context is closed")
        self.native.run()
        return self.out
