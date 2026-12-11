"""Explicit ownership of rank-local TP4 Attention communication resources."""

from dataclasses import dataclass, field

import torch
import torch.distributed as dist

from inference.high_tps.msa_v1.common.communication import (
    Tp4AllReduceWorkspace,
    create_tp_allreduce_workspace,
    destroy_tp_allreduce_workspace,
)


@dataclass
class AttentionTpContext:
    """Collective TP4 storage kept alive through Graph replay.

    Every runner on a context shares its writable storage: the TP4 workspace (one-request
    mailbox, multi-token mailbox regions and their generation words) and the kernel arenas (one
    per kernel family, or build variant of a family, and request count, holding that kernel
    instance's call epoch, counters and per-call intermediates). Calls on one context must
    therefore run serialized: every rank issues the same calls in the same order on one stream
    (or in one CUDA Graph). Runners of different contexts share nothing.
    """

    workspace: Tp4AllReduceWorkspace | None = None
    composed_workspace: object | None = None
    owns_workspaces: bool = False
    closed: bool = False
    # Physical rows per call the workspaces were sized (and the multi-token mailbox reset) for:
    # calls serve at most max_tokens / 8 requests.
    max_tokens: int = 8
    # (kernel family or family:variant, requests per call) -> zero-initialized rank-private uint8 arena.
    arenas: dict = field(default_factory=dict, compare=False, repr=False)

    def validate(self, device) -> None:
        if self.closed:
            raise RuntimeError("the Attention TP context is closed")
        if type(self.max_tokens) is not int or self.max_tokens not in range(8, 257, 8):
            raise ValueError("max_tokens must be a multiple of 8 in [8, 256]")
        if self.workspace is not None:
            self.require_multicast_workspace(device)
        if self.composed_workspace is not None:
            self.require_composed_workspace()

    def require_multicast_workspace(self, device) -> None:
        if not isinstance(self.workspace, Tp4AllReduceWorkspace):
            raise TypeError(
                "the non-mega, mega and mega_v0 Attention backends require a Tp4AllReduceWorkspace"
            )
        if not self.workspace.ready or self.workspace.world_size != 4:
            raise ValueError("an open TP4 multicast workspace is required")
        if self.workspace.device != device.index:
            raise ValueError("the TP4 workspace must use the weights' CUDA device")

    def require_composed_workspace(self) -> None:
        if self.composed_workspace is None:
            raise ValueError("composed Attention requires a FlashInfer TP4 workspace")
        if getattr(self.composed_workspace, "world_size", None) != 4:
            raise ValueError("the composed Attention workspace must use TP4")

    def kernel_arena(self, family, batch, size, device) -> torch.Tensor:
        """The arena of the `family` kernel instance serving `batch` requests per call, created
        zeroed on first use and shared by every runner on this context. The arena holds the
        instance's call epoch (advanced once per call) and its epoch-tagged per-call records, so
        consecutive calls of any runners (layers) continue one call sequence and a record left by
        an earlier call carries an earlier epoch."""
        if self.closed:
            raise RuntimeError("the Attention TP context is closed")
        arena = self.arenas.get((family, batch))
        if arena is None:
            arena = torch.zeros(size, dtype=torch.uint8, device=device)
            self.arenas[family, batch] = arena
        elif arena.numel() != size or arena.device != device:
            raise ValueError(f"the {family} arena of {batch} requests per call has another size")
        return arena

    def close(self) -> None:
        """Collectively release owned resources after Graphs and GPU work finish."""
        if self.closed:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("TP context destruction is not allowed during capture")
        if self.owns_workspaces:
            torch.cuda.synchronize()
            if self.composed_workspace is not None:
                self.composed_workspace.destroy()
            if self.workspace is not None:
                destroy_tp_allreduce_workspace(self.workspace)
        self.arenas.clear()
        self.closed = True


def create_attention_tp_context(
    *,
    backend=None,
    group=None,
    group_id,
    slot_id=0,
    allreduce_backend="auto",
    max_tokens=8,
    peer_mappings=False,
):
    """Collectively allocate one backend's TP4 workspace outside capture.

    ``backend``: as in ``create_attention_runner`` (``None``: the non-mega kernels). The non-mega,
    mega and mega_v0 backends share one TP4 multicast workspace layout, so a context created for
    any of them serves runners of all three (calls of more than one request: non-mega and mega).
    ``max_tokens``: physical rows per call (8 per request, a multiple of 8 up to 256); above 8 for
    the non-mega, mega and composed backends, which then serve up to ``max_tokens / 8`` requests
    per call. ``peer_mappings`` (non-mega, mega, mega_v0): also map every peer rank's workspace
    allocation into this process (``workspace.peer_ptrs``). On a ``mega`` context this enables the
    context-parallel indexer mode of the mega kernels: a request whose history is long enough is
    scored over the four ranks instead of one index head per rank, with the same outputs.
    """
    if backend not in (None, "mega", "mega_v0", "composed", "composed-subgraph"):
        raise ValueError(f"unknown Attention backend: {backend}")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("TP context creation is not allowed during capture")
    if not isinstance(group_id, str) or not group_id:
        raise ValueError("group_id must be nonempty")
    if type(slot_id) is not int or slot_id < 0:
        raise ValueError("slot_id must be a nonnegative integer")
    if type(max_tokens) is not int or max_tokens not in range(8, 257, 8):
        raise ValueError("max_tokens must be a multiple of 8 in [8, 256]")
    if max_tokens > 8 and backend not in (None, "mega", "composed"):
        raise ValueError(f"the {backend} TP4 workspace serves 8 rows per call")
    if type(peer_mappings) is not bool:
        raise TypeError("peer_mappings must be a bool")
    if peer_mappings and backend not in (None, "mega", "mega_v0"):
        raise ValueError(
            "peer_mappings applies to the TP4 workspace of the non-mega, mega and mega_v0 backends"
        )
    if not dist.is_initialized() or dist.get_world_size(group) != 4:
        raise ValueError("an initialized single-node TP4 process group is required")
    rank = dist.get_rank(group)
    device = torch.cuda.current_device()
    configuration = (backend, group_id, slot_id, allreduce_backend, max_tokens, peer_mappings)
    configurations = [None] * 4
    dist.all_gather_object(configurations, configuration, group=group)
    if any(value != configuration for value in configurations):
        raise ValueError("all TP ranks must select the same context configuration")
    if backend in (None, "mega", "mega_v0"):
        requested_size, reset = 1024 * 1024, None
        if backend is None:
            from inference.high_tps.msa_v1.attention import _build, _kernel_backend

            requested_size, reset = _kernel_backend.multi_token_workspace(
                _build.FAMILY, device, max_tokens
            )
        elif backend == "mega":
            from inference.high_tps.msa_v1.mega_attention import multi_token_workspace

            requested_size, reset = multi_token_workspace(device, max_tokens)
        workspace = create_tp_allreduce_workspace(
            rank, 4, group_id, slot_id, device, requested_size=requested_size,
            peer_mappings=peer_mappings,
        )
        if reset is not None:
            # Every rank initializes its copy of the multi-request regions before any peer can
            # publish into it.
            reset(workspace)
            torch.cuda.synchronize()
            dist.barrier(group)
        return AttentionTpContext(workspace=workspace, owns_workspaces=True, max_tokens=max_tokens)
    from flashinfer.comm import create_allreduce_fusion_workspace
    from flashinfer.comm.comm_backend import TorchDistBackend

    workspace = create_allreduce_fusion_workspace(
        backend=allreduce_backend,
        world_size=4,
        rank=rank,
        max_token_num=max_tokens,
        hidden_dim=6144,
        dtype=torch.bfloat16,
        gpus_per_node=4,
        comm_backend=TorchDistBackend(group),
    )
    return AttentionTpContext(
        composed_workspace=workspace, owns_workspaces=True, max_tokens=max_tokens
    )
