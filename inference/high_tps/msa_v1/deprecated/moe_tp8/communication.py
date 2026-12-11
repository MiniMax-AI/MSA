"""Explicit ownership of single-node TP8 communication state."""

import torch
import torch.distributed as dist


class MoeTp8Context:
    """Collectively created resources shared by sequential plans.

    Call close on every rank after all uses and graphs have finished.
    Contexts must not be shared by concurrent execution streams.
    """

    # Kernel variant compiled for this context.
    _kernel_variant = "moe_tp8_mega"

    def __init__(self, *, group, group_id, _variant_config=()):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("context creation is not allowed during capture")
        if not isinstance(group_id, str) or not group_id:
            raise ValueError("group_id must be a non-empty string")
        if not dist.is_initialized() or dist.get_world_size(group) != 8:
            raise ValueError("an initialized single-node TP8 process group is required")
        self.group = group
        self.rank = dist.get_rank(group)
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.closed = False
        self._workspace = None
        self._workspace_args = tuple(_variant_config)
        identifiers = [None] * 8
        dist.all_gather_object(identifiers, (group_id, self._workspace_args), group=group)
        if len(set(identifiers)) != 1:
            raise ValueError("all TP ranks must select the same context configuration")
        # Plans of one context share this output; each call overwrites it.
        self.output = torch.empty(
            (self._output_rows(), 6144), dtype=torch.bfloat16, device=self.device
        )

    def _output_rows(self):
        return 8

    def _native_workspace(self):
        # Created collectively by the first plan.
        if self._workspace is None:
            from inference.high_tps.msa_v1.deprecated.moe_tp8._native import NativeWorkspace

            self._workspace = NativeWorkspace(self)
        return self._workspace

    def close(self):
        if self.closed:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("context destruction is not allowed during capture")
        with torch.cuda.device(self.device):
            torch.cuda.synchronize()
            if self._workspace is not None:
                self._workspace.close()
                self._workspace = None
            self.closed = True


def create_moe_tp8_context(*, group=None, group_id):
    """Create TP8 resources collectively on each rank's current CUDA device."""
    return MoeTp8Context(group=group, group_id=group_id)
