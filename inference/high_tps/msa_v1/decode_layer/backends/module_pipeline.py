"""Attention of this rank's data-parallel group (TP4) feeding the MoE (TP8, mega or non-mega)."""

import torch
import torch.distributed as dist

_HIDDEN = 6144
_ATTENTION_OPERANDS = (
    "layer_input",
    "positions",
    "slot_mapping",
    "cos_sin_cache",
    "cache",
    "buffers",
    "plan_info",
)


class ModulePipeline:
    """One prepared TP4 Attention runner and one prepared MoE runner (mega or non-mega) of the same layer."""

    def __init__(self, attention, moe):
        self.attention = attention
        self.moe = moe
        self.device = moe.device
        self.data_parallel_group = moe.tp_context.data_parallel_group

    def prepare(self, *, requests, q_len, **attention_inputs):
        """Collectively bind one call of `requests` = (n_0, n_1) requests of eight query rows.

        This rank's group g holds n_g requests: the Attention operands describe them (8 n_g
        physical rows, plan_info of n_g requests); a rank whose group holds none (a call of one
        request) passes no Attention operand. The MoE binds the Attention outputs
        post_attention_norm / attention_residual [8 n_g, 6144] as hidden / residual without copy.
        Every rank must prepare the same layouts in the same order; an invalid operand on any rank
        raises ValueError on every rank.
        """
        from inference.high_tps.msa_v1.decode_layer.plan import DecodeLayerPlan

        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("plan preparation is not allowed during capture")
        attention, error = None, None
        try:
            attention = self._prepare_attention(requests, q_len, attention_inputs)
        except Exception as exception:  # noqa: BLE001 - raise the failure on every rank
            error = f"{type(exception).__name__}: {exception}"
        group = self.moe.tp_context.group
        errors = [None] * dist.get_world_size(group)
        dist.all_gather_object(errors, error, group=group)
        failed = [f"rank {rank}: {item}" for rank, item in enumerate(errors) if item]
        if failed:
            raise ValueError("decode-layer preparation failed: " + "; ".join(failed[:4]))
        if attention is None:
            hidden = torch.empty((0, _HIDDEN), dtype=torch.bfloat16, device=self.device)
            residual = torch.empty((0, _HIDDEN), dtype=torch.bfloat16, device=self.device)
        else:
            hidden = attention.buffers.post_attention_norm
            residual = attention.buffers.attention_residual
        moe = self.moe.prepare(q_len=q_len, requests=requests, hidden=hidden, residual=residual)
        return DecodeLayerPlan(requests=requests, attention=attention, moe=moe)

    def _prepare_attention(self, requests, q_len, attention_inputs):
        """Validate the call and bind this group's Attention call (None for a group without
        requests)."""
        if not isinstance(requests, tuple) or len(requests) != 2:
            raise ValueError("requests must be a tuple (n_0, n_1)")
        self.moe.select_kernel(requests)
        if q_len != 8:
            raise ValueError("the decode layer serves q_len=8 (eight query rows per request)")
        unknown = set(attention_inputs) - set(_ATTENTION_OPERANDS)
        if unknown:
            raise TypeError(f"unknown Attention operands: {sorted(unknown)}")
        local = requests[self.data_parallel_group]
        if local == 0:
            if any(value is not None for value in attention_inputs.values()):
                raise ValueError("ranks of a group without requests bind no Attention operands")
            return None
        missing = [name for name in _ATTENTION_OPERANDS if attention_inputs.get(name) is None]
        if missing:
            raise ValueError(f"missing Attention operands: {missing}")
        attention = self.attention.prepare(q_len=q_len, **attention_inputs)
        if attention.batch_size != local:
            raise ValueError(
                f"the Attention operands describe {attention.batch_size} requests; group "
                f"{self.data_parallel_group} holds {local}"
            )
        return attention
