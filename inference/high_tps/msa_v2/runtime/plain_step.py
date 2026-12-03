"""The plain (non-speculative) step of the decode runtime: one target token per step.

``step[p]`` gathers the embedding of ``draft_tokens[p][0]``, runs every target layer on the single row in one
``ia_moe_q1_stack`` call, runs ``head_draft_q1`` with the target model's final norm on that row (greedy prediction),
then the step control with accept length 1 (next position, next input token ``draft_tokens[1 - p][0]``, the emitted
token).
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from inference.high_tps.msa_v2.runtime.config import EngineConfig
from inference.high_tps.msa_v2.runtime.graphs import Launch, capture_graph
from inference.high_tps.msa_v2.runtime.state import DecodeState, allocate_state, reset_sequence
from inference.high_tps.msa_v2.runtime.step_control import StepControl
from inference.high_tps.msa_v2.runtime.weights import PreshardedWeights, StackLayerArgs, WeightSource


def _layer_stack():
    from inference.high_tps.msa_v2.tp16.ia_moe_q1_stack import IaMoeStackDecodeQ1Tp16Wrapper
    from inference.high_tps.msa_v2.tp16.ia_moe_q1_stack.interface import MOE_ALL_PLAN_TENSORS

    return IaMoeStackDecodeQ1Tp16Wrapper, MOE_ALL_PLAN_TENSORS


class PlainStep:
    """Planned modules, state and graphs of the plain step on one rank."""

    def __init__(self, cfg: EngineConfig, rank: int, device: torch.device) -> None:
        self.cfg, self.rank, self.device = cfg, rank, torch.device(device)
        self.state: DecodeState | None = None
        self.stack = self.head = None
        self.step_control = StepControl()
        self.embed: torch.Tensor | None = None
        self.graphs: dict[str, torch.cuda.CUDAGraph] = {}

    def plan(self, weights: WeightSource) -> None:
        from inference.high_tps.msa_v2.tp16.head_draft_q1 import HeadDraftDecodeTp16Wrapper

        cfg, m = self.cfg, self.cfg.model
        if isinstance(weights, PreshardedWeights):
            weights.validate_layout(cfg.world_size, cfg.index_rank)
        common = {"rank": self.rank, "world_size": cfg.world_size, "device": self.device}
        self.state = allocate_state(cfg, self.rank, self.device)
        stack_cls, moe_names = _layer_stack()
        self.stack = stack_cls()
        self.stack.plan(cache_capacity=cfg.cache_capacity, **common, layers=StackLayerArgs(weights, cfg.model, moe_names), first_layer=0,
                        lookahead_distance=m.lookahead_distance, lookahead_source=m.lookahead_source,
                        index_rank=cfg.index_rank)
        head = weights.head()
        self.head = HeadDraftDecodeTp16Wrapper()
        self.head.plan(**common, lm_head_shard=head["lm_head_shard"], norm_gamma=head["norm_gamma"])
        del head
        self.step_control.plan(device=self.device, vocab_size=m.vocab_size)
        self.embed = weights.embed_table()
        torch.cuda.empty_cache()

    def _launches(self, parity: int) -> list[Launch]:
        s, m = self.state, self.cfg.model
        c, a, nxt = s.control, s.act, 1 - parity
        token = c.draft_tokens[parity, 0:1]
        ring = [a.ring[i] for i in range(m.ring_slots)]
        caches = [layer.as_dict() for layer in s.caches]
        sc, past_max = self.step_control, self.cfg.max_context

        def gather() -> None:
            sc.embed_gather(token, self.embed, a.x[parity])

        def layers() -> None:
            self.stack.run(a.x[parity], a.zeros, past=c.past_verify[parity:parity + 1], past_max=past_max,
                           positions=c.pos_verify[parity][0:1], rope=s.rope, ring=ring, caches=caches,
                           idx_force_begin=m.idx_force_begin, idx_force_end=m.idx_force_end, hidden_states=a.hidden,
                           residual_out=a.residual, output=a.output, route_ids=a.route_ids, attn_out=a.attn_out)

        def head() -> None:
            self.head.run(a.head_x, a.residual, c.row_sel_one, token=c.target_predict[0:1], hidden_norm=a.hidden_norm,
                          top_logit=a.top_logit)

        def control() -> None:
            sc.step_ctl(target_predict=c.target_predict, accept_len=c.accept_one, past_in=c.past_verify[parity:parity + 1],
                        chunk_next_tokens=c.chunk_next_tokens, eos_ids=c.eos_ids, emit_mode=c.emit_mode,
                        teacher_rows=c.teacher_rows, past_out=c.past_verify[nxt:nxt + 1], past_draft=c.past_draft,
                        pos_verify_out=c.pos_verify[nxt], pos_draft=c.pos_draft, bonus=c.draft_tokens[nxt, 0:1],
                        glue_tokens=c.glue_tokens, out_tokens=c.out_tokens, out_counts=c.out_counts, stop_flag=c.stop_flag)

        return [gather, layers, head, control]

    def capture(self) -> None:
        for parity in (0, 1):
            self.graphs[f"step[{parity}]"] = capture_graph(self._launches(parity), self.device)
            dist.barrier()
        reset_sequence(self.state)

    def close(self) -> None:
        self.graphs = {}
        for module in (self.head, self.stack):
            if module is not None:
                module.close()
        self.step_control.close()
        self.head = self.stack = None


__all__ = ["PlainStep"]
