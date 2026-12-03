"""The DSpark speculative step of the decode runtime.

One step of parity ``p`` is two graphs replayed back to back:

* ``step[p]`` -- the verify: gather the embeddings of ``draft_tokens[p]`` = ``[t, d1 .. d7]`` (the last accepted token
  and the seven draft tokens), run every target layer on the eight rows in one ``ia_moe_q8_stack`` call (the residual
  stream after the draft's target layers lands in ``aux``), run ``head_verify_q8`` (final norm, lm_head, greedy
  acceptance of the longest matching draft prefix plus one target token), then the step control (next position,
  next input token ``draft_tokens[1 - p][0]``, emitted tokens);
* ``loop[p]`` -- the draft: commit the accepted rows of ``aux`` to the draft's context, then draft seven tokens from the
  next input token into ``draft_tokens[1 - p][1 .. 7]``, all from the device words the verify step left.

``chunk[p]`` is the verify graph fed with ``chunk_tokens``: the full prefill chunks of a prompt.

The modules follow ``EngineConfig.world_size``: on 16 ranks the layer stack is ``ia_moe_q8_stack``, on 8 ranks
``ia_moe_q8_dcp8``. Both share ``plan(cache_capacity, rank, world_size, device, layers, first_layer,
lookahead_distance, lookahead_source)`` and ``run(x, residual, past, past_max, positions, rope, ring, caches, ...)``
with the step's ``past_verify`` word and one ``caches`` entry per layer holding the four cache tensors of
:class:`LayerCaches`. The verify head and the draft are the forms of the same group size.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from inference.high_tps.msa_v2.runtime.config import DraftConfig, EngineConfig
from inference.high_tps.msa_v2.runtime.graphs import Launch, capture_graph
from inference.high_tps.msa_v2.runtime.state import DecodeState, allocate_state, reset_sequence
from inference.high_tps.msa_v2.runtime.step_control import StepControl
from inference.high_tps.msa_v2.runtime.weights import PreshardedWeights, StackLayerArgs, WeightSource


def verify_stack(world_size: int, attention_parallel: str = "auto"):
    """The layer-stack wrapper class of ``world_size`` ranks and the names of every MoE plan tensor it accepts."""

    if world_size == 16:
        from inference.high_tps.msa_v2.tp16.ia_moe_q8_stack import MOE_ALL_PLAN_TENSORS, IaMoeStackDecodeTp16Wrapper

        return IaMoeStackDecodeTp16Wrapper, MOE_ALL_PLAN_TENSORS
    if attention_parallel == "tp7_index1":
        from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7 import MOE_ALL_PLAN_TENSORS, IaMoeStackAttentionTp7Wrapper
        return IaMoeStackAttentionTp7Wrapper, MOE_ALL_PLAN_TENSORS
    if attention_parallel == "tp8":
        from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp8 import MOE_ALL_PLAN_TENSORS, IaMoeStackAttentionTp8Wrapper

        return IaMoeStackAttentionTp8Wrapper, MOE_ALL_PLAN_TENSORS
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_dcp8 import MOE_ALL_PLAN_TENSORS, IaMoeStackDecodeTp8Wrapper

    return IaMoeStackDecodeTp8Wrapper, MOE_ALL_PLAN_TENSORS


def _verify_head(world_size: int):
    from inference.high_tps.msa_v2.head_verify_q8 import HeadVerifyDecodeTp8Wrapper, HeadVerifyDecodeTp16Wrapper

    return HeadVerifyDecodeTp16Wrapper if world_size == 16 else HeadVerifyDecodeTp8Wrapper


def _draft_module(world_size: int):
    """The draft wrapper class of ``world_size`` ranks and its ``draft_plan_tensors``."""

    if world_size == 8:
        from inference.high_tps.msa_v2.tp8.dspark_draft_tp8 import DSparkDraftDecodeTp8Wrapper, draft_plan_tensors

        return DSparkDraftDecodeTp8Wrapper, draft_plan_tensors
    from inference.high_tps.msa_v2.tp16.dspark_draft import DSparkDraftDecodeTp16Wrapper, draft_plan_tensors

    return DSparkDraftDecodeTp16Wrapper, draft_plan_tensors


class MtpStep:
    """Planned modules, state and graphs of the speculative step on one rank."""

    def __init__(self, cfg: EngineConfig, rank: int, device: torch.device) -> None:
        self.cfg, self.rank, self.device = cfg, rank, torch.device(device)
        self.draft_cfg: DraftConfig | None = None
        self.state: DecodeState | None = None
        self.stack = self.head = self.draft = None
        self.step_control = StepControl()
        self.embed: torch.Tensor | None = None
        self.graphs: dict[str, torch.cuda.CUDAGraph] = {}

    # -- plan (collective) --------------------------------------------------------------------------------------------
    def plan(self, weights: WeightSource) -> None:
        cfg, m = self.cfg, self.cfg.model
        if dist.is_initialized() and dist.get_world_size() != cfg.world_size:
            raise ValueError(f"EngineConfig.world_size is {cfg.world_size} but the default process group has "
                             f"{dist.get_world_size()} ranks")
        if isinstance(weights, PreshardedWeights):
            weights.validate_layout(cfg.world_size, cfg.index_rank)
        common = {"rank": self.rank, "world_size": cfg.world_size, "device": self.device}
        self.draft_cfg = weights.draft_config()
        if any(not 0 <= layer < m.num_layers for layer in self.draft_cfg.target_layers):
            raise ValueError("the draft's target layers must be layers of the target model")
        self.state = allocate_state(cfg, self.rank, self.device, aux_layers=len(self.draft_cfg.target_layers))
        stack_cls, moe_names = (verify_stack(cfg.world_size, cfg.attention_parallel) if cfg.attention_parallel in ("tp8", "tp7_index1")
                               else verify_stack(cfg.world_size))
        self.stack = stack_cls()
        index = {"index_rank": cfg.index_rank} if cfg.world_size == 16 else {}
        self.stack.plan(cache_capacity=cfg.cache_capacity, **common, layers=StackLayerArgs(weights, cfg.model, moe_names), first_layer=0,
                        lookahead_distance=m.lookahead_distance, lookahead_source=m.lookahead_source, **index)
        head = weights.head()
        self.head = _verify_head(cfg.world_size)()
        self.head.plan(**common, lm_head_shard=head["lm_head_shard"], norm_gamma=head["norm_gamma"])
        self.step_control.plan(device=self.device, vocab_size=m.vocab_size)
        self.embed = weights.embed_table()
        a = self.state.act
        draft_cls, draft_plan_tensors = _draft_module(cfg.world_size)
        self.draft = draft_cls()
        self.draft.plan(**common, weights=draft_plan_tensors(weights.draft(), **common),
                        embed_table=self.embed, lm_head_shard=head["lm_head_shard"], rope=self.state.rope, aux8=a.aux,
                        cache_capacity=cfg.cache_capacity, mask_token_id=self.draft_cfg.mask_token_id, rms_norm_eps=m.rms_norm_eps)
        del head
        torch.cuda.empty_cache()

    # -- graphs -------------------------------------------------------------------------------------------------------
    def _verify_launches(self, parity: int, chunk: bool) -> list[Launch]:
        s, m = self.state, self.cfg.model
        c, a, nxt = s.control, s.act, 1 - parity
        tokens = c.chunk_tokens if chunk else c.draft_tokens[parity]
        ring = [a.ring[i] for i in range(m.ring_slots)]
        caches = [layer.as_dict() for layer in s.caches]
        aux = [a.aux[k] for k in range(a.aux.shape[0])]
        aux_layers = self.draft_cfg.target_layers
        sc, past_max = self.step_control, self.cfg.max_context

        def gather() -> None:
            sc.embed_gather(tokens, self.embed, a.x[parity])

        def layers() -> None:
            self.stack.run(a.x[parity], a.zeros, past=c.past_verify[parity:parity + 1], past_max=past_max,
                           positions=c.pos_verify[parity], rope=s.rope, ring=ring, caches=caches,
                           idx_force_begin=m.idx_force_begin, idx_force_end=m.idx_force_end, hidden_states=a.hidden,
                           residual_out=a.residual, output=a.output, route_ids=a.route_ids, attn_out=a.attn_out, aux=aux,
                           aux_layers=aux_layers)

        def head() -> None:
            self.head.run(a.hidden, a.residual, tokens, c.accept_override, target_predict=c.target_predict,
                          accept_len=c.accept_len, hidden_norm=a.hidden_norm, top_logit=a.top_logit)

        def control() -> None:
            sc.step_ctl(target_predict=c.target_predict, accept_len=c.accept_len, past_in=c.past_verify[parity:parity + 1],
                        chunk_next_tokens=c.chunk_next_tokens, eos_ids=c.eos_ids, emit_mode=c.emit_mode,
                        teacher_rows=c.teacher_rows, past_out=c.past_verify[nxt:nxt + 1], past_draft=c.past_draft,
                        pos_verify_out=c.pos_verify[nxt], pos_draft=c.pos_draft, bonus=c.draft_tokens[nxt, 0:1],
                        glue_tokens=c.glue_tokens, out_tokens=c.out_tokens, out_counts=c.out_counts, stop_flag=c.stop_flag)

        return [gather, layers, head, control]

    def capture(self) -> None:
        """Capture ``step[p]`` / ``chunk[p]`` (verify) and ``loop[p]`` (draft) for both parities (collective)."""

        for parity in (0, 1):
            for name, chunk in (("step", False), ("chunk", True)):
                self.graphs[f"{name}[{parity}]"] = capture_graph(self._verify_launches(parity, chunk), self.device)
                dist.barrier()
        reset_sequence(self.state)
        c = self.state.control
        self.draft.bind_step(c.past_verify, c.accept_len, c.draft_tokens)
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        for parity in (0, 1):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.draft.run_step(parity)
            self.graphs[f"loop[{parity}]"] = graph
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)

    # -- host-driven draft calls of the prefill -------------------------------------------------------------------------
    def commit(self, start: int, rows: int) -> None:
        """Commit ``rows`` rows of ``aux`` (the verify rows just accepted) at context positions ``start ..``."""

        self.draft.commit(start, rows)

    def draft_tokens(self, anchor: int, past: int) -> torch.Tensor:
        """The seven draft tokens following ``anchor`` at position ``past`` (int32 [7] device tensor)."""

        return self.draft.draft(anchor, past)

    def reset(self) -> None:
        self.draft.reset()

    def close(self) -> None:
        self.graphs = {}
        for module in (self.draft, self.head, self.stack):
            if module is not None:
                module.close()
        self.step_control.close()
        self.draft = self.head = self.stack = None


__all__ = ["MtpStep", "verify_stack"]
