"""Reference pieces for the decode-runtime tests.

* :func:`emulate_step_ctl` -- the control words of ``runtime/csrc/src/step_control.cu`` computed with Python
  integers (same clamps, same trash-slot writes, same error bits).
* :class:`SyntheticWeights` -- a weight source for a small synthetic model with the module data contracts of
  ``tests/inference/high_tps/msa_v2/common.py`` (NVFP4 routed experts in the sparse layers, the dense FFN of the other
  layers in its MoE form), and a synthetic DSpark draft checkpoint (:class:`SyntheticDraftCheckpoint`).
* :class:`PlainReference` -- an eager, host-driven plain decode: one call of a separately planned ``ia_moe_q1_stack`` per
  step (the step's position passed from the host), ``head_draft_q1`` on the stack's hidden row and host arithmetic for
  the position and the next token: the expected tokens of the runtime's plain mode.
* :class:`MtpReference` -- an eager, host-driven speculative decode: one ``ia_moe_q8_stack`` + ``head_verify_q8`` call
  per verify step, the host-driven ``commit`` / ``draft`` calls of ``dspark_draft``, and host arithmetic for the
  positions, the accepted rows and the next tokens: the expected tokens of the runtime's MTP mode.

Both references plan the stack the runtime uses from the same weights and drive it step by step; the stack kernels are
the subject of the stack tests, the runtime tests check the engine's graphs, step control and bookkeeping against this
host-driven form.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Callable, Mapping

import torch

from tests.inference.high_tps.msa_v2.common import (
    HIDDEN,
    WORLD_SIZE,
    _bf16,
    _e4m3_bytes,
    head_vocab_shard,
    make_dense_ffn_moe_weights,
    make_generator,
    make_indexer_attention_weights,
    make_moe_nvfp4_weights,
)

Q = 8
MAX_EOS = 8
ERR_TOKEN = 1
ERR_ACCEPT = 2
VOCAB = 200064
VOCAB_SHARD = VOCAB // WORLD_SIZE  # 16 ranks; head_vocab_shard(world_size) in general
MASK_TOKEN_ID = 200058
DRAFT_LAYERS = 5
DRAFT_HEAD_DIM = 256
DRAFT_Q_ROWS = 128 * DRAFT_HEAD_DIM  # all query heads
DRAFT_FFN = 20480
DRAFT_FEATURES = 5  # target layers feeding the draft


def _i32(v: int) -> int:
    return (v + 2**31) % 2**32 - 2**31


def _clamp(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else (hi if v > hi else v)


def emulate_step_ctl(*, target_predict: list[int], accept_len: int, past_in: int, chunk_next_tokens: list[int],
                     eos_ids: list[int], emit_mode: int, teacher_rows: int, chain: int, out_tokens: list[int],
                     out_counts: list[int], stop_flag: int, error_flag: int) -> dict:
    """One control launch of the step control kernel on host values; returns every written word (rings updated in place)."""

    a = accept_len
    past = _i32(past_in + a)
    n_emit = a if emit_mode == 2 else (1 if emit_mode == 1 else 0)
    start = a - 1 if emit_mode == 1 else 0
    trash = len(out_tokens) - 1
    count_tok, count_cnt = out_tokens[0], out_counts[0]
    sel = [target_predict[_clamp(start + lane, 0, Q - 1)] for lane in range(Q)]
    mask = [lane < n_emit for lane in range(Q)]
    any_hit = any(mask[lane] and sel[lane] in eos_ids for lane in range(Q))
    for lane in range(Q):
        if mask[lane]:
            out_tokens[min(1 + count_tok + lane, trash)] = sel[lane]
    out_tokens[0] = _i32(count_tok + n_emit)
    out_counts[min(1 + count_cnt, len(out_counts) - 1)] = n_emit
    out_counts[0] = _i32(count_cnt + 1)
    return {
        "past_out": past,
        "pos_verify_out": [_i32(past + lane) for lane in range(Q)],
        "past_draft": [_i32(past + lane) for lane in range(chain)],
        "glue_tokens": [chunk_next_tokens[lane] if lane < teacher_rows else target_predict[lane] for lane in range(Q)],
        "bonus": target_predict[_clamp(a - 1, 0, Q - 1)],
        "stop_flag": max(stop_flag, 1 if any_hit else 0),
        "error_flag": error_flag | (0 if 1 <= a <= Q else ERR_ACCEPT),
    }


class SyntheticWeights:
    """Weights of a synthetic model on one rank of a ``world_size`` group (layer ``l`` uses seeds derived from ``seed`` and ``l``).

    Layers in ``model.dense_ffn_layers`` get a dense FFN in its four expert-shaped pieces, served as an MoE block by the
    runtime's loader rule (``make_dense_ffn_moe_weights``); the other layers get an MoE block with NVFP4 routed experts
    (``make_moe_nvfp4_weights``). The embedding table and the final norm are replicated; the lm_head shard is
    rank-local. On 8 ranks the attention builder seeds every rank alike, so its replicated tensors (the index K
    projection among them) agree across the ranks while the per-rank heads differ.
    """

    def __init__(self, model, rank: int, device: torch.device, seed: int = 4100, world_size: int = WORLD_SIZE) -> None:
        self.model, self.rank, self.device, self.seed, self.world_size = model, rank, torch.device(device), seed, world_size

    def ia(self, layer: int) -> dict[str, torch.Tensor]:
        seed = self.seed + 100 * layer + (self.rank if self.world_size == 16 else 0)
        return make_indexer_attention_weights(self.rank, self.device, seed=seed, world_size=self.world_size)

    def moe(self, layer: int) -> dict[str, torch.Tensor]:
        make = make_dense_ffn_moe_weights if layer in self.model.dense_ffn_layers else make_moe_nvfp4_weights
        return make(self.device, seed=self.seed + 50 + 100 * layer, rank=self.rank, world_size=self.world_size)

    def head(self) -> dict[str, torch.Tensor]:
        shared = make_generator(self.device, self.seed + 7)
        local = make_generator(self.device, self.seed + 8 + self.rank)
        shard = head_vocab_shard(self.world_size)
        return {"norm_gamma": _bf16((HIDDEN,), shared, 0.1), "lm_head_shard": _bf16((shard, HIDDEN), local, HIDDEN**-0.5)}

    def embed_table(self) -> torch.Tensor:
        return _bf16((VOCAB, HIDDEN), make_generator(self.device, self.seed + 9), 1.0)

    def draft_config(self):
        from inference.high_tps.msa_v2.runtime import DraftConfig

        layers = tuple(range(self.model.num_layers - DRAFT_FEATURES, self.model.num_layers))
        return DraftConfig(mask_token_id=MASK_TOKEN_ID, vocab_size=VOCAB, target_layers=layers)

    def draft(self) -> Mapping[str, torch.Tensor]:
        return SyntheticDraftCheckpoint(self.device, self.seed + 11)


class SyntheticDraftCheckpoint(Mapping):
    """A full DSpark draft checkpoint (identical on every rank) made tensor by tensor on access.

    MXFP8 projections: Gaussian E4M3 codes with one UE8M0 scale ``~ cols^-1/2`` per tensor; norms, fc and the markov
    matrices: Gaussian BF16.
    """

    def __init__(self, device: torch.device, seed: int) -> None:
        self.device, self.seed = torch.device(device), seed
        self._shapes: dict[str, tuple[str, tuple[int, ...]]] = {}
        for layer in range(DRAFT_LAYERS):
            p = f"layers.{layer}.decoder_layer."
            for name, rows, cols in (("self_attn.q_proj", DRAFT_Q_ROWS, HIDDEN), ("self_attn.k_proj", DRAFT_HEAD_DIM, HIDDEN),
                                     ("self_attn.v_proj", DRAFT_HEAD_DIM, HIDDEN), ("self_attn.o_proj", HIDDEN, DRAFT_Q_ROWS),
                                     ("mlp.gate_proj", DRAFT_FFN, HIDDEN), ("mlp.up_proj", DRAFT_FFN, HIDDEN),
                                     ("mlp.down_proj", HIDDEN, DRAFT_FFN)):
                self._shapes[p + name + ".weight"] = ("codes", (rows, cols))
                self._shapes[p + name + ".weight_scale_inv"] = ("scales", (rows, cols // 32))
            for name, n in (("input_layernorm", HIDDEN), ("post_attention_layernorm", HIDDEN), ("self_attn.q_norm", DRAFT_HEAD_DIM),
                            ("self_attn.k_norm", DRAFT_HEAD_DIM)):
                self._shapes[p + name + ".weight"] = ("norm", (n,))
        self._shapes["fc.weight"] = ("dense", (HIDDEN, DRAFT_FEATURES * HIDDEN))
        self._shapes["hidden_norm.weight"] = ("norm", (HIDDEN,))
        self._shapes["final_norm.weight"] = ("norm", (HIDDEN,))
        self._shapes["markov_head.markov_w1.weight"] = ("markov", (VOCAB, 256))
        self._shapes["markov_head.markov_w2.weight"] = ("markov", (VOCAB, 256))

    def __getitem__(self, name: str) -> torch.Tensor:
        kind, shape = self._shapes[name]
        gen = make_generator(self.device, self.seed + zlib.crc32(name.encode()))
        if kind == "codes":
            return _e4m3_bytes(shape, gen, 1.0)
        if kind == "scales":
            code = 127 - round(0.5 * math.log2(shape[1] * 32))
            return torch.full(shape, code, dtype=torch.uint8, device=self.device)
        scale = {"norm": 0.1, "markov": 0.05, "dense": shape[-1] ** -0.5}[kind]
        return _bf16(shape, gen, scale)

    def __iter__(self):
        return iter(self._shapes)

    def __len__(self) -> int:
        return len(self._shapes)


class PlainReference:
    """Eager plain decode over a separately planned ``ia_moe_q1_stack`` (all target layers, one call per step) and
    ``head_draft_q1`` (one rank of a collective run); the position, the ring and the caches are driven from the host."""

    def __init__(self, model, weights: SyntheticWeights, rank: int, device: torch.device, cache_capacity: int, rope: torch.Tensor):
        from inference.high_tps.msa_v2.tp16.head_draft_q1 import HeadDraftDecodeTp16Wrapper
        from inference.high_tps.msa_v2.tp16.ia_moe_q1_stack import IaMoeStackDecodeQ1Tp16Wrapper
        from inference.high_tps.msa_v2.tp16.ia_moe_q1_stack.interface import MOE_ALL_PLAN_TENSORS
        from inference.high_tps.msa_v2.runtime.weights import StackLayerArgs

        self.model, self.rank, self.device, self.rope = model, rank, torch.device(device), rope
        common = {"rank": rank, "world_size": WORLD_SIZE, "device": self.device}
        self.stack = IaMoeStackDecodeQ1Tp16Wrapper()
        self.stack.plan(cache_capacity=cache_capacity, **common, layers=StackLayerArgs(weights, model, MOE_ALL_PLAN_TENSORS),
                        first_layer=0, lookahead_distance=model.lookahead_distance, lookahead_source=model.lookahead_source)
        head = weights.head()
        self.head = HeadDraftDecodeTp16Wrapper()
        self.head.plan(**common, lm_head_shard=head["lm_head_shard"], norm_gamma=head["norm_gamma"])
        self.embed = weights.embed_table()
        bf = {"dtype": torch.bfloat16, "device": self.device}
        u8 = {"dtype": torch.uint8, "device": self.device}
        blocks = (cache_capacity + 15) // 16
        self.caches = []
        for _ in range(model.num_layers):
            if rank == 0:
                self.caches.append({"cache": None, "idx_cache": torch.zeros(blocks, 4, 64, **u8),
                                    "idx_cache_scales": torch.zeros(blocks, 4, 8, **u8), "idx_tail": torch.zeros(32, 128, **bf)})
            else:
                self.caches.append({"cache": torch.zeros(cache_capacity, 1, 256, **u8), "idx_cache": None, "idx_cache_scales": None,
                                    "idx_tail": None})
        self.ring = [torch.zeros(1, HIDDEN, **bf) for _ in range(model.ring_slots)]
        self.x, self.zeros, self.attn_out, self.residual_out, self.output = (torch.zeros(1, HIDDEN, **bf) for _ in range(5))
        self.hidden_pad = torch.zeros(8, HIDDEN, **bf)  # the head reads eight rows; row 0 is the stack's hidden row
        self.hidden = self.hidden_pad[0:1]
        self.route_ids = torch.zeros(1, 4, dtype=torch.int32, device=self.device)
        self.positions = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.row_sel = torch.ones(1, dtype=torch.int32, device=self.device)
        self.token = torch.zeros(1, dtype=torch.int32, device=self.device)
        self.hidden_norm = torch.zeros(1, HIDDEN, **bf)
        self.top_logit = torch.zeros(1, dtype=torch.float32, device=self.device)

    def _step(self, token: int, past: int) -> int:
        m = self.model
        self.x.copy_(self.embed[token:token + 1])
        self.positions.fill_(past)
        self.stack.run(self.x, self.zeros, past=past, positions=self.positions, rope=self.rope, ring=self.ring,
                       caches=self.caches, idx_force_begin=m.idx_force_begin, idx_force_end=m.idx_force_end,
                       hidden_states=self.hidden, residual_out=self.residual_out, output=self.output,
                       route_ids=self.route_ids, attn_out=self.attn_out)
        self.head.run(self.hidden_pad, self.residual_out, self.row_sel, token=self.token, hidden_norm=self.hidden_norm,
                      top_logit=self.top_logit)
        return int(self.token.item())

    def generate(self, prompt: list[int], max_new_tokens: int, eos: tuple[int, ...] = ()) -> list[int]:
        """Greedy plain decode: one step per prompt token, then one step per generated token."""

        pred = 0
        for past, token in enumerate(prompt):
            pred = self._step(token, past)
        out = [pred]
        past = len(prompt)
        while len(out) < max_new_tokens and out[-1] not in eos:
            out.append(self._step(out[-1], past))
            past += 1
        return out

    def close(self) -> None:
        for module in (self.head, self.stack):
            module.close()


class MtpReference:
    """Eager speculative decode over separately planned layer-stack, ``head_verify_q8`` and draft modules (one rank of a
    collective run; the stack is ``ia_moe_q8_stack`` on 16 ranks and ``ia_moe_q8_dcp8`` on 8, the draft ``dspark_draft`` on 16
    ranks and ``dspark_draft_tp8`` on 8, as in the runtime)."""

    def __init__(self, model, weights: SyntheticWeights, rank: int, device: torch.device, cache_capacity: int, rope: torch.Tensor,
                 max_context: int, world_size: int = WORLD_SIZE):
        if world_size == 8:
            from inference.high_tps.msa_v2.tp8.dspark_draft_tp8 import DSparkDraftDecodeTp8Wrapper as DraftWrapper
            from inference.high_tps.msa_v2.tp8.dspark_draft_tp8 import draft_plan_tensors
        else:
            from inference.high_tps.msa_v2.tp16.dspark_draft import DSparkDraftDecodeTp16Wrapper as DraftWrapper
            from inference.high_tps.msa_v2.tp16.dspark_draft import draft_plan_tensors
        from inference.high_tps.msa_v2.head_verify_q8 import HeadVerifyDecodeTp8Wrapper, HeadVerifyDecodeTp16Wrapper
        from inference.high_tps.msa_v2.runtime import EngineConfig
        from inference.high_tps.msa_v2.runtime.mtp_step import verify_stack
        from inference.high_tps.msa_v2.runtime.state import allocate_layer_caches
        from inference.high_tps.msa_v2.runtime.weights import StackLayerArgs

        self.model, self.rank, self.device, self.rope, self.max_context = model, rank, torch.device(device), rope, max_context
        common = {"rank": rank, "world_size": world_size, "device": self.device}
        self.draft_cfg = weights.draft_config()
        stack_cls, moe_names = verify_stack(world_size)
        self.stack = stack_cls()
        self.stack.plan(cache_capacity=cache_capacity, **common, layers=StackLayerArgs(weights, model, moe_names),
                        first_layer=0, lookahead_distance=model.lookahead_distance, lookahead_source=model.lookahead_source)
        head = weights.head()
        self.head = HeadVerifyDecodeTp16Wrapper() if world_size == 16 else HeadVerifyDecodeTp8Wrapper()
        self.head.plan(**common, lm_head_shard=head["lm_head_shard"], norm_gamma=head["norm_gamma"])
        self.embed = weights.embed_table()
        bf = {"dtype": torch.bfloat16, "device": self.device}
        i32 = {"dtype": torch.int32, "device": self.device}
        cfg = EngineConfig(mode="mtp", max_context=cache_capacity - 15, model=model, world_size=world_size)
        self.caches = [allocate_layer_caches(cfg, rank, self.device).as_dict() for _ in range(model.num_layers)]
        self.ring = [torch.zeros(Q, HIDDEN, **bf) for _ in range(model.ring_slots)]
        self.x, self.zeros, self.attn_out = (torch.zeros(Q, HIDDEN, **bf) for _ in range(3))
        self.hidden, self.residual, self.output, self.hidden_norm = (torch.zeros(Q, HIDDEN, **bf) for _ in range(4))
        self.route_ids = torch.zeros(Q, 4, **i32)
        self.top_logit = torch.zeros(Q, dtype=torch.float32, device=self.device)
        self.aux = torch.zeros(len(self.draft_cfg.target_layers), Q, HIDDEN, **bf)
        self.tokens, self.target_predict = torch.zeros(Q, **i32), torch.zeros(Q, **i32)
        self.override, self.accept_len = torch.zeros(1, **i32), torch.zeros(1, **i32)
        self.past = torch.zeros(1, **i32)
        self.draft = DraftWrapper()
        self.draft.plan(**common, weights=draft_plan_tensors(weights.draft(), **common), embed_table=self.embed,
                        lm_head_shard=head["lm_head_shard"], rope=rope, aux8=self.aux, cache_capacity=cache_capacity,
                        mask_token_id=self.draft_cfg.mask_token_id, rms_norm_eps=model.rms_norm_eps)

    def _verify(self, tokens: list[int], past: int, override: int) -> tuple[int, list[int]]:
        """One verify step on the eight rows ``tokens`` at positions ``past ..``: (accepted rows, target predictions)."""

        m = self.model
        self.tokens.copy_(torch.tensor(tokens, dtype=torch.int32))
        self.x.copy_(self.embed[self.tokens.long()])
        self.past.fill_(past)
        self.override.fill_(override)
        positions = torch.arange(past, past + Q, dtype=torch.int64, device=self.device)
        self.stack.run(self.x, self.zeros, past=self.past, past_max=self.max_context, positions=positions, rope=self.rope,
                       ring=self.ring, caches=self.caches, idx_force_begin=m.idx_force_begin, idx_force_end=m.idx_force_end,
                       hidden_states=self.hidden, residual_out=self.residual, output=self.output, route_ids=self.route_ids,
                       attn_out=self.attn_out, aux=[self.aux[k] for k in range(self.aux.shape[0])],
                       aux_layers=self.draft_cfg.target_layers)
        self.head.run(self.hidden, self.residual, self.tokens, self.override, target_predict=self.target_predict,
                      accept_len=self.accept_len, hidden_norm=self.hidden_norm, top_logit=self.top_logit)
        accepted = int(self.accept_len.item())
        if override and accepted != override:
            raise AssertionError(f"forced {override} rows, the head accepted {accepted}")
        return accepted, self.target_predict.tolist()

    def prefill(self, prompt: list[int]) -> int:
        """Prompt chunks of eight rows (all accepted and committed); the first generated token."""

        self.draft.reset()
        full = (len(prompt) - 1) // Q
        for c in range(full):
            self._verify(prompt[Q * c:Q * c + Q], Q * c, Q)
            self.draft.commit(Q * c, Q)
        tail = prompt[Q * full:]
        k = len(tail)
        _, predict = self._verify(tail + [0] * (Q - k), Q * full, k)
        self.draft.commit(Q * full, k)
        return predict[k - 1]

    def generate(self, prompt: list[int], max_new_tokens: int, eos: tuple[int, ...] = (),
                 accept: Callable[[int], int] | None = None) -> tuple[list[int], list[int]]:
        """Greedy speculative decode (``accept(step)`` forces the accepted rows of decode step ``step``):
        (generated tokens, accepted rows per decode step)."""

        anchor = self.prefill(prompt)
        out, accepts = [anchor], []
        past = len(prompt)
        if max_new_tokens <= 1 or anchor in eos:
            return out, accepts
        drafts = self.draft.draft(anchor, past).tolist()
        step = 0
        while True:
            a, predict = self._verify([anchor] + drafts, past, accept(step) if accept else 0)
            accepts.append(a)
            self.draft.commit(past, a)
            past += a
            for token in predict[:a]:
                out.append(token)
                if token in eos or len(out) >= max_new_tokens:
                    return out, accepts
            anchor = predict[a - 1]
            drafts = self.draft.draft(anchor, past).tolist()
            step += 1

    def close(self) -> None:
        for module in (self.draft, self.head, self.stack):
            module.close()


__all__ = ["MtpReference", "PlainReference", "SyntheticDraftCheckpoint", "SyntheticWeights", "emulate_step_ctl"]
